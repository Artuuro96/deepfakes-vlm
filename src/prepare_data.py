"""Empareja DD-VQA (DQ_FF++) con frames de FaceForensics++ c23 y escribe <out>/{train,test}.jsonl.

DD-VQA no da indice de frame: hay UNA entrada por (metodo, video). Usamos el primer frame
del video con cara detectada (MTCNN, tope 50 frames) y la misma imagen para todas sus preguntas.
- Train: train_set + val oficiales, todas las preguntas (qid 0-5), ~4000 pares.
- Test: test_set oficial, solo qid 0 (pregunta general), una fila por imagen.
Sin FaceShifter.

Uso: python src/prepare_data.py --ffpp /ruta/a/ffpp [--limit 10 --out-dir data/_probe]
"""
import argparse, json, random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DDVQA = ROOT / "external" / "Research-DD-VQA" / "DQ_FF++"
SEED = 42
METHODS = {"0": "Deepfakes", "1": "Face2Face", "3": "FaceSwap", "6": "NeuralTextures", "5": "Original"}


def video_info(ffpp: Path, key: str):
    """key -> (metodo_id, video_id(target), ids involucrados, ruta mp4)."""
    p = key.split("_")
    if p[0] == "5":
        return p[0], p[1], {p[1]}, ffpp / "original_sequences" / "youtube" / "c23" / "videos" / f"{p[1]}.mp4"
    return p[0], p[1], {p[1], p[2]}, ffpp / "manipulated_sequences" / METHODS[p[0]] / "c23" / "videos" / f"{p[1]}_{p[2]}.mp4"


def load_entries(split_dirs):
    out = {}
    for sd in split_dirs:
        for f in (DDVQA / sd).glob("*/*.json"):
            if f.parent.name != "FaceShifter":
                out.update(json.loads(f.read_text(encoding="utf-8")))
    return {k: v for k, v in out.items() if k.split("_")[0] in METHODS}


def val_entries():
    tot = json.loads((DDVQA / "total.json").read_text(encoding="utf-8"))
    seen = set(load_entries(["train_set", "test_set"]))
    return {k: v for k, v in tot.items() if k not in seen and k.split("_")[0] in METHODS}


class FaceCropper:
    def __init__(self, size=224, margin=1.3, device=None):
        import torch
        from facenet_pytorch import MTCNN
        self.size, self.margin = size, margin
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.mtcnn = MTCNN(keep_all=False, device=device)

    def __call__(self, bgr):
        import cv2
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        boxes, _ = self.mtcnn.detect(rgb)
        if boxes is None:
            return None
        x1, y1, x2, y2 = boxes[0]
        cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * self.margin
        h, w = rgb.shape[:2]
        a, b = int(max(cx - s / 2, 0)), int(max(cy - s / 2, 0))
        c, d = int(min(cx + s / 2, w)), int(min(cy + s / 2, h))
        crop = bgr[b:d, a:c]
        if crop.size == 0:
            return None
        return cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA)


def first_face_crop(path: Path, cropper, max_frames=50, rel_start=0.0):
    """Primer frame con cara a partir de la posicion relativa rel_start del video."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        if rel_start > 0:
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * rel_start))
        for _ in range(max_frames):
            ok, fr = cap.read()
            if not ok:
                return None
            crop = cropper(fr)
            if crop is not None:
                return crop
    finally:
        cap.release()
    return None


def build(entries, ffpp, img_dir, cropper, stats, n_target=None, general_only=False, limit=None, frames=1):
    """frames=1: primer frame con cara. frames=k>1: ademas frames con cara desde 1/k, 2/k... del video,
    misma explicacion de DD-VQA para todos (la anotacion es por video)."""
    import cv2
    keys = sorted(entries)
    random.Random(SEED).shuffle(keys)
    if limit:
        keys = keys[:limit]
    img_dir.mkdir(parents=True, exist_ok=True)
    rows, used_ids = [], set()
    for key in keys:
        if n_target and len(rows) >= n_target:
            break
        qas = entries[key]
        if general_only:
            if "0" not in qas:
                stats["sin_qid0"] += 1
                continue
            qas = {"0": qas["0"]}
        m, vid, ids, vp = video_info(ffpp, key)
        if not vp.exists():
            stats["video_inexistente"] += 1
            continue
        imgs = []
        for i in range(frames):
            img = img_dir / (f"{key}.jpg" if frames == 1 else f"{key}_f{i}.jpg")
            if not img.exists():
                crop = first_face_crop(vp, cropper, rel_start=i / frames)
                if crop is None:
                    stats["sin_cara_en_50_frames"] += 1
                    continue
                cv2.imwrite(str(img), crop)
            imgs.append(img)
        if not imgs:
            continue
        used_ids |= ids
        for img in imgs:
            for qid in sorted(qas, key=int):
                qa = qas[qid]
                rows.append({
                    "image_path": img.relative_to(ROOT).as_posix(),
                    "label": "real" if m == "5" else "fake",
                    "manipulation": METHODS[m],
                    "video_id": vid,
                    "question": qa["question"],
                    "reference_explanation": qa["answer"][0],
                })
    return rows, used_ids


def write_jsonl(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def summary(name, rows):
    imgs = {r["image_path"]: r for r in rows}.values()
    print(f"[{name}] filas={len(rows)} imagenes={len(imgs)} videos={len({r['video_id'] for r in rows})}")
    print(f"  etiqueta (imagenes): {dict(Counter(r['label'] for r in imgs))}")
    print(f"  metodo (imagenes):   {dict(Counter(r['manipulation'] for r in imgs))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ffpp", required=True, type=Path)
    ap.add_argument("--n-train", type=int, default=4000, help="0 = todas las entradas")
    ap.add_argument("--frames", type=int, default=1, help="frames por video en train")
    ap.add_argument("--train-general-only", action="store_true", help="train solo con la pregunta general")
    ap.add_argument("--cpu", action="store_true", help="MTCNN en CPU (si la GPU esta ocupada)")
    ap.add_argument("--limit", type=int, default=None, help="max entradas por split (pruebas)")
    ap.add_argument("--out-dir", type=Path, default=Path("data"))
    a = ap.parse_args()
    out = ROOT / a.out_dir

    train = {**load_entries(["train_set"]), **val_entries()}
    test = load_entries(["test_set"])
    # Sin fugas: quita de train toda entrada que comparta un video (target o source) con test.
    test_ids = set().union(*(video_info(a.ffpp, k)[2] for k in test))
    n0 = len(train)
    train = {k: v for k, v in train.items() if not (video_info(a.ffpp, k)[2] & test_ids)}
    print(f"train: {n0 - len(train)} entradas quitadas por compartir video con test")
    cropper = FaceCropper(device="cpu" if a.cpu else None)

    st_tr, st_te = Counter(), Counter()
    tr, ids_tr = build(train, a.ffpp, out / "frames" / "train", cropper, st_tr, n_target=a.n_train or None,
                       general_only=a.train_general_only, limit=a.limit, frames=a.frames)
    te, ids_te = build(test, a.ffpp, out / "frames" / "test", cropper, st_te, general_only=True, limit=a.limit)
    write_jsonl(tr, out / "train.jsonl")
    write_jsonl(te, out / "test.jsonl")

    summary("train", tr)
    summary("test", te)
    print(f"descartes train: {dict(st_tr)} | test: {dict(st_te)}")
    common_target = {r["video_id"] for r in tr} & {r["video_id"] for r in te}
    print(f"video_id (target) en comun train/test: {len(common_target)}")
    print(f"ids de video (target o source) en comun train/test: {len(ids_tr & ids_te)}")


if __name__ == "__main__":
    main()
