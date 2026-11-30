"""Extrae 10 caras (224 px) igualmente espaciadas por video FF++ c23 (original + 4 metodos),
splits oficiales -> data/ffpp_frames/<split>/<method>/<video>_<k>.jpg + index_<split>.jsonl.
Excluye de train/val todo video cuyo target o source este en DD-VQA test (data/test.jsonl). Reanudable.

Uso: python src/extract_frames.py [--device cuda|cpu] [--shard i --nshards n]
"""
import argparse, json, os, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from prepare_data import FaceCropper  # noqa: E402

FFPP = Path(os.environ.get("FFPP", "ffpp"))  # carpeta de FaceForensics++ (variable de entorno FFPP)
SPLIT = ROOT / "external" / "Research-DD-VQA" / "DQ_FF++" / "split"
OUT = ROOT / "data" / "ffpp_frames"
METHODS = ["Original", "Face2Face", "Deepfakes", "FaceSwap", "NeuralTextures"]
K = 5
MAXP = {"test": 70, "val": 70, "train": 360}


def ddvqa_test_ids():
    ids = set()
    for l in (ROOT / "data" / "test.jsonl").read_text(encoding="utf-8").splitlines():
        stem = Path(json.loads(l)["image_path"]).stem
        p = stem.split("_")
        ids |= set(p[1:3]) if p[0] != "5" else {p[1]}
    return ids


def videos(split):
    pairs = json.loads((SPLIT / f"{split}.json").read_text())[:MAXP[split]]
    out = []
    for a, b in pairs:
        for v in (a, b):
            out.append(("Original", v, {v}, FFPP / "original_sequences/youtube/c23/videos" / f"{v}.mp4"))
        for m in METHODS[1:]:
            for t, s in ((a, b), (b, a)):
                out.append((m, f"{t}_{s}", {t, s}, FFPP / "manipulated_sequences" / m / "c23/videos" / f"{t}_{s}.mp4"))
    return out


def fast_crop(cropper, bgr, det_side=360):
    """Misma logica que FaceCropper (MTCNN, margen 1.3, 224) pero detecta en el frame reducido y recorta del original."""
    import cv2
    h, w = bgr.shape[:2]
    f = min(1.0, det_side / min(h, w))
    small = cv2.resize(bgr, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA) if f < 1 else bgr
    boxes, _ = cropper.mtcnn.detect(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    if boxes is None:
        return None
    x1, y1, x2, y2 = boxes[0] / f
    cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * cropper.margin
    a, b = int(max(cx - s / 2, 0)), int(max(cy - s / 2, 0))
    c, d = int(min(cx + s / 2, w)), int(min(cy + s / 2, h))
    crop = bgr[b:d, a:c]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (cropper.size, cropper.size), interpolation=cv2.INTER_AREA)


def extract(vp, dst_dir, vid, cropper):
    import cv2
    todo = [k for k in range(K) if not (dst_dir / f"{vid}_{k}.jpg").exists()]
    if not todo:
        return K
    cap = cv2.VideoCapture(str(vp))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok_n = K - len(todo)
    for k in todo:
        pos = int((k + 0.5) * n / K)
        for t in range(6):  # si no hay cara, probar frames siguientes
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(pos + t * 5, n - 1))
            ok, fr = cap.read()
            if not ok:
                break
            crop = fast_crop(cropper, fr)
            if crop is not None:
                cv2.imwrite(str(dst_dir / f"{vid}_{k}.jpg"), crop)
                ok_n += 1
                break
    cap.release()
    return ok_n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--index-only", action="store_true")
    a = ap.parse_args()
    excl = ddvqa_test_ids()
    cropper = None if a.index_only else FaceCropper(device=a.device)
    for split in ["test", "val", "train"]:
        vids = videos(split)
        if split != "test":
            keep = [v for v in vids if not (v[2] & excl)]
            print(f"[{split}] videos {len(vids)} -> excluidos por DD-VQA test: {len(vids) - len(keep)} (quedan {len(keep)})", flush=True)
            vids = keep
        t0 = time.time()
        if not a.index_only:
            for i, (m, vid, _, vp) in enumerate(vids):
                if i % a.nshards != a.shard:
                    continue
                d = OUT / split / m
                d.mkdir(parents=True, exist_ok=True)
                n = extract(vp, d, vid, cropper)
                if n < K:
                    print(f"WARN {split}/{m}/{vid}: {n}/{K} caras", flush=True)
                if i % 50 == a.shard:
                    print(f"[{split}] {i}/{len(vids)} {time.time()-t0:.0f}s", flush=True)
        if a.nshards == 1 or a.index_only:
            rows = []
            for m, vid, ids, _ in vids:
                for k in range(K):
                    p = OUT / split / m / f"{vid}_{k}.jpg"
                    if p.exists():
                        rows.append({"image_path": p.relative_to(ROOT).as_posix(), "label": "real" if m == "Original" else "fake",
                                     "method": m, "video_id": vid, "split": split})
            with (OUT / f"index_{split}.jsonl").open("w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            print(f"[{split}] index: {len(rows)} imagenes", flush=True)


if __name__ == "__main__":
    main()
