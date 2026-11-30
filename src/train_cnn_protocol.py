"""CNN a nivel de frame, protocolo FaceForensics (Rossler 2018): f2f = Face2Face vs original; all = original vs 4 metodos.
Uso: python src/train_cnn_protocol.py --config f2f|all [--model legacy_xception --img 299 --bs 16 --epochs 4]
"""
import argparse, json, random, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from PIL import Image
import timm
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms as T
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parent.parent
IDX = ROOT / "data" / "ffpp_frames"
METHODS = ["Face2Face", "Deepfakes", "FaceSwap", "NeuralTextures"]


def seed_all(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load(split, config):
    rows = [json.loads(l) for l in (IDX / f"index_{split}.jsonl").read_text().splitlines()]
    if config == "f2f":
        rows = [r for r in rows if r["method"] in ("Original", "Face2Face")]
    return rows


class DS(Dataset):
    def __init__(self, rows, tf):
        self.rows, self.tf = rows, tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(ROOT / r["image_path"]).convert("RGB")
        return self.tf(img), int(r["label"] == "fake")


@torch.no_grad()
def predict(model, rows, tf, bs, dev):
    dl = DataLoader(DS(rows, tf), batch_size=bs, shuffle=False, num_workers=4)
    out = []
    model.eval()
    for x, _ in dl:
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(x.to(dev))
        out.append(torch.softmax(lg.float(), 1)[:, 1].cpu())
    return torch.cat(out).numpy()


def acc(p, y):
    return float(((p > 0.5).astype(int) == y).mean()) if len(y) else None


def evaluate(model, rows, tf, bs, dev, config):
    p = predict(model, rows, tf, bs, dev)
    y = np.array([int(r["label"] == "fake") for r in rows])
    res = {"n_frames": len(rows), "frame_acc": acc(p, y), "frame_balanced_acc": float(balanced_accuracy_score(y, p > 0.5))}
    vids = {}
    for r, pi in zip(rows, p):
        vids.setdefault((r["method"], r["video_id"]), []).append(pi)
    vy = np.array([int(m != "Original") for m, _ in vids]); vp = np.array([np.mean(v) for v in vids.values()])
    res["n_videos"] = len(vids); res["video_acc"] = acc(vp, vy)
    meth = np.array([r["method"] for r in rows])
    rng = np.random.RandomState(42)
    res["per_method_frame_acc"] = {m: acc(p[meth == m], y[meth == m]) for m in ["Original"] + METHODS if (meth == m).any()}
    # estilo paper: cada metodo vs original, clases balanceadas (submuestreo de reales)
    real = np.where(meth == "Original")[0]
    pm = {}
    for m in METHODS:
        fk = np.where(meth == m)[0]
        if len(fk) == 0:
            continue
        rs = rng.choice(real, size=min(len(fk), len(real)), replace=False)
        fs = rng.choice(fk, size=len(rs), replace=False)
        idx = np.concatenate([rs, fs])
        pm[m] = acc(p[idx], y[idx])
    res["paper_style_per_method_balanced_acc"] = pm
    return res, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=["f2f", "all"])
    ap.add_argument("--model", default="legacy_xception")
    ap.add_argument("--img", type=int, default=299)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--predict-ddvqa", action="store_true")
    a = ap.parse_args()
    seed_all()
    dev = "cuda"
    out = ROOT / "results" / f"cnn_{a.config}"
    out.mkdir(parents=True, exist_ok=True)
    model = timm.create_model(a.model, pretrained=True, num_classes=2).to(dev)
    cfg = timm.data.resolve_data_config({}, model=model)
    norm = T.Normalize(cfg["mean"], cfg["std"])
    tf_tr = T.Compose([T.Resize(a.img), T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), norm])
    tf_ev = T.Compose([T.Resize(a.img), T.ToTensor(), norm])

    tr, va, te = load("train", a.config), load("val", a.config), load("test", a.config)
    ytr = np.array([int(r["label"] == "fake") for r in tr])
    w = np.where(ytr == 1, 0.5 / ytr.sum(), 0.5 / (1 - ytr).sum())
    sampler = WeightedRandomSampler(torch.tensor(w), num_samples=len(tr), replacement=True,
                                    generator=torch.Generator().manual_seed(42))
    dl = DataLoader(DS(tr, tf_tr), batch_size=a.bs, sampler=sampler, num_workers=4, drop_last=True)
    print(f"train {len(tr)} (fake {ytr.sum()}) val {len(va)} test {len(te)}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(dl), pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler()
    best, hist, t0 = -1, [], time.time()
    for ep in range(a.epochs):
        model.train(); tot = 0
        for x, y in dl:
            with torch.autocast("cuda", dtype=torch.float16):
                loss = nn.functional.cross_entropy(model(x.to(dev)), y.to(dev))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        vres, _ = evaluate(model, va, tf_ev, 32, dev, a.config)
        hist.append({"epoch": ep, "loss": tot / len(dl), "val_frame_acc": vres["frame_acc"], "val_balanced": vres["frame_balanced_acc"]})
        print(hist[-1], f"{time.time()-t0:.0f}s", flush=True)
        if vres["frame_balanced_acc"] > best:
            best = vres["frame_balanced_acc"]; torch.save(model.state_dict(), out / "best.pt")
    train_time = time.time() - t0
    model.load_state_dict(torch.load(out / "best.pt"))
    tres, _ = evaluate(model, te, tf_ev, 32, dev, a.config)
    vres, _ = evaluate(model, va, tf_ev, 32, dev, a.config)
    # verificacion de fuga: ids de train/val vs DD-VQA test
    excl = set()
    for l in (ROOT / "data" / "test.jsonl").read_text(encoding="utf-8").splitlines():
        p = Path(json.loads(l)["image_path"]).stem.split("_")
        excl |= set(p[1:3]) if p[0] != "5" else {p[1]}
    leak = sum(1 for r in tr + va if set(r["video_id"].split("_")) & excl)
    metrics = {"config": a.config, "model": a.model, "img": a.img, "epochs": a.epochs, "bs": a.bs, "train_time_s": train_time,
               "n_train_frames": len(tr), "paper_reference_xception_f2f_c23_acc": 0.9813,
               "history": hist, "val": vres, "test": tres, "ddvqa_leak_frames_in_train_val": leak}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps({k: v for k, v in tres.items()}, indent=1), "leak:", leak, flush=True)

    if a.predict_ddvqa:
        rows = [json.loads(l) for l in (ROOT / "data" / "test.jsonl").read_text(encoding="utf-8").splitlines()]
        fake_rows = [{"image_path": r["image_path"], "label": r["label"], "method": "x", "video_id": "x"} for r in rows]
        p = predict(model, fake_rows, tf_ev, 32, dev)
        od = ROOT / "results" / "cnn_all_ddvqa"
        od.mkdir(parents=True, exist_ok=True)
        with (od / "predictions.jsonl").open("w", encoding="utf-8") as f:
            for r, pi in zip(rows, p):
                f.write(json.dumps({"image_path": r["image_path"], "label": r["label"], "pred_label": "fake" if pi > 0.5 else "real",
                                    "pred_explanation": "", "raw_output": "", "prob_fake": float(pi)}) + "\n")
        y = np.array([int(r["label"] == "fake") for r in rows])
        print("DD-VQA test acc", acc(p, y), "n", len(rows), flush=True)


if __name__ == "__main__":
    main()
