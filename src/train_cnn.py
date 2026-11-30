import argparse, json, random, numpy as np, torch, timm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True)
ap.add_argument("--test", required=True)
ap.add_argument("--out", default="results/cnn_effnet")
ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=3e-4)
a = ap.parse_args()
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
dev = "cuda"
m = timm.create_model("efficientnet_b0", pretrained=True, num_classes=2).to(dev)
mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class DS(Dataset):
    def __init__(s, rows, train):
        s.r, s.t = rows, train

    def __len__(s):
        return len(s.r)

    def __getitem__(s, i):
        im = Image.open(abs_img(s.r[i]["image_path"])).convert("RGB").resize((224, 224))
        x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255
        if s.t and random.random() < 0.5:
            x = x.flip(2)
        return (x - mean) / std, int(s.r[i]["label"] == "fake")


tr, te = read_jsonl(a.train), read_jsonl(a.test)
# imagenes unicas; ~10% de los videos como validacion
seen, uniq = set(), []
for r in tr:
    if r["image_path"] not in seen:
        seen.add(r["image_path"])
        uniq.append(r)
vids = sorted({r["video_id"] for r in uniq})
random.Random(42).shuffle(vids)
vset = set(vids[:max(1, len(vids) // 10)])
va = [r for r in uniq if r["video_id"] in vset]
tr = [r for r in uniq if r["video_id"] not in vset]
nf = sum(r["label"] == "fake" for r in tr)
cw = torch.tensor([len(tr) / (2 * (len(tr) - nf)), len(tr) / (2 * nf)], dtype=torch.float).to(dev)
print("train", len(tr), "val", len(va), "class weights", cw.tolist(), flush=True)
best = (-1, None)
dl = DataLoader(DS(tr, True), batch_size=a.bs, shuffle=True, num_workers=2)
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-2)
for e in range(a.epochs):
    m.train()
    tot = 0
    for x, y in dl:
        loss = torch.nn.functional.cross_entropy(m(x.to(dev)), y.to(dev), weight=cw)
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += loss.item() * len(y)
    m.eval()
    ok = [0, 0]  # recall por clase -> accuracy balanceada para elegir epoca
    cnt = [0, 0]
    with torch.no_grad():
        for x, y in DataLoader(DS(va, False), batch_size=64):
            pr = m(x.to(dev)).argmax(1).cpu()
            for c in (0, 1):
                cnt[c] += (y == c).sum().item()
                ok[c] += ((pr == c) & (y == c)).sum().item()
    vacc = sum(ok[c] / max(cnt[c], 1) for c in (0, 1)) / 2
    print(f"epoch {e + 1} loss {tot / len(tr):.4f} val_bal_acc {vacc:.4f}", flush=True)
    if vacc >= best[0]:
        best = (vacc, {k: v.clone() for k, v in m.state_dict().items()})
m.load_state_dict(best[1])
m.eval()
preds = []
with torch.no_grad():
    for x, _ in DataLoader(DS(te, False), batch_size=64):
        preds += m(x.to(dev)).softmax(1).cpu().tolist()
out = ROOT / a.out
out.mkdir(parents=True, exist_ok=True)
with open(out / "predictions.jsonl", "w") as f:
    for r, p in zip(te, preds):
        pl = "fake" if p[1] > 0.5 else "real"
        f.write(json.dumps({"image_path": r["image_path"], "label": r["label"], "pred_label": pl,
                            "pred_explanation": "", "raw_output": f"p_fake={p[1]:.4f}"}) + "\n")
