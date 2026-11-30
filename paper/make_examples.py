"""examples.pdf: 3 caras del test con la explicacion del sistema hibrido vs la referencia DD-VQA.
Uso: python paper/make_examples.py [results/hybrid]"""
import json, sys, textwrap
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
res = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results/hybrid")
ref = {json.loads(l)["image_path"]: json.loads(l) for l in open(ROOT / "data/test.jsonl", encoding="utf-8")}
pr = [json.loads(l) for l in open(res / "predictions.jsonl", encoding="utf-8")]
pick = [next(p for p in pr if p["label"] == "fake" and p["pred_label"] == "fake" and ref[p["image_path"]]["manipulation"] == "Face2Face"),
        next(p for p in pr if p["label"] == "real" and p["pred_label"] == "real"),
        next(p for p in pr if p["label"] != p["pred_label"])]
fig, axs = plt.subplots(1, 3, figsize=(7.0, 3.3))
for ax, p in zip(axs, pick):
    r = ref[p["image_path"]]
    ax.imshow(Image.open(ROOT / p["image_path"]))
    ax.set_xticks([]); ax.set_yticks([])
    ES = {'fake': 'FALSO', 'real': 'REAL'}
    ax.set_title(f"Verdad: {r['manipulation'] if r['label']=='fake' else 'real'} | pred.: {ES[p['pred_label']]}", fontsize=7)
    w = lambda s: "\n".join(textwrap.wrap(s if len(s) < 140 else s[:137] + "...", 44))
    ax.set_xlabel(f"Nuestra: {w(p['pred_explanation'])}\n\nRef: {w(r['reference_explanation'])}", fontsize=5.5, loc="left")
fig.tight_layout(); fig.subplots_adjust(bottom=0.27)
out = ROOT / "paper/figs/examples.pdf"
fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
print("wrote", out, [p["image_path"] for p in pick])
