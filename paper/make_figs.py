"""Figuras del paper en espanol: dataset.pdf (caras de FF++ c23) y metrics.pdf (3 paneles de metricas).
Uso: python paper/make_figs.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "paper" / "figs"
R = ROOT / "results"
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "legend.fontsize": 6, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
C = ["#4c72b0", "#dd8452", "#55a868", "#8172b3"]

# 1) Caras del dataset: un mismo video objetivo (000, fuente 003) original y con los 4 metodos
T, S, K = "000", "003", 2
fr = ROOT / "data" / "ffpp_frames" / "test"
cells = [("Original", f"Original/{T}_{K}.jpg"), ("Deepfakes", f"Deepfakes/{T}_{S}_{K}.jpg"),
         ("Face2Face", f"Face2Face/{T}_{S}_{K}.jpg"), ("FaceSwap", f"FaceSwap/{T}_{S}_{K}.jpg"),
         ("NeuralTextures", f"NeuralTextures/{T}_{S}_{K}.jpg"), ("Fuente (Original)", f"Original/{S}_{K}.jpg")]
fig, axs = plt.subplots(1, 6, figsize=(7.0, 1.45))
for ax, (t, p) in zip(axs, cells):
    ax.imshow(Image.open(fr / p)); ax.set_title(t); ax.axis("off")
fig.tight_layout(pad=0.2)
fig.savefig(FIG / "dataset.pdf", bbox_inches="tight", pad_inches=0.02); plt.close(fig)

# 2) Metricas
M = {d.name: json.loads((d / "metrics.json").read_text()) for d in R.iterdir()
     if (d / "metrics.json").exists() and not d.name.startswith("_")}
names = {"cnn_effnet": "EffNet", "qwen_zeroshot": "0-shot", "qwen_qlora": "QLoRA\nv1",
         "qwen_qlora_v2": "QLoRA\nv2", "hybrid_v2": "Híbrido\n(B)"}
fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.85), gridspec_kw={"width_ratios": [1.15, 1, 1.15]})

ax = axs[0]; ks = list(names); x = np.arange(len(ks))
for j, (k, lab) in enumerate([("balanced_accuracy", "Exactitud bal."), ("f1_macro", "F1 macro")]):
    b = ax.bar(x + (j - .5) * .38, [M[m][k] for m in ks], .38, label=lab, color=C[j])
    ax.bar_label(b, fmt="%.2f", fontsize=4.5, padding=1)
ax.axhline(0.5, color="gray", ls="--", lw=.8, label="Siempre falso")
ax.set_xticks(x, [names[m] for m in ks]); ax.set_ylim(0, 1.42); ax.legend(ncol=2, loc="upper left", frameon=False, fontsize=5.5, handlelength=1.2, columnspacing=0.8)
ax.set_title("(a) Clasificación")

ax = axs[1]; ks = ["qwen_zeroshot", "qwen_qlora", "qwen_qlora_v2", "hybrid_v2"]; x = np.arange(len(ks))
for j, (k, lab, f) in enumerate([("bertscore_f1", "BERTScore", 1), ("rouge_l", "ROUGE-L", 1), ("bleu", "BLEU/100", .01)]):
    b = ax.bar(x + (j - 1) * .27, [M[m][k] * f for m in ks], .27, label=lab, color=C[j])
    ax.bar_label(b, fmt="%.2f", fontsize=4.5, padding=1)
ax.set_xticks(x, [names[m] for m in ks]); ax.set_ylim(0, 1.42); ax.legend(ncol=2, loc="upper left", frameon=False, fontsize=5.5, handlelength=1.2, columnspacing=0.8)
ax.set_title("(b) Calidad de la explicación")

ax = axs[2]; meth = ["Original", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]; x = np.arange(len(meth))
ks = [("qwen_zeroshot", "0-shot"), ("qwen_qlora_v2", "QLoRA v2"), ("hybrid_v2", "Híbrido (B)")]
for j, (m, lab) in enumerate(ks):
    ax.bar(x + (j - 1) * .27, [M[m]["accuracy_by_manipulation"][t] for t in meth], .27, label=lab, color=C[j])
ax.set_xticks(x, ["Orig.", "DF", "F2F", "FS", "NT"]); ax.set_ylim(0, 1.42); ax.legend(ncol=2, loc="upper left", frameon=False, fontsize=5.5, handlelength=1.2, columnspacing=0.8)
ax.set_title("(c) Exactitud por método")
for ax in axs:
    ax.set_yticks(np.arange(0, 1.01, .2))
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(pad=0.3)
fig.savefig(FIG / "metrics.pdf"); plt.close(fig)
print("ok")
