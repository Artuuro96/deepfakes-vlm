"""Genera f1_by_model.pdf, confusion_matrix.pdf, text_metrics.pdf (3.5 in de ancho)."""
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7})
NAMES = {"cnn_effnet": "EffNet-B0", "qwen_zeroshot": "Qwen 0-shot", "qwen_qlora": "QLoRA v1", "qwen_qlora_v2": "QLoRA v2", "hybrid": "Xception+Qwen", "hybrid_v2": "Xception+Qwen"}
ORDER = ["cnn_effnet", "qwen_zeroshot", "qwen_qlora", "qwen_qlora_v2", "hybrid_v2"]
W = 3.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="paper/figs")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    allm = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(a.results).glob("*/metrics.json"))
            if not p.parent.name.startswith("_")]
    ref = next((m for m in allm if m["model"] == "always_fake"), None)
    ms = sorted([m for m in allm if m.get("model") in ORDER], key=lambda m: ORDER.index(m["model"]))
    if not ms:
        raise SystemExit("no hay metrics.json")
    lab = lambda m: NAMES.get(m["model"], m["model"])

    # 1) Balanced accuracy y F1 macro por modelo
    fig, ax = plt.subplots(figsize=(W, 2.4))
    x = np.arange(len(ms))
    for k, (key, name, c) in enumerate([("balanced_accuracy", "Bal. acc.", "#4c72b0"), ("f1_macro", "F1 macro", "#dd8452")]):
        bb = ax.bar(x + (k - 0.5) * 0.38, [m[key] for m in ms], 0.38, label=name, color=c)
        ax.bar_label(bb, fmt="%.2f", padding=1, fontsize=6)
    if ref:
        ax.axhline(ref["balanced_accuracy"], color="gray", ls="--", lw=1, label="always-fake")
    ax.set_xticks(x, [lab(m) for m in ms])
    ax.set_ylim(0, 1.1)
    ax.legend(loc="upper left", ncol=3, fontsize=6)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    fig.savefig(out / "f1_by_model.pdf")
    plt.close(fig)

    # 2) Matriz de confusion del mejor modelo
    best = max(ms, key=lambda m: m["balanced_accuracy"])
    cm = np.array(best["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(W * 0.8, W * 0.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["real", "fake"])
    ax.set_yticks([0, 1], ["real", "fake"])
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    ax.set_title(lab(best))
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.pdf")
    plt.close(fig)

    # 3) Metricas de texto (solo VLMs)
    vl = [m for m in ms if "bertscore_f1" in m]
    if vl:
        names = ["BERTScore-F1", "BLEU/100", "ROUGE-L"]
        fig, ax = plt.subplots(figsize=(W, 2.3))
        w = 0.8 / len(vl)
        x = np.arange(3)
        for i, m in enumerate(vl):
            vals = [m["bertscore_f1"], m["bleu"] / 100, m["rouge_l"]]
            bb = ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=lab(m))
            ax.bar_label(bb, fmt="%.2f", padding=1, fontsize=6)
        ax.set_xticks(x, names)
        ax.set_ylim(0, 1.1)
        ax.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(out / "text_metrics.pdf")
        plt.close(fig)
    print("figuras en", out, "| mejor modelo:", best["model"])


if __name__ == "__main__":
    main()
