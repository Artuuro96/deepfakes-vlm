"""Curvas de entrenamiento: pérdida de QLoRA (v1, v2) y XceptionNet por época.

Lee results/<modelo>/train.log si existe y guarda la pérdida en results/<modelo>/train_loss.csv,
para que la figura se pueda regenerar sin los logs (que no se distribuyen).
"""
import csv, json, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent.parent
res = root / "results"
STEP = re.compile(r"^step (\d+)/(\d+) loss ([\d.]+)")


def qlora_loss(name, total):
    log, out = res / name / "train.log", res / name / "train_loss.csv"
    if log.exists():
        loss = {}
        for line in log.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = STEP.match(line)
            if m and int(m.group(2)) == total:
                loss[int(m.group(1))] = float(m.group(3))  # al reanudar, la última gana
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "loss"])
            w.writerows(sorted(loss.items()))
    rows = list(csv.DictReader(open(out)))
    return [int(r["step"]) for r in rows], [float(r["loss"]) for r in rows]


def ema(y, a=0.9):
    s, out = y[0], []
    for v in y:
        s = a * s + (1 - a) * v
        out.append(s)
    return out


plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "legend.fontsize": 6})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 1.55))

for name, total, label, c in [("qwen_qlora", 500, "QLoRA v1", "#4477aa"),
                              ("qwen_qlora_v2", 317, "QLoRA v2", "#ee7733")]:
    x, y = qlora_loss(name, total)
    ax1.plot(x, y, color=c, alpha=0.25, lw=0.6)
    ax1.plot(x, ema(y), color=c, lw=1.2, label=label)
ax1.set_title("(a) Qwen2.5-VL + QLoRA")
ax1.set_xlabel("paso (lote efectivo 8)")
ax1.set_ylabel("pérdida")
ax1.set_ylim(0, 3.5)
ax1.legend(frameon=False)

ax2b = ax2.twinx()
for name, label, c in [("cnn_f2f", "F2F", "#228833"), ("cnn_all", "4 métodos", "#aa3377")]:
    h = json.loads((res / name / "metrics.json").read_text())["history"]
    ep = [e["epoch"] + 1 for e in h]
    ax2.plot(ep, [e["loss"] for e in h], "o-", color=c, ms=2.5, lw=1, label=label)
    ax2b.plot(ep, [e["val_balanced"] for e in h], "s--", color=c, ms=2.5, lw=1)
ax2.set_title("(b) XceptionNet")
ax2.set_xlabel("época")
ax2.set_ylabel("pérdida")
ax2.set_xticks([1, 2, 3, 4])
ax2.set_ylim(0, 0.4)
ax2b.set_ylim(0.8, 1.0)
ax2b.set_ylabel("ExB validación")
ax2.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.32))
for a in (ax1, ax2, ax2b):
    a.tick_params(length=2, pad=1)

fig.tight_layout(pad=0.3, w_pad=0.6)
out = root / "paper" / "figs" / "training.pdf"
fig.savefig(out, bbox_inches="tight")
print("wrote", out)
