"""Turn results/summary.csv into table_results.tex (usage: python make_table.py [csv] [out])."""
import csv, sys
from pathlib import Path

here = Path(__file__).resolve().parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent / "results" / "summary.csv"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else here / "table_results.tex"
cols = [("accuracy", "Exac."), ("balanced_accuracy", "ExB"), ("f1", "F1$_\\text{falso}$"),
        ("f1_macro", "F1$_\\text{macro}$"), ("bertscore_f1", "BERTSc."),
        ("bleu", "BLEU"), ("rouge_l", "R-L")]
NAMES = {"always_fake": "Siempre FALSO", "cnn_effnet": "EfficientNet-B0 (caras DD-VQA)", "cnn_all_ddvqa": "Xception (protocolo FF++)", "qwen_zeroshot": "(A) Qwen zero-shot",
         "qwen_qlora": "(A) Qwen + QLoRA v1", "qwen_qlora_v2": "(A) Qwen + QLoRA v2",
         "hybrid": "(B) Xception + Qwen v1", "hybrid_v2": "(B) Xception + Qwen v2"}
ORDER = list(NAMES)

def fmt(v):
    v = (v or "").strip()
    try:
        return f"{float(v):.3f}"
    except ValueError:
        return "--"

def esc(s):
    return s.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")

rows = sorted((r for r in csv.DictReader(open(src, newline="", encoding="utf-8")) if r["model"] in NAMES), key=lambda r: ORDER.index(r["model"]))
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Resultados en el conjunto de prueba de DD-VQA (239 caras: 155 falsas y 84 reales). Exac.\ = exactitud; ExB = exactitud balanceada. Las métricas de texto comparan la explicación generada con la referencia de DD-VQA (BLEU en escala 0--100); -- = no aplica.}",
         r"\label{tab:results}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\resizebox{\columnwidth}{!}{%",
         r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
         "Modelo & " + " & ".join(h for _, h in cols) + r" \\", r"\midrule"]
for r in rows:
    lines.append(esc(NAMES.get(r["model"], r["model"])) + " & " + " & ".join(fmt(r.get(k)) for k, _ in cols) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
out.write_text("\n".join(lines), encoding="utf-8")
print(f"wrote {out}")
