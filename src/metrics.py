"""Calcula metricas por modelo: results/<modelo>/metrics.json y results/summary.csv."""
import argparse, json, re
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

COLS = ["model", "accuracy", "balanced_accuracy", "f1", "f1_macro", "bertscore_f1", "bleu", "rouge_l"]


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def parse_label(rec):
    """Devuelve 'real'/'fake' o None si no se puede parsear."""
    p = rec.get("pred_label")
    if isinstance(p, str) and p.strip().lower() in ("real", "fake"):
        return p.strip().lower()
    m = re.search(r"answer\s*:\s*(real|fake)", rec.get("raw_output") or "", re.I)
    return m.group(1).lower() if m else None


def base_metrics(model, y, p, meth):
    cnt = lambda g, q: sum(1 for u, v in zip(y, p) if u == g and v == q)
    df = pd.DataFrame({"m": meth, "ok": [int(u == v) for u, v in zip(y, p)]})
    return {"model": model, "n": len(y),
            "accuracy": accuracy_score(y, p),
            "balanced_accuracy": balanced_accuracy_score(y, p),
            "f1": f1_score(y, p, pos_label=1, zero_division=0),
            "f1_macro": f1_score(y, p, average="macro", zero_division=0),
            # filas: gold real/fake; columnas: pred real/fake
            "confusion_matrix": [[cnt(0, 0), cnt(0, 1)], [cnt(1, 0), cnt(1, 1)]],
            "accuracy_by_manipulation": df.groupby("m")["ok"].mean().to_dict()}


def text_metrics(preds, refs):
    from bert_score import score as bscore
    from sacrebleu import corpus_bleu
    from rouge_score import rouge_scorer
    _, _, f1 = bscore(preds, refs, lang="en", device="cpu", rescale_with_baseline=False)
    bleu = corpus_bleu(preds, [refs]).score
    sc = rouge_scorer.RougeScorer(["rougeL"])
    rl = sum(sc.score(r, p)["rougeL"].fmeasure for p, r in zip(preds, refs)) / len(preds)
    return float(f1.mean()), float(bleu), float(rl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/test.jsonl")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    test = {r["image_path"]: r for r in read_jsonl(a.test)}
    res = Path(a.results)
    rows = []
    for pf in sorted(res.glob("*/predictions.jsonl")):
        if pf.parent.name.startswith("_"):
            continue
        model = pf.parent.name
        recs = read_jsonl(pf)
        y, p, meth, preds, refs, unparse = [], [], [], [], [], 0
        for r in recs:
            t = test.get(r["image_path"])
            if t is None:
                continue
            gold = (r.get("label") or t["label"]).lower()
            pl = parse_label(r)
            if pl is None:
                unparse += 1
                pl = "real" if gold == "fake" else "fake"  # cuenta como error
            y.append(int(gold == "fake"))
            p.append(int(pl == "fake"))
            meth.append(t.get("manipulation", "unknown"))
            preds.append((r.get("pred_explanation") or "").strip())
            refs.append(t.get("reference_explanation") or "")
        if not y:
            print(f"[warn] {model}: 0 muestras unidas con test")
            continue
        m = base_metrics(model, y, p, meth)
        m["n_unparseable"] = unparse
        m["n_missing_in_test"] = len(recs) - len(y)
        if any(preds) and model != "cnn_effnet":
            m["bertscore_f1"], m["bleu"], m["rouge_l"] = text_metrics(preds, refs)
        (pf.parent / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        rows.append({c: m.get(c, "") for c in COLS})
        print(model, {k: v for k, v in m.items() if k != "accuracy_by_manipulation"})
    # referencia: siempre predecir fake
    ty = [int(t["label"].lower() == "fake") for t in test.values()]
    m = base_metrics("always_fake", ty, [1] * len(ty), [t.get("manipulation", "unknown") for t in test.values()])
    (res / "always_fake").mkdir(exist_ok=True)
    (res / "always_fake" / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    rows.append({c: m.get(c, "") for c in COLS})
    pd.DataFrame(rows, columns=COLS).to_csv(res / "summary.csv", index=False)
    print("escrito", res / "summary.csv")


if __name__ == "__main__":
    main()
