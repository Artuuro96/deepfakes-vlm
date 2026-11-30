import argparse
import torch
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--train")
ap.add_argument("--test", required=True)
ap.add_argument("--out", default="results/qwen_zeroshot")
ap.add_argument("--bs", type=int, default=4)
a = ap.parse_args()
rows = read_jsonl(a.test)
model, proc = load_qwen()
raws = generate(model, proc, rows, a.bs)
write_preds(a.out, rows, raws)
print("peak GB", torch.cuda.max_memory_allocated() / 1e9)
