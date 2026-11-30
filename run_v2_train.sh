#!/bin/bash
cd "$(dirname "$0")"
PY=~/venvs/ddvqa/bin/python
mkdir -p results/_smoke
# smoke v2: 10 pasos, test de 4 imagenes
head -4 data/test.jsonl > results/_smoke/test4.jsonl
rm -rf results/_smoke/v2
$PY -u src/vlm_qlora.py --train data/v2/train.jsonl --test results/_smoke/test4.jsonl --out results/_smoke/v2 \
  --lora_vision --balance --max_steps 10 --save_every 100 > results/_smoke/v2.log 2>&1
grep -E "^step 10/|trainable|balance" results/_smoke/v2.log
SPS=$(grep -E "^step 10/" results/_smoke/v2.log | sed -E 's/.* ([0-9.]+)s\/step.*/\1/')
[ -z "$SPS" ] && { echo "smoke v2 fallo, abortando"; exit 1; }

# pasos naturales (filas tras balance / accum 8) y tope de ~2 h (7200 s entrenando + ~10 min de inferencia)
read NAT MAXS <<< $($PY - "$SPS" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open("data/v2/train.jsonl") if l.strip()]
nf = sum(r["label"] == "fake" for r in rows); nr = len(rows) - nf
nat = 2 * max(nf, nr) // 8
print(nat, min(nat, int(7200 / float(sys.argv[1]))))
EOF
)
echo "$(date) s/paso=$SPS pasos naturales=$NAT max_steps=$MAXS ETA_h=$($PY -c "print(round($MAXS*$SPS/3600,2))")"

mkdir -p results/qwen_qlora_v2
$PY -u src/vlm_qlora.py --train data/v2/train.jsonl --test data/test.jsonl --out results/qwen_qlora_v2 \
  --lora_vision --balance --max_steps $MAXS --save_every 25 >> results/qwen_qlora_v2/train.log 2>&1
echo "$(date) v2 terminado"
