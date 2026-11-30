#!/bin/bash
# Cola secuencial en GPU (un trabajo a la vez). Lanzar: (setsid nohup bash run_queue.sh > results/run_queue.log 2>&1 &)
cd "$(dirname "$0")"
PY=~/venvs/ddvqa/bin/python
log(){ echo "$(date '+%F %T') $*"; }

# 1) QLoRA v1: reanuda desde results/qwen_qlora/ckpt
log "v1 start"
$PY -u src/vlm_qlora.py --train data/train.jsonl --test data/test.jsonl --out results/qwen_qlora --save_every 25 >> results/qwen_qlora/train.log 2>&1
log "v1 done: $(wc -l < results/qwen_qlora/predictions.jsonl) preds"

# 2) CNN protocolo FaceForensics
log "cnn f2f start"
$PY -u src/train_cnn_protocol.py --config f2f --bs 24 --epochs 4 > results/cnn_f2f.log 2>&1
log "cnn all start"
$PY -u src/train_cnn_protocol.py --config all --bs 24 --epochs 4 --predict-ddvqa > results/cnn_all.log 2>&1
log "cnn done"

# 3) Hibrido: etiqueta CNN + explicacion Qwen v1
mkdir -p results/hybrid
$PY -u src/vlm_explain.py --preds results/cnn_all_ddvqa/predictions.jsonl --adapter results/qwen_qlora/ckpt \
  --out results/hybrid > results/hybrid/explain.log 2>&1
log "hybrid done: $(wc -l < results/hybrid/predictions.jsonl) preds"

# 4) v2 (espera los frames que se extraen en CPU en paralelo)
until [ -s data/v2/train.jsonl ]; do sleep 60; done
bash run_v2_train.sh
log "queue done"
