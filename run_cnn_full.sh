#!/bin/bash
# Tras la cola y la extraccion completa: CNN protocolo con todos los splits oficiales + hibrido de nuevo.
# Lanzar: (setsid nohup bash run_cnn_full.sh > results/run_cnn_full.log 2>&1 &)
cd "$(dirname "$0")"
PY=~/venvs/ddvqa/bin/python
log(){ echo "$(date '+%F %T') $*"; }
until grep -q "queue done\|abortando" results/run_queue.log && grep -q "index" data/ffpp_frames/extract.log 2>/dev/null \
      && [ "$(stat -c %Y data/ffpp_frames/extract.log)" -gt "$(stat -c %Y src/extract_frames.py)" ]; do sleep 60; done
log "start; train frames: $(wc -l < data/ffpp_frames/index_train.jsonl)"
for c in cnn_f2f cnn_all cnn_all_ddvqa hybrid; do [ -d results/$c ] && rm -rf results/_small_$c && mv results/$c results/_small_$c; done
$PY -u src/train_cnn_protocol.py --config f2f --bs 24 --epochs 4 > results/cnn_f2f.log 2>&1
$PY -u src/train_cnn_protocol.py --config all --bs 24 --epochs 4 --predict-ddvqa > results/cnn_all.log 2>&1
log "cnn done"
mkdir -p results/hybrid
$PY -u src/vlm_explain.py --preds results/cnn_all_ddvqa/predictions.jsonl --adapter results/qwen_qlora/ckpt \
  --out results/hybrid > results/hybrid/explain.log 2>&1
log "hybrid done: $(wc -l < results/hybrid/predictions.jsonl)"
