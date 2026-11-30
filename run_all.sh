#!/bin/bash
# Corre los 3 modelos en secuencia. Lanzar: nohup bash run_all.sh > results/run_all.log 2>&1 &
cd "$(dirname "$0")"
PY=~/venvs/ddvqa/bin/python
mkdir -p results/cnn_effnet results/qwen_zeroshot results/qwen_qlora
$PY -u src/train_cnn.py --train data/train.jsonl --test data/test.jsonl --out results/cnn_effnet --epochs 8 > results/cnn_effnet/train.log 2>&1
$PY -u src/vlm_infer.py --test data/test.jsonl --out results/qwen_zeroshot > results/qwen_zeroshot/train.log 2>&1
$PY -u src/vlm_qlora.py --train data/train.jsonl --test data/test.jsonl --out results/qwen_qlora --save_every 25 >> results/qwen_qlora/train.log 2>&1
