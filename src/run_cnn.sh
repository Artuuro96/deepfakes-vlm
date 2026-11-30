#!/bin/bash
cd "$(dirname "$0")/.."
PY=$HOME/venvs/ddvqa/bin/python
$PY -u src/train_cnn_protocol.py --config f2f --bs 24 --epochs 4 > results/cnn_f2f.log 2>&1
$PY -u src/train_cnn_protocol.py --config all --bs 24 --epochs 4 --predict-ddvqa > results/cnn_all.log 2>&1
