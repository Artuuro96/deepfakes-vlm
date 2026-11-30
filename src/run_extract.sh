#!/bin/bash
cd "$(dirname "$0")/.."
PY=$HOME/venvs/ddvqa/bin/python
export OMP_NUM_THREADS=2
for s in 0 1 2 3; do
  $PY src/extract_frames.py --device cpu --shard $s --nshards 4 > data/ffpp_frames/extract$s.log 2>&1 &
done
wait
$PY src/extract_frames.py --index-only > data/ffpp_frames/extract.log 2>&1
