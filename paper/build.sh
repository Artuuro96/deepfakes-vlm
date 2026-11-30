#!/bin/bash
# Regenera tabla y figuras y compila el paper. Uso (WSL): bash paper/build.sh
cd "$(dirname "$0")/.."
P=~/venvs/ddvqa/bin/python
for s in "$@"; do $P "$s" || exit 1; done
$P paper/make_table.py
$P paper/make_figs.py
$P paper/make_train_fig.py
$P paper/make_examples.py results/hybrid_v2 | cut -c1-12
cd paper
/tmp/tt/tectonic main.tex 2>&1 | grep -iE "error|warning: .*(undefined|overfull)" | head
$P -c "
import pymupdf; d = pymupdf.open('main.pdf'); print('paginas', len(d))
for i, p in enumerate(d): p.get_pixmap(dpi=80).save(f'../results/_p{i+1}.png')"
