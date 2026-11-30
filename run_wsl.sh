#!/bin/bash
# uso: wsl -d Ubuntu-20.04 -- bash /ruta/al/proyecto/run_wsl.sh vlm_qlora.py --train ... (corre desde la raiz del proyecto)
cd "$(dirname "$0")"
s="src/$1"; shift
exec ~/venvs/ddvqa/bin/python -u "$s" "$@"
