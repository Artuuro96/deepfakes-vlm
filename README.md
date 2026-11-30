# Detección explicable de deepfakes con un VLM pequeño

Réplica simplificada de **DD-VQA** (Zhang et al., [arXiv:2402.00126](https://arxiv.org/abs/2402.00126)) sobre **FaceForensics++ c23**, en una sola GPU de 8 GB.

Comparamos dos sistemas:

- **(A) VLM detector y explicador.** Qwen2.5-VL-3B-Instruct, sin entrenamiento (zero-shot) y ajustado con QLoRA, responde `Answer: REAL|FAKE` y `Reason: ...`.
- **(B) Híbrido.** Una XceptionNet, entrenada con el protocolo de FaceForensics ([arXiv:1803.09179](https://arxiv.org/abs/1803.09179)), da la etiqueta y el VLM la explica.

El artículo (IEEE, en español) está en [`paper/main.pdf`](paper/main.pdf).

## Resultados

Protocolo de FaceForensics: Face2Face contra prístinos, compresión c23 (QP23), exactitud en prueba.

| Método | Cuadros | Videos |
|---|---|---|
| Zhou et al. (reportado) | 96.00 % | – |
| XceptionNet (reportado) | 98.13 % | – |
| Nuestra XceptionNet | 96.29 % | 97.50 % |

Prueba de DD-VQA (239 rostros: 155 falsos y 84 reales). ExB es la exactitud balanceada.

| Sistema | ExB | F1 macro | BERTScore | BLEU | ROUGE-L |
|---|---|---|---|---|---|
| (A) Qwen zero-shot | 0.553 | 0.441 | 0.865 | 0.5 | 0.155 |
| (A) Qwen + QLoRA v1 | 0.506 | 0.406 | 0.896 | 25.3 | 0.364 |
| (A) Qwen + QLoRA v2 | 0.609 | 0.590 | 0.902 | 25.7 | 0.398 |
| (B) XceptionNet + Qwen v2 | **0.897** | **0.884** | **0.916** | 22.6 | **0.460** |

Las métricas completas de cada modelo están en `results/<modelo>/metrics.json` y en `results/summary.csv`.

## Estructura

```
src/            preparación de datos, entrenamiento, inferencia y métricas
paper/          artículo LaTeX, tablas y scripts de figuras
results/        métricas y predicciones (sin pesos)
run_*.sh        lanzadores de la secuencia completa
requirements.txt
```

## Requisitos

- Linux o WSL2 con una GPU NVIDIA de al menos 8 GB (probado con una RTX 3070).
- Python 3.11 y unos 25 GB de disco para los videos y los recortes.

```bash
python3.11 -m venv ~/venvs/ddvqa
source ~/venvs/ddvqa/bin/activate
pip install -r requirements.txt
```

Los lanzadores `run_*.sh` usan el intérprete `~/venvs/ddvqa/bin/python`. Si tu entorno está en otra ruta, cambia la variable `PY` dentro de cada lanzador.

## Datos (no incluidos)

1. **FaceForensics++.** Pide acceso con el formulario oficial en <https://github.com/ondyari/FaceForensics> y acepta sus términos de uso. Descarga solo los **videos c23** de `original`, `Deepfakes`, `Face2Face`, `FaceSwap` y `NeuralTextures` (~9 GB), con la estructura oficial:

   ```
   <FFPP>/original_sequences/youtube/c23/videos/*.mp4
   <FFPP>/manipulated_sequences/<Metodo>/c23/videos/*.mp4
   ```

2. **Anotaciones de DD-VQA**, clonadas en `external/`:

   ```bash
   git clone https://github.com/Reality-Defender/Research-DD-VQA external/Research-DD-VQA
   ```

Este repositorio no redistribuye ni los videos ni los recortes de rostros.

## Cómo correrlo

Todos los comandos se ejecutan desde la raíz del proyecto.

### 1. Preparar los datos

```bash
export FFPP=/ruta/a/ffpp

# DD-VQA v1: primer cuadro con rostro, las 6 preguntas en train y la pregunta general en test
python src/prepare_data.py --ffpp $FFPP

# DD-VQA v2: todos los videos anotados, 3 cuadros por video, solo la pregunta general
python src/prepare_data.py --ffpp $FFPP --n-train 0 --frames 3 --train-general-only --out-dir data/v2

# Protocolo de FaceForensics: 5 cuadros por video de las particiones oficiales
bash src/run_extract.sh
```

`prepare_data.py` quita del entrenamiento todo video que comparta identidad con la prueba de DD-VQA, e imprime al final cuántos videos comparten train y test (debe ser 0).

### 2. Sistema A (VLM)

```bash
python src/vlm_infer.py --test data/test.jsonl --out results/qwen_zeroshot
python src/vlm_qlora.py --train data/train.jsonl --test data/test.jsonl --out results/qwen_qlora --save_every 25
python src/vlm_qlora.py --train data/v2/train.jsonl --test data/test.jsonl --out results/qwen_qlora_v2 \
  --lora_vision --balance --max_steps 317 --save_every 25
```

El entrenamiento se reanuda solo desde `results/<modelo>/ckpt/` si se interrumpe.

### 3. Sistema B (híbrido)

```bash
python src/train_cnn_protocol.py --config f2f --bs 24 --epochs 4                   # comparación con FaceForensics
python src/train_cnn_protocol.py --config all --bs 24 --epochs 4 --predict-ddvqa   # 4 métodos y predicción en DD-VQA
python src/vlm_explain.py --preds results/cnn_all_ddvqa/predictions.jsonl \
  --adapter results/qwen_qlora_v2/ckpt --lora_vision --out results/hybrid_v2
```

Referencia ligera: una EfficientNet-B0 entrenada solo con los rostros de DD-VQA.

```bash
python src/train_cnn.py --train data/train.jsonl --test data/test.jsonl --out results/cnn_effnet --epochs 8
```

### 4. Métricas, figuras y artículo

```bash
python src/metrics.py          # escribe results/<modelo>/metrics.json y results/summary.csv
bash paper/build.sh            # tabla, figuras y PDF (requiere tectonic en /tmp/tt/tectonic)
```

Para compilar el artículo con otra herramienta, corre `paper/make_table.py`, `paper/make_figs.py`, `paper/make_train_fig.py` y `paper/make_examples.py results/hybrid_v2`, y después compila `paper/main.tex` con XeLaTeX o LuaLaTeX, o súbelo a Overleaf.

### Secuencia completa

`run_all.sh` corre la EfficientNet, el zero-shot y QLoRA v1. Después, `run_queue.sh` reanuda v1, entrena las CNN del protocolo y lanza el híbrido y v2.

## Tiempos aproximados (RTX 3070, 8 GB)

| Paso | Tiempo |
|---|---|
| QLoRA v1 (500 pasos) | ~75 min, más ~25 min de inferencia |
| QLoRA v2 (317 pasos) | ~52 min |
| XceptionNet, 4 métodos (18 000 cuadros) | ~1.5 h |
| Explicaciones del híbrido | ~8 min |

## Autores

Alcides Toledo Espinosa, Edmar Yaffet Salmerón Castellanos, Rubén Gutiérrez Manso y Arturo Rodríguez Olvera.
