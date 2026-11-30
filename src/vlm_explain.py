"""Hibrido: la etiqueta la da una CNN (--preds), el VLM solo explica (la respuesta se prefija con la etiqueta)."""
import argparse, json, torch
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--preds", required=True, help="predictions.jsonl de la CNN (con pred_label)")
ap.add_argument("--adapter", default=None, help="adapter.pt (o carpeta ckpt) de QLoRA; sin el = zero-shot")
ap.add_argument("--lora_vision", action="store_true", help="el adapter se entreno con --lora_vision")
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=-1, help="solo las primeras n imagenes (pruebas)")
ap.add_argument("--bs", type=int, default=4)
a = ap.parse_args()

rows = read_jsonl(a.preds)
if a.n > 0:
    rows = rows[:a.n]
model, proc = load_qwen()
if a.adapter:
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    t = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)"
    if a.lora_vision:
        t = r".*(language_model.*\.(q_proj|k_proj|v_proj|o_proj)|visual\.blocks\.\d+\.attn\.(qkv|proj)|visual\.merger\.mlp\.(0|2))"
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, task_type="CAUSAL_LM", target_modules=t))
    ap_ = Path(a.adapter)
    ap_ = ap_ / "adapter.pt" if ap_.is_dir() else ap_
    set_peft_model_state_dict(model, torch.load(ap_, map_location="cpu"))
model.eval()


def prompt_for(label):
    L = label.upper()
    user = (f"A forensic detector classified this face image as {L}. "
            "Explain the visible evidence that supports this verdict. "
            f"Reply exactly in this format:\nAnswer: {L}\nReason: <one or two sentences>")
    return build_prompt(proc, user) + f"Answer: {L}\nReason:"


outs = []
for i in tqdm(range(0, len(rows), a.bs)):
    b = rows[i:i + a.bs]
    imgs = [Image.open(abs_img(r["image_path"])).convert("RGB").resize((224, 224)) for r in b]
    inp = proc(text=[prompt_for(r["pred_label"]) for r in b], images=imgs, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        g = model.generate(**inp, max_new_tokens=100, do_sample=False)
    outs += proc.batch_decode(g[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
with open(out / "predictions.jsonl", "w", encoding="utf-8") as f:
    for r, o in zip(rows, outs):
        reason = o.strip()
        f.write(json.dumps({"image_path": r["image_path"], "label": r["label"], "pred_label": r["pred_label"],
                            "pred_explanation": reason,
                            "raw_output": f"Answer: {r['pred_label'].upper()}\nReason: {reason}"}) + "\n")
print("peak GB", torch.cuda.max_memory_allocated() / 1e9)
