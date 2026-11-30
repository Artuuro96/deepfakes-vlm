import json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
PROMPT = ("Is this face image real or a deepfake (manipulated)? "
          "Reply exactly in this format:\nAnswer: REAL or FAKE\nReason: <one or two sentences explaining visual evidence>")
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def abs_img(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def parse_output(txt):
    m = re.search(r"Answer\s*:\s*(REAL|FAKE)", txt, re.I)
    pred = m.group(1).lower() if m else ("fake" if re.search(r"\bfake\b|deepfake|manipulat", txt, re.I) else "real")
    r = re.search(r"Reason\s*:\s*(.*)", txt, re.I | re.S)
    return pred, (r.group(1).strip() if r else txt.strip())


def write_preds(out, rows, raws):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as f:
        for r, raw in zip(rows, raws):
            pl, ex = parse_output(raw)
            f.write(json.dumps({"image_path": r["image_path"], "label": r["label"], "pred_label": pl,
                                "pred_explanation": ex, "raw_output": raw}) + "\n")


def load_qwen():
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, quantization_config=bnb, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0})
    proc = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=224 * 224, max_pixels=224 * 224)
    proc.tokenizer.padding_side = "left"
    return model, proc


def build_prompt(proc, user_text):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True)


def generate(model, proc, rows, bs=4, max_new=100):
    import torch
    from PIL import Image
    from tqdm import tqdm
    model.eval()
    outs = []
    text = build_prompt(proc, PROMPT)
    for i in tqdm(range(0, len(rows), bs)):
        b = rows[i:i + bs]
        imgs = [Image.open(abs_img(r["image_path"])).convert("RGB").resize((224, 224)) for r in b]
        inp = proc(text=[text] * len(b), images=imgs, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            g = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
        outs += proc.batch_decode(g[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs
