import argparse, random, time, json, torch
from pathlib import Path
from PIL import Image
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True)
ap.add_argument("--test", required=True)
ap.add_argument("--out", default="results/qwen_qlora")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--max_steps", type=int, default=-1)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--save_every", type=int, default=50)
ap.add_argument("--max_len", type=int, default=384)
ap.add_argument("--lora_vision", action="store_true", help="LoRA tambien en atencion de la torre visual + merger")
ap.add_argument("--balance", action="store_true", help="sobremuestrea la clase minoritaria (real) a ~50/50")
a = ap.parse_args()
random.seed(42)
torch.manual_seed(42)
out = Path(a.out)
ck = out / "ckpt"
out.mkdir(parents=True, exist_ok=True)
rows = read_jsonl(a.train)
if a.balance:
    rng = random.Random(42)
    real = [r for r in rows if r["label"] == "real"]
    fake = [r for r in rows if r["label"] == "fake"]
    mn, mx = sorted([real, fake], key=len)
    rows = rows + [rng.choice(mn) for _ in range(len(mx) - len(mn))]
    print("balance:", len(real), "real,", len(fake), "fake ->", len(rows), "filas", flush=True)
model, proc = load_qwen()
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, set_peft_model_state_dict, get_peft_model_state_dict
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
# LoRA r=8 solo en atencion del LLM (el regex excluye la torre visual)
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)"
if a.lora_vision:  # + torre visual: attn.qkv / attn.proj de cada bloque y merger.mlp.0 / .2
    LORA_TARGETS = r".*(language_model.*\.(q_proj|k_proj|v_proj|o_proj)|visual\.blocks\.\d+\.attn\.(qkv|proj)|visual\.merger\.mlp\.(0|2))"
cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, task_type="CAUSAL_LM",
                 target_modules=LORA_TARGETS)
model = get_peft_model(model, cfg)
model.print_trainable_parameters()
import bitsandbytes as bnb
params = [p for p in model.parameters() if p.requires_grad]
opt = bnb.optim.PagedAdamW8bit(params, lr=a.lr)


def make_example(r, i):
    # pregunta general -> formato Answer/Reason; preguntas especificas (piel, ojos...) -> VQA con su pregunta
    if not r.get("question") or "image looks real/fake" in r["question"]:
        user, target = PROMPT, "Answer: " + r["label"].upper() + "\nReason: " + r["reference_explanation"]
    else:
        user, target = r["question"], r["reference_explanation"]
    prompt = build_prompt(proc, user)
    img = Image.open(abs_img(r["image_path"])).convert("RGB").resize((224, 224))
    full = proc(text=[prompt + target + "<|im_end|>"], images=[img], return_tensors="pt")
    pl = proc(text=[prompt], images=[img], return_tensors="pt")["input_ids"].shape[1]
    labels = full["input_ids"].clone()
    labels[:, :pl] = -100
    full["input_ids"] = full["input_ids"][:, :a.max_len]
    full["attention_mask"] = full["attention_mask"][:, :a.max_len]
    full["labels"] = labels[:, :a.max_len]
    return full


order = []
for e in range(a.epochs):
    idx = list(range(len(rows)))
    random.Random(42 + e).shuffle(idx)
    order += idx
total_steps = len(order) // a.accum
if a.max_steps > 0:
    total_steps = min(total_steps, a.max_steps)
step = 0
if (ck / "state.pt").exists():  # resume
    st = torch.load(ck / "state.pt", map_location="cpu")
    set_peft_model_state_dict(model, torch.load(ck / "adapter.pt", map_location="cpu"))
    opt.load_state_dict(st["opt"])
    step = st["step"]
    print("resumed at step", step)
model.train()
model.config.use_cache = False
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
t_steps = 0
while step < total_steps:
    lr = a.lr * min(1.0, (step + 1) / 5) * max(0.1, 1 - step / max(total_steps, 1))
    for g in opt.param_groups:
        g["lr"] = lr
    tl = 0.0
    for k in range(a.accum):
        j = order[step * a.accum + k]
        b = make_example(rows[j], j).to(model.device)
        loss = model(**b).loss / a.accum
        loss.backward()
        tl += loss.item()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    step += 1
    t_steps += 1
    el = time.time() - t0
    print(f"step {step}/{total_steps} loss {tl:.4f} {el / t_steps:.1f}s/step peak {torch.cuda.max_memory_allocated() / 1e9:.2f}GB", flush=True)
    if step % a.save_every == 0 or step == total_steps:
        ck.mkdir(exist_ok=True)
        torch.save(get_peft_model_state_dict(model), ck / "adapter.pt")
        torch.save({"opt": opt.state_dict(), "step": step}, ck / "state.pt")
stats = {"peak_gb": torch.cuda.max_memory_allocated() / 1e9, "s_per_step": (time.time() - t0) / max(t_steps, 1),
         "accum": a.accum, "steps": step}
(out / "train_stats.json").write_text(json.dumps(stats))
print(stats)
model.eval()
model.config.use_cache = True
test = read_jsonl(a.test)
write_preds(out, test, generate(model, proc, test, bs=2))
