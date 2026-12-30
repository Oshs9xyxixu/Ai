import argparse
import contextlib
import json
import math
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from model import MiniGPT
from tokenizer_lib import ASSISTANT_TAG, USER_TAG, CharTokenizer

PRESETS = {
    "fast": {"context_length": 256, "d_model": 128, "n_heads": 4, "n_layers": 4, "dropout": 0.15, "batch_size": 16, "learning_rate": 1e-3, "max_steps": 600, "eval_interval": 100, "eval_iters": 10, "warmup_steps": 50, "weight_decay": 0.1, "grad_clip": 1.0, "seed": 42},
    "quality": {"context_length": 320, "d_model": 256, "n_heads": 8, "n_layers": 6, "dropout": 0.2, "batch_size": 32, "learning_rate": 5e-4, "max_steps": 2500, "eval_interval": 200, "eval_iters": 15, "warmup_steps": 150, "weight_decay": 0.1, "grad_clip": 1.0, "seed": 42},
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default="fast")
    ap.add_argument("--steps", type=int, default=None)
    args = ap.parse_args()

    cfg = dict(PRESETS[args.preset])
    if args.steps:
        cfg["max_steps"] = args.steps

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    if use_amp and torch.cuda.is_bf16_supported():
        amp_dtype, use_scaler = torch.bfloat16, False
    elif use_amp:
        amp_dtype, use_scaler = torch.float16, True
    else:
        amp_dtype, use_scaler = torch.float32, False
    print(f"Device: {device.upper()} | Preset: {args.preset} | Steps: {cfg['max_steps']}", flush=True)

    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if device == "cuda":
        torch.cuda.manual_seed_all(cfg["seed"])

    records = json.loads(Path("records.json").read_text(encoding="utf-8"))
    tok = CharTokenizer.fit("".join(records))
    cfg["vocab_size"] = tok.vocab_size
    assert tok.decode(tok.encode(records[0][:80])) == records[0][:80]

    shuffled = list(records)
    random.Random(cfg["seed"]).shuffle(shuffled)
    cut = max(2, int(0.10 * len(shuffled)))
    tr_ids = torch.tensor(tok.encode("".join(shuffled[:-cut])), dtype=torch.long)
    va_ids = torch.tensor(tok.encode("".join(shuffled[-cut:])), dtype=torch.long)
    if len(va_ids) < cfg["context_length"] + 2 or len(tr_ids) < cfg["context_length"] + 2:
        all_ids = torch.tensor(tok.encode("".join(shuffled)), dtype=torch.long)
        s = int(0.85 * len(all_ids))
        tr_ids, va_ids = all_ids[:s], all_ids[s:]

    def get_batch(split):
        d = tr_ids if split == "train" else va_ids
        bs = min(cfg["context_length"], len(d) - 1)
        ix = torch.randint(0, len(d) - bs, (cfg["batch_size"],))
        x = torch.stack([d[i:i + bs] for i in ix]).to(device)
        y = torch.stack([d[i + 1:i + bs + 1] for i in ix]).to(device)
        return x, y

    model = MiniGPT(cfg).to(device)
    print(f"Vocab: {tok.vocab_size} | Params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]}, {"params": nodecay, "weight_decay": 0.0}], lr=cfg["learning_rate"], betas=(0.9, 0.95))
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    def lr_at(step):
        peak, mn, w, tot = cfg["learning_rate"], cfg["learning_rate"] * 0.1, cfg["warmup_steps"], cfg["max_steps"]
        if step < w:
            return peak * (step + 1) / max(1, w)
        if tot <= w:
            return mn
        p = min(1.0, (step - w) / (tot - w))
        return mn + 0.5 * (1.0 + math.cos(math.pi * p)) * (peak - mn)

    def amp_ctx():
        return torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else contextlib.nullcontext()

    @torch.no_grad()
    def eval_loss():
        model.eval()
        res = {}
        for sp in ("train", "val"):
            vals = []
            for _ in range(cfg["eval_iters"]):
                xb, yb = get_batch(sp)
                with amp_ctx():
                    _, l = model(xb, yb)
                vals.append(l.item())
            res[sp] = sum(vals) / len(vals)
        model.train()
        return res

    hist, best_val, best_step, best_state, t0 = {"s": [], "tr": [], "va": []}, float("inf"), 0, None, time.time()
    prompt_ids = tok.encode(f"{USER_TAG}What is MITNC-1.1?{ASSISTANT_TAG}")
    try:
        for step in range(cfg["max_steps"] + 1):
            lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr
            if step % cfg["eval_interval"] == 0 or step == cfg["max_steps"]:
                ev = eval_loss()
                hist["s"].append(step); hist["tr"].append(ev["train"]); hist["va"].append(ev["val"])
                tag = ""
                if ev["val"] < best_val:
                    best_val, best_step = ev["val"], step
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    tag = " [BEST]"
                inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                out = model.generate(inp, max_new_tokens=70, stop_ids=[tok.end_id, tok.user_id])
                ans = tok.decode(out[0, len(prompt_ids):].tolist(), skip_special=True).replace("\n", " ").strip()
                print(f"Step {step:4d} | tr {ev['train']:.3f} | va {ev['val']:.3f} | {time.time()-t0:5.1f}s{tag}\n  EN -> {ans}", flush=True)
            if step == cfg["max_steps"]:
                break
            xb, yb = get_batch("train")
            opt.zero_grad(set_to_none=True)
            with amp_ctx():
                _, loss = model(xb, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
    except KeyboardInterrupt:
        print("\nStopped early - saving best checkpoint.")

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    out_dir = Path("my_mini_ai")
    out_dir.mkdir(exist_ok=True)
    torch.save(best_state, out_dir / "model.pt")
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tok.save(out_dir / "tokenizer.json")
    plt.figure(figsize=(7, 3.5))
    plt.plot(hist["s"], hist["tr"], label="Train")
    plt.plot(hist["s"], hist["va"], label="Val")
    plt.legend(); plt.grid(alpha=0.3); plt.title("Loss Curve"); plt.tight_layout()
    plt.savefig("loss_curve.png", dpi=120)
    print(f"Saved my_mini_ai/ (best step {best_step}, val {best_val:.3f}) and loss_curve.png")

if __name__ == "__main__":
    main()
