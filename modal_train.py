"""
modal_train.py — Train on Modal.com GPU (optional, much faster).

Setup:
    pip install modal
    modal setup          ← authenticate once

Train:
    modal run modal_train.py --data data/train.txt --steps 50000
    modal run modal_train.py --data data/train.txt --steps 50000 --resume
"""

import modal
import os
import sys
from pathlib import Path

app   = modal.App("my-llm")
vol   = modal.Volume.from_name("my-llm-vol", create_if_missing=True)
VPATH = Path("/vol")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.3.0", "numpy")
    .add_local_file("model.py", "/root/model.py")
)


@app.function(
    image=image,
    gpu=modal.gpu.A10G(),
    volumes={str(VPATH): vol},
    timeout=3600 * 4,
)
def run_training(text: str, steps: int = 5000, vocab_size: int = 8192, resume: bool = False):
    import math, time, torch
    sys.path.insert(0, "/root")
    from model import LLM, Tokenizer, Config

    device = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    ckpt_path = VPATH / "model_checkpoint.pt"
    tok_path  = VPATH / "model_checkpoint_tokenizer.json"
    step_path = VPATH / "step.txt"

    # ── Tokenizer ──
    if resume and tok_path.exists():
        print("  Reusing existing tokenizer...")
        tok = Tokenizer.load(str(tok_path))
    else:
        tok = Tokenizer()
        tok.train(text, vocab_size=vocab_size)
        tok.save(str(tok_path))
        vol.commit()

    ids = tok.encode(text)
    print(f"  Tokens: {len(ids):,}")

    # ── Model ──
    if resume and ckpt_path.exists():
        print("  Resuming from checkpoint...")
        model = LLM.load(str(ckpt_path), device=device)
        start_step = int(step_path.read_text()) if step_path.exists() else 0
        print(f"  Continuing from step {start_step}...")
    else:
        print("  Starting fresh training...")
        cfg = Config(
            vocab_size  = tok.size,
            context_len = 256,
            n_layers    = 8,
            n_heads     = 8,
            embed_dim   = 512,
            ffn_dim     = 2048,
            dropout     = 0.1,
        )
        model = LLM(cfg)
        start_step = 0

    model = model.to(device)

    # ── Data ──
    ids_t = torch.tensor(ids, dtype=torch.long)
    def batch(bs=64, ctx=256):
        n = len(ids_t)
        s = torch.randint(0, n - ctx - 1, (bs,))
        x = torch.stack([ids_t[i:i+ctx]     for i in s]).to(device)
        y = torch.stack([ids_t[i+1:i+ctx+1] for i in s]).to(device)
        return x, y

    # ── Optimizer ──
    opt    = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    scaler = torch.cuda.amp.GradScaler()

    total_steps = start_step + steps

    def get_lr(step):
        warmup = 300
        if step < warmup:
            return 3e-4 * step / warmup
        t = (step - warmup) / max(1, total_steps - warmup)
        return 3e-5 + 0.5 * (3e-4 - 3e-5) * (1 + math.cos(math.pi * t))

    # ── Training loop ──
    print(f"\n  Training steps {start_step} → {total_steps}")
    print(f"  {'Step':>6}  {'Loss':>8}  {'tok/s':>10}")
    print("  " + "─" * 30)

    t0 = time.time()
    model.train()

    for step in range(start_step + 1, total_steps + 1):
        for g in opt.param_groups:
            g["lr"] = get_lr(step)

        x, y = batch()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)

        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad()

        if step % 200 == 0:
            tps = 64 * 256 * 200 / (time.time() - t0)
            print(f"  {step:>6}  {loss.item():>8.4f}  {tps:>10,.0f}")
            t0 = time.time()

        # Save checkpoint every 1000 steps
        if step % 1000 == 0:
            model.save(str(ckpt_path))
            step_path.write_text(str(step))
            vol.commit()
            print(f"  ── checkpoint saved at step {step}")

    # Final save
    model.save(str(ckpt_path))
    tok.save(str(tok_path))
    step_path.write_text(str(total_steps))
    vol.commit()
    print(f"\n  Done! Trained to step {total_steps}")
    return total_steps


@app.local_entrypoint()
def main(
    data:   str  = None,
    steps:  int  = 50000,
    resume: bool = False,
):
    if data:
        text = open(data, encoding="utf-8", errors="ignore").read()
    else:
        from train import SEED_TEXT
        text = SEED_TEXT

    action = "Resuming" if resume else "Starting"
    print(f"{action} training on {len(text):,} chars for {steps} steps...")
    run_training.remote(text=text, steps=steps, resume=resume)

    # Download model
    print("\nDownloading trained model...")
    import subprocess
    subprocess.run(["modal", "volume", "get", "--force", "my-llm-vol",
                    "model_checkpoint.pt", "."], check=True)
    subprocess.run(["modal", "volume", "get", "--force", "my-llm-vol",
                    "model_checkpoint_tokenizer.json", "."], check=True)
    print("\nDone! Now run:  python run.py")