"""
train.py — Train your LLM from scratch.

Usage:
    python train.py                        # train on built-in sample text
    python train.py --data mytext.txt      # train on your own text file
    python train.py --data mytext.txt --steps 5000
    python train.py --resume               # continue from last checkpoint

What it does:
    1. Trains a BPE tokenizer on your text
    2. Trains the Transformer model
    3. Saves checkpoints every N steps
    4. Prints loss + sample completions as it trains
"""

import os
import sys
import math
import time
import random
import argparse
import torch

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
from model import LLM, Tokenizer, Config

# ─────────────────────────────────────────────────────────────
#  ARGS
# ─────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train your LLM")
    p.add_argument("--data",    type=str,   default=None,    help="Path to .txt training file")
    p.add_argument("--steps",   type=int,   default=20000,   help="Training steps (default 20000)")
    p.add_argument("--batch",   type=int,   default=16,      help="Batch size")
    p.add_argument("--ctx",     type=int,   default=512,     help="Context length")
    p.add_argument("--lr",      type=float, default=3e-4,    help="Learning rate")
    p.add_argument("--vocab",   type=int,   default=16384,   help="Vocabulary size")
    p.add_argument("--resume",  action="store_true",         help="Resume from checkpoint")
    p.add_argument("--out",     type=str,   default="model_checkpoint.pt")
    p.add_argument("--log",     type=int,   default=100,     help="Log every N steps")
    p.add_argument("--save",    type=int,   default=500,     help="Save every N steps")
    p.add_argument("--sample",  type=int,   default=500,     help="Show sample every N steps")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────
#  SEED CORPUS  (used when no --data provided)
# ─────────────────────────────────────────────────────────────

SEED_TEXT = """
The quick brown fox jumps over the lazy dog. A journey of a thousand miles begins with a single step.
To be or not to be, that is the question. All models are wrong, but some are useful.
In the beginning was the word. The best way to predict the future is to create it.
Language is the tool of my trade. Every word has its own weight and meaning.
The transformer architecture revolutionized natural language processing forever.
Attention is all you need to understand the world around you completely.
Learning requires patience, practice, and persistence above all else.
A good model learns from every single example it sees during training.
The neural network adjusts its weights based on the error signal received.
Backpropagation computes gradients and updates the model parameters gradually.
Once upon a time there was a small language model that learned to speak.
It trained on thousands of words and slowly began to understand patterns.
The model learned that words follow each other in predictable sequences often.
After many iterations, the loss decreased and the completions improved greatly.
The quick fox ran through the forest looking for food and shelter always.
Technology advances rapidly and changes the way humans interact with machines.
Programming is the art of telling a computer what to do step by step.
Python is a wonderful language for building machine learning systems today.
The model generates text by predicting the most likely next token each time.
With enough data and compute, a language model can learn almost anything well.
Science is the systematic study of the natural world through observation.
Mathematics is the language in which the universe is written precisely.
Every great journey begins with a single step in the right direction.
Knowledge is power when combined with wisdom and good judgment always.
The human brain contains approximately one hundred billion neurons connected.
Artificial neural networks are loosely inspired by biological brain structure.
Deep learning has transformed computer vision, speech, and language tasks completely.
The future belongs to those who prepare for it today and work hard consistently.
Reading expands the mind and fills it with new ideas and perspectives daily.
Writing is thinking made visible on the page for others to understand better.
A well-trained language model can assist with writing, coding, and research tasks.
The tokenizer converts raw text into numerical representations called tokens.
Each token is mapped to a high dimensional vector called an embedding vector.
The attention mechanism allows the model to focus on relevant context dynamically.
""" * 20   # repeat to give more training signal


# ─────────────────────────────────────────────────────────────
#  DATA HELPERS
# ─────────────────────────────────────────────────────────────

def load_text(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def make_batches(ids, ctx, batch):
    """Randomly sample (x, y) pairs from token stream."""
    ids_t = torch.tensor(ids, dtype=torch.long)
    n = len(ids_t)
    while True:
        starts = torch.randint(0, n - ctx - 1, (batch,))
        x = torch.stack([ids_t[s: s+ctx]   for s in starts])
        y = torch.stack([ids_t[s+1: s+ctx+1] for s in starts])
        yield x, y

def cosine_lr(step, max_steps, lr, min_lr=1e-5, warmup=200):
    if step < warmup:
        return lr * step / max(1, warmup)
    t = (step - warmup) / max(1, max_steps - warmup)
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * t))


# ─────────────────────────────────────────────────────────────
#  TRAINING
# ─────────────────────────────────────────────────────────────

def train():
    args = parse_args()

    device = (
        "cuda"  if torch.cuda.is_available() else
        "mps"   if torch.backends.mps.is_available() else
        "cpu"
    )

    print("=" * 55)
    print("  AutocompleteGPT — Training")
    print("=" * 55)
    print(f"  Device  : {device.upper()}")
    print(f"  Steps   : {args.steps}")
    print(f"  Batch   : {args.batch}")
    print(f"  Context : {args.ctx}")
    print(f"  Output  : {args.out}")
    print()

    # ── Load text ──
    if args.data:
        print(f"  Loading data from: {args.data}")
        text = load_text(args.data)
    else:
        print("  No --data provided. Using built-in sample text.")
        print("  Tip: run  python train.py --data yourfile.txt  for better results!")
        text = SEED_TEXT
    print(f"  Text size: {len(text):,} chars\n")

    # ── Tokenizer ──
    tok_path = args.out.replace(".pt", "_tokenizer.json")

    if args.resume and os.path.exists(tok_path):
        print("  Loading existing tokenizer…")
        tokenizer = Tokenizer.load(tok_path)
    else:
        tokenizer = Tokenizer()
        tokenizer.train(text, vocab_size=args.vocab)
        tokenizer.save(tok_path)
    print()

    # ── Encode ──
    print("  Encoding text…")
    ids = tokenizer.encode(text)
    print(f"  Encoded: {len(ids):,} tokens\n")

    if len(ids) < args.ctx * 2:
        print("  ⚠ Warning: very short text. Add more data with --data for good results.")

    # ── Model ──
    cfg = Config(
        vocab_size   = tokenizer.size,
        context_len  = args.ctx,
        n_layers     = 12,
        n_heads      = 12,
        embed_dim    = 384,
        ffn_dim      = 1536,
        dropout      = 0.1,
    )

    start_step = 0
    if args.resume and os.path.exists(args.out):
        print(f"  Resuming from {args.out} …")
        model = LLM.load(args.out, device=device)
    else:
        model = LLM(cfg)

    model = model.to(device)
    print()

    # ── Optimizer ──
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr,
        betas=(0.9, 0.95), weight_decay=0.1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    # ── Training loop ──
    loader = make_batches(ids, args.ctx, args.batch)
    best_loss = float("inf")
    t0 = time.time()

    print("─" * 55)
    print(f"  {'Step':>6}  {'Loss':>8}  {'LR':>10}  {'tok/s':>10}")
    print("─" * 55)

    model.train()
    for step in range(1, args.steps + 1):
        lr = cosine_lr(step, args.steps, args.lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        x, y = next(loader)
        x, y = x.to(device), y.to(device)

        with torch.autocast(device_type=device if device != "mps" else "cpu",
                            dtype=torch.float16 if device == "cuda" else torch.float32,
                            enabled=(device == "cuda")):
            _, loss = model(x, y)

        scaler.scale(loss).backward() if device == "cuda" else loss.backward()

        if device == "cuda":
            scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        if device == "cuda":
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        optimizer.zero_grad()

        # ── Log ──
        if step % args.log == 0:
            t1 = time.time()
            tps = args.batch * args.ctx * args.log / (t1 - t0)
            print(f"  {step:>6}  {loss.item():>8.4f}  {lr:>10.2e}  {tps:>10,.0f}")
            t0 = t1
            if loss.item() < best_loss:
                best_loss = loss.item()

        # ── Sample ──
        if step % args.sample == 0:
            model.eval()
            sample_prompts = ["the ", "Հայաստանը ", "I love ", "Երևանը "]
            print(f"\n  ── Sample at step {step} ──")
            for prompt in sample_prompts:
                p_ids = tokenizer.encode(prompt, add_bos=True)
                inp   = torch.tensor([p_ids], dtype=torch.long).to(device)
                out   = model.generate(inp, max_new=40, temperature=0.8)
                gen   = tokenizer.decode(out[0, len(p_ids):].tolist())
                print(f"  [{prompt.strip():>12}] : {gen.strip()}")
            print()
            model.train()

        # ── Save ──
        if step % args.save == 0:
            model.save(args.out)

    # Final save
    model.save(args.out)
    tokenizer.save(tok_path)

    print("\n" + "=" * 55)
    print(f"  Training complete!")
    print(f"  Best loss    : {best_loss:.4f}")
    print(f"  Model saved  : {args.out}")
    print(f"  Tokenizer    : {tok_path}")
    print("=" * 55)
    print("\n  Now run:  python run.py")


if __name__ == "__main__":
    train()
