"""
run.py — Use your trained model interactively.

Usage:
    python run.py                          # interactive autocomplete
    python run.py --prompt "Once upon"    # single completion
    python run.py --mode chat             # chat-style loop
    python run.py --temp 1.2              # more creative
    python run.py --temp 0.3              # more focused

Controls (interactive mode):
    Type your text and press Enter → get a completion
    Type 'exit' or Ctrl+C to quit
"""

import os
import sys
import argparse
import torch
from model import LLM, Tokenizer

# ─────────────────────────────────────────────────────────────
#  ARGS
# ─────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Run your trained LLM")
    p.add_argument("--model",   type=str,   default="model_checkpoint.pt")
    p.add_argument("--prompt",  type=str,   default=None,   help="Single prompt (non-interactive)")
    p.add_argument("--tokens",  type=int,   default=60,     help="Max tokens to generate")
    p.add_argument("--temp",    type=float, default=0.8,    help="Temperature (0.1–2.0)")
    p.add_argument("--top_k",   type=int,   default=40,     help="Top-k sampling")
    p.add_argument("--top_p",   type=float, default=0.9,    help="Top-p nucleus sampling")
    p.add_argument("--mode",    type=str,   default="autocomplete",
                   choices=["autocomplete", "chat"],        help="Interaction mode")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────

def find_tokenizer(model_path):
    tok_path = model_path.replace(".pt", "_tokenizer.json")
    if os.path.exists(tok_path):
        return tok_path
    # fallback: look in same dir
    d = os.path.dirname(model_path) or "."
    for f in os.listdir(d):
        if f.endswith("_tokenizer.json"):
            return os.path.join(d, f)
    return None

def complete(model, tokenizer, text, max_new, temperature, top_k, top_p, device):
    ids = tokenizer.encode(text, add_bos=True)
    inp = torch.tensor([ids], dtype=torch.long).to(device)
    out = model.generate(inp, max_new=max_new, temperature=temperature,
                         top_k=top_k, top_p=top_p)
    new_ids = out[0, len(ids):].tolist()
    return tokenizer.decode(new_ids)


# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── Check files ──
    if not os.path.exists(args.model):
        print(f"\n  ✗ Model not found: {args.model}")
        print(f"  Run  python train.py  first!\n")
        sys.exit(1)

    tok_path = find_tokenizer(args.model)
    if not tok_path:
        print(f"\n  ✗ Tokenizer not found. Make sure it's in the same folder as the model.\n")
        sys.exit(1)

    # ── Device ──
    device = (
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )

    # ── Load ──
    print(f"\n  Loading model from {args.model} …")
    model = LLM.load(args.model, device=device).to(device)
    model.eval()

    print(f"  Loading tokenizer from {tok_path} …")
    tokenizer = Tokenizer.load(tok_path)

    print(f"  Device: {device.upper()}")
    print()

    # ── Single prompt mode ──
    if args.prompt:
        print(f"  Prompt     : \"{args.prompt}\"")
        result = complete(model, tokenizer, args.prompt,
                          args.tokens, args.temp, args.top_k, args.top_p, device)
        print(f"  Completion : \"{result.strip()}\"\n")
        return

    # ── Interactive: Autocomplete mode ──
    if args.mode == "autocomplete":
        print("─" * 55)
        print("  AUTOCOMPLETE MODE")
        print("  Type the beginning of text, press Enter.")
        print("  The model completes it.")
        print("  Type 'exit' to quit.")
        print("─" * 55)
        while True:
            try:
                prompt = input("\n  You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n  Goodbye!")
                break
            if not prompt or prompt.lower() == "exit":
                print("  Goodbye!")
                break
            result = complete(model, tokenizer, prompt,
                              args.tokens, args.temp, args.top_k, args.top_p, device)
            print(f"  Model: {prompt}{result}")

    # ── Chat mode ──
    elif args.mode == "chat":
        print("─" * 55)
        print("  CHAT MODE")
        print("  Type messages, model continues the conversation.")
        print("  Type 'exit' to quit.")
        print("─" * 55)
        history = ""
        while True:
            try:
                user_input = input("\n  You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n  Goodbye!")
                break
            if not user_input or user_input.lower() == "exit":
                print("  Goodbye!")
                break
            history += f"You: {user_input}\nModel: "
            result = complete(model, tokenizer, history,
                              args.tokens, args.temp, args.top_k, args.top_p, device)
            # Take just the first "sentence" as response
            reply = result.split("\n")[0].strip()
            print(f"  Model: {reply}")
            history += reply + "\n"
            # Keep history bounded
            if len(history) > 2000:
                history = history[-2000:]


if __name__ == "__main__":
    main()
