"""
test_autocomplete.py — Interactive CLI to test context-aware autocomplete.

Simulates a chat session: type a message, get top-3 suggestions from the model.
Supports Armenian and English. Uses model_multilingual.pt by default.

Usage:
  python test_autocomplete.py
  python test_autocomplete.py --model model_checkpoint.pt       # English only
  python test_autocomplete.py --model model_multilingual.pt     # Bilingual
  python test_autocomplete.py --suggestions 5 --max_new 12
"""

import sys
import os
import argparse
import torch

os.environ["PYTHONIOENCODING"] = "utf-8"

from model import LLM, Tokenizer

DUMMY_HISTORY = [
    "բարև, ոնց ես?",
    "ամեն ինչ լավ է, շնորհակալ եմ",
    "այսօր ի՞նչ ես անում",
    "ուղղակի աշխատում եմ տնից",
    "hey how are you doing today",
    "just finished lunch, about to get back to work",
    "did you see the news this morning",
    "yeah it was pretty surprising honestly",
]


def load_model(model_path: str, device: str):
    tok_path = model_path.replace(".pt", "_tokenizer.json")
    if not os.path.exists(tok_path):
        d = os.path.dirname(model_path) or "."
        for f in os.listdir(d):
            if f.endswith("_tokenizer.json"):
                tok_path = os.path.join(d, f)
                break

    if not os.path.exists(model_path):
        print(f"\n  ✗ Model not found: {model_path}")
        sys.exit(1)
    if not os.path.exists(tok_path):
        print(f"\n  ✗ Tokenizer not found for: {model_path}")
        sys.exit(1)

    print(f"\n  Loading model   : {model_path}")
    model = LLM.load(model_path, device=device).to(device)
    model.eval()

    print(f"  Loading tokenizer: {tok_path}")
    tokenizer = Tokenizer.load(tok_path)

    return model, tokenizer


def format_suggestions(suggestions, current_input):
    lines = []
    for i, s in enumerate(suggestions, 1):
        lines.append(f"  [{i}] {s}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Fastype Context Autocomplete CLI")
    parser.add_argument("--model", default="model_multilingual.pt")
    parser.add_argument("--suggestions", type=int, default=3, help="Number of suggestions")
    parser.add_argument("--max_new", type=int, default=8, help="Max new tokens per suggestion")
    parser.add_argument("--temperature", type=float, default=0.4, help="Sampling temperature")
    parser.add_argument("--no_dummy_history", action="store_true", help="Start with empty history")
    args = parser.parse_args()

    device = (
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )

    model, tokenizer = load_model(args.model, device)
    print(f"  Device          : {device.upper()}")

    session_history = [] if args.no_dummy_history else list(DUMMY_HISTORY)
    past_samples = []

    print("\n" + "─" * 60)
    print("  FASTYPE — Context-Aware Autocomplete")
    print("  Bilingual: Armenian + English")
    print()
    print("  Commands:")
    print("    Type any text  → get 3 autocomplete suggestions")
    print("    Type a number  → accept that suggestion into history")
    print("    'history'      → show session history")
    print("    'clear'        → clear session history")
    print("    'exit'         → quit")
    print("─" * 60)

    if session_history:
        print(f"\n  Loaded {len(session_history)} dummy history messages.")
        print("  (Use --no_dummy_history to start fresh)\n")

    last_suggestions = []

    while True:
        try:
            user_input = input("\n  You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Goodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() == "exit":
            print("  Goodbye!")
            break

        if user_input.lower() == "history":
            if not session_history:
                print("  (no history yet)")
            else:
                print("\n  Session history:")
                for i, msg in enumerate(session_history[-10:], 1):
                    print(f"    {i:2}. {msg}")
            continue

        if user_input.lower() == "clear":
            session_history.clear()
            past_samples.clear()
            last_suggestions = []
            print("  History cleared.")
            continue

        if user_input in ("1", "2", "3", "4", "5") and last_suggestions:
            idx = int(user_input) - 1
            if idx < len(last_suggestions):
                accepted = last_suggestions[idx]
                session_history.append(accepted)
                past_samples.append(accepted)
                print(f"  ✓ Accepted: \"{accepted}\"")
                last_suggestions = []
            continue

        print(f"\n  Generating suggestions …")

        suggestions = model.generate_with_context(
            tokenizer=tokenizer,
            recent_history=session_history[-3:],
            past_samples=past_samples[-10:],
            current_input=user_input,
            max_new=args.max_new,
            temperature=args.temperature,
            n_suggestions=args.suggestions,
        )

        last_suggestions = suggestions

        print(f"\n  ┌─ Suggestions ({'↑ temperature' if args.temperature > 0.7 else '↓ focused'}) ──────────")
        for i, s in enumerate(suggestions, 1):
            typed_part = user_input
            completion_part = s[len(user_input):].strip() if s.startswith(user_input) else s
            print(f"  │ [{i}] {typed_part} \033[90m{completion_part}\033[0m")
        print(f"  └─ Type 1-{len(suggestions)} to accept, or keep typing")

        session_history.append(user_input)
        if len(session_history) > 50:
            session_history = session_history[-50:]


if __name__ == "__main__":
    main()
