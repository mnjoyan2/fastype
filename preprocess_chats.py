"""
preprocess_chats.py — Convert Telegram/WhatsApp exports into context-aware training data.

Output format per line:
  [CONTEXT: <past messages>] [RECENT: <last 3 messages>] [TARGET: <next message>]

Usage:
  python preprocess_chats.py --input result.json --out data/my_chats.txt
  python preprocess_chats.py --input WhatsApp.txt --out data/my_chats.txt
  python preprocess_chats.py --input result.json --out data/my_chats.txt --context_window 10 --min_len 3
"""

import os
import re
import json
import random
import argparse
from typing import List


def clean(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def is_valid(text: str, min_len: int = 3) -> bool:
    text = text.strip()
    if len(text.split()) < min_len:
        return False
    if re.match(r"^https?://\S+$", text):
        return False
    return True


def parse_telegram(path: str) -> List[str]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    messages = data.get("messages", [])
    result = []
    for msg in messages:
        if msg.get("type") != "message":
            continue
        text = msg.get("text", "")
        if isinstance(text, list):
            text = "".join(
                t if isinstance(t, str) else t.get("text", "") for t in text
            )
        text = clean(text)
        if text:
            result.append(text)
    print(f"  Parsed {len(result):,} messages from Telegram export")
    return result


def parse_whatsapp(path: str) -> List[str]:
    pattern = re.compile(
        r"^\[?\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4},?\s*\d{1,2}:\d{2}"
        r"(?::\d{2})?(?:\s?[AP]M)?\]?\s*[-–]\s*.+?:\s*(.+)$",
        re.IGNORECASE,
    )
    result = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = pattern.match(line.strip())
            if m:
                text = clean(m.group(1))
                if text and text.lower() not in ("<media omitted>", "null"):
                    result.append(text)
    print(f"  Parsed {len(result):,} messages from WhatsApp export")
    return result


def build_samples(
    messages: List[str],
    context_window: int = 10,
    recent_window: int = 3,
    min_len: int = 3,
) -> List[str]:
    samples = []
    valid = [m for m in messages if is_valid(m, min_len)]

    for i in range(recent_window + 1, len(valid)):
        target = valid[i]

        recent_msgs = valid[i - recent_window : i]
        recent_str = " | ".join(recent_msgs)

        start = max(0, i - recent_window - context_window)
        context_pool = valid[start : i - recent_window]
        if context_pool:
            n_ctx = random.randint(1, min(len(context_pool), context_window))
            ctx_msgs = random.sample(context_pool, n_ctx)
            context_str = " | ".join(ctx_msgs)
        else:
            context_str = ""

        if context_str:
            line = (
                f"[CONTEXT: {context_str}] "
                f"[RECENT: {recent_str}] "
                f"[TARGET: {target}]"
            )
        else:
            line = f"[RECENT: {recent_str}] [TARGET: {target}]"

        samples.append(line)

    return samples


def main():
    parser = argparse.ArgumentParser(description="Preprocess chat exports for Fastype")
    parser.add_argument("--input", required=True, help="Path to Telegram .json or WhatsApp .txt")
    parser.add_argument("--out", required=True, help="Output .txt path")
    parser.add_argument("--context_window", type=int, default=10, help="Max past messages for CONTEXT")
    parser.add_argument("--recent_window", type=int, default=3, help="Number of RECENT messages")
    parser.add_argument("--min_len", type=int, default=3, help="Min words for a message to be included")
    args = parser.parse_args()

    print(f"\n  Reading: {args.input}")
    if args.input.endswith(".json"):
        messages = parse_telegram(args.input)
    else:
        messages = parse_whatsapp(args.input)

    if not messages:
        print("  No messages found. Check your input file format.")
        return

    print(f"  Building context samples (window={args.context_window}, recent={args.recent_window}) …")
    samples = build_samples(
        messages,
        context_window=args.context_window,
        recent_window=args.recent_window,
        min_len=args.min_len,
    )

    os.makedirs(os.path.dirname(args.out) if os.path.dirname(args.out) else ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(s + "\n")

    print(f"\n  Done!")
    print(f"  Total samples : {len(samples):,}")
    print(f"  Saved to      : {args.out}")
    print(f"\n  Now fine-tune with:")
    print(f"  python train.py --data {args.out} --steps 5000 --resume")


if __name__ == "__main__":
    main()
