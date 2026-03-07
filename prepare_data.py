"""
prepare_data.py — Download & prepare chat datasets for autocomplete training.

Downloads:
  1. UltraChat    — natural multi-turn conversations
  2. ProSocial    — everyday dialog exchanges
  3. TinyStories  — short natural sentences (helps with fluency)
  4. Your own chats (optional — export from Telegram/WhatsApp and drop in folder)

Usage:
    pip install datasets
    python prepare_data.py

Output:
    data/train.txt   ← ready to feed into train.py
"""

import os
import re
import json

DATA_DIR = "data"
OUT_FILE = os.path.join(DATA_DIR, "train.txt")
os.makedirs(DATA_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────

def clean(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text

def is_good_line(s: str) -> bool:
    s = s.strip()
    if len(s) < 5 or len(s) > 500:
        return False
    if s.count(" ") < 1:
        return False
    return True


# ─────────────────────────────────────────────────────────────
#  1. ULTRACHAT  (natural multi-turn conversations)
# ─────────────────────────────────────────────────────────────

def get_ultrachat(limit=150_000):
    print("  Downloading UltraChat …")
    try:
        from datasets import load_dataset
        ds = load_dataset("stingning/ultrachat", split="train", streaming=True)
        lines = []
        for item in ds:
            turns = item.get("data", [])
            for turn in turns:
                for sent in re.split(r"(?<=[.!?])\s+", turn):
                    sent = clean(sent)
                    if is_good_line(sent):
                        lines.append(sent)
            if len(lines) >= limit:
                break
        lines = lines[:limit]
        print(f"    Got {len(lines):,} UltraChat sentences")
        return lines
    except Exception as e:
        print(f"    UltraChat failed: {e}")
        return []


# ─────────────────────────────────────────────────────────────
#  2. PROSOCIAL DIALOG  (everyday conversation exchanges)
# ─────────────────────────────────────────────────────────────

def get_prosocial_dialog(limit=100_000):
    print("  Downloading ProSocial Dialog …")
    try:
        from datasets import load_dataset
        ds = load_dataset("allenai/prosocial-dialog", split="train")
        lines = []
        for item in ds:
            ctx = clean(item.get("context", ""))
            resp = clean(item.get("response", ""))
            if is_good_line(ctx):
                lines.append(ctx)
            if is_good_line(resp):
                lines.append(resp)
            if len(lines) >= limit:
                break
        lines = lines[:limit]
        print(f"    Got {len(lines):,} ProSocial sentences")
        return lines
    except Exception as e:
        print(f"    ProSocial Dialog failed: {e}")
        return []


# ─────────────────────────────────────────────────────────────
#  3. TINY STORIES  (fluency, natural completions)
# ─────────────────────────────────────────────────────────────

def get_tiny_stories(limit=100_000):
    print("  Downloading TinyStories …")
    try:
        from datasets import load_dataset
        ds = load_dataset("roneneldan/TinyStories", split="train",
                          streaming=True)
        lines = []
        for item in ds:
            story = item.get("text", "")
            sentences = re.split(r"(?<=[.!?])\s+", story)
            for s in sentences:
                s = clean(s)
                if is_good_line(s):
                    lines.append(s)
            if len(lines) >= limit:
                break
        lines = lines[:limit]
        print(f"    Got {len(lines):,} TinyStories sentences")
        return lines
    except Exception as e:
        print(f"    TinyStories failed: {e}")
        return []


# ─────────────────────────────────────────────────────────────
#  4. YOUR OWN CHATS (Telegram / WhatsApp export)
# ─────────────────────────────────────────────────────────────

def parse_telegram_export(path: str):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    lines = []
    messages = data.get("messages", [])
    for msg in messages:
        if msg.get("type") != "message":
            continue
        text = msg.get("text", "")
        if isinstance(text, list):
            text = "".join(t if isinstance(t, str) else t.get("text", "") for t in text)
        text = clean(text)
        if is_good_line(text):
            lines.append(text)

    print(f"    Parsed {len(lines):,} messages from Telegram export")
    return lines


def parse_whatsapp_export(path: str):
    lines = []
    pattern = re.compile(
        r"^\[?\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4},?\s*\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AP]M)?\]?\s*[-–]\s*.+?:\s*(.+)$",
        re.IGNORECASE
    )
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = pattern.match(line.strip())
            if m:
                text = clean(m.group(1))
                if is_good_line(text):
                    lines.append(text)

    print(f"    Parsed {len(lines):,} messages from WhatsApp export")
    return lines


def get_personal_chats():
    lines = []
    for fname in os.listdir(DATA_DIR):
        fpath = os.path.join(DATA_DIR, fname)
        if fname.endswith(".json"):
            print(f"  Found Telegram export: {fname}")
            try:
                lines += parse_telegram_export(fpath)
            except Exception as e:
                print(f"    Could not parse {fname}: {e}")
        elif fname.endswith(".txt") and fname != "train.txt":
            pass
    return lines


# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  Chat Autocomplete — Data Preparation")
    print("=" * 55)
    print()

    all_lines = []

    uc = get_ultrachat(limit=150_000)
    all_lines += uc
    print()

    ps = get_prosocial_dialog(limit=100_000)
    all_lines += ps
    print()

    ts = get_tiny_stories(limit=100_000)
    all_lines += ts
    print()

    pc = get_personal_chats()
    if pc:
        all_lines += pc * 5
        print(f"  Personal chats boosted 5x for stronger personalization")
    print()

    if not all_lines:
        print("  ERROR: No data collected. Check your internet connection.")
        return

    import random
    random.shuffle(all_lines)
    all_lines = list(dict.fromkeys(all_lines))

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for line in all_lines:
            f.write(line + "\n")

    total_chars = sum(len(l) for l in all_lines)

    print("=" * 55)
    print(f"  Done!")
    print(f"  Total sentences : {len(all_lines):,}")
    print(f"  Total chars     : {total_chars:,}")
    print(f"  Saved to        : {OUT_FILE}")
    print("=" * 55)
    print()
    print("  Now train:")
    print(f"  python train.py --data {OUT_FILE} --steps 20000")


if __name__ == "__main__":
    main()