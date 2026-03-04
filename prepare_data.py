"""
prepare_data.py — Download & prepare chat datasets for autocomplete training.

Downloads:
  1. DailyDialog   — real everyday conversations (how people type in chats)
  2. TinyStories   — short natural sentences (helps with fluency)
  3. Your own chats (optional — export from Telegram/WhatsApp and drop in folder)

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
    """Normalize chat-style text."""
    text = text.strip()
    text = re.sub(r"\s+", " ", text)          # collapse whitespace
    text = re.sub(r"[^\x00-\x7F]+", " ", text)  # remove non-ascii (optional)
    return text

def is_good_sentence(s: str) -> bool:
    """Keep only sentences that look like real chat messages."""
    s = s.strip()
    if len(s) < 5 or len(s) > 300:      # too short or too long
        return False
    if s.count(" ") < 1:                 # single word
        return False
    return True


# ─────────────────────────────────────────────────────────────
#  1. DAILY DIALOG
# ─────────────────────────────────────────────────────────────

def get_daily_dialog(limit=80_000):
    print("  Downloading DailyDialog …")
    try:
        from datasets import load_dataset
        ds = load_dataset("li2017dailydialog/daily_dialog", split="train",
                          trust_remote_code=True)
        lines = []
        for item in ds:
            for turn in item["dialog"]:
                t = clean(turn)
                if is_good_sentence(t):
                    lines.append(t)
                if len(lines) >= limit:
                    break
            if len(lines) >= limit:
                break
        print(f"    Got {len(lines):,} DailyDialog sentences")
        return lines
    except Exception as e:
        print(f"    DailyDialog failed: {e}")
        return []


# ─────────────────────────────────────────────────────────────
#  2. TINY STORIES
# ─────────────────────────────────────────────────────────────

def get_tiny_stories(limit=100_000):
    print("  Downloading TinyStories (this may take a minute) …")
    try:
        from datasets import load_dataset
        ds = load_dataset("roneneldan/TinyStories", split="train",
                          streaming=True)
        lines = []
        for item in ds:
            # Split stories into individual sentences
            story = item.get("text", "")
            sentences = re.split(r"(?<=[.!?])\s+", story)
            for s in sentences:
                s = clean(s)
                if is_good_sentence(s):
                    lines.append(s)
            if len(lines) >= limit:
                break
        print(f"    Got {len(lines):,} TinyStories sentences")
        return lines
    except Exception as e:
        print(f"    TinyStories failed: {e}")
        return []


# ─────────────────────────────────────────────────────────────
#  3. YOUR OWN CHATS (Telegram / WhatsApp export)
# ─────────────────────────────────────────────────────────────

def parse_telegram_export(path: str):
    """
    Parse Telegram JSON export.
    Export from Telegram: Settings → Export Telegram Data → Messages → JSON format
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    lines = []
    messages = data.get("messages", [])
    for msg in messages:
        if msg.get("type") != "message":
            continue
        text = msg.get("text", "")
        if isinstance(text, list):
            # Telegram sometimes uses rich text arrays
            text = "".join(t if isinstance(t, str) else t.get("text", "") for t in text)
        text = clean(text)
        if is_good_sentence(text):
            lines.append(text)

    print(f"    Parsed {len(lines):,} messages from Telegram export")
    return lines


def parse_whatsapp_export(path: str):
    """
    Parse WhatsApp .txt export.
    Export from WhatsApp: Chat → More → Export Chat → Without Media → .txt file
    """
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
                if is_good_sentence(text):
                    lines.append(text)

    print(f"    Parsed {len(lines):,} messages from WhatsApp export")
    return lines


def get_personal_chats():
    """Auto-detect any chat exports in data/ folder."""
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
            print(f"  Found WhatsApp export: {fname}")
            try:
                lines += parse_whatsapp_export(fpath)
            except Exception as e:
                print(f"    Could not parse {fname}: {e}")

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

    # 1. Daily Dialog (most important for chat style)
    dd = get_daily_dialog(limit=80_000)
    all_lines += dd
    print()

    # 2. TinyStories (fluency, natural completions)
    ts = get_tiny_stories(limit=100_000)
    all_lines += ts
    print()

    # 3. Personal chats (drop your exports in data/ folder)
    pc = get_personal_chats()
    if pc:
        all_lines += pc * 5   # repeat personal chats 5x — they're gold
        print(f"  Personal chats boosted 5x for stronger personalization")
    else:
        print("  No personal chat exports found in data/ folder.")
        print("  Tip: Export your Telegram/WhatsApp chats and drop them in data/")
        print("       Telegram: Settings → Export Telegram Data → JSON")
        print("       WhatsApp: Chat → More → Export Chat → Without Media")
    print()

    if not all_lines:
        print("  ERROR: No data collected. Check your internet connection.")
        return

    # Shuffle and deduplicate
    import random
    random.shuffle(all_lines)
    all_lines = list(dict.fromkeys(all_lines))  # deduplicate preserving order

    # Write to train.txt — one sentence per line, blank line as separator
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
    print(f"  python train.py --data {OUT_FILE} --steps 10000")
    print()
    print("  Or on Modal GPU (much faster):")
    print(f"  modal run modal_train.py --data {OUT_FILE} --steps 10000")


if __name__ == "__main__":
    main()