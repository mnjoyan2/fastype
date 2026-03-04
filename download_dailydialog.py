#!/usr/bin/env python3
import os
import sys

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
OUTPUT_PATH = os.path.join(DATA_DIR, "dailydialog.txt")

def main():
    from datasets import load_dataset

    os.makedirs(DATA_DIR, exist_ok=True)
    print("Downloading DailyDialogs from Hugging Face...")
    ds = load_dataset("roskoN/dailydialog", "default", trust_remote_code=False)
    lines = []
    for split in ("train", "validation", "test"):
        for ex in ds[split]:
            dialog = ex.get("dialog") or ex.get("dialogue") or ex.get("dialogues")
            if isinstance(dialog, list):
                if dialog and isinstance(dialog[0], list):
                    for turn in dialog:
                        if isinstance(turn, list):
                            lines.extend(turn)
                        else:
                            lines.append(str(turn))
                else:
                    lines.extend(str(t) for t in dialog)
            else:
                lines.append(str(dialog))
            lines.append("")
    text = "\n".join(lines).strip()
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Saved {len(text):,} chars to {OUTPUT_PATH}")
    print("Train with: python train.py --data data/dailydialog.txt --steps 5000")

if __name__ == "__main__":
    main()
    sys.exit(0)
