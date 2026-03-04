#!/usr/bin/env python3
import urllib.request
import sys
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
OUTPUT_PATH = os.path.join(DATA_DIR, "train.txt")

WIKITEXT_TRAIN = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt"
WIKITEXT_VALID = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/valid.txt"
WIKITEXT_TEST = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt"

def download(url, dest_path):
    req = urllib.request.Request(url, headers={"User-Agent": "fastype-download/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read().decode("utf-8", errors="replace")
    with open(dest_path, "w", encoding="utf-8") as f:
        f.write(data)
    return len(data)

def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    print("Downloading WikiText-2 (train)...")
    n = download(WIKITEXT_TRAIN, OUTPUT_PATH)
    print(f"  Saved {n:,} chars to {OUTPUT_PATH}")
    valid_path = os.path.join(DATA_DIR, "valid.txt")
    test_path = os.path.join(DATA_DIR, "test.txt")
    print("Downloading WikiText-2 (valid)...")
    download(WIKITEXT_VALID, valid_path)
    print("Downloading WikiText-2 (test)...")
    download(WIKITEXT_TEST, test_path)
    print("Done. Train with: python train.py --data data/train.txt --steps 5000")

if __name__ == "__main__":
    main()
    sys.exit(0)
