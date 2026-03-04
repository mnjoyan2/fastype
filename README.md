# My LLM — From Scratch

A real Transformer language model with zero dependencies beyond PyTorch.

## Files

```
model.py         ← The entire LLM (tokenizer + architecture)
train.py         ← Train it
run.py           ← Use it after training
download_data.py ← Download WikiText-2 text dataset for training
modal_train.py   ← Optional: train on Modal GPU (much faster)
```

---

## Quickstart

```bash
# 0. Virtual environment (recommended on macOS/Homebrew Python)
python3 -m venv .venv
source .venv/bin/activate

# 1. Install
pip install -r requirements.txt

# 2. Download a text dataset (optional, for better results)
python download_data.py

# 3. Train (use built-in text for a quick test, or the downloaded dataset)
python train.py --steps 1000
python train.py --data data/train.txt --steps 5000

# 4. Train on your own text
python train.py --data yourfile.txt --steps 5000

# 5. Use the model
python run.py

# 6. Single completion
python run.py --prompt "The future of AI is"

# 7. Chat mode
python run.py --mode chat
```

---

## Train on Modal GPU (10x faster, ~$0.50/hr)

```bash
source .venv/bin/activate              # if not already active
modal setup                            # one-time auth

# Train (uses A10G GPU)
modal run modal_train.py               # built-in text
modal run modal_train.py --data myfile.txt --steps 10000

# Model auto-downloads when done
python run.py
```

---

## Options

### train.py
| Flag | Default | Description |
|------|---------|-------------|
| `--data` | built-in | Path to your .txt file |
| `--steps` | 3000 | Training steps |
| `--batch` | 32 | Batch size |
| `--ctx` | 256 | Context window length |
| `--lr` | 3e-4 | Learning rate |
| `--resume` | false | Continue from checkpoint |

### run.py
| Flag | Default | Description |
|------|---------|-------------|
| `--prompt` | interactive | One-shot prompt |
| `--tokens` | 60 | Max tokens to generate |
| `--temp` | 0.8 | Temperature (higher = more creative) |
| `--mode` | autocomplete | `autocomplete` or `chat` |

---

## Tips for better results

- **More data = better model.** Feed it books, articles, code — anything in a .txt file.
- **More steps = better model.** 3000 for testing, 20000+ for real use.
- **Match your data to your use.** Train on code for code completion, prose for writing assistance.
- **GPU helps a lot.** Even a consumer RTX 3060 makes training 20x faster.
