import sys
import json
import torch
from model import LLM, Tokenizer

def main():
    data = json.loads(sys.argv[1])
    prompt      = data.get("prompt", "")
    tokens      = int(data.get("tokens", 60))
    temperature = float(data.get("temperature", 0.8))
    top_k       = int(data.get("top_k", 40))
    top_p       = float(data.get("top_p", 0.9))
    model_name  = data.get("model", "multilingual")

    if model_name == "english":
        model_path = "model_checkpoint.pt"
        tok_path   = "model_checkpoint_tokenizer.json"
    else:
        model_path = "model_multilingual.pt"
        tok_path   = "model_multilingual_tokenizer.json"

    device = (
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )

    model = LLM.load(model_path, device=device).to(device)
    model.eval()
    tokenizer = Tokenizer.load(tok_path)

    ids = tokenizer.encode(prompt, add_bos=True)
    inp = torch.tensor([ids], dtype=torch.long).to(device)
    out = model.generate(inp, max_new=tokens, temperature=temperature, top_k=top_k, top_p=top_p)
    new_ids = out[0, len(ids):].tolist()
    completion = tokenizer.decode(new_ids)

    print(json.dumps({"completion": completion}))

if __name__ == "__main__":
    main()
