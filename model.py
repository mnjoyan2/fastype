"""
model.py — The entire LLM built from scratch.
Contains: Tokenizer + Transformer architecture + save/load.
"""

import math
import json
import os
import re
import tempfile
from collections import Counter
from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, asdict


# ─────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────

@dataclass
class Config:
    vocab_size:     int   = 16384
    context_len:    int   = 512
    n_layers:       int   = 12
    n_heads:        int   = 12
    embed_dim:      int   = 384
    ffn_dim:        int   = 1536
    dropout:        float = 0.1

    def params_estimate(self):
        emb = self.vocab_size * self.embed_dim
        attn = self.n_layers * (4 * self.embed_dim ** 2)
        ffn  = self.n_layers * (2 * self.embed_dim * self.ffn_dim)
        return emb + attn + ffn


# ─────────────────────────────────────────────────────────────
#  BPE TOKENIZER  (built from scratch)
# ─────────────────────────────────────────────────────────────

SPACE_PREFIX = "▁"

class Tokenizer:
    PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<bos>", "<eos>"
    SPECIAL = ["<pad>", "<unk>", "<bos>", "<eos>"]

    def __init__(self):
        self.vocab: dict   = {}
        self.ivocab: dict  = {}
        self.merges: list  = []
        self.trained       = False
        self._encode_cache: dict = {}
        self._hf_tok = None

    # ── train ──────────────────────────────────────────────

    def train(self, text: str, vocab_size: int = 16384):
        print(f"  Training tokenizer on {len(text):,} chars …")
        from tokenizers import Tokenizer as HFTokenizer
        from tokenizers.models import BPE
        from tokenizers.trainers import BpeTrainer
        from tokenizers.pre_tokenizers import Whitespace
        from tokenizers.normalizers import Lowercase

        hf_tok = HFTokenizer(BPE(unk_token="<unk>"))
        hf_tok.normalizer = Lowercase()
        hf_tok.pre_tokenizer = Whitespace()

        special_tokens = self.SPECIAL + [SPACE_PREFIX]
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            show_progress=True,
        )

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write(text)
            tmp_path = f.name

        try:
            hf_tok.train([tmp_path], trainer)
        finally:
            os.unlink(tmp_path)

        hf_vocab = hf_tok.get_vocab()
        self.vocab = hf_vocab
        self.ivocab = {v: k for k, v in hf_vocab.items()}

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
            tok_tmp = f.name
        try:
            hf_tok.save(tok_tmp)
            with open(tok_tmp, encoding="utf-8") as f:
                tok_data = json.load(f)
        finally:
            os.unlink(tok_tmp)

        raw_merges = tok_data.get("model", {}).get("merges", [])
        self.merges = [tuple(m.split(" ", 1)) if isinstance(m, str) else tuple(m) for m in raw_merges]

        for sp in self.SPECIAL:
            if sp not in self.vocab:
                idx = len(self.vocab)
                self.vocab[sp] = idx
                self.ivocab[idx] = sp

        self._hf_tok = hf_tok
        self.trained = True
        self._encode_cache = {}
        print(f"  Tokenizer ready — vocab size: {len(self.vocab)}")

    def _build_word_cache(self, wfreq):
        self._encode_cache = {}
        for word in wfreq:
            self._encode_cache[word] = self._encode_word_nocache(word)

    def _encode_word_nocache(self, word: str) -> List[int]:
        spl = list(word)
        for pair in self.merges:
            spl = self._merge(spl, pair, pair[0] + pair[1])
        return [self.vocab.get(tok, self.vocab[self.UNK]) for tok in spl]

    def _merge(self, spl, pair, merged):
        out, i = [], 0
        while i < len(spl):
            if i < len(spl)-1 and spl[i] == pair[0] and spl[i+1] == pair[1]:
                out.append(merged); i += 2
            else:
                out.append(spl[i]); i += 1
        return out

    # ── encode / decode ─────────────────────────────────────

    def _encode_word(self, word: str) -> List[int]:
        if word in self._encode_cache:
            return self._encode_cache[word]
        ids = self._encode_word_nocache(word)
        self._encode_cache[word] = ids
        return ids

    def encode(self, text: str, add_bos=False, add_eos=False) -> List[int]:
        if self._hf_tok is not None:
            enc = self._hf_tok.encode(text.lower())
            ids = enc.ids
            if add_bos:
                ids = [self.vocab[self.BOS]] + ids
            if add_eos:
                ids = ids + [self.vocab[self.EOS]]
            return ids
        ids = []
        if add_bos:
            ids.append(self.vocab[self.BOS])
        words = re.findall(r"\S+", text.lower())
        for i, word in enumerate(words):
            if i > 0 and SPACE_PREFIX in self.vocab:
                ids.append(self.vocab[SPACE_PREFIX])
            ids.extend(self._encode_word(word))
        if add_eos:
            ids.append(self.vocab[self.EOS])
        return ids

    def decode(self, ids: List[int]) -> str:
        if self._hf_tok is not None:
            filtered = [i for i in ids if self.ivocab.get(i, "") not in self.SPECIAL]
            return self._hf_tok.decode(filtered)
        parts = []
        for i in ids:
            tok = self.ivocab.get(i, self.UNK)
            if tok not in self.SPECIAL:
                parts.append(" " if tok == SPACE_PREFIX else tok)
        return "".join(parts).strip()

    @property
    def pad_id(self): return self.vocab[self.PAD]
    @property
    def bos_id(self): return self.vocab[self.BOS]
    @property
    def size(self):   return len(self.vocab)

    # ── save / load ─────────────────────────────────────────

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"vocab": self.vocab, "merges": self.merges}, f)

    @classmethod
    def _build_hf_tok(cls, vocab, merges):
        try:
            from tokenizers import Tokenizer as HFTokenizer
            from tokenizers.models import BPE
            from tokenizers.pre_tokenizers import Whitespace
            from tokenizers.normalizers import Lowercase
            merges_tuples = [(a, b) for a, b in merges]
            bpe = BPE(vocab=vocab, merges=merges_tuples, unk_token="<unk>")
            hf_tok = HFTokenizer(bpe)
            hf_tok.normalizer = Lowercase()
            hf_tok.pre_tokenizer = Whitespace()
            return hf_tok
        except Exception:
            return None

    @classmethod
    def load(cls, path):
        t = cls()
        with open(path) as f:
            d = json.load(f)
        t.vocab   = d["vocab"]
        t.ivocab  = {v: k for k, v in d["vocab"].items()}
        t.merges  = [tuple(m) for m in d["merges"]]
        t._hf_tok = cls._build_hf_tok(t.vocab, t.merges)
        t.trained = True
        t._encode_cache = {}
        return t


# ─────────────────────────────────────────────────────────────
#  TRANSFORMER COMPONENTS
# ─────────────────────────────────────────────────────────────

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w   = nn.Parameter(torch.ones(d))
        self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def rope_freqs(head_dim, seq_len, base=10000.0):
    theta = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    pos   = torch.arange(seq_len).float()
    f     = torch.outer(pos, theta)
    return torch.polar(torch.ones_like(f), f)

def apply_rope(x, freqs):
    B, T, H, D = x.shape
    xc = torch.view_as_complex(x.float().reshape(B, T, H, D//2, 2))
    xc = xc * freqs[:T].unsqueeze(0).unsqueeze(2)
    return torch.view_as_real(xc).reshape(B, T, H, D).type_as(x)


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.h  = cfg.n_heads
        self.hd = cfg.embed_dim // cfg.n_heads
        self.qkv    = nn.Linear(cfg.embed_dim, 3 * cfg.embed_dim, bias=False)
        self.proj   = nn.Linear(cfg.embed_dim, cfg.embed_dim, bias=False)
        self.drop   = nn.Dropout(cfg.dropout)

    def forward(self, x, freqs):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.h, self.hd)
        k = k.view(B, T, self.h, self.hd)
        v = v.view(B, T, self.h, self.hd)
        q = apply_rope(q, freqs)
        k = apply_rope(k, freqs)
        q, k, v = q.transpose(1,2), k.transpose(1,2), v.transpose(1,2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.drop.p if self.training else 0.0, is_causal=True)
        return self.proj(out.transpose(1,2).reshape(B, T, C))


class FFN(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.gate = nn.Linear(cfg.embed_dim, cfg.ffn_dim, bias=False)
        self.up   = nn.Linear(cfg.embed_dim, cfg.ffn_dim, bias=False)
        self.down = nn.Linear(cfg.ffn_dim, cfg.embed_dim, bias=False)
        self.drop = nn.Dropout(cfg.dropout)
    def forward(self, x):
        return self.down(self.drop(F.silu(self.gate(x)) * self.up(x)))


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.n1  = RMSNorm(cfg.embed_dim)
        self.attn = Attention(cfg)
        self.n2  = RMSNorm(cfg.embed_dim)
        self.ffn = FFN(cfg)
    def forward(self, x, freqs):
        x = x + self.attn(self.n1(x), freqs)
        x = x + self.ffn(self.n2(x))
        return x


# ─────────────────────────────────────────────────────────────
#  THE MODEL
# ─────────────────────────────────────────────────────────────

class LLM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.emb    = nn.Embedding(cfg.vocab_size, cfg.embed_dim)
        self.drop   = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm   = RMSNorm(cfg.embed_dim)
        self.head   = nn.Linear(cfg.embed_dim, cfg.vocab_size, bias=False)
        self.head.weight = self.emb.weight   # weight tying

        # RoPE & causal mask
        hd = cfg.embed_dim // cfg.n_heads
        self.register_buffer("freqs",
            rope_freqs(hd, cfg.context_len), persistent=False)

        self.apply(self._init)
        n = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"  Model ready — {n/1e6:.2f}M parameters")

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0, 0.02)

    def forward(self, ids, targets=None):
        B, T = ids.shape
        x = self.drop(self.emb(ids))
        f = self.freqs[:T]
        for block in self.blocks:
            x = block(x, f)
        x = self.norm(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.cfg.vocab_size),
                                   targets.view(-1), ignore_index=-1)
        return logits, loss

    @torch.inference_mode()
    def generate(self, ids, max_new=30, temperature=0.8, top_k=40, top_p=0.9):
        self.eval()
        for _ in range(max_new):
            ctx = ids[:, -self.cfg.context_len:]
            logits, _ = self(ctx)
            logits = logits[:, -1] / temperature
            # top-k
            if top_k:
                v = torch.topk(logits, min(top_k, logits.size(-1))).values
                logits[logits < v[:, -1:]] = -float("inf")
            # top-p
            probs = F.softmax(logits, dim=-1)
            sp, si = torch.sort(probs, descending=True)
            cp = torch.cumsum(sp, dim=-1)
            sp[cp - sp > top_p] = 0
            sp /= sp.sum()
            next_id = si.gather(-1, torch.multinomial(sp, 1))
            ids = torch.cat([ids, next_id], dim=-1)
        return ids

    @torch.inference_mode()
    def generate_with_context(
        self,
        tokenizer,
        recent_history: List[str],
        past_samples: List[str] = None,
        current_input: str = "",
        max_new: int = 8,
        temperature: float = 0.4,
        top_k: int = 40,
        top_p: float = 0.9,
        n_suggestions: int = 3,
    ) -> List[str]:
        self.eval()
        device = next(self.parameters()).device
        past_samples = past_samples or []

        parts = []
        if past_samples:
            ctx_str = " | ".join(past_samples[-10:])
            parts.append(f"[CONTEXT: {ctx_str}]")
        if recent_history:
            recent_str = " | ".join(recent_history[-3:])
            parts.append(f"[RECENT: {recent_str}]")
        parts.append(f"[TARGET: {current_input}")
        prompt = " ".join(parts)

        suggestions = []
        seen = set()
        for _ in range(n_suggestions * 2):
            if len(suggestions) >= n_suggestions:
                break
            ids = tokenizer.encode(prompt, add_bos=True)
            inp = torch.tensor([ids], dtype=torch.long).to(device)
            out = self.generate(inp, max_new=max_new, temperature=temperature, top_k=top_k, top_p=top_p)
            new_ids = out[0, len(ids):].tolist()
            completion = tokenizer.decode(new_ids).strip()
            if not completion or completion in seen:
                continue
            seen.add(completion)
            full = (current_input.strip() + " " + completion).strip() if current_input.strip() else completion
            suggestions.append(full)

        return suggestions

    # ── save / load ─────────────────────────────────────────

    def save(self, path):
        torch.save({"cfg": asdict(self.cfg), "weights": self.state_dict()}, path)
        print(f"  Saved → {path}")

    @classmethod
    def load(cls, path, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        cfg = Config(**ck["cfg"])
        m = cls(cfg)
        m.load_state_dict(ck["weights"])
        return m
