"""
model.py — The entire LLM built from scratch.
Contains: Tokenizer + Transformer architecture + save/load.
"""

import math
import json
import os
import re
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
    # Tokenizer
    vocab_size:     int   = 4096

    # Architecture
    context_len:    int   = 256
    n_layers:       int   = 6
    n_heads:        int   = 6
    embed_dim:      int   = 192
    ffn_dim:        int   = 768
    dropout:        float = 0.1

    def params_estimate(self):
        # rough estimate
        emb = self.vocab_size * self.embed_dim
        attn = self.n_layers * (4 * self.embed_dim ** 2)
        ffn  = self.n_layers * (2 * self.embed_dim * self.ffn_dim)
        return emb + attn + ffn


# ─────────────────────────────────────────────────────────────
#  BPE TOKENIZER  (built from scratch)
# ─────────────────────────────────────────────────────────────

class Tokenizer:
    PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<bos>", "<eos>"
    SPECIAL = ["<pad>", "<unk>", "<bos>", "<eos>"]

    def __init__(self):
        self.vocab: dict   = {}
        self.ivocab: dict  = {}
        self.merges: list  = []
        self.trained       = False

    # ── train ──────────────────────────────────────────────

    def train(self, text: str, vocab_size: int = 4096):
        print(f"  Training tokenizer on {len(text):,} chars …")
        # word frequencies
        words = re.findall(r"\S+", text.lower())
        wfreq = Counter(words)

        # splits: word → list of chars
        splits = {w: list(w) for w in wfreq}
        charset = set(c for w in splits for c in w)

        merges = []
        vocab  = set(charset)

        n_merges = vocab_size - len(self.SPECIAL) - len(charset)
        for i in range(max(0, n_merges)):
            # count pairs
            pair_freq: Counter = Counter()
            for word, spl in splits.items():
                f = wfreq[word]
                for a, b in zip(spl, spl[1:]):
                    pair_freq[(a, b)] += f
            if not pair_freq:
                break
            best = pair_freq.most_common(1)[0][0]
            if pair_freq[best] < 2:
                break
            # apply merge
            merged = best[0] + best[1]
            merges.append(best)
            vocab.add(merged)
            splits = {
                w: self._merge(spl, best, merged)
                for w, spl in splits.items()
            }
            if (i + 1) % 1000 == 0:
                print(f"    merge {i+1}/{n_merges}  vocab={len(vocab)+len(self.SPECIAL)}")

        # build vocab dict
        self.vocab = {}
        for sp in self.SPECIAL:
            self.vocab[sp] = len(self.vocab)
        for tok in sorted(vocab):
            self.vocab[tok] = len(self.vocab)

        self.ivocab = {v: k for k, v in self.vocab.items()}
        self.merges = merges
        self.trained = True
        print(f"  Tokenizer ready — vocab size: {len(self.vocab)}")

    def _merge(self, spl, pair, merged):
        out, i = [], 0
        while i < len(spl):
            if i < len(spl)-1 and spl[i] == pair[0] and spl[i+1] == pair[1]:
                out.append(merged); i += 2
            else:
                out.append(spl[i]); i += 1
        return out

    # ── encode / decode ─────────────────────────────────────

    def encode(self, text: str, add_bos=False, add_eos=False) -> List[int]:
        ids = []
        if add_bos:
            ids.append(self.vocab[self.BOS])
        for word in re.findall(r"\S+|\s+", text.lower()):
            word = word.strip()
            if not word:
                continue
            spl = list(word)
            for pair in self.merges:
                spl = self._merge(spl, pair, pair[0]+pair[1])
            for tok in spl:
                ids.append(self.vocab.get(tok, self.vocab[self.UNK]))
        if add_eos:
            ids.append(self.vocab[self.EOS])
        return ids

    def decode(self, ids: List[int]) -> str:
        out = []
        for i in ids:
            tok = self.ivocab.get(i, self.UNK)
            if tok not in self.SPECIAL:
                out.append(tok)
        return "".join(out)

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
    def load(cls, path):
        t = cls()
        with open(path) as f:
            d = json.load(f)
        t.vocab   = d["vocab"]
        t.ivocab  = {v: k for k, v in d["vocab"].items()}
        t.merges  = [tuple(m) for m in d["merges"]]
        t.trained = True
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

    def forward(self, x, freqs, mask):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.h, self.hd)
        k = k.view(B, T, self.h, self.hd)
        v = v.view(B, T, self.h, self.hd)
        q = apply_rope(q, freqs)
        k = apply_rope(k, freqs)
        q, k, v = q.transpose(1,2), k.transpose(1,2), v.transpose(1,2)
        s = (q @ k.transpose(-2,-1)) / math.sqrt(self.hd) + mask
        a = self.drop(F.softmax(s, dim=-1))
        return self.proj((a @ v).transpose(1,2).reshape(B, T, C))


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
    def forward(self, x, freqs, mask):
        x = x + self.attn(self.n1(x), freqs, mask)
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
        self.register_buffer("mask",
            torch.triu(torch.full((cfg.context_len, cfg.context_len), float("-inf")), diagonal=1),
            persistent=False)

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
        m = self.mask[:T, :T]
        f = self.freqs[:T]
        for block in self.blocks:
            x = block(x, f, m)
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
