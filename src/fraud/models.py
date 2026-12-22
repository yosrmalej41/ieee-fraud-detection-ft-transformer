"""Neural models, implemented from scratch in PyTorch.

All models take the same inputs:
    x_num (B, n_num) float  – scaled numeric features (0 where missing)
    m_num (B, n_num) float  – 1 where the numeric value is missing
    x_cat (B, n_cat) long   – categorical tokens (0 = missing, 1 = rare/unseen)
and return fraud logits of shape (B,).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class EmbeddingMLP(nn.Module):
    """Baseline D1: categorical embeddings + numeric features + missing masks -> MLP."""

    def __init__(self, n_num, cards, hidden=(512, 256), dropout=0.3):
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(c, min(16, (c + 1) // 2)) for c in cards)
        d_in = 2 * n_num + sum(e.embedding_dim for e in self.embs)
        layers = []
        for h in hidden:
            layers += [nn.Linear(d_in, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d_in = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d_in, 1))

    def forward(self, x_num, m_num, x_cat):
        e = [emb(x_cat[:, j]) for j, emb in enumerate(self.embs)]
        return self.mlp(torch.cat([x_num, m_num] + e, dim=1)).squeeze(-1)


class FeatureTokenizer(nn.Module):
    """Turns one tabular row into a sequence of d-dimensional tokens.

    * numeric features are tokenized in groups of `group` consecutive columns: [values, missing flags] of the
      group -> per-group linear projection -> one token (group=1 gives the classic one-token-per-feature FT).
    * each categorical feature -> its own embedding + a learned column embedding.
    """

    def __init__(self, n_num, cards, d, group=4):
        super().__init__()
        self.group = group
        self.n_groups = math.ceil(n_num / group)
        self.pad = self.n_groups * group - n_num
        self.num_w = nn.Parameter(torch.randn(self.n_groups, 2 * group, d) / math.sqrt(2 * group))
        self.num_b = nn.Parameter(torch.zeros(self.n_groups, d))
        offsets = np.concatenate([[0], np.cumsum(cards)[:-1]])
        self.register_buffer("cat_offsets", torch.tensor(offsets, dtype=torch.long))
        self.cat_emb = nn.Embedding(int(sum(cards)), d)
        self.col_emb = nn.Parameter(torch.zeros(len(cards), d))
        nn.init.normal_(self.cat_emb.weight, std=0.02)

    @property
    def n_tokens(self):
        return self.n_groups + len(self.cat_offsets)

    def forward(self, x_num, m_num, x_cat):
        B = x_num.size(0)
        x_num, m_num = F.pad(x_num, (0, self.pad)), F.pad(m_num, (0, self.pad))
        g = torch.cat([x_num.view(B, self.n_groups, self.group), m_num.view(B, self.n_groups, self.group)], -1)
        t_num = torch.einsum("bgk,gkd->bgd", g, self.num_w) + self.num_b
        t_cat = self.cat_emb(x_cat + self.cat_offsets) + self.col_emb
        return torch.cat([t_num, t_cat], dim=1)                         # (B, n_tokens, d)


class FTTransformer(nn.Module):
    """Core model: Feature-Tokenizer Transformer (Gorishniy et al., 2021), implemented from scratch."""

    def __init__(self, n_num, cards, d=64, n_layers=3, n_heads=8, ffn_mult=2, dropout=0.1,
                 attn_dropout=0.1, group=4):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_num, cards, d, group)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.layers = nn.ModuleList(TransformerBlock(d, n_heads, ffn_mult, dropout, attn_dropout)
                                    for _ in range(n_layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def encode(self, x_num, m_num, x_cat, return_attn=False, token_mask=None, mask_embedding=None):
        """token_mask (B, n_tokens) bool + mask_embedding (d,): replace masked feature tokens by a [MASK] vector
        (used by self-supervised pre-training, see pretrain.py)."""
        t = self.tokenizer(x_num, m_num, x_cat)
        if token_mask is not None:
            t = torch.where(token_mask.unsqueeze(-1), mask_embedding.to(t.dtype), t)
        h = torch.cat([self.cls.expand(t.size(0), -1, -1), t], dim=1)
        attns = []
        for layer in self.layers:
            h, a = layer(h, need_weights=return_attn)
            attns.append(a)
        h = self.norm(h)
        return (h, attns) if return_attn else h

    def forward(self, x_num, m_num, x_cat):
        return self.head(self.encode(x_num, m_num, x_cat)[:, 0]).squeeze(-1)

    @torch.no_grad()
    def cls_attention(self, x_num, m_num, x_cat):
        """Attention from [CLS] to every feature token, averaged over heads and layers -> (B, n_tokens)."""
        _, attns = self.encode(x_num, m_num, x_cat, return_attn=True)
        return torch.stack([a[:, :, 0, 1:].mean(1) for a in attns]).mean(0)


class TransformerBlock(nn.Module):
    """Pre-norm Transformer encoder block: x + MHSA(LN(x)); x + FFN(LN(x))."""

    def __init__(self, d, n_heads, ffn_mult=2, dropout=0.1, attn_dropout=0.1):
        super().__init__()
        assert d % n_heads == 0
        self.n_heads, self.d_head = n_heads, d // n_heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.attn_dropout = attn_dropout
        self.ffn = nn.Sequential(nn.Linear(d, ffn_mult * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn_mult * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, need_weights=False):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        if need_weights:   # explicit attention (for interpretation)
            a = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.d_head), dim=-1)
            o = a @ v
        else:              # fused kernel (flash / memory-efficient attention on GPU)
            a = None
            o = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_dropout if self.training else 0.0)
        x = x + self.drop(self.out(o.transpose(1, 2).reshape(B, T, D)))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x, a


def build_model(name: str, meta: dict, **kw) -> nn.Module:
    n_num, cards = len(meta["num_features"]), meta["cat_cardinalities"]
    if name == "mlp":
        return EmbeddingMLP(n_num, cards, **kw)
    if name == "ft":
        return FTTransformer(n_num, cards, **kw)
    raise ValueError(f"unknown model {name!r}")
