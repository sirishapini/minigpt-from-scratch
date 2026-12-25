"""A tiny GPT: decoder-only transformer, pre-norm blocks, causal attention.

Shapes throughout: B = batch, T = sequence length, C = embedding width,
H = attention heads, D = C // H (head width), V = vocabulary size.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass

import numpy as np

from .autograd import Tensor, cross_entropy, embedding
from .tokenizer import CharTokenizer


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 32  # maximum context length
    n_layer: int = 2
    n_head: int = 4
    n_embd: int = 32

    def __post_init__(self):
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")


class Linear:
    def __init__(self, rng, in_features, out_features, bias=True, std=0.02):
        self.weight = Tensor(
            rng.normal(0.0, std, size=(in_features, out_features))
        )
        self.bias = Tensor(np.zeros(out_features)) if bias else None

    def __call__(self, x: Tensor) -> Tensor:
        out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias
        return out

    def params(self):
        return [self.weight] + ([self.bias] if self.bias is not None else [])


class LayerNorm:
    def __init__(self, dim):
        self.weight = Tensor(np.ones(dim))
        self.bias = Tensor(np.zeros(dim))

    def __call__(self, x: Tensor) -> Tensor:
        return x.layernorm(self.weight, self.bias)

    def params(self):
        return [self.weight, self.bias]


class CausalSelfAttention:
    """Multi-head self-attention with a causal (look-back-only) mask."""

    def __init__(self, rng, config: GPTConfig):
        c = config.n_embd
        self.n_head = config.n_head
        self.head_dim = c // config.n_head
        self.q_proj = Linear(rng, c, c)
        self.k_proj = Linear(rng, c, c)
        self.v_proj = Linear(rng, c, c)
        self.out_proj = Linear(rng, c, c, std=0.02 / math.sqrt(2 * config.n_layer))
        # Additive mask: 0 where attending is allowed, -1e9 where it is not.
        mask = np.triu(
            np.full((config.block_size, config.block_size), -1e9), k=1
        )
        self.mask = mask.reshape(1, 1, config.block_size, config.block_size)

    def _split_heads(self, x: Tensor, B: int, T: int) -> Tensor:
        # (B, T, C) -> (B, H, T, D)
        return x.reshape((B, T, self.n_head, self.head_dim)).transpose(
            (0, 2, 1, 3)
        )

    def __call__(self, x: Tensor) -> Tensor:
        B, T, C = x.shape
        q = self._split_heads(self.q_proj(x), B, T)
        k = self._split_heads(self.k_proj(x), B, T)
        v = self._split_heads(self.v_proj(x), B, T)
        # (B, H, T, T) scaled dot-product scores, causally masked.
        scores = (q @ k.transpose((0, 1, 3, 2))) * (1.0 / math.sqrt(self.head_dim))
        scores = scores + self.mask[:, :, :T, :T]
        weights = scores.softmax(axis=-1)
        attended = weights @ v  # (B, H, T, D)
        merged = attended.transpose((0, 2, 1, 3)).reshape((B, T, C))
        return self.out_proj(merged)

    def params(self):
        params = []
        for proj in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            params += proj.params()
        return params


class MLP:
    def __init__(self, rng, config: GPTConfig):
        c = config.n_embd
        self.fc = Linear(rng, c, 4 * c)
        self.proj = Linear(
            rng, 4 * c, c, std=0.02 / math.sqrt(2 * config.n_layer)
        )

    def __call__(self, x: Tensor) -> Tensor:
        return self.proj(self.fc(x).gelu())

    def params(self):
        return self.fc.params() + self.proj.params()


class Block:
    """Pre-norm transformer block with residual connections."""

    def __init__(self, rng, config: GPTConfig):
        self.ln1 = LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(rng, config)
        self.ln2 = LayerNorm(config.n_embd)
        self.mlp = MLP(rng, config)

    def __call__(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

    def params(self):
        return (
            self.ln1.params()
            + self.attn.params()
            + self.ln2.params()
            + self.mlp.params()
        )


class GPT:
    def __init__(self, config: GPTConfig, seed: int = 0):
        self.config = config
        rng = np.random.default_rng(seed)
        self.token_embedding = Tensor(
            rng.normal(0.0, 0.02, size=(config.vocab_size, config.n_embd))
        )
        self.position_embedding = Tensor(
            rng.normal(0.0, 0.02, size=(config.block_size, config.n_embd))
        )
        self.blocks = [Block(rng, config) for _ in range(config.n_layer)]
        self.final_ln = LayerNorm(config.n_embd)
        self.head = Linear(rng, config.n_embd, config.vocab_size, bias=False)

    def params(self) -> list[Tensor]:
        params = [self.token_embedding, self.position_embedding]
        for block in self.blocks:
            params += block.params()
        params += self.final_ln.params()
        params += self.head.params()
        return params

    def num_params(self) -> int:
        return sum(p.data.size for p in self.params())

    def forward(self, idx: np.ndarray) -> Tensor:
        """idx: (B, T) int array -> logits Tensor (B, T, V)."""
        idx = np.asarray(idx)
        _, T = idx.shape
        if T > self.config.block_size:
            raise ValueError(
                f"sequence length {T} exceeds block_size {self.config.block_size}"
            )
        positions = embedding(self.position_embedding, np.arange(T))
        x = embedding(self.token_embedding, idx) + positions
        for block in self.blocks:
            x = block(x)
        return self.head(self.final_ln(x))

    def loss(self, idx: np.ndarray, targets: np.ndarray) -> Tensor:
        return cross_entropy(self.forward(idx), targets)

    # -- checkpointing ---------------------------------------------------
    def save(self, path: str, tokenizer: CharTokenizer):
        payload = {f"param_{i}": p.data for i, p in enumerate(self.params())}
        payload["meta"] = np.array(
            json.dumps(
                {"config": asdict(self.config), "chars": tokenizer.chars}
            )
        )
        np.savez(path, **payload)

    @classmethod
    def load(cls, path: str) -> tuple["GPT", CharTokenizer]:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            model = cls(GPTConfig(**meta["config"]))
            params = model.params()
            if len(params) != len(data.files) - 1:
                raise ValueError("checkpoint parameter count does not match model")
            for i, param in enumerate(params):
                saved = data[f"param_{i}"]
                if saved.shape != param.shape:
                    raise ValueError(
                        f"checkpoint shape mismatch for param_{i}: "
                        f"{saved.shape} vs {param.shape}"
                    )
                param.data = saved.copy()
                param.zero_grad()
        return model, CharTokenizer.from_chars(meta["chars"])
