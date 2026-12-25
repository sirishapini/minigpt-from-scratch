"""Training loop and text generation."""

from __future__ import annotations

import numpy as np

from .model import GPT, GPTConfig
from .optim import Adam
from .tokenizer import CharTokenizer

BUILTIN_CORPUS = (
    "the cat sat on the mat. the dog sat on the rug. "
    "the cat saw the dog and the dog saw the cat. "
    "a small bird sang in the tree. the sun rose over the hill. "
    "we read a book and we wrote a song. "
    "the quick fox ran past the lazy dog. "
) * 12


def get_batch(data: np.ndarray, block_size: int, batch_size: int, rng):
    starts = rng.integers(0, len(data) - block_size - 1, size=batch_size)
    x = np.stack([data[s : s + block_size] for s in starts])
    y = np.stack([data[s + 1 : s + block_size + 1] for s in starts])
    return x, y


def train(
    text: str,
    steps: int = 300,
    batch_size: int = 16,
    lr: float = 3e-3,
    seed: int = 0,
    config_kwargs: dict | None = None,
    log_every: int = 50,
    verbose: bool = True,
) -> tuple[GPT, CharTokenizer, list[float]]:
    """Train on ``text``; return (model, tokenizer, per-step losses)."""
    tokenizer = CharTokenizer(text)
    data = np.array(tokenizer.encode(text), dtype=np.int64)
    config = GPTConfig(vocab_size=tokenizer.vocab_size, **(config_kwargs or {}))
    if len(data) <= config.block_size + 1:
        raise ValueError("corpus is too short for the configured block_size")
    model = GPT(config, seed=seed)
    optimizer = Adam(model.params(), lr=lr)
    rng = np.random.default_rng(seed + 1)

    losses: list[float] = []
    for step in range(steps):
        x, y = get_batch(data, config.block_size, batch_size, rng)
        loss = model.loss(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.data))
        if verbose and (step % log_every == 0 or step == steps - 1):
            print(f"step {step:4d}  loss {losses[-1]:.4f}")
    return model, tokenizer, losses


def generate(
    model: GPT,
    tokenizer: CharTokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int | None = 10,
    seed: int = 0,
) -> str:
    """Autoregressively sample text continuing ``prompt``."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    ids = tokenizer.encode_known(prompt)
    if not ids:
        ids = [0]
    rng = np.random.default_rng(seed)
    block_size = model.config.block_size

    for _ in range(max_new_tokens):
        context = np.array([ids[-block_size:]], dtype=np.int64)
        logits = model.forward(context).data[0, -1] / temperature
        if top_k is not None and 0 < top_k < len(logits):
            threshold = np.sort(logits)[-top_k]
            logits = np.where(logits < threshold, -np.inf, logits)
        shifted = logits - logits.max()
        probs = np.exp(shifted)
        probs /= probs.sum()
        ids.append(int(rng.choice(len(probs), p=probs)))
    return tokenizer.decode(ids)
