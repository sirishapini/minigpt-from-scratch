"""Character-level tokenizer: one token per distinct character."""

from __future__ import annotations


class CharTokenizer:
    def __init__(self, text: str):
        if not text:
            raise ValueError("cannot build a tokenizer from empty text")
        self.chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    @classmethod
    def from_chars(cls, chars: list[str]) -> "CharTokenizer":
        obj = cls.__new__(cls)
        obj.chars = list(chars)
        obj.stoi = {ch: i for i, ch in enumerate(obj.chars)}
        obj.itos = {i: ch for ch, i in obj.stoi.items()}
        return obj

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        unknown = sorted(set(text) - set(self.stoi))
        if unknown:
            raise ValueError(f"characters not in vocabulary: {unknown!r}")
        return [self.stoi[ch] for ch in text]

    def encode_known(self, text: str) -> list[int]:
        """Encode, silently dropping characters outside the vocabulary."""
        return [self.stoi[ch] for ch in text if ch in self.stoi]

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)
