"""minigpt-from-scratch: a tiny GPT transformer in pure Python/NumPy."""

from .autograd import Tensor, cross_entropy, embedding
from .model import GPT, GPTConfig
from .optim import Adam
from .tokenizer import CharTokenizer
from .train import BUILTIN_CORPUS, generate, train

__all__ = [
    "Adam",
    "BUILTIN_CORPUS",
    "CharTokenizer",
    "GPT",
    "GPTConfig",
    "Tensor",
    "cross_entropy",
    "embedding",
    "generate",
    "train",
]

__version__ = "0.1.0"
