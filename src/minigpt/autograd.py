"""A tiny reverse-mode autograd engine over NumPy arrays.

This is deliberately small: just enough operations to build and train a
GPT-style transformer (matmul, broadcasting add/mul, transpose, reshape,
softmax, layer norm, embedding lookup and cross-entropy), with real
backpropagation through every one of them.
"""

from __future__ import annotations

import numpy as np


def _unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum ``grad`` down to ``shape``, undoing NumPy broadcasting."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, dim in enumerate(shape):
        if dim == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)


class Tensor:
    """An ndarray plus its gradient and a backward closure."""

    __slots__ = ("data", "grad", "_backward", "_prev", "_op")

    def __init__(self, data, _children=(), _op=""):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    # -- basics ---------------------------------------------------------
    @property
    def shape(self):
        return self.data.shape

    def zero_grad(self):
        self.grad = np.zeros_like(self.data)

    def backward(self):
        """Backpropagate from this (scalar) tensor through the graph."""
        topo: list[Tensor] = []
        seen: set[int] = set()

        def build(node: Tensor):
            if id(node) not in seen:
                seen.add(id(node))
                for child in node._prev:
                    build(child)
                topo.append(node)

        build(self)
        self.grad = np.ones_like(self.data)
        for node in reversed(topo):
            node._backward()

    def __repr__(self):  # pragma: no cover - debugging aid
        return f"Tensor(shape={self.shape}, data={self.data!r})"

    # -- elementwise ----------------------------------------------------
    def __add__(self, other):
        if isinstance(other, Tensor):
            out = Tensor(self.data + other.data, (self, other), "+")

            def _backward():
                self.grad += _unbroadcast(out.grad, self.shape)
                other.grad += _unbroadcast(out.grad, other.shape)

            out._backward = _backward
            return out
        other_arr = np.asarray(other, dtype=np.float64)
        out = Tensor(self.data + other_arr, (self,), "+const")

        def _backward():
            self.grad += _unbroadcast(out.grad, self.shape)

        out._backward = _backward
        return out

    __radd__ = __add__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        if isinstance(other, Tensor):
            return self + (-other)
        return self + (-np.asarray(other, dtype=np.float64))

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if isinstance(other, Tensor):
            out = Tensor(self.data * other.data, (self, other), "*")

            def _backward():
                self.grad += _unbroadcast(out.grad * other.data, self.shape)
                other.grad += _unbroadcast(out.grad * self.data, other.shape)

            out._backward = _backward
            return out
        other_arr = np.asarray(other, dtype=np.float64)
        out = Tensor(self.data * other_arr, (self,), "*const")

        def _backward():
            self.grad += _unbroadcast(out.grad * other_arr, self.shape)

        out._backward = _backward
        return out

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, Tensor):
            raise NotImplementedError("Tensor / Tensor is not needed here")
        return self * (1.0 / float(other))

    def tanh(self):
        t = np.tanh(self.data)
        out = Tensor(t, (self,), "tanh")

        def _backward():
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def gelu(self):
        """GELU (tanh approximation) with its analytic derivative."""
        x = self.data
        c = np.sqrt(2.0 / np.pi)
        u = c * (x + 0.044715 * x**3)
        t = np.tanh(u)
        out = Tensor(0.5 * x * (1.0 + t), (self,), "gelu")

        def _backward():
            du_dx = c * (1.0 + 3.0 * 0.044715 * x * x)
            dy_dx = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du_dx
            self.grad += dy_dx * out.grad

        out._backward = _backward
        return out

    # -- linear algebra / shape -----------------------------------------
    def __matmul__(self, other: "Tensor"):
        out = Tensor(np.matmul(self.data, other.data), (self, other), "@")

        def _backward():
            self.grad += _unbroadcast(
                np.matmul(out.grad, np.swapaxes(other.data, -1, -2)),
                self.shape,
            )
            other.grad += _unbroadcast(
                np.matmul(np.swapaxes(self.data, -1, -2), out.grad),
                other.shape,
            )

        out._backward = _backward
        return out

    def transpose(self, axes):
        out = Tensor(np.transpose(self.data, axes), (self,), "transpose")
        inverse = np.argsort(axes)

        def _backward():
            self.grad += np.transpose(out.grad, inverse)

        out._backward = _backward
        return out

    def reshape(self, shape):
        out = Tensor(self.data.reshape(shape), (self,), "reshape")

        def _backward():
            self.grad += out.grad.reshape(self.shape)

        out._backward = _backward
        return out

    def sum(self):
        out = Tensor(np.array(self.data.sum()), (self,), "sum")

        def _backward():
            self.grad += np.ones_like(self.data) * out.grad

        out._backward = _backward
        return out

    # -- normalisation ---------------------------------------------------
    def softmax(self, axis: int = -1):
        shifted = self.data - self.data.max(axis=axis, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=axis, keepdims=True)
        out = Tensor(probs, (self,), "softmax")

        def _backward():
            dot = np.sum(out.grad * probs, axis=axis, keepdims=True)
            self.grad += probs * (out.grad - dot)

        out._backward = _backward
        return out

    def layernorm(self, weight: "Tensor", bias: "Tensor", eps: float = 1e-5):
        """Layer norm over the last axis with learnable gain/bias."""
        x = self.data
        mean = x.mean(axis=-1, keepdims=True)
        centered = x - mean
        var = np.mean(centered * centered, axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + eps)
        x_hat = centered * inv_std
        out = Tensor(
            x_hat * weight.data + bias.data, (self, weight, bias), "layernorm"
        )

        def _backward():
            d = x.shape[-1]
            weight.grad += _unbroadcast(out.grad * x_hat, weight.shape)
            bias.grad += _unbroadcast(out.grad, bias.shape)
            dx_hat = out.grad * weight.data
            # Standard layernorm gradient (per row over the last axis).
            dx = (inv_std / d) * (
                d * dx_hat
                - dx_hat.sum(axis=-1, keepdims=True)
                - x_hat * np.sum(dx_hat * x_hat, axis=-1, keepdims=True)
            )
            self.grad += dx

        out._backward = _backward
        return out


def embedding(weight: Tensor, indices: np.ndarray) -> Tensor:
    """Gather rows of ``weight`` (vocab, dim) at integer ``indices``."""
    indices = np.asarray(indices)
    out = Tensor(weight.data[indices], (weight,), "embedding")

    def _backward():
        np.add.at(weight.grad, indices, out.grad)

    out._backward = _backward
    return out


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Mean cross-entropy of ``logits`` (..., vocab) against int targets."""
    targets = np.asarray(targets)
    flat = logits.data.reshape(-1, logits.shape[-1])
    flat_targets = targets.reshape(-1)
    shifted = flat - flat.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=-1, keepdims=True)
    n = flat.shape[0]
    picked = probs[np.arange(n), flat_targets]
    loss = -np.log(np.maximum(picked, 1e-12)).mean()
    out = Tensor(np.array(loss), (logits,), "cross_entropy")

    def _backward():
        grad = probs.copy()
        grad[np.arange(n), flat_targets] -= 1.0
        grad /= n
        logits.grad += grad.reshape(logits.shape) * out.grad

    out._backward = _backward
    return out
