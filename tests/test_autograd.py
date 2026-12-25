import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minigpt.autograd import Tensor, cross_entropy, embedding  # noqa: E402


def numeric_grad(fn, x, eps=1e-6):
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        original = x[idx]
        x[idx] = original + eps
        plus = fn()
        x[idx] = original - eps
        minus = fn()
        x[idx] = original
        grad[idx] = (plus - minus) / (2 * eps)
        it.iternext()
    return grad


class TestAutograd(unittest.TestCase):
    def test_matmul_and_broadcast_add_gradients(self):
        rng = np.random.default_rng(0)
        a_data = rng.normal(size=(2, 3, 4))
        w_data = rng.normal(size=(4, 5))
        b_data = rng.normal(size=(5,))
        weights = rng.normal(size=(2, 3, 5))

        def value():
            a, w, b = Tensor(a_data), Tensor(w_data), Tensor(b_data)
            return float(((a @ w + b) * weights).sum().data)

        a, w, b = Tensor(a_data.copy()), Tensor(w_data.copy()), Tensor(b_data.copy())
        ((a @ w + b) * weights).sum().backward()
        np.testing.assert_allclose(a.grad, numeric_grad(value, a_data), atol=1e-5)
        np.testing.assert_allclose(w.grad, numeric_grad(value, w_data), atol=1e-5)
        np.testing.assert_allclose(b.grad, numeric_grad(value, b_data), atol=1e-5)

    def test_softmax_gelu_layernorm_gradients(self):
        rng = np.random.default_rng(1)
        x_data = rng.normal(size=(3, 6))
        gain_data = rng.normal(size=(6,))
        bias_data = rng.normal(size=(6,))
        weights = rng.normal(size=(3, 6))

        def value():
            x, gain, bias = Tensor(x_data), Tensor(gain_data), Tensor(bias_data)
            out = x.layernorm(gain, bias).gelu().softmax(axis=-1)
            return float((out * weights).sum().data)

        x, gain, bias = (
            Tensor(x_data.copy()),
            Tensor(gain_data.copy()),
            Tensor(bias_data.copy()),
        )
        (x.layernorm(gain, bias).gelu().softmax(axis=-1) * weights).sum().backward()
        np.testing.assert_allclose(x.grad, numeric_grad(value, x_data), atol=1e-5)
        np.testing.assert_allclose(
            gain.grad, numeric_grad(value, gain_data), atol=1e-5
        )
        np.testing.assert_allclose(
            bias.grad, numeric_grad(value, bias_data), atol=1e-5
        )

    def test_embedding_and_cross_entropy_gradients(self):
        rng = np.random.default_rng(2)
        emb_data = rng.normal(size=(7, 4))
        head_data = rng.normal(size=(4, 7))
        idx = np.array([[1, 3, 3], [0, 5, 2]])
        targets = np.array([[3, 3, 4], [5, 2, 6]])

        def value():
            emb, head = Tensor(emb_data), Tensor(head_data)
            return float(cross_entropy(embedding(emb, idx) @ head, targets).data)

        emb, head = Tensor(emb_data.copy()), Tensor(head_data.copy())
        cross_entropy(embedding(emb, idx) @ head, targets).backward()
        np.testing.assert_allclose(
            emb.grad, numeric_grad(value, emb_data), atol=1e-5
        )
        np.testing.assert_allclose(
            head.grad, numeric_grad(value, head_data), atol=1e-5
        )

    def test_transpose_reshape_gradient(self):
        rng = np.random.default_rng(3)
        x_data = rng.normal(size=(2, 3, 4))
        weights = rng.normal(size=(2, 4, 3))

        def value():
            return float((Tensor(x_data).transpose((0, 2, 1)) * weights).sum().data)

        x = Tensor(x_data.copy())
        (x.transpose((0, 2, 1)).reshape((2, 4, 3)) * weights).sum().backward()
        np.testing.assert_allclose(x.grad, numeric_grad(value, x_data), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
