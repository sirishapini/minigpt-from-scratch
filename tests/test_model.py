import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minigpt.model import GPT, GPTConfig  # noqa: E402
from minigpt.tokenizer import CharTokenizer  # noqa: E402


def small_model(vocab_size=11, seed=0):
    config = GPTConfig(
        vocab_size=vocab_size, block_size=8, n_layer=2, n_head=2, n_embd=16
    )
    return GPT(config, seed=seed)


class TestModel(unittest.TestCase):
    def test_forward_shape(self):
        model = small_model()
        logits = model.forward(np.zeros((2, 5), dtype=np.int64))
        self.assertEqual(logits.shape, (2, 5, 11))

    def test_sequence_longer_than_block_size_raises(self):
        model = small_model()
        with self.assertRaises(ValueError):
            model.forward(np.zeros((1, 9), dtype=np.int64))

    def test_attention_is_causal(self):
        model = small_model(seed=3)
        idx = np.array([[1, 2, 3, 4, 5]])
        changed_future = np.array([[1, 2, 3, 4, 9]])
        logits = model.forward(idx).data
        logits_changed = model.forward(changed_future).data
        # Changing the last token must not affect earlier positions.
        np.testing.assert_allclose(logits[:, :-1], logits_changed[:, :-1], atol=1e-10)
        self.assertFalse(np.allclose(logits[:, -1], logits_changed[:, -1]))

    def test_every_parameter_receives_gradient(self):
        model = small_model(seed=4)
        idx = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
        targets = np.array([[2, 3, 4, 5], [6, 7, 8, 9]])
        for param in model.params():
            param.zero_grad()
        model.loss(idx, targets).backward()
        for param in model.params():
            self.assertTrue(np.all(np.isfinite(param.grad)))
            self.assertGreater(np.abs(param.grad).sum(), 0.0)

    def test_checkpoint_round_trip(self):
        tokenizer = CharTokenizer("abcdefghijk")
        model = small_model(vocab_size=tokenizer.vocab_size, seed=5)
        idx = np.array([[1, 2, 3]])
        before = model.forward(idx).data
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "checkpoint.npz")
            model.save(path, tokenizer)
            loaded, loaded_tokenizer = GPT.load(path)
        self.assertEqual(loaded_tokenizer.chars, tokenizer.chars)
        np.testing.assert_allclose(loaded.forward(idx).data, before)


if __name__ == "__main__":
    unittest.main()
