import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minigpt.train import BUILTIN_CORPUS, generate, train  # noqa: E402


class TestTraining(unittest.TestCase):
    def test_loss_decreases_on_tiny_corpus(self):
        _, _, losses = train(
            BUILTIN_CORPUS, steps=60, seed=0, verbose=False
        )
        first = sum(losses[:5]) / 5
        last = sum(losses[-5:]) / 5
        self.assertLess(last, first)
        self.assertLess(last, 2.0)

    def test_generate_extends_prompt(self):
        model, tokenizer, _ = train(
            BUILTIN_CORPUS, steps=5, seed=0, verbose=False
        )
        text = generate(
            model, tokenizer, "the cat", max_new_tokens=20,
            temperature=0.8, top_k=5, seed=1,
        )
        self.assertTrue(text.startswith("the cat"))
        self.assertEqual(len(text), len("the cat") + 20)

    def test_generate_rejects_nonpositive_temperature(self):
        model, tokenizer, _ = train(
            BUILTIN_CORPUS, steps=1, seed=0, verbose=False
        )
        with self.assertRaises(ValueError):
            generate(model, tokenizer, "the", temperature=0.0)


if __name__ == "__main__":
    unittest.main()
