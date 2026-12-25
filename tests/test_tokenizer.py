import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minigpt.tokenizer import CharTokenizer  # noqa: E402


class TestCharTokenizer(unittest.TestCase):
    def test_round_trip(self):
        tokenizer = CharTokenizer("hello world")
        text = "hello world"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        self.assertEqual(tokenizer.vocab_size, len(set(text)))

    def test_unknown_character_raises(self):
        tokenizer = CharTokenizer("abc")
        with self.assertRaises(ValueError):
            tokenizer.encode("abcd")

    def test_encode_known_drops_unknown(self):
        tokenizer = CharTokenizer("abc")
        self.assertEqual(
            tokenizer.decode(tokenizer.encode_known("aXbYc")), "abc"
        )

    def test_empty_text_raises(self):
        with self.assertRaises(ValueError):
            CharTokenizer("")


if __name__ == "__main__":
    unittest.main()
