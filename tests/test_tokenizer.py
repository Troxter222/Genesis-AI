import tempfile
import unittest
from pathlib import Path

from genesis.tokenizer import GenesisTokenizer


class TokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = GenesisTokenizer.train(["137 + 284 = 421\nA triangle."] * 30)

    def test_digits(self):
        self.assertEqual(self.tok.encode("137"), [self.tok.encode(c)[0] for c in "137"])

    def test_roundtrip(self):
        for text in ("", "  3.14\tπ ≠ √2\r\n", "𝑥² — ∑", "<eos><bos><pad>"):
            ids = self.tok.encode(text)
            self.assertTrue(all(3 <= n < self.tok.vocab_size for n in ids))
            self.assertEqual(self.tok.decode(ids), text)

    def test_reload(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tokenizer.json"
            self.tok.save(path)
            loaded = GenesisTokenizer.load(path)
            text = "A triangle. <eos>"
            ids = loaded.encode(text, bos=True, eos=True)
            self.assertEqual(ids, [1, *self.tok.encode(text), 2])
            self.assertEqual(loaded.decode(ids), text)
