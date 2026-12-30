import unittest

import torch

from genesis.config import load_config
from genesis.embedding import TokenEmbedding
from genesis.model import Genesis


class ModelTests(unittest.TestCase):
    def test_shared_projection(self):
        emb = TokenEmbedding(20, 8)
        hidden = emb(torch.tensor([[1, 3]]))
        self.assertEqual(hidden.shape, (1, 2, 8))
        emb.project(hidden).sum().backward()
        self.assertTrue(emb.weight.grad[19].abs().sum() > 0)

    def test_pilot_size(self):
        model = Genesis(**load_config()["model"])
        self.assertEqual(sum(p.numel() for p in model.parameters()), 9_885_440)

    def test_causality(self):
        model = Genesis(vocab_size=32, width=32, heads=4, layers=2, context=5, ffn=64)
        logits = model(torch.tensor([[1, 2, 3, 4], [1, 2, 3, 9]]))
        torch.testing.assert_close(logits[0, :3], logits[1, :3])
        self.assertFalse(torch.equal(logits[0, 3], logits[1, 3]))
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 6, dtype=torch.long))
