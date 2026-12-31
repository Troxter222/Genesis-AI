import math
import unittest

import torch

from evaluate import score_book
from genesis.decoding import Sampling, continuation


class Uniform:
    context = 4

    def __init__(self):
        self.inputs = []

    def __call__(self, ids):
        self.inputs.append(ids.clone())
        return torch.zeros(*ids.shape, 8)


class DecodingTests(unittest.TestCase):
    def test_exact_book_coverage(self):
        model = Uniform()
        ids = torch.tensor([1, 3, 4, 5, 6, 7, 4, 3, 4, 2])
        nll, count = score_book(model, ids, "cpu", 2)
        self.assertEqual(count, 9)
        self.assertAlmostEqual(nll, 9 * math.log(8), places=5)
        self.assertEqual(model.inputs[0].tolist(), [[1, 3, 4, 5], [6, 7, 4, 3]])
        self.assertEqual(model.inputs[1].tolist(), [[4, 0, 0, 0]])

    def test_greedy_skips_control_tokens(self):
        logits = torch.tensor([100.0, 100.0, -2.0, -1.0, -1.1])
        self.assertEqual(Sampling().choose(logits, [], None), 3)
        self.assertEqual(Sampling(repetition_penalty=1.2).choose(logits, [3], None), 4)
        self.assertEqual(
            Sampling(repetition_penalty=1.2).choose(logits + 3, [3], None), 4
        )

    def test_sampling_limits_and_seed(self):
        logits = torch.tensor([100.0, 100.0, 1.0, 2.0, 3.0])

        def draw(sampler):
            rng = torch.Generator().manual_seed(sampler.seed)
            return [sampler.choose(logits, [], rng) for _ in range(40)]

        self.assertEqual(draw(Sampling(1, 1)), [4] * 40)
        self.assertEqual(draw(Sampling(1, top_p=0.2)), [4] * 40)
        sampler = Sampling(1, 2, seed=3)
        self.assertEqual(set(draw(sampler)), {3, 4})
        self.assertEqual(draw(sampler), draw(sampler))

    def test_eos_and_cropping(self):
        class Fake:
            eos_id = 2

            def encode(self, text, bos):
                return [1, 3, 3, 4, 5, 6]

        model = Uniform()
        self.assertEqual(continuation(model, Fake(), "", 10, Sampling()), [])
        self.assertEqual(model.inputs[0].tolist(), [[3, 4, 5, 6]])

    def test_invalid_settings(self):
        for args in [(-1,), (0.8, -2), (1, 0, 0), (1, 0, 1.2), (1, 0, 1, 0.5)]:
            with self.assertRaises(ValueError):
                Sampling(*args)
