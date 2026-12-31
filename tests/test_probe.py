import unittest

import torch

from tools.probe import arithmetic, repeat_rate


class IntegerTokens:
    def encode(self, text, bos=False):
        if bos:
            a, op, b, _ = text.split()
            return [int(a), int(b), int(op == "+")]
        return [int(text.strip().rstrip(".")), 31]


class Calculator:
    def __init__(self, ignore_sign=False):
        self.ignore_sign = ignore_sign

    def __call__(self, ids):
        a, b, op = ids[:, :3].unbind(dim=1)
        expected = a + b if self.ignore_sign else torch.where(op.bool(), a + b, a - b)
        logits = torch.zeros(*ids.shape, 32)
        logits[torch.arange(len(a)), 2, expected] = 10
        return logits


class ProbeTests(unittest.TestCase):
    def test_sign_matters(self):
        tokens = IntegerTokens()
        self.assertEqual(arithmetic(Calculator(), tokens)["both_correct"], 50)
        only_add = arithmetic(Calculator(ignore_sign=True), tokens)
        self.assertEqual(only_add["plus_correct"], 50)
        self.assertEqual(only_add["minus_correct"], 0)
        self.assertEqual(only_add["both_correct"], 0)

    def test_repeated_windows(self):
        self.assertEqual(repeat_rate([]), 0)
        self.assertEqual(repeat_rate([1, 2, 3, 4]), 0)
        self.assertEqual(repeat_rate([1, 1, 1, 1, 1]), 0.5)
