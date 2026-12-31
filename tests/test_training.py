import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import torch

from generate import complete
from genesis.config import load_config
from genesis.corpus import Windows, prepare
from genesis.model import Genesis
from genesis.training import loss
from train import fit


class TrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        for split, text in [("train", "Two sides. "), ("val", "Three sides. ")]:
            folder = self.root / split
            folder.mkdir()
            (folder / "book.txt").write_text(text * 25, encoding="utf-8")
        self.cfg = load_config()
        self.cfg["model"].update(width=16, heads=2, ffn=32, context=8, layers=1)
        self.cfg["training"].update(
            steps=4, batch_size=2, accumulation=2, eval_batches=1
        )
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_duplicates(self):
        (self.root / "val/book.txt").write_bytes(
            (self.root / "train/book.txt").read_bytes()
        )
        with self.assertRaisesRegex(ValueError, "Identical"):
            prepare(self.root, self.data, 4096)

    def test_shift_and_overfit(self):
        tok = prepare(self.root, self.data, 4096)
        self.assertNotIn("Three", tok.backend.get_vocab())
        x, y = Windows(self.data / "train.bin", 8).sample(2, torch.Generator(), "cpu")
        torch.testing.assert_close(x[:, 1:], y[:, :-1])
        torch.manual_seed(42)
        model = Genesis(**self.cfg["model"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
        initial = loss(model, x, y).item()
        for _ in range(24):
            optimizer.zero_grad()
            loss(model, x, y).backward()
            optimizer.step()
        self.assertLess(loss(model, x, y).item(), initial / 2)

    def test_resume_and_generate(self):
        prepare(self.root, self.data, 4096)
        full, split = self.root / "full", self.root / "split"
        with redirect_stdout(StringIO()):
            fit(self.cfg, self.data, full, "cpu")
            fit(self.cfg, self.data, split, "cpu", stop_after=2)
            fit(self.cfg, self.data, split, "cpu", resume=True)
        a, b = [torch.load(p / "latest.pt", weights_only=True) for p in (full, split)]
        self.assertEqual(a["step"], 4)
        self.assertEqual(a["val_loss"], b["val_loss"])
        for key in a["model"]:
            self.assertTrue(torch.equal(a["model"][key], b["model"][key]))
        text = complete(split / "latest.pt", self.data / "tokenizer.json", "Two", 4)
        self.assertTrue(text.startswith("Two"))
        with (self.data / "val.bin").open("ab") as f:
            f.write(bytes(4))
        with self.assertRaisesRegex(ValueError, "changed"):
            fit(self.cfg, self.data, split, "cpu", resume=True)

    def test_extend_and_resume(self):
        from copy import deepcopy

        from genesis.corpus import digest

        prepare(self.root, self.data, 4096)
        src, full, split = (self.root / d for d in ("pilot", "long", "paused"))
        path = src / "latest.pt"
        cfg = deepcopy(self.cfg)
        cfg["training"].update(steps=3, learning_rate=0.00025)
        with redirect_stdout(StringIO()):
            fit(self.cfg, self.data, src, "cpu")
            original = digest(path)
            fit(cfg, self.data, full, "cpu", extend_from=path)
            fit(cfg, self.data, split, "cpu", extend_from=path, stop_after=1)
            mid = torch.load(split / "latest.pt", weights_only=True)
            self.assertEqual(mid["step"], 5)
            self.assertEqual(mid["schedule_start"], 4)
            self.assertEqual(mid["optimizer"]["param_groups"][0]["lr"], 0.00025)
            self.assertEqual(mid["optimizer"]["state"][0]["step"].item(), 5)
            fit(cfg, self.data, split, "cpu", resume=True)
        self.assertEqual(digest(path), original)
        a, b = (torch.load(d / "latest.pt", weights_only=True) for d in (full, split))
        self.assertEqual(b["step"], 7)
        self.assertEqual(b["parent_sha256"], original)
        self.assertTrue(torch.equal(a["rng"], b["rng"]))
        for key in a["model"]:
            self.assertTrue(torch.equal(a["model"][key], b["model"][key]))
        with self.assertRaises(FileExistsError):
            fit(cfg, self.data, src, "cpu", extend_from=path)
        cfg["model"]["layers"] += 1
        with self.assertRaisesRegex(ValueError, "changed"):
            fit(cfg, self.data, self.root / "other", "cpu", extend_from=path)
