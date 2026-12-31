import tempfile
import unittest
from collections import Counter
from pathlib import Path

from tools.corpus.build import remove_overlap
from tools.corpus.clean import extract, reason


class CorpusPolicyTests(unittest.TestCase):
    def test_exclusions(self):
        for phrase in (
            "neural networks",
            "machine‑learning",
            "deep learning",
            "perceptron",
            "least squares",
            "sums of cubes",
            "backpropagation",
            "gradient descent",
            "the fit of a model by adjusting its weights",
            "artificial intelligence",
            "method of successive approximations",
            "the sum 1³ + 2³ + 3³",
            "the sum of the third powers",
            "Project Gutenberg",
            "neuron",
        ):
            with self.subTest(phrase=phrase):
                self.assertIsNotNone(reason(phrase))

    def test_math(self):
        line = r"The derivative of $x^2$ with respect to $x$ is $2x$."
        self.assertIsNone(reason(line))
        self.assertEqual(extract(line, True), line)
        self.assertFalse(extract(line[:-2] + ".", True))

    def test_same_exercise_different_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            for name in ("train", "val"):
                (base / name).mkdir()
            question = "What time between 8 and 9 will the hands of the watch coincide?"
            (base / "train/a.txt").write_text(question)
            (base / "val/b.txt").write_text(
                question.replace("8", "4") + "\n\nOther text."
            )
            counts = Counter()
            remove_overlap(base, counts)
            self.assertEqual(counts["shared_window"], 1)
            self.assertEqual((base / "val/b.txt").read_text(), "Other text.\n")

    def test_snapshot_rejects_unreviewed_changes(self):
        import json

        from tools.corpus.build import SOURCES, sha
        from tools.corpus.verify import verify_snapshot

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            text = root / "train" / "source.txt"
            text.parent.mkdir()
            text.write_text("Original")
            lock = root / "test.json"
            lock.write_text(
                json.dumps(
                    {
                        "source_lock": sha(SOURCES.read_bytes()),
                        "files": [
                            {
                                "file": "train/source.txt",
                                "sha256": sha(text.read_bytes()),
                            }
                        ],
                    }
                )
            )
            verify_snapshot(root, lock)
            text.write_text("Changed")
            with self.assertRaisesRegex(ValueError, "Changed"):
                verify_snapshot(root, lock)
            (root / "train/extra.txt").write_text("Extra")
            with self.assertRaisesRegex(ValueError, "Corpus files"):
                verify_snapshot(root, lock)
