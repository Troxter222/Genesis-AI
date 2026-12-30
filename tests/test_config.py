import tomllib
import unittest

from genesis.__main__ import ROOT, validate


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.config = tomllib.loads((ROOT / "configs/pilot.toml").read_text("utf-8"))

    def test_pilot(self):
        validate(self.config)

    def test_reject_pretrained(self):
        self.config["experiment"]["random_init"] = False
        with self.assertRaises(ValueError):
            validate(self.config)

    def test_reject_project_as_dataset(self):
        self.config["corpus"]["directory"] = "."
        with self.assertRaises(ValueError):
            validate(self.config)

    def test_reject_incompatible_heads(self):
        self.config["model"]["heads"] = 3
        with self.assertRaises(ValueError):
            validate(self.config)
