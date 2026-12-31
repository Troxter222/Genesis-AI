"""Train Genesis from prepared token streams or run a disposable smoke test."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from genesis.config import ROOT, load_config
from genesis.corpus import Windows, digest, prepare
from genesis.tokenizer import GenesisTokenizer
from genesis.training import train


def fit(config, data, run, device, resume=False, stop_after=None, extend_from=None):
    tokenizer = GenesisTokenizer.load(data / "tokenizer.json")
    if tokenizer.vocab_size > config["model"]["vocab_size"]:
        raise ValueError("Tokenizer exceeds the configured vocabulary size.")
    config = {
        **config,
        "model": {**config["model"], "vocab_size": tokenizer.vocab_size},
    }
    context = config["model"]["context"]
    train_set = Windows(data / "train.bin", context)
    val = Windows(data / "val.bin", context)
    files = {
        name: digest(data / name) for name in ("tokenizer.json", "train.bin", "val.bin")
    }
    train(config, train_set, val, run, files, device, resume, stop_after, extend_from)


def smoke_test(config, device):
    # Repeated artificial labels exercise the full vocabulary on a tiny fixture.
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for split, offset in [("train", 0), ("val", 5)]:
            folder = root / split
            folder.mkdir()
            with (folder / "toy.txt").open("w", encoding="utf-8") as f:
                for i in range(5000):
                    label = "".join(chr(97 + (i // k) % 26) for k in (676, 26, 1))
                    f.write(
                        f"Point {label} lies at {i + offset}. Point {label} is marked.\n"
                    )
        prepare(root, root / "tokens", config["model"]["vocab_size"])
        config["training"].update(steps=2, eval_batches=1)
        print("Synthetic smoke test. All temporary files will be discarded.")
        fit(config, root / "tokens", root / "run", device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "tokenized/pilot")
    parser.add_argument("--run", type=Path, default=ROOT / "runs/pilot")
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pilot.toml")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument(
        "--extend-from",
        type=Path,
        help="Continue an existing model with a fresh schedule in a new run directory.",
    )
    parser.add_argument(
        "--stop-after", type=int, help="Save and stop after N additional updates."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Test two updates on temporary synthetic data.",
    )
    args = parser.parse_args()
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("--stop-after must be positive")
    if args.smoke and (args.resume or args.stop_after or args.extend_from):
        parser.error("--smoke cannot resume or change its step count")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment.")
    config = load_config(args.config)
    try:
        if args.smoke:
            smoke_test(config, args.device)
        else:
            if not (args.data / "tokenizer.json").is_file():
                parser.error(
                    "Missing prepared data. Run prepare.py first or use --smoke."
                )
            fit(
                config,
                args.data,
                args.run,
                args.device,
                args.resume,
                args.stop_after,
                args.extend_from,
            )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
