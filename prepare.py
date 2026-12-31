"""Prepare the approved corpus. No model training takes place here."""

import argparse
from pathlib import Path

from genesis.config import ROOT, load_config
from genesis.corpus import prepare
from tools.corpus.verify import verify_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "tokenized/pilot")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pilot.toml")
    args = parser.parse_args()
    try:
        cfg = load_config(args.config)
        corpus = cfg["corpus"]
        root = ROOT / corpus["directory"]
        if "snapshot" in corpus:
            verify_snapshot(root, ROOT / corpus["snapshot"], ROOT / corpus["sources"])
        else:
            verify_snapshot(root)
        tok = prepare(root, args.output, cfg["model"]["vocab_size"])
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Saved {tok.vocab_size} tokens and both splits to {args.output}")


if __name__ == "__main__":
    main()
