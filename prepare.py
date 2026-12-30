"""Prepare the approved corpus. No model training takes place here."""

import argparse
from pathlib import Path

from genesis.config import ROOT, load_config
from genesis.corpus import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "tokenized/pilot")
    args = parser.parse_args()
    cfg = load_config()
    try:
        tok = prepare(
            ROOT / cfg["corpus"]["directory"], args.output, cfg["model"]["vocab_size"]
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Saved {tok.vocab_size} tokens and both splits to {args.output}")


if __name__ == "__main__":
    main()
