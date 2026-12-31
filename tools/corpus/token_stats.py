"""Check exact stream reconstruction and count model tokens per book."""

import json
from collections import Counter
from pathlib import Path

from genesis.tokenizer import GenesisTokenizer

ROOT = Path(__file__).resolve().parents[2]


def main():
    from array import array

    data = ROOT / "tokenized/pilot"
    corpus = ROOT / "dataset/approved"
    tok = GenesisTokenizer.load(data / "tokenizer.json")
    report = {}
    for split in ("train", "val"):
        counts = Counter()
        with (data / f"{split}.bin").open("rb") as stream:
            for path in sorted((corpus / split).glob("*.txt")):
                size = 0
                with path.open(encoding="utf-8") as book:
                    for line in book:
                        ids = tok.encode(line)
                        if tok.decode(ids) != line or any(
                            i < 3 or i >= tok.vocab_size for i in ids
                        ):
                            raise ValueError(f"Round trip failed in {path}")
                        size += len(ids)
                stored = array("i")
                stored.fromfile(stream, size + 2)
                if (
                    stored[0] != tok.bos_id
                    or stored[-1] != tok.eos_id
                    or tok.decode(stored) != path.read_text()
                ):
                    raise ValueError(f"Unexpected token stream for {path}")
                counts[path.stem.split("-")[0]] += len(stored)
            if stream.read(1):
                raise ValueError(f"Extra tokens in {split}")
        report[split] = {**counts, "total": sum(counts.values())}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
