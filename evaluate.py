"""Score every next-token target in each validation book once."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from genesis.config import ROOT
from genesis.corpus import digest
from genesis.model import Genesis
from genesis.tokenizer import GenesisTokenizer


@torch.inference_mode()
def score_book(model, ids, device, batch_size=4):
    # Reset context every block. Carry the last target into the next input.
    length = model.context
    blocks = []
    for start in range(0, len(ids) - 1, batch_size * length):
        seq = ids[start : start + batch_size * length + 1].to(device, torch.long)
        padding = -(seq.numel() - 1) % length
        x = F.pad(seq[:-1], (0, padding)).view(-1, length)
        y = F.pad(seq[1:], (0, padding), value=-100)
        blocks.append(F.cross_entropy(model(x).flatten(0, 1), y, reduction="sum"))
    return torch.stack(blocks).double().sum().item(), len(ids) - 1


def evaluate(checkpoint, data, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for name in ("val.bin", "tokenizer.json"):
        if digest(data / name) != state["files"][name]:
            raise ValueError(f"{name} differs from the checkpoint")
    model = Genesis(**state["config"]["model"])
    model.load_state_dict(state["model"])
    model.to(device).eval()
    binary = data / "val.bin"
    ids = torch.from_file(
        str(binary), size=binary.stat().st_size // 4, dtype=torch.int32
    )
    tok = GenesisTokenizer.load(data / "tokenizer.json")
    paths = sorted(
        (ROOT / state["config"]["corpus"]["directory"] / "val").glob("*.txt")
    )
    ends = (ids == tok.eos_id).nonzero().flatten().tolist()
    if not ends or len(ends) != len(paths) or ends[-1] != len(ids) - 1:
        raise ValueError("Unexpected validation book boundaries")
    books = {}
    start = 0
    for path, end in zip(paths, ends, strict=True):
        book = ids[start : end + 1]
        if (
            book[0] != tok.bos_id
            or tok.decode(book.tolist()) != path.read_bytes().decode()
        ):
            raise ValueError(f"Incorrect book mapping for {path}")
        nll, count = score_book(model, book, device)
        books[path.stem] = {"tokens": count, "loss": nll / count}
        start = end + 1
    total = sum(b["tokens"] for b in books.values())
    loss = sum(b["loss"] * b["tokens"] for b in books.values()) / total
    return {
        "checkpoint_sha256": digest(checkpoint),
        "step": state["step"],
        "val_sha256": state["files"]["val.bin"],
        "tokens": total,
        "loss": loss,
        "perplexity": math.exp(loss),
        "books": books,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "tokenized/pilot")
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    print(json.dumps(evaluate(args.checkpoint, args.data, args.device), indent=2))
