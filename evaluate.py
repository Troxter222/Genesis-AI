"""Score every next-token target in each validation book once.

Losses are in nats per token. Bits per byte divide the same total by the UTF-8
size of the text, so models with different tokenizers can be compared.
"""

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
        books[path.stem] = record(nll, count, path.stat().st_size)
        start = end + 1
    return {
        "checkpoint_sha256": digest(checkpoint),
        "step": state["step"],
        "val_sha256": state["files"]["val.bin"],
        **summary(books),
        "books": books,
    }


def record(nll, count, size):
    return {"tokens": count, "bytes": size, "loss": nll / count, "bits_per_byte": nll / math.log(2) / size}


def summary(books):
    tokens = sum(b["tokens"] for b in books.values())
    size = sum(b["bytes"] for b in books.values())
    nll = sum(b["loss"] * b["tokens"] for b in books.values())
    return {
        "tokens": tokens,
        "bytes": size,
        "loss": nll / tokens,
        "perplexity": math.exp(nll / tokens),
        "bits_per_byte": nll / math.log(2) / size,
    }


def evaluate_texts(checkpoint, tokenizer, folder, device):
    """Score any folder of .txt books with the checkpoint's own tokenizer."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if digest(tokenizer) != state["files"]["tokenizer.json"]:
        raise ValueError("tokenizer.json differs from the checkpoint")
    model = Genesis(**state["config"]["model"])
    model.load_state_dict(state["model"])
    model.to(device).eval()
    tok = GenesisTokenizer.load(tokenizer)
    books = {}
    for path in sorted(folder.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        ids = torch.tensor(tok.encode(text, bos=True, eos=True), dtype=torch.int32)
        if tok.decode(ids.tolist()) != text:
            raise ValueError(f"Tokenizer does not round-trip {path}")
        nll, count = score_book(model, ids, device)
        books[path.stem] = record(nll, count, path.stat().st_size)
    return {
        "checkpoint_sha256": digest(checkpoint),
        "step": state["step"],
        "texts": str(folder.relative_to(ROOT) if folder.is_relative_to(ROOT) else folder),
        **summary(books),
        "books": books,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "tokenized/pilot")
    parser.add_argument(
        "--texts",
        type=Path,
        help="Score this folder of books instead, e.g. dataset/approved/val.",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    if args.texts:
        result = evaluate_texts(
            args.checkpoint, args.data / "tokenizer.json", args.texts.resolve(), args.device
        )
    else:
        result = evaluate(args.checkpoint, args.data, args.device)
    print(json.dumps(result, indent=2))
