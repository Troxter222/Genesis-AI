"""Build token streams once and sample next-token windows from disk."""

import hashlib
from array import array
from pathlib import Path

import torch

from .tokenizer import GenesisTokenizer


def sources(root, split):
    directory = root / split
    if root.is_symlink() or directory.is_symlink():
        raise ValueError("Corpus directories cannot be symbolic links.")
    files = sorted(directory.glob("*.txt"))
    if not files:
        raise ValueError(f"Expected reviewed UTF-8 .txt files in {directory}")
    if any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError("Expected regular text files, without symbolic links.")
    return files


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lines(files):
    for path in files:
        with path.open(encoding="utf-8", newline="") as stream:
            yield from stream


def write_tokens(path, files, tokenizer):
    with path.open("xb") as out:
        for source in files:
            array("i", [tokenizer.bos_id]).tofile(out)
            for line in lines([source]):
                array("i", tokenizer.encode(line)).tofile(out)
            array("i", [tokenizer.eos_id]).tofile(out)


def prepare(root, output, vocab_size):
    train, val = sources(root, "train"), sources(root, "val")
    if set(map(digest, train)) & set(map(digest, val)):
        raise ValueError("Identical document in train and val.")
    if any(not any(line.strip() for line in lines([p])) for p in train + val):
        raise ValueError("Remove empty documents before training.")
    tokenizer = GenesisTokenizer.train(lines(train), vocab_size)
    output.mkdir(parents=True, exist_ok=False)
    tokenizer.save(output / "tokenizer.json")
    write_tokens(output / "train.bin", train, tokenizer)
    write_tokens(output / "val.bin", val, tokenizer)
    return tokenizer


class Windows:
    def __init__(self, path: Path, context):
        size, remainder = divmod(path.stat().st_size, 4)
        if remainder or size <= context:
            raise ValueError(f"{path} needs at least {context + 1} int32 tokens.")
        self.ids = torch.from_file(str(path), size=size, dtype=torch.int32)
        self.offsets = torch.arange(context + 1)

    def sample(self, count, generator, device):
        limit = self.ids.numel() - len(self.offsets) + 1
        start = torch.randint(limit, (count, 1), generator=generator)
        tokens = self.ids[start + self.offsets].to(device=device, dtype=torch.long)
        return tokens[:, :-1], tokens[:, 1:]
