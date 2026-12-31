"""Check the selected texts, partition, fingerprints and leakage rules."""

import argparse
import json
from pathlib import Path

from .build import ROOT, SOURCES, sha, windows, words
from .clean import reason


def verify_snapshot(base, lock=None, sources=SOURCES):
    """Check the precise files used by prepare.py before fitting the tokenizer."""
    if lock is None:
        lock = SOURCES.with_name("approved.json")
    expected = json.loads(lock.read_text())
    if expected["source_lock"] != sha(sources.read_bytes()):
        raise ValueError("The approved source list changed.")
    files = {p.relative_to(base).as_posix() for p in base.glob("*/*.txt")}
    if files != {f["file"] for f in expected["files"]}:
        raise ValueError(
            "Corpus files differ from the reviewed snapshot. See docs/corpus.md."
        )
    for record in expected["files"]:
        path = base / record["file"]
        if (
            path.is_symlink()
            or path.parent.is_symlink()
            or sha(path.read_bytes()) != record["sha256"]
        ):
            raise ValueError(f"Changed or redirected book: {path}")


def audit(base, sources=SOURCES, lock=None, profile="v0.1"):
    lock = lock or SOURCES.with_name("approved.json")
    verify_snapshot(base, lock, sources)
    books = json.loads(sources.read_text())
    expected = {f"{b['split']}/{b['domain']}-{b['id']}.txt" for b in books}
    files = {p.relative_to(base).as_posix() for p in base.glob("*/*.txt")}
    # A v0.2 book whose every paragraph appeared earlier is listed, not written.
    skipped = set(json.loads(lock.read_text()).get("skipped", []))
    expected -= {f"{b['split']}/{b['domain']}-{b['id']}.txt" for b in books if b["id"] in skipped}
    if expected != files:
        raise ValueError(f"File set changed: {expected ^ files}")
    authors = {}
    for b in books:
        name = b["authors"].split(";")[0]
        if authors.setdefault(name, b["split"]) != b["split"]:
            raise ValueError(f"Shared primary author: {name}")
    if json.loads((base / "manifest.json").read_text()) != json.loads(
        lock.read_text()
    ):
        raise ValueError("The local manifest differs from the reviewed build.")
    seen, val = set(), set()
    count = 0
    # Visit validation first so only its windows need to stay in memory.
    for name in sorted(files, key=lambda path: not path.startswith("val/")):
        path = base / name
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line:
                continue
            label = reason(line, profile, path.name.split("-")[0])
            if label:
                raise ValueError(f"{label} at {name}:{n}")
            key = " ".join(words(line))
            if key in seen:
                raise ValueError(f"Duplicate at {name}:{n}")
            seen.add(key)
            if name.startswith("val/"):
                val.update(windows(line))
            elif not val.isdisjoint(windows(line)):
                raise ValueError(f"Shared validation window at {name}:{n}")
            count += 1
    print(
        f"Checked {len(files)} sources and {count:,} paragraphs. No rule matches or shared windows."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "dataset/approved")
    parser.add_argument("--sources", type=Path, default=SOURCES)
    parser.add_argument("--lock", type=Path, help="Snapshot to check against.")
    parser.add_argument("--profile", choices=["v0.1", "v0.2"], default="v0.1")
    args = parser.parse_args()
    audit(args.input, args.sources, args.lock, args.profile)
