"""Rebuild the historical corpus from checked source ranges."""

import argparse
import hashlib
import json
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

from .clean import extract, paragraphs, reason

ROOT = Path(__file__).resolve().parents[2]
SOURCES = Path(__file__).with_name("sources.json")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def source(book, folder, fetch):
    url = book["url"]
    path = folder / (book["id"] + Path(url).suffix)
    if fetch and not path.exists():
        if not url.startswith("https://mirrors.xmission.com/gutenberg/"):
            raise ValueError(url)
        folder.mkdir(parents=True, exist_ok=True)
        raw = subprocess.check_output(
            ["curl", "-fsS", "--compressed", "--max-time", "120", url]
        )
        if sha(raw) != book["sha256"]:
            raise ValueError(f"Changed edition: {url}")
        path.write_bytes(raw)
        time.sleep(2)
    raw = path.read_bytes()
    if sha(raw) != book["sha256"]:
        raise ValueError(f"Unreviewed edition: {url}")
    return raw.decode(book["encoding"]).splitlines(), path.suffix == ".tex"


def words(text):
    return re.findall("[a-z0-9]+", text.lower())


def windows(text):
    tokens = re.findall(r"[a-z]+|[0-9]+", text.lower())
    tokens = ["0" if t.isdigit() else t for t in tokens]
    for i in range(len(tokens) - 11):
        yield " ".join(tokens[i : i + 12])


def remove_overlap(base, rejected):
    # Store only validation windows to keep memory bounded by the smaller split.
    val = sorted((base / "val").glob("*.txt"))
    candidates = {
        key
        for p in val
        for paragraph in p.read_text().splitlines()
        for key in windows(paragraph)
    }
    shared = set()
    for p in (base / "train").glob("*.txt"):
        for paragraph in p.read_text().splitlines():
            shared.update(k for k in windows(paragraph) if k in candidates)
    for path in val:
        texts = path.read_text().strip().split("\n\n")
        kept = [s for s in texts if not any(k in shared for k in windows(s))]
        rejected["shared_window"] += len(texts) - len(kept)
        if not kept:
            raise ValueError(f"No independent validation passages: {path}")
        path.write_text("\n\n".join(kept) + "\n")


def build(args):
    base = args.output
    books = json.loads(SOURCES.read_text())
    if len({b["id"] for b in books}) != len(books):
        raise ValueError("Multiple assignments for one book")
    base.mkdir(parents=True, exist_ok=False)
    manifest = []
    seen = set()
    rejected = Counter()
    matches = []
    for book in sorted(books, key=lambda row: row["split"]):
        lines, tex = source(book, args.raw, args.fetch)
        out = []
        for start, end in book["lines"]:
            if not 1 <= start <= end <= len(lines):
                raise ValueError(book["id"])
            chunks = paragraphs("\n".join(lines[start - 1 : end]), tex)
            blocked = set()
            accepted = {}
            for i, chunk in enumerate(chunks):
                raw = " ".join(chunk.split())
                if not raw:
                    continue
                text = extract(raw, tex)
                why = reason(raw) or (reason(text) if text and raw != text else None)
                if why:
                    rejected[why] += 1
                    if why not in ("editorial", "quality", "obsolete"):
                        matches.append([book["id"], why, i, raw[:700]])
                        radius = (
                            12 if why in ("method", "ml", "analogy", "review") else 3
                        )
                        blocked.update(range(i - radius, i + radius + 1))
                elif text:
                    accepted[i] = text
                else:
                    rejected["format"] += 1
            for i, text in accepted.items():
                if i in blocked:
                    rejected["context"] += 1
                    continue
                key = " ".join(words(text))
                if key in seen:
                    rejected["duplicate"] += 1
                    continue
                seen.add(key)
                out.append(text)
        if not out:
            raise ValueError(book["id"])
        rel = Path(book["split"]) / (book["domain"] + "-" + book["id"] + ".txt")
        path = base / rel
        path.parent.mkdir(exist_ok=True)
        data = ("\n\n".join(out) + "\n").encode()
        path.write_bytes(data)
        manifest.append({"file": str(rel), "source": book["id"]})
    remove_overlap(base, rejected)
    for record in manifest:
        data = (base / record["file"]).read_bytes()
        record.update(
            sha256=sha(data),
            paragraphs=data.count(b"\n\n") + 1,
            bytes=len(data),
            words=len(data.split()),
        )
    report = {
        "source_lock": sha(SOURCES.read_bytes()),
        "files": manifest,
        "excluded": rejected,
    }
    (base / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    (base.with_name(base.name + ".flags.json")).write_text(
        json.dumps(matches, ensure_ascii=False, indent=1)
    )
    print(len(manifest), sum(x["bytes"] for x in manifest), rejected)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=ROOT / "dataset/books")
    p.add_argument("--output", type=Path, default=ROOT / "dataset/approved")
    p.add_argument("--fetch", action="store_true")
    build(p.parse_args())
