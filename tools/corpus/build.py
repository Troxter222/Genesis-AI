"""Rebuild the historical corpus from checked source ranges."""

import argparse
import hashlib
import json
import re
import subprocess
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from . import proofwiki
from .clean import extract, paragraphs, reason

ROOT = Path(__file__).resolve().parents[2]
SOURCES = Path(__file__).with_name("sources.json")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def source(book, folder, fetch):
    url = book["url"]
    path = folder / (book["id"] + Path(url).suffix)
    if fetch and not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        if url.startswith("https://mirrors.xmission.com/gutenberg/"):
            raw = subprocess.check_output(
                ["curl", "-fsS", "--compressed", "--max-time", "120", url]
            )
        elif url.startswith("rsync://aleph.gutenberg.org/gutenberg-epub/"):
            subprocess.run(["rsync", "-q", url, str(path) + ".part"], check=True)
            part = Path(str(path) + ".part")
            raw = part.read_bytes()
            part.unlink()
        else:
            raise ValueError(url)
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


def proofwiki_source(book, raw_dir):
    path = raw_dir / "proofwiki.xml.gz"
    if sha(path.read_bytes()) != book["sha256"]:
        raise ValueError(f"Unreviewed ProofWiki dump: {path}")
    return path


def sections(book, raw_dir, fetch, profile):
    """Lists of paragraphs; leakage context never crosses from one to the next."""
    if book.get("kind") == "proofwiki":
        if profile == "v0.1":
            raise ValueError("ProofWiki needs the v0.2 rules")
        for _, blocks in proofwiki.documents(proofwiki_source(book, raw_dir)):
            yield blocks, True
        return
    lines, tex = source(book, raw_dir, fetch)
    for start, end in book["lines"]:
        if not 1 <= start <= end <= len(lines):
            raise ValueError(book["id"])
        yield paragraphs("\n".join(lines[start - 1 : end]), tex, profile), tex


def clean_book(book, raw_dir, fetch, profile):
    """Paragraphs of one book that pass every rule, in source order."""
    kept, rejected, matches = [], Counter(), []
    for chunks, tex in sections(book, raw_dir, fetch, profile):
        blocked = set()
        accepted = {}
        for i, chunk in enumerate(chunks):
            raw = " ".join(chunk.split())
            if not raw:
                continue
            text = extract(raw, tex, profile)
            domain = book["domain"]
            why = reason(raw, profile, domain) or (
                reason(text, profile, domain) if text and raw != text else None
            )
            if why:
                rejected[why] += 1
                if why not in ("editorial", "quality", "obsolete", "biology_mind"):
                    matches.append([book["id"], why, i, raw[:700]])
                    radius = 12 if why in ("method", "ml", "analogy", "review", "estimation") else 3
                    blocked.update(range(i - radius, i + radius + 1))
                if why == "biology_mind":
                    blocked.update(range(i - 2, i + 3))
            elif text:
                accepted[i] = text
            else:
                rejected["format"] += 1
        for i, text in accepted.items():
            if i in blocked:
                rejected["context"] += 1
            else:
                kept.append(text)
    return kept, rejected, matches


def build(args):
    base = args.output
    sources = args.sources
    profile = args.profile
    books = json.loads(sources.read_text())
    if len({b["id"] for b in books}) != len(books):
        raise ValueError("Multiple assignments for one book")
    base.mkdir(parents=True, exist_ok=False)
    manifest = []
    seen = set()
    rejected = Counter()
    matches = []
    skipped = []
    order = sorted(books, key=lambda row: row["split"])
    jobs = [(book, args.raw, args.fetch, profile) for book in order]
    with Pool(1 if args.fetch else None) as pool:
        results = pool.starmap(clean_book, jobs, chunksize=2)
    for book, (accepted, counts, found) in zip(order, results, strict=True):
        rejected.update(counts)
        matches.extend(found)
        out = []
        for text in accepted:
            key = " ".join(words(text))
            if key in seen:
                rejected["duplicate"] += 1
                continue
            seen.add(key)
            out.append(text)
        if not out:
            if profile == "v0.1":
                raise ValueError(book["id"])
            rejected["duplicate book"] += 1
            skipped.append(book["id"])
            continue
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
        "source_lock": sha(sources.read_bytes()),
        "files": manifest,
        "excluded": rejected,
    }
    if skipped:
        report["skipped"] = skipped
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
    p.add_argument("--sources", type=Path, default=SOURCES)
    p.add_argument("--profile", choices=["v0.1", "v0.2"], default="v0.1")
    build(p.parse_args())
