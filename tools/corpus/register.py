"""Turn downloaded v0.2 candidates into pinned source entries, or exclude them.

For each candidate this finds the Project Gutenberg body, runs the v0.2 paragraph
rules over it and keeps the book only if leakage flags stay rare. It assigns
whole authors to one split and writes sources-v0.2.json: the v0.1 sources with
their reviewed ranges, followed by the new books.
"""

import argparse
import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

from .clean import RULES, extract, paragraphs, reason

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
START = re.compile(r"^\*\*\* ?START OF (?:THE|THIS) PROJECT GUTENBERG", re.I)
END = re.compile(r"^\*\*\* ?END OF (?:THE|THIS) PROJECT GUTENBERG", re.I)
# Flags that suggest a book discusses machines, minds or fitting procedures.
LEAK = {"ml", "analogy", "method", "review", "estimation"}
# The paragraph rules are broad on purpose ("network", "gradient", "nervous
# system") and remove single passages. A whole book is excluded when its
# subject looks risky: two or more paragraphs with one of these strong signals.
STRONG = re.compile(
    r"\b(?:machines? (?:that|which|to|could|can|might) (?:think|learn|reason)\w*"
    r"|thinking machines?|learning machines?|reasoning machines?|mechanical (?:brain|mind|thought)"
    r"|artificial (?:intelligence|brain|mind|man|men|life)|automat(?:on|ons|a)\b|robots?\b"
    r"|neurons?|neurones?|nerve[ -]cells?|synaps\w+|perceptron|cybernetic"
    r"|least squares|method of least|probable errors?|normal equations|theory of errors"
    r"|curve[ -]fitting|steepest descent|successive approximations?"
    r"|calculating (?:engine|machine)s?|analytical engine|difference engine|babbage"
    r"|computing machine\w*|trial and error|law of effect|conditioned reflex\w*"
    r"|learning by (?:trial|experience)|association of ideas)\b",
    re.IGNORECASE,
)
MAX_STRONG = 1
MIN_WORDS = 3000
VAL_SHARE = 0.03


def tex_body(lines):
    """1-based inclusive range inside the LaTeX document environment."""
    start = next((i for i, l in enumerate(lines) if l.strip().startswith("\\begin{document}")), None)
    end = next((i for i, l in enumerate(lines) if l.strip().startswith("\\end{document}")), None)
    if start is None or end is None or end - start < 20:
        return None
    return [start + 2, end]


def body(lines):
    """1-based inclusive range between the Gutenberg start and end markers."""
    start = next((i for i, l in enumerate(lines) if START.match(l)), None)
    end = next((i for i, l in enumerate(lines) if END.match(l)), None)
    if start is None or end is None or end - start < 20:
        return None
    return [start + 2, end]


def scan(lines, rng, tex=False, domain=None):
    counts, words, examples = Counter(), 0, []
    strong = 0
    for chunk in paragraphs("\n".join(lines[rng[0] - 1 : rng[1]]), tex, "v0.2"):
        raw = " ".join(chunk.split())
        if not raw:
            continue
        text = extract(raw, tex, "v0.2")
        why = reason(raw, "v0.2", domain) or (
            reason(text, "v0.2", domain) if text and raw != text else None
        )
        if why:
            # License and transcriber text is dropped anyway; it says "computers"
            # and "network" in every book and must not count against it.
            if why in LEAK and RULES["editorial"].search(raw):
                why = "editorial"
            counts[why] += 1
            if why != "editorial" and STRONG.search(raw):
                strong += 1
                if len(examples) < 3:
                    examples.append(raw[:300])
        elif text:
            words += len(text.split())
    counts["strong"] = strong
    return counts, words, examples


def first_author(authors):
    return authors.split(";")[0].strip()


def inspect(c, raw_dir, tex_urls, old_split):
    """Check one candidate. Returns ("kept", entry, path) or ("excluded", detail, key)."""
    path = raw_dir / c["id"] / f"pg{c['id']}.txt"
    tex = not path.exists() and c["id"] in tex_urls
    if tex:
        path = raw_dir.parent / "tex" / f"{c['id']}.tex"
        url = tex_urls[c["id"]]
    else:
        url = f"rsync://aleph.gutenberg.org/gutenberg-epub/{c['id']}/pg{c['id']}.txt"
    if not path.exists():
        return "excluded", "no plain-text edition", "no plain-text edition"
    if old_split.get(first_author(c["authors"])) == "val":
        return "excluded", "author of a v0.1 validation book", "author of a v0.1 validation book"
    raw = path.read_bytes()
    try:
        encoding = "utf-8-sig"
        lines = raw.decode(encoding).splitlines()
    except UnicodeDecodeError:
        encoding = "iso-8859-1"
        lines = raw.decode(encoding).splitlines()
    rng = tex_body(lines) if tex else body(lines)
    if rng is None:
        return "excluded", "no Gutenberg body markers", "no Gutenberg body markers"
    counts, words, examples = scan(lines, rng, tex, c["domain"])
    if counts["strong"] > MAX_STRONG:
        detail = {"excluded": f"{counts['strong']} strong leakage signals", "flags": dict(counts), "examples": examples}
        return "excluded", detail, "strong leakage signals"
    if words < MIN_WORDS:
        return "excluded", f"only {words} clean words", "too little clean text"
    paragraphs_seen = sum(counts.values()) + words // 60
    if c["domain"] == "biology" and counts["biology_mind"] > 0.15 * paragraphs_seen:
        detail = {"excluded": "mostly about behaviour or the nervous system", "flags": dict(counts), "examples": examples}
        return "excluded", detail, "biology about the mind"
    entry = {
        "id": c["id"],
        "title": c["title"],
        "authors": c["authors"],
        "gutenberg_release": c["gutenberg_release"],
        "url": url,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "encoding": encoding,
        "domain": c["domain"],
        "split": None,
        "lines": [rng],
        "clean_words": words,
        "flags": {k: v for k, v in counts.items() if k in LEAK or k == "strong"},
    }
    return "kept", entry, path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=ROOT / "dataset/raw-v0.2/txt")
    p.add_argument("--books", type=Path, default=ROOT / "dataset/books")
    p.add_argument("--seed", type=int, default=2)
    args = p.parse_args()

    old = json.loads((HERE / "sources.json").read_text())
    old_split = {first_author(b["authors"]): b["split"] for b in old}
    candidates = json.loads((HERE / "candidates-v0.2.json").read_text())
    tex_urls = json.loads((args.raw.parent / "tex/urls.json").read_text())
    jobs = [(c, args.raw, tex_urls, old_split) for c in candidates]
    with Pool() as pool:
        results = pool.starmap(inspect, jobs, chunksize=4)
    kept, report = [], {}
    why = Counter()
    for c, (status, detail, extra) in zip(candidates, results, strict=True):
        if status == "excluded":
            report[c["id"]] = detail
            why[extra] += 1
            continue
        entry, path = detail, extra
        raw = path.read_bytes()
        target = args.books / (c["id"] + Path(entry["url"]).suffix)
        if target.exists() and target.read_bytes() != raw:
            raise ValueError(f"A different file already uses {target}")
        shutil.copyfile(path, target)
        kept.append(entry)

    # Whole authors go to one split; v0.1 authors keep theirs.
    by_author = defaultdict(list)
    for b in kept:
        by_author[first_author(b["authors"])].append(b)
    rng = random.Random(args.seed)
    for domain in sorted({b["domain"] for b in kept}):
        names = sorted(a for a, bs in by_author.items() if bs[0]["domain"] == domain and a not in old_split)
        val = set(rng.sample(names, max(1, round(len(names) * VAL_SHARE)))) if len(names) > 10 else set()
        for a in names:
            for b in by_author[a]:
                b["split"] = "val" if a in val else "train"
    for a, bs in by_author.items():
        for b in bs:
            if b["split"] is None:
                b["split"] = old_split.get(a, "train")

    sources = old + [{k: v for k, v in b.items() if k not in ("clean_words", "flags")} for b in kept]
    dump = args.books / "proofwiki.xml.gz"
    sources.append({
        "id": "proofwiki",
        "kind": "proofwiki",
        "title": "ProofWiki XML dump",
        "authors": "ProofWiki contributors",
        "license": "CC BY-SA 3.0",
        "url": "https://proofwiki.org/xmldump/latest.xml.gz",
        "sha256": hashlib.sha256(dump.read_bytes()).hexdigest(),
        "domain": "math",
        "split": "train",
        "lines": [],
    })
    if len({b["id"] for b in sources}) != len(sources):
        raise ValueError("Duplicate book id")
    (HERE / "sources-v0.2.json").write_text(json.dumps(sources, indent=1, ensure_ascii=False) + "\n")
    (HERE / "register-v0.2.json").write_text(json.dumps({
        "kept": {b["id"]: {"clean_words": b["clean_words"], "flags": b["flags"], "split": b["split"]} for b in kept},
        "excluded": report,
    }, indent=1, ensure_ascii=False) + "\n")
    print(f"kept {len(kept)} new books", Counter(b["domain"] for b in kept), Counter(b["split"] for b in kept))
    print("clean words by domain", {d: sum(b["clean_words"] for b in kept if b["domain"] == d) for d in sorted({b["domain"] for b in kept})})
    print(dict(why))


if __name__ == "__main__":
    main()
