"""Select corpus v0.2 candidates from the Project Gutenberg CSV catalog.

The rules are metadata only. Every candidate still passes the paragraph rules in
clean.py and the book-level checks in build.py before it reaches a split.
"""

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "dataset/catalog/pg_catalog.csv"
OUTPUT = Path(__file__).with_name("candidates-v0.2.json")

# Nothing written by someone who lived past 1945 can describe the post-1943
# literature on artificial neurons, or modern computing.
DEATH_CUTOFF = 1945

# Mathematics is reviewed by hand: the class is small and mixes classical texts
# with computing manuals, digit tables, probability and the psychology of learning.
MATH = {
    "97": "Flatland",
    "7825": "Archimedes, geometrical solutions derived from mechanics",
    "8746": "Smith, history of modern mathematics",
    "9930": "Neikirk, groups of order p^m",
    "9933": "Glenn, theory of invariants",
    "13609": "Macfarlane, vector analysis and quaternions",
    "13692": "McMahon, hyperbolic functions",
    "13702": "Manning, non-Euclidean geometry",
    "17204": "Hearn, curves of the second order",
    "19600": "Waters, Jerome Cardan",
    "26262": "McAulay, utility of quaternions in physics",
    "29779": "Byerly, Fourier's series and spherical harmonics",
    "29807": "Slaught and Lennes, solid geometry",
    "31076": "Baker, elliptic functions",
    "36856": "Gauss, general investigations of curved surfaces",
    "36959": "Klein, Riemann's theory of algebraic functions",
    "37354": "Carroll, condensation of determinants",
    "37681": "Smith, the teaching of geometry",
    "38640": "Archibald, Euclid's book on divisions of figures",
    "39702": "Comte, the philosophy of mathematics",
    "40395": "Burnside, theory of groups of finite order",
    "44730": "Moritz, Memorabilia mathematica",
    "46815": "Cajori, William Oughtred",
    "49289": "Hinton, scientific romances",
    "50977": "Gibbs, on multiple algebra",
    "53161": "Pemberton, a view of Newton's philosophy",
    "60607": "Hinton, a new era of thought",
    "65078": "How to become a lightning calculator (mental arithmetic)",
    "67153": "Hinton, the fourth dimension",
    "74253": "Proclus on Euclid, volume 1",
    "76404": "Newton's Principia, Motte translation",
    "78586": "Carroll, Curiosa mathematica part 1",
    "79080": "Carroll, Curiosa mathematica part 2",
    "79455": "Proclus on Euclid, volume 2",
}
# Reviewed and left out, with the reason.
MATH_REJECTED = {
    "13693": "Carmichael died 1967; kept out by the date rule",
    "18741": "Veblen died 1960",
    "20073": "Carmichael died 1967",
    "29788": "Hadamard died 1963",
    "37030": "Hardy on Waring's problem: sums of cubes are held out",
    "38079": "Hardy died 1947",
    "38993": "Hardy died 1947",
    "41654": "Russell died 1970",
    "52091": "Russell died 1970",
    "71655": "Hilbert died 1943 but the translation is undated; problem list cites probability",
    "78050": "Whitehead and Russell died after 1945",
    "78255": "Whitehead and Russell died after 1945",
    "17224": "probability and gambling",
    "57359": "Venn discusses least squares",
    "58881": "Laplace on probabilities and the method of least squares",
    "39300": "Thorndike on the psychology of learning",
    "57532": "Babbage and the analytical engine",
    "71292": "Babbage, the calculating engine",
    "75107": "Menabrea and Lovelace on the analytical engine",
    "42216": "history of calculating instruments",
    "20214": "slide rule manual",
    "22062": "sixteenth-century spelling",
    "26752": "sixteenth-century spelling",
    "33093": "sixteenth-century spelling",
    "25664": "Middle English",
}

DOMAINS = [
    # (domain, LoCC prefixes, books drawn first, books added by a second draw)
    ("physics", ("QB", "QC", "QD", "QE"), None, 0),
    # Natural history, botany, zoology and microbiology, evolution included.
    # Physiology (QP) and psychology (BF) stay out: they describe nerves and learning.
    ("biology", ("QH", "QK", "QL", "QR"), None, 0),
    ("logic", ("BC",), None, 0),
    ("prose", ("PR", "PS", "PZ"), 1400, 1000),
    ("history", ("D", "E", "F", "G"), 500, 400),
]

RISKY = re.compile(
    r"science fiction|robot|automat|machine|mechani[sz]m|computer|comput|calculat"
    r"|cybernet|brain|nerv|neur|psycholog|mind|consciousness|thought|memory|instinct"
    r"|learning|educat|hypnot|mesmer|spiritual|occult|telepath|mental|intelligen"
    r"|probabilit|statistic|chance|least squares|errors?\b|insurance|actuar|economic"
    r"|evolution|natural selection|heredit|eugenic|darwin|biolog|physiolog|animal behaviou?r"
    r"|invent|future|utopia|dystopia|prophec|telegraph|telephone|engine|electric light"
    r"|cipher|cryptograph|code\b|logic machine|games?\b|chess|puzzle|periodical|magazine"
    r"|index of|complete works|collected works|works of|anthology|bibliograph|catalog"
    r"|dictionary|encyclop|glossary|vocabular",
    re.IGNORECASE,
)
# Biological evolution and heredity are allowed in biology; the mind is not.
BIOLOGY_ALLOWED = ("evolution", "natural selection", "heredit", "darwin", "biolog")
RISKY_BIOLOGY = re.compile(
    "|".join(
        part for part in RISKY.pattern.split("|")
        if not any(part.startswith(a) for a in BIOLOGY_ALLOWED)
    )
    + r"|behaviou?r|habits? of|sense organs?|senses of|animal (?:mind|intelligence|psychology)",
    re.IGNORECASE,
)
ALLOWED_CLASSES = ("QB", "QC", "QD", "QE", "QH", "QK", "QL", "QR", "BC")


def deaths(authors):
    """Death year of every listed person, or None when one is unknown."""
    out = []
    for person in filter(None, (p.strip() for p in authors.split(";"))):
        m = re.search(r"-\s*(\d{1,4})\??\s*(BCE)?(?:\s*\[[^\]]*\])?\s*$", person)
        if m:
            out.append(-int(m[1]) if m[2] else int(m[1]))
        elif re.search(r"\bBCE\b", person):
            out.append(-1)
        else:
            return None
    return out or None


def select(catalog, existing, seed):
    rows = [
        r
        for r in csv.DictReader(catalog.open(encoding="utf-8"))
        if r["Type"] == "Text" and r["Language"] == "en" and r["Text#"] not in existing
    ]
    chosen, why = [], Counter()
    seen_titles = set()
    pools = {d: [] for d, *_ in DOMAINS}
    for r in rows:
        book = r["Text#"]
        classes = [c.strip() for c in r["LoCC"].split(";") if c.strip()]
        meta = " ".join((r["Title"], r["Subjects"], r["Bookshelves"]))
        if book in MATH:
            chosen.append(entry(r, "math"))
            continue
        if any(c.startswith("QA") for c in classes):
            why["math not on the reviewed list"] += 1
            continue
        domain = next(
            (d for d, prefixes, *_ in DOMAINS if any(c.startswith(prefixes) for c in classes)),
            None,
        )
        if domain is None:
            continue
        years = deaths(r["Authors"])
        if years is None:
            why["unknown author dates"] += 1
            continue
        if max(years) > DEATH_CUTOFF:
            why[f"an author lived past {DEATH_CUTOFF}"] += 1
            continue
        # Books split across classes go to the riskier domain's checks too.
        if any(c.startswith(("Q", "B", "H", "T", "R")) and not c.startswith(ALLOWED_CLASSES) for c in classes):
            why["also classed outside the allowed subjects"] += 1
            continue
        if (RISKY_BIOLOGY if domain == "biology" else RISKY).search(meta):
            why["risky title, subject or shelf"] += 1
            continue
        key = (re.sub(r"\W+", " ", r["Title"].lower()).strip()[:60], r["Authors"])
        if key in seen_titles:
            why["another edition already selected"] += 1
            continue
        seen_titles.add(key)
        pools[domain].append(r)
    rng = random.Random(seed)
    # The second draw comes from what the first left, so the first stays as it was.
    extra = random.Random(seed + 1)
    for domain, _, cap, more in DOMAINS:
        pool = pools[domain]
        if cap is not None and len(pool) > cap:
            first = rng.sample(pool, cap)
            ids = {r["Text#"] for r in first}
            rest = [r for r in pool if r["Text#"] not in ids]
            second = extra.sample(rest, min(more, len(rest)))
            why[f"{domain}: not drawn in the sample"] += len(rest) - len(second)
            pool = first + second
        chosen.extend(entry(r, domain) for r in pool)
    return sorted(chosen, key=lambda e: int(e["id"])), why


def entry(r, domain):
    return {
        "id": r["Text#"],
        "title": " ".join(r["Title"].split()),
        "authors": r["Authors"],
        "gutenberg_release": r["Issued"],
        "locc": r["LoCC"],
        "domain": domain,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, default=CATALOG)
    p.add_argument("--seed", type=int, default=2)
    args = p.parse_args()
    existing = {b["id"] for b in json.loads(Path(__file__).with_name("sources.json").read_text())}
    chosen, why = select(args.catalog, existing, args.seed)
    OUTPUT.write_text(json.dumps(chosen, indent=1, ensure_ascii=False) + "\n")
    print(Counter(e["domain"] for e in chosen), dict(why))


if __name__ == "__main__":
    main()
