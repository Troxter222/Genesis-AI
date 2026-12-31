"""ProofWiki pages as plain paragraphs with inline TeX, for corpus v0.2.

Each top-level page becomes one document: its statement with the transcluded
proofs, definitions and examples, without the Sources and Also see sections.
Pages on excluded subjects are skipped whole; the paragraph rules in clean.py
then screen every paragraph as for the books. Markup this module does not know
leaves a control character behind, which makes clean.extract reject the
paragraph.
"""

import gzip
import re
import xml.etree.ElementTree as ET

from .tex import group

NS = "{http://www.mediawiki.org/xml/export-0.11/}"
UNKNOWN = "\x01"

# Pages on subjects the v0.2 policy excludes, matched on title and categories.
EXCLUDED_PAGE = re.compile(
    r"statistic|regression|least squares|estimat(?:or|ion)\b|likelihood|interpolat"
    r"|approximation theory|numerical|newton'?s method|newton.raphson|optimi[sz]"
    r"|linear programming|game theory|sigmoid|logistic (?:function|map|regression)"
    r"|generali[sz]ed linear|dummy variable|control theory|cybernet|neur|perceptron"
    r"|machine learning|artificial|computer hardware|automat(?:on|a)\b|turing machine"
    r"|cube|cubic number|nicomachus|third power|sum of sequence of powers"
    r"|^mathematician:|^book:|^symbols:|^user:|^help:|^category:",
    re.IGNORECASE,
)
DROP_SECTIONS = re.compile(r"^(?:sources|also see|external links|references|further reading|historical note/sources)$", re.I)

# \name: (arguments, replacement)
MACROS = {
    "map": (2, "#1(#2)"),
    "paren": (1, "(#1)"),
    "set": (1, r"\{#1\}"),
    "struct": (1, "(#1)"),
    "tuple": (1, "(#1)"),
    "sequence": (1, "(#1)"),
    "family": (1, "(#1)"),
    "norm": (1, r"\|#1\|"),
    "size": (1, "|#1|"),
    "cmod": (1, "|#1|"),
    "card": (1, "|#1|"),
    "order": (1, "|#1|"),
    "sqbrk": (1, "[#1]"),
    "closedint": (2, "[#1, #2]"),
    "openint": (2, "(#1, #2)"),
    "hointr": (2, "[#1, #2)"),
    "hointl": (2, "(#1, #2]"),
    "eqclass": (2, "[#1]_{#2}"),
    "innerprod": (2, r"\langle #1, #2 \rangle"),
    "powerset": (1, r"\mathcal{P}(#1)"),
    "expect": (1, "E(#1)"),
    "var": (1, r"\mathrm{var}(#1)"),
    "relcomp": (2, r"#1 \setminus #2"),
    "laptrans": (1, r"\mathcal{L}(#1)"),
    "floor": (1, r"\lfloor #1 \rfloor"),
    "ceiling": (1, r"\lceil #1 \rceil"),
    "abs": (1, "|#1|"),
    "condprob": (2, r"\Pr(#1 \mid #2)"),
    "gcd": (0, r"\gcd"),
    "lcm": (0, r"\mathrm{lcm}"),
    "mathop": (0, ""),
    "ds": (0, ""),
    "rd": (0, "d"),
    "d": (0, "d"),
    "leadsto": (0, r"\implies"),
    "leadstoandfrom": (0, r"\iff"),
    "divides": (0, r"\mid"),
    "nmid": (0, r"\nmid"),
    "dbinom": (0, r"\binom"),
    "cfrac": (0, r"\frac"),
    "degrees": (0, "°"),
    "Img": (0, r"\mathrm{Im}"),
    "Dom": (0, r"\mathrm{Dom}"),
    "Cdm": (0, r"\mathrm{Cdm}"),
    "pr": (0, r"\mathrm{pr}"),
    "cl": (0, r"\mathrm{cl}"),
    "restriction": (0, "|"),
    "N": (0, r"\mathbb{N}"),
    "Z": (0, r"\mathbb{Z}"),
    "Q": (0, r"\mathbb{Q}"),
    "R": (0, r"\mathbb{R}"),
    "C": (0, r"\mathbb{C}"),
    "Bbb": (1, r"\mathbb{#1}"),
    **{c * 2: (0, r"\mathcal{" + c + "}") for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"},
}

TEMPLATES = {
    "qed": "", "qedlemma": "", "proofwanted": UNKNOWN, "explain": "", "missinglinks": "",
    "proofread": "", "refactor": "", "finish": UNKNOWN, "namedfor": "", "citation": "",
    "mizar": "", "oeis": "", "wp": "", "booklink": "", "bookreference": "", "authorref": "",
    "numberpagelink": "", "pagelink": "", "dsflink": "", "euclid note": "", "daterange": "",
    "previous potw": "", "euclidsaid": "", "euclidproplink": "", "euclidpropstatement": "",
    "euclidpropstatementnocat": "", "euclidpropref": "", "tidy": "", "improve": "",
    "questionable": UNKNOWN, "mistake": UNKNOWN, "help": "", "stub": "", "delete": UNKNOWN,
    "merge": "", "rename": "", "expand": "", "link": "", "transclude": "",
    "begin-itemize": "", "end-itemize": "", "corollary": "", "lemma": "",
    "iff": "if and only if", "wrt": "with respect to", "tfae": "the following are equivalent",
    "wlog": "without loss of generality", "hypothesis": "by hypothesis", "rhs": "right hand side",
    "lhs": "left hand side", "=": "=", "aimforcont": "Aiming for a contradiction, suppose that",
    "recall": "Recall", "assumption": "by assumption", "premise": "premise",
    "afortiori": "a fortiori", "mutatis": "mutatis mutandis", "apriori": "a priori",
    "aoc": "the Axiom of Choice", "wtd": "", "mathworld": "", "mergeto": "", "wip": "",
    "proofwiki": "", "pi-base": "", "cs-link": "", "disambiguation": "", "disambiguate": "",
    "extracttheorem": "", "about": "", "sourcereview": "", "handwaving": UNKNOWN,
    "notzfc": "", "linkwanted": "", "journallink": "", "khanacademy": "", "mathlib": "",
    "recall-transclude": "", "date": "", "formulation": "", "proof wanted": UNKNOWN,
}


def pages(path):
    """(title, text) for every article page, redirects left out."""
    with gzip.open(path) as stream:
        for _, el in ET.iterparse(stream, events=("end",)):
            if el.tag != NS + "page":
                continue
            if el.findtext(NS + "ns") == "0" and el.find(NS + "redirect") is None:
                text = el.find(NS + "revision").findtext(NS + "text") or ""
                if not text.lower().startswith("#redirect"):
                    yield el.findtext(NS + "title"), text
            el.clear()


def categories(text):
    return re.findall(r"\[\[Category:([^\]|]+)", text)


def excluded(title, text):
    return bool(EXCLUDED_PAGE.search(title)) or any(EXCLUDED_PAGE.search(c) for c in categories(text))


def templates(s, fn):
    """Replace every top-level {{...}} with fn(content), innermost first."""
    out, i = [], 0
    while True:
        j = s.find("{{", i)
        if j < 0:
            out.append(s[i:])
            return "".join(out)
        depth, k = 0, j
        while k < len(s) - 1:
            if s.startswith("{{", k):
                depth += 1
                k += 2
            elif s.startswith("}}", k):
                depth -= 1
                k += 2
                if depth == 0:
                    break
            else:
                k += 1
        if depth:
            out.append(s[i:j] + UNKNOWN)
            return "".join(out)
        out.append(s[i:j])
        out.append(fn(s[j + 2 : k - 2]))
        i = k


def split_args(body):
    """Split template arguments on top-level pipes."""
    parts, depth, cur = [], 0, []
    i = 0
    while i < len(body):
        if body.startswith("{{", i) or body.startswith("[[", i):
            depth += 1
            cur.append(body[i : i + 2])
            i += 2
            continue
        if body.startswith("}}", i) or body.startswith("]]", i):
            depth -= 1
            cur.append(body[i : i + 2])
            i += 2
            continue
        if body[i] == "|" and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(body[i])
        i += 1
    parts.append("".join(cur))
    return parts


def expand_page(title, text, index, depth=0):
    """Transclude {{:Page}} references, honouring onlyinclude and noinclude."""
    text = re.sub(r"(?s)<noinclude>.*?</noinclude>", "", text) if depth else text
    if depth and "<onlyinclude>" in text:
        text = "\n".join(re.findall(r"(?s)<onlyinclude>(.*?)</onlyinclude>", text))
    text = re.sub(r"</?(?:onlyinclude|includeonly|noinclude)>", "", text)

    def transclude(body):
        if not body.startswith(":"):
            return "{{" + body + "}}"
        name = split_args(body[1:])[0].strip()
        target = index.get(name)
        if target is None or depth >= 4 or excluded(name, target):
            return ""
        return expand_page(name, target, index, depth + 1)

    return templates(text, transclude)


def eqn_block(body):
    rows = []
    for line in re.findall(r"\{\{\s*eqn\s*\|(.*?)\}\}\s*$", body, flags=re.M | re.S):
        args = {}
        for part in split_args(line):
            if "=" in part:
                key, value = part.split("=", 1)
                args[key.strip().lower()] = value.strip()
        lhs, op, rhs = args.get("l", ""), args.get("o", "="), args.get("r", "")
        formula = " ".join(x for x in (lhs.strip("$"), op.strip("$"), rhs.strip("$")) if x)
        comment = args.get("c", "").strip()
        row = f"${formula}$" if formula else ""
        if comment:
            row += f" ({comment})"
        rows.append(row)
    return " ".join(r for r in rows if r)


def macros(s, rounds=6):
    for _ in range(rounds):
        changed = False
        out, i = [], 0
        for m in re.finditer(r"\\([A-Za-z]+)", s):
            if m.start() < i or m[1] not in MACROS:
                continue
            count, template = MACROS[m[1]]
            j = m.end()
            args = []
            for _ in range(count):
                while j < len(s) and s[j] == " ":
                    j += 1
                g = group(s, j)
                if g is None:
                    # Unbraced single-token argument: \map f x, \map {f} \alpha.
                    t = re.match(r"\\[A-Za-z]+|[^\s{}\\$]", s[j:])
                    if not t:
                        break
                    g = (t[0], j + t.end())
                args.append(g[0])
                j = g[1]
            if len(args) < count:
                continue
            text = template
            for n, a in enumerate(args, 1):
                text = text.replace(f"#{n}", a)
            if count == 0 and j < len(s) and s[j].isalpha() and text[-1:].isalpha():
                text += " "
            out.append(s[i : m.start()])
            out.append(text)
            i = j
            changed = True
        out.append(s[i:])
        s = "".join(out)
        if not changed:
            break
    return s


def plain(text):
    """Wiki markup of one assembled page to paragraphs of text and inline TeX."""
    text = re.sub(r"(?s)<!--.*?-->", "", text)
    text = re.sub(r"(?s)<ref[^>]*?/>|<ref[^>]*>.*?</ref>", "", text)
    text = re.sub(r"<br\s*/?>", "\n", text)
    text = re.sub(r"(?s)\{\{\s*begin-eqn\s*\}\}(.*?)\{\{\s*end-eqn\s*\}\}", lambda m: "\n" + eqn_block(m[1]) + "\n", text)

    def template(body):
        name = split_args(body)[0].strip().lower()
        if name == "defof":
            args = split_args(body)
            return "definition of " + (args[-1] if len(args) > 1 else "")
        if name in TEMPLATES:
            return TEMPLATES[name]
        if name == "item":
            return "\n\n" + split_args(body)[-1].strip() + "\n\n"
        return UNKNOWN

    text = templates(text, template)
    text = re.sub(r"\[\[(?:Category|File|Image):[^\]]*\]\]", "", text)
    text = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"\[\[(?:[A-Za-z]+:)?([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"'{2,}", "", text)
    text = re.sub(r"(?m)^[:*#;]+\s*", "", text)
    text = macros(text)
    # Sections, without the ones that only list references.
    blocks, keep, prefix = [], True, ""
    same_section = False
    for chunk in re.split(r"\n[ \t]*\n+", text):
        chunk = chunk.strip()
        heading = re.fullmatch(r"(=+)\s*(.*?)\s*\1", chunk)
        if heading or re.match(r"^=+[^=]", chunk):
            lines = chunk.split("\n")
            first = re.fullmatch(r"(=+)\s*(.*?)\s*\1", lines[0].strip())
            if first:
                name = first[2].strip()
                keep = not DROP_SECTIONS.match(name)
                same_section = False
                label = re.match(r"(Theorem|Proof|Definition|Lemma|Corollary|Example)s?\b", name)
                prefix = label[1] + ". " if label else ""
                chunk = "\n".join(lines[1:]).strip()
                if not chunk:
                    continue
        if not keep or not chunk:
            continue
        chunk = " ".join(chunk.split())
        # ProofWiki writes one step per line. Steps of one section join into
        # paragraphs of a few sentences; a lone formula joins the step before it.
        if blocks and not prefix and same_section and (
            len(blocks[-1]) < 400 or re.fullmatch(r"(?:\$[^$]*\$[\s,.;:]*)+", chunk)
        ) and len(blocks[-1]) + len(chunk) < 2400:
            blocks[-1] += " " + chunk
            continue
        blocks.append(prefix + chunk)
        prefix = ""
        same_section = True
    # Proof steps often end on a displayed formula; it closes the sentence.
    return [b + "." if b.endswith("$") and not re.search(r"[.!?]\$$", b) else b for b in blocks]


def documents(path):
    """(title, paragraphs) for every top-level page outside the excluded subjects."""
    index = dict(pages(path))
    for title in sorted(index):
        if "/" in title or excluded(title, index[title]):
            continue
        yield title, plain(expand_page(title, index[title], index))
