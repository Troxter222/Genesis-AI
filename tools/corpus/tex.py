"""Corpus v0.2 TeX normalisation, applied before the v0.1 paragraph rules.

Version 0.1 rejected every paragraph with a TeX command outside a short list. That
kept the text clean but dropped most mathematics from TeX editions. This pass
rewrites the commonest layout, displayed-equation and transcriber markup into
the plain inline form that the v0.1 checks already accept. Anything it does not
recognise is left in place, so the v0.1 rules still reject the paragraph.

Leakage rules never see this output alone: build.py screens the raw source
paragraph as well as the normalised text.
"""

import re

# Math environments become one inline formula per row.
DISPLAY = {
    "equation", "equation*", "displaymath", "align", "align*", "flalign", "flalign*",
    "gather", "gather*", "multline", "multline*", "eqnarray", "eqnarray*",
    "alignat", "alignat*", "DPalign*", "DPgather*", "DPalign", "DPgather",
}
# Inner alignment environments inside a formula: keep the content, drop the frame.
INNER = {"aligned", "gathered", "split", "alignedat"}
# Environments whose content is figures, tables or page layout.
DROP = {
    "figure", "figure*", "wrapfigure", "table", "table*", "tabular", "tabular*",
    "picture", "minipage", "MagicSquare", "PGtext", "multicols", "longtable",
}
# Theorem-like environments start a paragraph with their name.
NAMED = {
    "theorem": "Theorem", "Theorem": "Theorem", "lemma": "Lemma", "Lemma": "Lemma",
    "corollary": "Corollary", "Corollary": "Corollary", "proposition": "Proposition",
    "definition": "Definition", "Definition": "Definition", "proof": "Proof",
    "Proof": "Proof", "proofex": "Proof", "remark": "Remark", "Remark": "Remark",
    "Result": "Result", "example": "Example", "Example": "Example",
}

# name: (optional argument?, number of arguments, replacement using #o, #1, #2...)
MACROS = {
    # Formatting: keep the words.
    **{n: (False, 1, "#1") for n in (
        "emph", "textit", "textbf", "textsc", "textrm", "textsl", "textup",
        "textnormal", "textsf", "texttt", "mbox", "hbox", "underline", "uline",
        "First", "Add", "Num", "nbparagraph", "ensuremath", "textmd", "upshape",
        "Strong", "Emph", "Lowercase", "smallcaps", "Sc", "sc", "Itl",
    )},
    "Paragraph": (True, 1, "#1"),
    "paragraph": (False, 1, "#1"),
    "lintertext": (False, 1, "#1"),
    "intertext": (False, 1, "#1"),
    # Transcriber corrections: keep the corrected reading.
    "DPtypo": (False, 2, "#2"),
    "DPchg": (False, 2, "#2"),
    "Chg": (False, 2, "#2"),
    "Typo": (False, 2, "#2"),
    "Erratum": (False, 2, "#2"),
    # Cross references keep their visible label.
    "Eq": (False, 1, "(#1)"),
    "SecNo": (True, 1, "#o#1"),
    "hyperref": (True, 1, "#1"),
    "hyperlink": (False, 2, "#2"),
    "hypertarget": (False, 2, "#2"),
    "Pageref": (True, 1, ""),
    # Invisible markup.
    **{n: (False, 1, "") for n in (
        "index", "label", "nblabel", "tag", "Tag", "phantom", "hphantom",
        "vphantom", "PageSep", "pdfbookmark", "DPnote", "Pagelabel", "pagelabel",
        "markboth", "pagestyle", "thispagestyle", "vspace", "hspace", "settowidth",
    )},
    "tag*": (False, 1, ""),
    "footnote": (True, 1, ""),
    "footnotemark": (True, 0, ""),
    "DPPageSep": (False, 2, ""),
    "addcontentsline": (False, 3, ""),
    "markright": (False, 1, ""),
    # Headings that open a paragraph keep their words; standalone ones vanish.
    "Section": (False, 2, "#2."),
    "Article": (False, 2, "#2"),
    "nbarticle": (False, 1, "#1"),
    "nbparatext": (False, 1, "#1"),
    "Topic": (False, 1, "#1"),
    "Par": (True, 1, "#1#o"),
    "Chapter": (False, 2, ""),
    "mysect": (False, 1, ""),
    "section*": (False, 1, ""),
    "subsection*": (False, 1, ""),
    "section": (False, 1, ""),
    "subsection": (False, 1, ""),
    "Foreign": (False, 1, "#1"),
    "Title": (False, 1, "#1"),
    "Date": (False, 1, "#1"),
    "SecRef": (False, 1, "§#1"),
    "Artref": (False, 1, "Art. #1"),
    "artref": (False, 1, "Art. #1"),
    "MNote": (False, 1, ""),
    "footnotetext": (True, 1, ""),
    # Layout switches.
    **{n: (False, 0, "") for n in (
        "Restore", "Smaller", "Loosen", "sloppy", "phantomsection", "displaybreak",
        "medskip", "smallskip", "bigskip", "hfill", "hfil", "indent", "noindent",
        "par", "allowdisplaybreaks", "clearpage", "newpage", "vfill", "null",
    )},
    # Symbols.
    "ie": (False, 0, "i.e."),
    "eg": (False, 0, "e.g."),
    "BC": (False, 0, "B.C."),
    "AD": (False, 0, "A.D."),
    "eps": (False, 0, r"\epsilon"),
    "DELTA": (False, 0, r"\delta"),
    "EPSILON": (False, 0, r"\epsilon"),
    "dd": (False, 0, "d"),
    "ctrdot": (False, 0, r"\cdot"),
    "sqrtp": (True, 1, r"\sqrt{#1}"),
    "etc": (False, 0, "etc"),
    "dotsc": (False, 0, r"\dots"),
    "dotsb": (False, 0, r"\dots"),
    "dotsm": (False, 0, r"\dots"),
    "dotsi": (False, 0, r"\dots"),
    "nonumber": (False, 0, ""),
    "notag": (False, 0, ""),
    "displaystyle": (False, 0, ""),
    "textstyle": (False, 0, ""),
    "scriptstyle": (False, 0, ""),
    "normalsize": (False, 0, ""),
    "small": (False, 0, ""),
    "footnotesize": (False, 0, ""),
    "large": (False, 0, ""),
    "Large": (False, 0, ""),
    "centering": (False, 0, ""),
    "raggedright": (False, 0, ""),
    "linebreak": (False, 0, " "),
    "newline": (False, 0, " "),
    "break": (False, 0, " "),
    "nobreak": (False, 0, ""),
    "relax": (False, 0, ""),
    "protect": (False, 0, ""),
    "em": (False, 0, ""),
    "it": (False, 0, ""),
    "bf": (False, 0, ""),
    "rm": (False, 0, ""),
    "upright": (False, 0, ""),
    "mathbin": (False, 1, "#1"),
    "mathrel": (False, 1, "#1"),
    "mathord": (False, 1, "#1"),
    "mathop": (False, 1, "#1"),
    "operatorname": (False, 1, r"\mathrm{#1}"),
    "textemdash": (False, 0, "—"),
    "textendash": (False, 0, "–"),
    "S": (False, 0, "§"),
    "textsection": (False, 0, "§"),
    "pounds": (False, 0, "£"),
    "dag": (False, 0, "†"),
    "colon": (False, 0, ":"),
    "dfrac": (False, 0, r"\frac"),
    "tfrac": (False, 0, r"\frac"),
    "efrac": (False, 0, r"\frac"),
    "ds": (False, 0, ""),
}
# Spacing commands spelled with a symbol.
SPACING = re.compile(r"(?<!\\)\\[,;:> ]|~")


def group(s, i, open_="{", close="}"):
    """Return (content, end) of the balanced group starting at s[i], or None."""
    if i >= len(s) or s[i] != open_:
        return None
    depth = 0
    j = i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == open_:
            depth += 1
        elif c == close:
            depth -= 1
            if depth == 0:
                return s[i + 1 : j], j + 1
        j += 1
    return None


def skip_space(s, i):
    while i < len(s) and s[i] in " \t\n":
        i += 1
    return i


COMMAND = re.compile(r"\\([A-Za-z]+\*?)")


def expand(s, rounds=8):
    """Rewrite known macros, innermost arguments first, until nothing changes."""
    for _ in range(rounds):
        out, i, changed = [], 0, False
        for m in COMMAND.finditer(s):
            if m.start() < i:
                continue
            name = m[1]
            if name not in MACROS and name.rstrip("*") in MACROS and name.endswith("*"):
                name = name.rstrip("*")
            spec = MACROS.get(name)
            if spec is None:
                continue
            optional, count, template = spec
            j = m.end()
            opt = ""
            if optional:
                k = skip_space(s, j)
                g = group(s, k, "[", "]")
                if g:
                    opt, j = g
            args = []
            for _ in range(count):
                k = skip_space(s, j)
                g = group(s, k)
                if g is None:
                    # A single-token argument, as in \tag 3 or \emph x.
                    if k < len(s) and s[k] not in "\\{}$":
                        g = (s[k], k + 1)
                    else:
                        break
                args.append(g[0])
                j = g[1]
            if len(args) < count:
                continue
            text = template.replace("#o", opt)
            for n, a in enumerate(args, 1):
                text = text.replace(f"#{n}", a)
            out.append(s[i : m.start()])
            out.append(text)
            i = j
            changed = True
        out.append(s[i:])
        s = "".join(out)
        if not changed:
            break
    return s


ENV = re.compile(r"\\begin\{([A-Za-z*]+)\}")


def environments(text):
    """Rewrite environments over the whole range, before paragraph splitting."""
    out, i = [], 0
    while True:
        m = ENV.search(text, i)
        if m is None:
            out.append(text[i:])
            return "".join(out)
        name = m[1]
        end_tag = "\\end{" + name + "}"
        # Find the matching end, allowing nested environments of the same name.
        depth, j = 1, m.end()
        while depth:
            nxt_end = text.find(end_tag, j)
            if nxt_end < 0:
                break
            nxt_begin = text.find(m[0], j)
            if 0 <= nxt_begin < nxt_end:
                depth += 1
                j = nxt_begin + len(m[0])
            else:
                depth -= 1
                j = nxt_end + len(end_tag)
        if depth:
            out.append(text[i:])
            return "".join(out)
        body = text[m.end() : j - len(end_tag)]
        out.append(text[i : m.start()])
        if name in DISPLAY:
            out.append(" " + display(body, name) + " ")
        elif name in DROP:
            out.append("\n\n")
        elif name in NAMED:
            k = skip_space(body, 0)
            g = group(body, k, "[", "]")
            title = NAMED[name]
            if g:
                title += " (" + g[0].strip() + ")"
                body = body[g[1] :]
            out.append("\n\n" + title + ". " + environments(body) + "\n\n")
        else:
            # Lists, centring, quotations and unknown frames: keep the content.
            out.append("\n\n" + environments(body) + "\n\n")
        i = j


def display(body, name):
    """A displayed formula as inline formulas, one per row."""
    if name.startswith("alignat"):
        g = group(body, skip_space(body, 0))
        if g:
            body = body[g[1] :]
    body = re.sub(r"\\(?:begin|end)\{(?:" + "|".join(map(re.escape, INNER)) + r")\}(?:\{[^{}]*\})?", " ", body)
    # Words between rows of a display become text between the formulas.
    marked = []
    while True:
        m = re.search(r"\\l?intertext\s*", body)
        g = m and group(body, m.end())
        if not g:
            break
        marked.append(g[0])
        body = body[: m.start()] + "\\\\ \x00" + str(len(marked) - 1) + "\x00 \\\\" + body[g[1] :]
    pieces = []
    for row in re.split(r"\\\\(?:\[[^\]]*\])?", body):
        row = " ".join(row.replace("&", " ").split())
        t = re.fullmatch(r"\x00(\d+)\x00", row)
        if t:
            pieces.append(marked[int(t[1])])
        elif row:
            pieces.append("$" + row + "$")
    return " ".join(pieces)


def normalize_range(text):
    """Whole-range pass: comments, page markers and environments."""
    text = re.sub(r"(?m)^[ \t]*\\(?:PG|DPPageSep|PageSep)\b[^\n]*\n", "", text)
    # Comments go without their line break, so that v0.1's line rules still see
    # \index lines on their own and never swallow the following words.
    text = re.sub(r"(?m)^[ \t]*%[^\n]*\n", "", text)
    text = re.sub(r"(?m)(?<!\\)%[^\n]*", "", text)
    return environments(text)


def normalize_paragraph(s):
    """Paragraph pass: macros, spacing, escaped ampersands, discretionary hyphens."""
    s = s.replace("\\-", "").replace("\\/", "")
    s = s.replace("\\&", "£AMP£")
    s = expand(s)
    s = SPACING.sub(" ", s)
    s = re.sub(r"\\quad\b|\\qquad\b", " ", s)
    # Forced line breaks in running text (verse, addresses).
    if "$" not in s:
        s = s.replace("\\\\", " ")
    return " ".join(s.split())
