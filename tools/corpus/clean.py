"""Extract standalone English paragraphs from pinned historical editions."""

import re
import unicodedata

# Screen at source paragraph level before discarding markup and again on output.
RISKS = {
    "ml": r"\b(?:artificial (?:general )?intelligence|machine[ -]?learning|deep learning|artificial (?:mind|brain)|mechanical brain|thinking machine|intelligent machine|machine intelligence|machine[s]? (?:think|learn)|learning machine|neuro\w*|neural\w*|synap\w*|axons?|dendrit\w*|perceptron\w*|back[ -]?prop\w*|transformer\w*|networks?|language models?|automa(?:ton|ta)|cybernetic\w*|robot\w*|computers?|classifiers?|tokenizers?|reinforcement learning|supervised learning|training (?:set|data|examples?)|predictive model|data[ -]?sets?|deep (?:net|model)|embeddings?|activation function|hidden layers?|weighted (?:sum|average)|(?:input|output) (?:signal|node|layer|unit)s?|(?:AI|ML|LLM|GPT|NLP|ANN|CNN|RNN|LSTM|BERT|SVM)s?)\b",
    "analogy": r"\b(?:babbage|analytical engine|difference engine|(?:arithmetical|logical|calculating|reasoning|intelligent|automatic) machines?|theory of errors|method of (?:the )?least|probable errors?|normal equations|fitted to the data|mechanical (?:thought|reasoning|intelligence)|(?:learning|thinking) (?:apparatus|device|mechanism)|mathematical model of the brain|electronic brains?|human brain|electrical brain|(?:fit|fits|fitting) (?:the |a )?(?:data|observations)|trial and error|(?:nerve|brain) cells?|nervous system|mechanical brains?|data mining|trained models?|(?:error|cost) function|transfer learning|heavy side function|logical gates?|machine translation|(?:validation|training|test) sets?|learning from experience|artificially, a human mind|artificial minds?|computing machinery)\b",
    "method": r"\b(?:optimi[sz]a\w+|gradient\w*|interpolat\w*|regression\w*|successive approximations?|least[ -](?:squares?|errors?)|steepest descent|loss function|curve[ -]?fitting|fit(?:ting|ted)? (?:a |the )?(?:curve|line|model|formula|observations)|(?:adjust|updat|vary|correct|train)\w* (?:(?:the|its|these|those|our|their) )?(?:weights?|parameters?|coefficients?|biases?)|root mean square|mean square[ds]?|minimi[sz]\w* (?:the )?(?:error|loss)|method of (?:correction|approximation)|pattern recognition|learning (?:rule|algorithm)|generalization from examples|decision tree|nearest neighbou?rs?|learn\w* from (?:data|examples)|error corrections?|sigmoid\w*|binary classification)\b",
    "held_out": r"\bcub(?:e[ds]?|ic\w*)\b|\bthird powers?\b|³|(?:\^\s*\{?\s*3\b.*){2}|(?:sum|series|sigma|dots|cdots|\.\.\.).{0,140}\^\s*\{?3\b|\b1\s*\+\s*8\s*\+\s*27",
    "review": r"\b(?:adjust(?:ing|ment|ed)?[\\\"'” ]+(?:of )?(?:the )?observations|mean squared|residual error|thinking apparatus|electro(?:nic|mechanical) calculator|robotics|artificially intelligent|recognition of patterns|recognizing patterns|connectionism|connectionist|feed[ -]?forward|self[ -]?learning|adaptive machine|automated reasoning|learn by trial|linear discriminant|self[ -]?attention|overfitting|activation functions?|electronic calculator|Turing|Markov|brain[ -]?like|Hopfield|Hebbian|arithmetic(?:al)? engine|artificial (?:memory|reason|thought)|mechanical calculator|learning automaton|formal neuron|logic machines?)\b",
    "quality": r"\b(?:nigg\w+|negro\w*|savages?|racial|inferior races?|heathens?|uncivilised|uncivilized|mongol\w+|white races?|superior races?|updated editions|cloth boards|[0-9]+vo\b|price of this book|[0-9]+ cents net|post.?paid|this edition|hyperlinks?|pagination|italics|public domain|this electronic|book[- ]seller|bibliographic|\\textgoth|page references?|ECLECTIC SERIES|ECLECTIC READER|grammar school reader)\b",
    "obsolete": r"\b(?:luminiferous|ether|aether|æther|phlogiston|canals? (?:on|of) mars|planet vulcan|caloric fluid|animal magnetism|spontaneous generation|perpetual motion|phrenolog\w*|phrenetic|theory of caloric|etherial medium|racial\w*|inferior race|superior race|white man|black race|Caucasian race|eugenic\w*)\b",
    "editorial": r"gutenberg|transcrib|proofread|e-?book|copyright|https?\b|www\.|\.org\b|isbn|digitiz|scanner|typographi|printed by|errata|(?:19[4-9]|20[0-9])\d\b|publishers?|advertise?ment|all rights reserved|unicode|ascii|internet|electronic (?:edition|text)|proof.reading|postpaid|sidenote|original scan|printer.s error|page image|corrected from|digital edition|scanned|page number|\d+mo\b|footnote|illustration|\[image|\breprint\w*|distributed proofreading",
}
RULES = {k: re.compile(v, re.IGNORECASE) for k, v in RISKS.items()}
ABBREV = re.compile(r"\b(?:A\s*\.\s*I|M\s*\.\s*L)\b")
MATH_COMMANDS = {
    "frac",
    "dfrac",
    "tfrac",
    "sqrt",
    "left",
    "right",
    "over",
    "pm",
    "mp",
    "cdot",
    "cdots",
    "ldots",
    "dots",
    "times",
    "div",
    "int",
    "iint",
    "sum",
    "prod",
    "lim",
    "infty",
    "to",
    "le",
    "ge",
    "leq",
    "geq",
    "ne",
    "neq",
    "equiv",
    "sim",
    "approx",
    "propto",
    "angle",
    "triangle",
    "perp",
    "parallel",
    "circ",
    "degree",
    "sin",
    "cos",
    "tan",
    "cot",
    "sec",
    "csc",
    "cosec",
    "log",
    "ln",
    "exp",
    "arctan",
    "arcsin",
    "arccos",
    "sinh",
    "cosh",
    "tanh",
    "max",
    "min",
    "pi",
    "theta",
    "delta",
    "alpha",
    "beta",
    "gamma",
    "lambda",
    "mu",
    "nu",
    "omega",
    "epsilon",
    "sigma",
    "rho",
    "phi",
    "varphi",
    "psi",
    "xi",
    "eta",
    "tau",
    "kappa",
    "chi",
    "zeta",
    "varepsilon",
    "nabla",
    "partial",
    "Delta",
    "Sigma",
    "Pi",
    "Omega",
    "Theta",
    "Phi",
    "Gamma",
    "cdotp",
    "centerdot",
    "binom",
    "quad",
    "qquad",
    "mathrm",
    "text",
    "mathit",
    "mathbf",
    "lvert",
    "rvert",
    "lbrace",
    "rbrace",
    "prime",
    "ldotp",
    "ldot",
    "therefore",
    "because",
    "pmatrix",
    "rightarrow",
    "Rightarrow",
    "implies",
    "iff",
    "leftrightarrow",
    "in",
    "subset",
    "cup",
    "cap",
    "forall",
    "exists",
    "vert",
    "Vert",
    "langle",
    "rangle",
    "overline",
    "bar",
    "vec",
    "dot",
    "ddot",
    "hat",
    "tilde",
}


DASH = str.maketrans({c: "-" for c in "‐‑‒–—−"})


def reason(text):
    s = " ".join(
        unicodedata.normalize("NFKC", text.replace("³", "^3")).translate(DASH).split()
    )
    if ABBREV.search(s):
        return "ml"
    return next((name for name, rule in RULES.items() if rule.search(s)), None)


def paragraphs(text, tex):
    text = text.replace("\xad", "").replace("\ufeff", "")
    if tex:
        text = re.sub(
            r"(?m)^[ \t]*\\(?:DPPageSep|PageSep|PGx|index\{|label\{)[^\n]*\n", "", text
        )
        text = re.sub(r"(?m)^[ \t]*%[^\n]*\n", "", text)
        text = re.sub(r"(?m)(?<!\\)%[^\n]*", "", text)
        text = re.sub(
            r"\\(?:begin|end)\{(?:enumerate|center|quote|itemize|description|quotation|proof)\}",
            "\n\n",
            text,
        )
        text = re.sub(r"\\(?:item|Item)\b(?:\[[^\]]*\])?", "\n\n", text)
    return re.split(r"\n[ \t]*\n+", text)


def extract(text, tex):
    s = " ".join(text.split())
    if not tex and re.match(r"^\[\d+\]", s):
        return ""
    if not tex and re.search(r"\{\d+\}", s):
        return ""
    if tex:
        s = s.replace("~", " ").replace("\\@", "").replace("\\ ", " ")
        s = re.sub(r"\\(?:index|label|tag|hypertarget)\{[^{}]*\}", "", s)
        s = re.sub(
            r"\\(?:textit|emph|textbf|textsc|textrm|textsl|First|textnormal|mbox)\s*\{([^{}]*)\}",
            r"\1",
            s,
        )
        s = re.sub(
            r"\\(?:smallskip|medskip|bigskip|noindent|displaystyle|ds|hfill|indent|par|quad|qquad|allowbreak|ignorespaces)\b",
            " ",
            s,
        )
        s = re.sub(r"\\(?:efrac|tfrac|dfrac)\b", r"\\frac", s)
        s = (
            s.replace(r"\[", " $")
            .replace(r"\]", "$ ")
            .replace(r"\(", "$")
            .replace(r"\)", "$")
        )
        s = (
            s.replace(r"\$", "£DOLLAR£")
            .replace(r"\%", "%")
            .replace(r"\,", " ")
            .replace(r"\!", "")
        )
        s = s.replace("---", "—")
        if "$" not in s:
            s = s.replace("``", "“").replace("''", "”")
        s = re.sub(r"^\{(\d+\.)\} ", r"\1 ", s)
        if s.count("$") % 2 or any(
            c not in MATH_COMMANDS for c in re.findall(r"\\([a-zA-Z]+)", s)
        ):
            return ""
        if re.search(r"\\\\|&|\\[\[\]#~]|\$\$|\{\}|\b(?:pt|em)\}", s):
            return ""
        depth = 0
        for c in s:
            depth += (c == "{") - (c == "}")
            if depth < 0:
                return ""
        if depth:
            return ""
        s = s.replace("£DOLLAR£", "$")
    else:
        s = re.sub(r"(?<!\w)_([^_]+)_(?!\w)", r"\1", s)
        s = re.sub(r"\[(?:\d+|[a-zA-Z])\]", "", s)
        if re.search(
            r"\[[^\]]{2,}\]|[|]{2}|[-=]{4}|[+][ -]+[+]|_{2}|[.]\s*[.]\s*[.]\s*[.]\s*[.]",
            s,
        ):
            return ""
    s = " ".join(s.split())
    if re.search(
        r"\b(?:figs?\.|figures? \d|plates? [IVX0-9]|see (?:the )?(?:diagram|page|picture)|diagram (?:above|below)|pp?\.\s*[0-9]|chapter [IVX]+\b|page \d|vol\. |dollars per|see illustration)|\ufffd|[\x00-\x1f\x7f-\x9f]|\.png|\.jpg|\*\*|[@#]|[|]{2}",
        s,
        re.IGNORECASE,
    ):
        return ""
    if re.search(
        r"\b(?:[0-9]+ (?:ECLECTIC SERIES|READER)|(?:a|b|c)\s*[-+*/]\s*=)|\[|\]|[_]{2,}|\u00c2\s|â€|\*|[+\-]{3,}",
        s,
    ):
        return ""
    if s.count("(") != s.count(")") or s.count("{") != s.count("}"):
        return ""
    if (
        not 35 <= len(s) <= 3200
        or len(re.findall(r"[A-Za-z]{2,}", s)) < 6
        or s.isupper()
    ):
        return ""
    if re.match(r"^[a-z]|^\d+\s+\d|^[,;:)=+]", s) or not re.search(
        r"[.!?][\]$'”’\"*)}]*$", s
    ):
        return ""
    if re.search(
        r"\b(?:fig(?:ure)?s?\.? (?:[0-9]+|[IVX]+\b)|illustrated by the (?:following|preceding)|(?:in|from|by) (?:the )?(?:annexed|accompanying) (?:drawing|figure|diagram)|(?:following|above|annexed) (?:table|diagram|figure))\b",
        s,
        re.IGNORECASE,
    ):
        return ""
    if sum(c.isalpha() for c in s) < len(s) * 0.55:
        return ""
    return s
