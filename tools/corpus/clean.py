"""Extract standalone English paragraphs from pinned historical editions."""

import re
import unicodedata

from . import tex as texnorm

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
# v0.2 reads acronyms case-sensitively, so "Ann", "Bert" and French "j'ai" no
# longer remove whole passages. None of these acronyms existed before 1945.
_ACRONYMS = "|(?:AI|ML|LLM|GPT|NLP|ANN|CNN|RNN|LSTM|BERT|SVM)s?"
if _ACRONYMS not in RISKS["ml"]:
    raise RuntimeError("The ml rule changed; update the v0.2 acronym split.")
# v0.2 policy (docs/protocol.md): statistical estimation, numerical optimization,
# control theory, cybernetics and evolutionary computation are excluded. Modern
# reference text names them directly, so they get a rule of their own.
ESTIMATION = (
    r"\b(?:maximum[- ]likelihood|likelihood (?:function|ratio|equation)s?|log[- ]likelihood"
    r"|estimators?|unbiased (?:estimat\w*|statistics?)|estimat\w* (?:the |of )?(?:parameters?|coefficients?|population)"
    r"|sample (?:mean|variance) (?:is|as)|linear models?|generali[sz]ed linear|logistic (?:function|regression|curve|map)"
    r"|softmax|cross[- ]entropy|kullback|newton'?s method|newton[- ]raphson|method of newton"
    r"|iterative (?:method|procedure|scheme|improvement|algorithm)s?|fixed[- ]point iteration"
    r"|converges? quadratically|line search|simulated annealing|hill[- ]climbing"
    r"|linear programming|simplex (?:method|algorithm)|dynamic programming|optimal control|control theory"
    r"|feedback (?:control|loops?|systems?|mechanisms?)|servo\w*|governors? of (?:an|the) engine"
    r"|centrifugal governors?|kalman|wiener filter|adaline|hebb\w*|genetic (?:algorithm|programming)s?"
    r"|evolutionary (?:algorithm|computation|programming|strateg)\w*|fitness function"
    r"|dummy variables?|covariates?|explanatory variables?|response variables?|predictors?)\b"
)
# v0.2 also narrows three spellings that removed whole passages for nothing:
# the insect order Neuroptera, "our nearest neighbour" in novels, and the Dutch
# verb "hebben" or the French name "Servoz".
_NARROW = {
    "ml": [(r"|neuro\w*|", r"|(?!neuropter)neuro\w*|")],
    "method": [
        (
            r"|nearest neighbou?rs?|",
            r"|nearest[- ]neighbou?rs? (?:rule|method|classif\w*|algorithm|search|interpolation)|",
        )
    ],
}
_NARROW_ESTIMATION = [
    (r"|servo\w*|", r"|servo(?:s|[- ]?mechanisms?|[- ]?motors?|[- ]?control\w*)?|"),
    (r"|hebb\w*|", r"|hebb(?:ian|'s)?|"),
]


def _narrow(pattern, pairs):
    for old, new in pairs:
        if old not in pattern:
            raise RuntimeError(f"A rule changed; update the v0.2 narrowing of {old}.")
        pattern = pattern.replace(old, new)
    return pattern


RULES_V2 = {
    **RULES,
    "ml": re.compile(
        _narrow(RISKS["ml"].replace(_ACRONYMS, ""), _NARROW["ml"]), re.IGNORECASE
    ),
    "method": re.compile(_narrow(RISKS["method"], _NARROW["method"]), re.IGNORECASE),
    "estimation": re.compile(_narrow(ESTIMATION, _NARROW_ESTIMATION), re.IGNORECASE),
}
# v0.2 biology: evolution and heredity stay, the nervous system, behaviour and
# learning go. Applied only to biology books, where these words mean what they
# say; in a novel "nervous" and "habit" are ordinary English.
BIOLOGY_MIND = re.compile(
    r"\b(?:brains?|cerebr\w*|cerebell\w*|cortex|cortical|nerv\w*|neur\w*|gangli\w*"
    r"|spinal|medulla|reflex\w*|instinct\w*|intelligen\w*|learn(?:s|t|ed|ing)? (?:to|by|from)"
    r"|habits? of|memor(?:y|ies) of|conscious\w*|sensation\w*|sense[- ]organs?"
    r"|(?:animal|its|their) minds?|mental\w*|psych\w*|behaviou?r\w*|imitat\w*"
    r"|by experience|power of reasoning)\b",
    re.IGNORECASE,
)
ACRONYMS = re.compile(r"\b(?:AI|ML|LLM|GPT|NLP|ANN|CNN|RNN|LSTM|BERT|SVM)s?\b")
# Initials such as "A. I. Smith" or "M. L. Jones" are names, not abbreviations.
ABBREV_V2 = re.compile(r"\b(?:A\s*\.\s*I\.|M\s*\.\s*L\.)(?!\s*(?:[A-Z]\.|[A-Z][a-z]))")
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


# Standard notation from modern texts: sets, logic, order, analysis, algebra.
MATH_COMMANDS_V2 = MATH_COMMANDS | {
    "mathbb", "mathcal", "mathscr", "mathfrak", "mathsf", "boldsymbol", "subseteq",
    "supseteq", "supset", "subsetneq", "supsetneq", "setminus", "emptyset", "varnothing",
    "notin", "ni", "bigcup", "bigcap", "bigoplus", "bigotimes", "bigvee", "bigwedge",
    "mid", "nmid", "land", "lor", "neg", "lnot", "wedge", "vee", "ast", "star", "oplus",
    "otimes", "odot", "ominus", "sup", "inf", "liminf", "limsup", "arg", "deg", "det",
    "dim", "ker", "gcd", "hom", "Pr", "preceq", "succeq", "prec", "succ", "preccurlyeq",
    "succcurlyeq", "ll", "gg", "leqslant", "geqslant", "nless", "ngtr", "nleq", "ngeq",
    "pmod", "bmod", "mod", "ell", "hbar", "aleph", "Re", "Im", "lfloor", "rfloor",
    "lceil", "rceil", "langle", "rangle", "vdash", "dashv", "models", "top", "bot",
    "mapsto", "to", "gets", "longrightarrow", "longleftarrow", "Longrightarrow",
    "Longleftrightarrow", "leftarrow", "Leftarrow", "uparrow", "downarrow", "hookrightarrow",
    "twoheadrightarrow", "cong", "simeq", "asymp", "doteq", "triangleq", "cdots", "vdots",
    "ddots", "hat", "bar", "tilde", "vec", "dot", "ddot", "overline", "underline",
    "widehat", "widetilde", "overrightarrow", "prime", "complement", "Lambda", "Xi",
    "Upsilon", "Psi", "vartheta", "varrho", "varsigma", "iota", "upsilon", "operatorname",
    "bullet", "diamond", "Box", "square", "blacksquare", "dagger", "ddagger", "S", "P",
    "lbrack", "rbrack", "backslash", "wp", "Diamond", "lim", "nexists", "nsubseteq",
    "sqrt", "frac", "binom", "choose", "text", "mathrm", "mathit", "mathbf", "circ",
}

DASH = str.maketrans({c: "-" for c in "‐‑‒–—−"})


def reason(text, profile="v0.1", domain=None):
    if profile != "v0.1":
        # Command names are markup, not text: \footnote must not read as an editorial note.
        text = re.sub(r"\\[A-Za-z]+\*?", " ", text)
    s = " ".join(
        unicodedata.normalize("NFKC", text.replace("³", "^3")).translate(DASH).split()
    )
    if profile == "v0.1":
        if ABBREV.search(s):
            return "ml"
        return next((name for name, rule in RULES.items() if rule.search(s)), None)
    letters = [c for c in s if c.isalpha()]
    shouting = letters and sum(c.isupper() for c in letters) > 0.5 * len(letters)
    # In capitals, "SALLY ANN" is a heading, not an acronym; such lines never
    # reach a split, but a match would also drop the paragraphs around them.
    if not shouting and (ACRONYMS.search(s) or ABBREV_V2.search(s)):
        return "ml"
    found = next((name for name, rule in RULES_V2.items() if rule.search(s)), None)
    if found is None and domain == "biology" and BIOLOGY_MIND.search(s):
        return "biology_mind"
    return found


def paragraphs(text, tex, profile="v0.1"):
    text = text.replace("\xad", "").replace("\ufeff", "")
    if tex and profile != "v0.1":
        text = texnorm.normalize_range(text)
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


def extract(text, tex, profile="v0.1"):
    s = " ".join(text.split())
    if tex and profile != "v0.1":
        s = texnorm.normalize_paragraph(s)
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
            c not in (MATH_COMMANDS if profile == "v0.1" else MATH_COMMANDS_V2)
            for c in re.findall(r"\\([a-zA-Z]+)", s)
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
        s = s.replace("£DOLLAR£", "$").replace("£AMP£", "&")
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
    # v0.2 allows brackets and asterisks inside formulas: [a, b], \sqrt[n]{x}, $G * H$.
    outside = s if profile == "v0.1" else re.sub(r"\$[^$]*\$", "$", s)
    if re.search(
        r"\b(?:[0-9]+ (?:ECLECTIC SERIES|READER)|(?:a|b|c)\s*[-+*/]\s*=)|\[|\]|[_]{2,}|\u00c2\s|â€|\*|[+\-]{3,}",
        outside,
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
