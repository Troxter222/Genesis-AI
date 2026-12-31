"""Generate the frozen Genesis benchmark from a fixed seed.

Run once to create benchmark/genesis-bench-v1.jsonl. The scorer refuses a file
whose SHA-256 differs from the pinned value, so the tasks cannot drift. Sums of
cubes are left out: the protocol reserves them for its own held-out test.
"""

import argparse
import json
import random
from pathlib import Path

from genesis.config import ROOT

OUTPUT = ROOT / "benchmark/genesis-bench-v1.jsonl"
PER_CATEGORY = 80
GENERATED = 40
# Invented nouns keep the logic tasks free of world knowledge.
NOUNS = [
    "wug", "blicket", "dax", "fep", "zorb", "glim", "toma", "kiv", "pell", "rask",
    "snib", "vorn", "yeb", "quill", "trop", "mib", "gorp", "lume", "nask", "frib",
]
ADJECTIVES = [
    "red", "heavy", "round", "sweet", "cold", "hollow", "bright", "smooth",
    "sharp", "soft", "loud", "wet", "green", "thin", "warm", "bitter",
]
VARIABLES = ["a", "b", "x", "y", "m", "p"]
# Keys that tools.bench.contamination found verbatim in the v0.1 and v0.2
# training text. They are treated as used, so no task repeats a book.
EXCLUDED = {"1,2,3,5,8,13", "14×6=84", "1,3,9,27,81,243", "23-16=7"}


def unique(values, count, rng, fill):
    """Return count distinct choices: values first, then fill() until full."""
    out = []
    for v in values:
        if v not in out:
            out.append(v)
    while len(out) < count:
        v = fill(rng)
        if v not in out:
            out.append(v)
    return out[:count]


def number_choices(answer, rng, extra=()):
    near = [answer + 1, answer - 1, answer + 10, *extra]
    near = [v for v in near if v >= 0 and v != answer]
    rng.shuffle(near)
    return unique([answer, *near], 4, rng, lambda r: answer + r.randint(-20, 20))


def near_choices(answer, rng):
    """Three wrong values within three of the answer, so size gives no hint."""
    near = [v for v in range(answer - 3, answer + 4) if v > 0 and v != answer]
    return [answer, *rng.sample(near, 3)]


def arithmetic(rng, count=PER_CATEGORY):
    ops = ["add", "sub", "mul"]
    formats = ["spaced", "compact", "words", "sentence"]
    for i in range(count):
        op, form = ops[i % 3], formats[(i // 3) % 4]
        if op == "mul":
            a, b = rng.randint(13, 39), rng.randint(3, 9)
            c, wrong = a * b, [a + b, a * (b + 1)]
        else:
            a, b = rng.randint(20, 99), rng.randint(2, 19)
            c = a + b if op == "add" else a - b
            wrong = [a - b if op == "add" else a + b]
        sign = {"add": "+", "sub": "-", "mul": "×"}[op]
        word = {"add": "plus", "sub": "minus", "mul": "times"}[op]
        prompt = {
            "spaced": f"{a} {sign} {b} =",
            "compact": f"{a}{sign}{b}=",
            "words": f"{a} {word} {b} is",
            "sentence": {
                "add": f"The sum of {a} and {b} is",
                "sub": f"If {b} is taken from {a}, the remainder is",
                "mul": f"The product of {a} and {b} is",
            }[op],
        }[form]
        space = "" if form == "compact" else " "
        choices = [f"{space}{v}." for v in number_choices(c, rng, wrong)]
        yield {
            "family": f"{op}-{form}",
            "prompt": prompt,
            "choices": choices,
            "key": f"{a}{sign}{b}={c}",
        }


def equations(rng, count=PER_CATEGORY):
    for i in range(count):
        x, p = rng.randint(2, 15), rng.randint(2, 9)
        q = rng.randint(1, 30)
        if i % 2:
            r = p * x + q
            prompt = f"If {p}x + {q} = {r}, then x ="
            key = f"{p}x+{q}={r}"
            family = "linear-plus"
        else:
            q = rng.randint(1, p * x - 1)
            r = p * x - q
            prompt = f"If {p}x - {q} = {r}, then x ="
            key = f"{p}x-{q}={r}"
            family = "linear-minus"
        yield {
            "family": family,
            "prompt": prompt,
            "choices": [f" {v}." for v in near_choices(x, rng)],
            "key": key,
        }


def sequence_terms(kind, rng):
    if kind == "arithmetic":
        a, d = rng.randint(1, 30), rng.randint(2, 11)
        return [a + d * k for k in range(6)]
    if kind == "geometric":
        # A first term that is a power of the ratio gives the textbook powers.
        a, r = rng.choice([5, 6, 7, 9, 10, 11, 12]), rng.choice([2, 3, 4])
        if a == 9 and r == 3:
            a = 10
        return [a * r**k for k in range(6)]
    if kind == "squares":
        s, b = rng.randint(1, 6), rng.randint(0, 9)
        return [(s + k) ** 2 + b for k in range(6)]
    if kind == "triangular":
        s, b = rng.randint(1, 12), rng.randint(0, 9)
        if s == 1 and b == 0:
            b = 1  # 1, 3, 6, 10, 15 is the textbook series
        return [(s + k) * (s + k + 1) // 2 + b for k in range(6)]
    # Two consecutive Fibonacci numbers would start the textbook series.
    a, b = rng.randint(1, 9), rng.randint(1, 9)
    while (a, b) in {(1, 1), (1, 2), (2, 3), (3, 5), (5, 8)}:
        b += 1
    terms = [a, b]
    while len(terms) < 6:
        terms.append(terms[-1] + terms[-2])
    return terms


def sequences(rng, count=PER_CATEGORY):
    kinds = ["arithmetic", "geometric", "squares", "triangular", "fibonacci"]
    for i in range(count):
        kind = kinds[i % 5]
        terms = sequence_terms(kind, rng)
        shown, answer = terms[:5], terms[5]
        step = shown[-1] - shown[-2]
        yield {
            "family": kind,
            "prompt": f"The next number in the series {', '.join(map(str, shown))} is",
            "choices": [f" {v}." for v in number_choices(answer, rng, [shown[-1] + step])],
            "key": ",".join(map(str, terms)),
        }


def simplification(rng, count=PER_CATEGORY):
    for i in range(count):
        v, w = rng.sample(VARIABLES, 2)
        kind = i % 4
        if kind == 0:
            m, n = rng.randint(2, 9), rng.randint(2, 9)
            prompt = f"{m}{v} + {n}{v} ="
            right, wrong = f"{m + n}{v}", [f"{m * n}{v}", f"{m + n}{v}^2", f"{m + n + 1}{v}"]
        elif kind == 1:
            m, k = rng.randint(2, 9), rng.randint(2, 9)
            prompt = f"{m}({v} + {k}) ="
            right = f"{m}{v} + {m * k}"
            wrong = [f"{m}{v} + {k}", f"{m + k}{v}", f"{m}{v} + {m + k}"]
        elif kind == 2:
            k = rng.randint(2, 12)
            prompt = f"({v} + {k})({v} - {k}) ="
            right = f"{v}^2 - {k * k}"
            wrong = [f"{v}^2 + {k * k}", f"{v}^2 - {2 * k}", f"{v}^2 - {k}"]
        else:
            m, n, k = rng.randint(2, 9), rng.randint(2, 9), rng.randint(2, 9)
            prompt = f"{m}{v} + {n}{w} + {k}{v} ="
            right = f"{m + k}{v} + {n}{w}"
            # Every ending keeps the untouched term, so copying it gives no hint.
            pool = sorted({m * k, m + k + 1, m + k - 1, m + k + 2, m + n + k} - {m + k})
            wrong = [f"{c}{v} + {n}{w}" for c in rng.sample(pool, 3)]
        # Small numbers can make two endings equal (2 x 2 = 2 + 2); skip those.
        wrong = [x for x in dict.fromkeys(wrong) if x != right]
        if len(wrong) < 3:
            continue
        yield {
            "family": ["collect", "distribute", "difference-of-squares", "two-terms"][kind],
            "prompt": prompt,
            "choices": [f" {c}." for c in [right, *wrong]],
            "key": (prompt + right).replace(" ", ""),
        }


def logic(rng, count=PER_CATEGORY):
    # Half of each family needs "not" in the right answer, so a model that
    # merely prefers or avoids "not" scores at chance.
    for i in range(count):
        a, b = rng.sample(NOUNS, 2)
        p, q = rng.sample(ADJECTIVES, 2)
        kind, negated = i % 4, (i // 4) % 2
        if kind == 0:
            quantifier = "No" if negated else "All"
            prompt = f"{quantifier} {a}s are {p}. Every {b} is a {a}. Therefore every {b} is"
            right, wrong = f"not {p}", p
            family = "syllogism"
        elif kind == 1:
            consequent = f"not {q}" if negated else q
            prompt = f"If a {a} is {p}, it is {consequent}. This {a} is {p}. Therefore it is"
            right, wrong = consequent, (q if negated else f"not {q}")
            family = "modus-ponens"
        elif kind == 2:
            antecedent = f"not {p}" if negated else p
            prompt = f"If a {a} is {antecedent}, it is {q}. This {a} is not {q}. Therefore it is"
            right, wrong = (p if negated else f"not {p}"), antecedent
            family = "modus-tollens"
        else:
            # Each alternative appears once, so word frequency gives no hint.
            first = (i // 4) % 2 == 0
            prompt = (
                f"Either the {a} is {p} or it is {q}. "
                f"It is not the {'first' if first else 'second'}. Therefore it is"
            )
            right, wrong = (q, p) if first else (p, q)
            family = "disjunctive"
        if kind == 0 and not negated:
            right, wrong = p, f"not {p}"
        yield {
            "family": family,
            "prompt": prompt,
            "choices": [f" {right}.", f" {wrong}."],
            "key": prompt,
        }


FORMULAS = {
    "linear": (lambda a, b: (lambda n: a * n + b), lambda a, b: f"{a}n + {b}"),
    "square-plus": (lambda a, b: (lambda n: n * n + a * b), lambda a, b: f"n^2 + {a * b}"),
    "scaled-square": (lambda a, b: (lambda n: a * n * n), lambda a, b: f"{a}n^2"),
    "pronic": (lambda a, b: (lambda n: n * (n + a + b)), lambda a, b: f"n(n + {a + b})"),
}


def formulas(rng, count=PER_CATEGORY):
    names = list(FORMULAS)
    for i in range(count):
        name = names[i % 4]
        a, b = rng.randint(2, 12), rng.randint(1, 9)
        f = FORMULAS[name][0](a, b)
        right = FORMULAS[name][1](a, b)
        values = [f(n) for n in range(1, 5)]
        # Distractors agree with the first value, so only the pattern decides.
        wrong = []
        for other in names:
            for a2 in range(2, 10):
                for b2 in range(1, 20):
                    g = FORMULAS[other][0](a2, b2)
                    text = FORMULAS[other][1](a2, b2)
                    if g(1) == values[0] and text != right and [g(n) for n in range(1, 5)] != values:
                        wrong.append(text)
        wrong = sorted(set(wrong))
        if len(wrong) < 3:
            continue
        choices = [right, *rng.sample(wrong, 3)]
        prompt = (
            f"When n is 1 the value is {values[0]}; when n is 2 it is {values[1]}; "
            f"when n is 3 it is {values[2]}; when n is 4 it is {values[3]}. "
            "In general the value is"
        )
        yield {
            "family": name,
            "prompt": prompt,
            "choices": [f" {c}." for c in choices],
            "key": ",".join(map(str, values)) + ":" + right.replace(" ", ""),
        }


def proofs(rng, count=PER_CATEGORY):
    for i in range(count):
        kind = i % 4
        if kind == 0:
            c = rng.randint(2, 40)
            b = c + rng.randint(2, 30)
            a = b + rng.randint(2, 30)
            # Both endings follow the same sign somewhere in the prompt, and the
            # unrelated fact comes last in half the tasks. Only the chain decides.
            if (i // 4) % 2:
                e = rng.randint(1, c - 1)
                chain, extra = f"{c} < {b} and {b} < {a}", f"{rng.randint(0, e - 1)} < {e}"
                tail, choices = f"{c} <", [f" {a}.", f" {e}."]
            else:
                d = a + rng.randint(2, 30)
                chain, extra = f"{a} > {b} and {b} > {c}", f"{d + rng.randint(2, 30)} > {d}"
                tail, choices = f"{a} >", [f" {c}.", f" {d}."]
            if (i // 8) % 2:
                prompt = f"Since {chain}, and {extra}, it follows that {tail}"
            else:
                prompt = f"We have {extra}. Since {chain}, it follows that {tail}"
            family = "transitivity"
        elif kind == 1:
            k = rng.randint(2, 7)
            m = k * rng.randint(2, 6)
            n = m * rng.randint(2, 9)
            j = next(x for x in rng.sample(range(2, 10), 8) if n % x)
            # The wrong divisor is named in the prompt as well, first or last.
            if (i // 8) % 2:
                facts = f"{n} is not divisible by {j}, {n} is divisible by {m}, and {m} is divisible by {k}"
            else:
                facts = f"{n} is divisible by {m}, {m} is divisible by {k}, and {n} is not divisible by {j}"
            prompt = f"{facts}. Therefore {n} is divisible by"
            choices = [f" {k}.", f" {j}."]
            family = "divisibility"
        elif kind == 2:
            a, b = rng.randint(10, 99), rng.randint(10, 99)
            right = "even" if (a + b) % 2 == 0 else "odd"
            wrong = "odd" if right == "even" else "even"
            pa = "even" if a % 2 == 0 else "odd"
            pb = "even" if b % 2 == 0 else "odd"
            prompt = f"Since {a} is {pa} and {b} is {pb}, their sum is"
            choices = [f" {right}.", f" {wrong}."]
            family = "parity"
        else:
            p, q = rng.randint(2, 30), rng.randint(2, 30)
            # The question ends in words, not "=", so copying after "=" gives no hint.
            if (i // 8) % 2:
                prompt = f"Let y = x + {q} and x = {p}. Then the difference y - x is"
            else:
                prompt = f"Let x = {p} and y = x + {q}. Then the difference y - x is"
            choices = [f" {q}.", f" {p}."] if p != q else [f" {q}.", f" {q + 1}."]
            family = "substitution"
        yield {"family": family, "prompt": prompt, "choices": choices, "key": prompt}


CATEGORIES = {
    "arithmetic": arithmetic,
    "equations": equations,
    "sequences": sequences,
    "simplification": simplification,
    "logic": logic,
    "formulas": formulas,
    "proofs": proofs,
}
# Free generation, scored by the first integer the model writes.
GENERATION = ["arithmetic", "equations", "sequences"]


def answer_of(item):
    return item["choices"][0].strip().rstrip(".")


def build(seed=20270101):
    rng = random.Random(seed)
    items, keys = [], set(EXCLUDED)
    for category, make in CATEGORIES.items():
        n = 0
        for item in make(rng):
            if item["key"] in keys:
                continue
            keys.add(item["key"])
            n += 1
            items.append({"id": f"{category}-{n:03d}", "category": category, "mode": "choice", **item})
    # Three solved examples fix the answer format. They come from a separate
    # draw and never repeat a scored task.
    for category in GENERATION:
        pool = [i for i in items if i["category"] == category and i["mode"] == "choice"]
        draw = CATEGORIES[category](random.Random(seed + 1), 10 * PER_CATEGORY)
        extra = [i for i in draw if i["key"] not in keys]
        for n, item in enumerate(pool[:GENERATED], 1):
            shots = rng.sample([s for s in extra if s["family"] == item["family"]], 3)
            context = "\n".join(f"{s['prompt']}{s['choices'][0]}" for s in shots)
            items.append({
                "id": f"{category}-gen-{n:03d}",
                "category": category,
                "mode": "generate",
                "family": item["family"],
                "prompt": f"{context}\n{item['prompt']}",
                "answer": answer_of(item),
                "key": item["key"],
                "shots": [s["key"] for s in shots],
            })
            keys.update(s["key"] for s in shots)
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    items = build()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Wrote {len(items)} tasks to {args.output}")


if __name__ == "__main__":
    main()
