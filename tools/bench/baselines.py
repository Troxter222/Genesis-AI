"""Score simple strategies that read no model, to show what needs no reasoning.

shortest: pick the shortest ending. overlap: pick the ending whose words and
numbers appear most often in the prompt. recent: pick the ending whose last
word or number appears latest in the prompt. follow: pick the ending whose
first word most recently followed the prompt's final word earlier in the
prompt, as in copying "c" from "b > c" after "a >". Ties count as misses.
"""

import json
import re
from collections import defaultdict

from .score import load_tasks

WORD = re.compile(r"[a-z]+|\d+")


def pick(values):
    best = max(values)
    return values.index(best) if values.count(best) == 1 else None


def strategies(item):
    prompt = WORD.findall(item["prompt"].lower())
    endings = [WORD.findall(c.lower()) for c in item["choices"]]
    def last_seen(ending):
        word = ending[-1] if ending else None
        return max((i for i, w in enumerate(prompt) if w == word), default=-1)

    def followed(ending):
        if not ending:
            return -1
        hits = [i for i in range(len(prompt) - 2) if prompt[i] == prompt[-1] and prompt[i + 1] == ending[0]]
        return max(hits, default=-1)

    return {
        "follow": pick([followed(e) for e in endings]),
        "recent": pick([last_seen(e) for e in endings]),
        "shortest": pick([-len(c) for c in item["choices"]]),
        "overlap": pick([sum(prompt.count(w) for w in e) for e in endings]),
    }


def main():
    totals = defaultdict(lambda: defaultdict(int))
    for item in load_tasks():
        if item["mode"] != "choice":
            continue
        for name, choice in strategies(item).items():
            for key in (item["category"], "all"):
                totals[key][name] += choice == 0
                totals[key]["tasks"] += name == "shortest"
    print(json.dumps(totals, indent=1))


if __name__ == "__main__":
    main()
