"""Report benchmark tasks that occur verbatim in a training corpus.

Keys and text are compared in lower case with spaces and tabs removed, so
"17 + 3 = 20" in a book matches the key "17+3=20". A key inside a longer
number also matches; that errs towards reporting. Pass every training folder
that a model saw. Any future generated exercises must report zero matches.
"""

import argparse
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from genesis.config import ROOT

from .score import TASKS, load_tasks


def normalize(text):
    return "".join(text.lower().split())


def keys(tasks=TASKS):
    """Every scored task and solved example key, normalized."""
    out = set()
    for item in load_tasks(tasks):
        out.add(normalize(item["key"]))
        out.update(normalize(k) for k in item.get("shots", []))
    return out


def matches(folders, wanted):
    files = sorted(str(p) for folder in folders for p in Path(folder).rglob("*.txt"))
    with tempfile.NamedTemporaryFile("w", suffix=".keys", encoding="utf-8") as f:
        f.write("\n".join(sorted(wanted)) + "\n")
        f.flush()
        cat = subprocess.Popen(["cat", *files], stdout=subprocess.PIPE)
        strip = subprocess.Popen(["tr", "-d", " \t\r"], stdin=cat.stdout, stdout=subprocess.PIPE)
        lower = subprocess.Popen(["tr", "A-Z", "a-z"], stdin=strip.stdout, stdout=subprocess.PIPE)
        found = subprocess.run(
            ["grep", "-F", "-o", "-f", f.name],
            stdin=lower.stdout,
            capture_output=True,
            env={"LC_ALL": "C"},
        )
    if found.returncode not in (0, 1):
        raise RuntimeError(found.stderr.decode())
    return Counter(found.stdout.decode("utf-8", "replace").split("\n")[:-1]), len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folders",
        nargs="*",
        type=Path,
        default=[ROOT / "dataset/approved/train", ROOT / "dataset/v0.2/train"],
    )
    args = parser.parse_args()
    found, count = matches(args.folders, keys())
    print(json.dumps({"files": count, "keys": len(keys()), "matches": found}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
