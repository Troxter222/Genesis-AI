"""Score a checkpoint on the frozen Genesis benchmark.

Choice tasks compare the total log probability of each ending after the same
prompt; the first listed ending is correct. The normalized accuracy divides each
total by the ending's UTF-8 length first, which removes most of the preference
for short endings and does not depend on the tokenizer. Generation tasks decode greedily
and compare the first integer written with the answer. Chance is the expected
choice accuracy of a uniform guess; generation has no chance level.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import torch

from generate import load_model
from genesis.config import ROOT
from genesis.corpus import digest

TASKS = ROOT / "benchmark/genesis-bench-v1.jsonl"
# Pinned after generation. A different file is a different benchmark.
PINNED = "2eed1b2cbb1133fcbca4b2e1f8b1635f6c592794b83717cb8aadd3fc38032197"
MAX_NEW = 12
NUMBER = re.compile(r"-?\d+")


def load_tasks(path=TASKS, pinned=PINNED):
    if pinned != "PENDING" and digest(path) != pinned:
        raise ValueError(f"{path} differs from the frozen benchmark.")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@torch.inference_mode()
def choose(model, tok, item, device):
    prefix = tok.encode(item["prompt"], bos=True)
    endings = [tok.encode(c) for c in item["choices"]]
    rows = [torch.tensor(prefix + e) for e in endings]
    batch = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True).to(device)
    logp = model(batch[:, :-1]).float().log_softmax(-1)
    scores = []
    for n, e in enumerate(endings):
        start = len(prefix) - 1
        positions = torch.arange(start, start + len(e), device=device)
        scores.append(logp[n, positions, torch.tensor(e, device=device)].sum().item())
    return scores


@torch.inference_mode()
def generate(model, tok, item, device):
    ids = tok.encode(item["prompt"], bos=True)
    out = []
    for _ in range(MAX_NEW):
        logits = model(torch.tensor([ids[-model.context :]], device=device))[0, -1]
        logits[:2] = -torch.inf
        token = logits.argmax().item()
        if token == tok.eos_id:
            break
        out.append(token)
        ids.append(token)
        if "\n" in tok.decode(out):
            break
    return tok.decode(out).split("\n")[0]


def score(checkpoint, tokenizer, device, tasks=TASKS):
    model, tok = load_model(checkpoint, tokenizer)
    model.to(device)
    items = load_tasks(tasks)
    totals = defaultdict(lambda: [0, 0, 0.0, 0])
    records = []
    for item in items:
        if item["mode"] == "choice":
            scores = choose(model, tok, item, device)
            correct = max(range(len(scores)), key=scores.__getitem__) == 0
            norm = [v / len(c.encode()) for v, c in zip(scores, item["choices"], strict=True)]
            normalized = max(range(len(norm)), key=norm.__getitem__) == 0
            chance = 1 / len(scores)
            records.append(
                {"id": item["id"], "correct": correct, "correct_norm": normalized, "scores": scores}
            )
        else:
            text = generate(model, tok, item, device)
            found = NUMBER.search(text)
            correct = found is not None and found.group() == item["answer"]
            normalized = correct
            chance = 0.0
            records.append({"id": item["id"], "correct": correct, "output": text})
        for key in (f"{item['category']}/{item['mode']}", f"all/{item['mode']}"):
            t = totals[key]
            t[0] += correct
            t[1] += 1
            t[2] += chance
            t[3] += normalized
    summary = {
        key: {"correct": c, "tasks": n, "accuracy": c / n, "accuracy_norm": cn / n, "chance": ch / n}
        for key, (c, n, ch, cn) in sorted(totals.items())
    }
    return {
        "checkpoint_sha256": digest(checkpoint),
        "tasks_sha256": digest(tasks),
        "summary": summary,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    result = score(args.checkpoint, args.tokenizer, args.device)
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
