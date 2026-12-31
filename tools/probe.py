"""Fixed, exploratory checks for repetition and basic arithmetic."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from generate import load_model
from genesis.config import ROOT
from genesis.corpus import digest
from genesis.decoding import Sampling, continuation

PROMPTS = [
    "The sum of two consecutive odd numbers is",
    "The area of a rectangle is",
    "If the radius of a circle is doubled,",
    "Two plus two equals",
    "The difference between a square and a rectangle is",
    "If all the premises are true,",
    "When a beam of light passes through glass,",
    "The motion of the earth around the sun",
    "The distance between the two stars",
    "At the end of the road there was",
    "When I opened the letter,",
    "She looked across the river and",
]


def repeat_rate(ids):
    grams = list(zip(ids, ids[1:], ids[2:], ids[3:], strict=False))
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


@torch.inference_mode()
def arithmetic(model, tokenizer):
    # Both choices always have two digits. Neither answer gets a length advantage.
    rows = []
    for a in range(15, 25):
        for b in range(1, 6):
            for op in ("+", "-"):
                for answer in (a + b, a - b):
                    prefix = tokenizer.encode(f"{a} {op} {b} =", bos=True)
                    suffix = tokenizer.encode(f" {answer}.")
                    rows.append((prefix, suffix))
    scores = []
    for i in range(0, len(rows), 32):
        batch = rows[i : i + 32]
        sequences = [p + s for p, s in batch]
        padded = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(seq) for seq in sequences], batch_first=True
        )
        log_probs = model(padded[:, :-1]).log_softmax(-1)
        for n, (prefix, suffix) in enumerate(batch):
            start = len(prefix) - 1
            scores.append(
                sum(log_probs[n, start + j, tid].item() for j, tid in enumerate(suffix))
            )
    # [operand pair, sign, candidate answer]
    matrix = torch.tensor(scores, dtype=torch.float64).view(-1, 2, 2)
    plus = matrix[:, 0, 0] > matrix[:, 0, 1]
    minus = matrix[:, 1, 1] > matrix[:, 1, 0]
    return {
        "pairs": len(plus),
        "plus_correct": plus.sum().item(),
        "minus_correct": minus.sum().item(),
        "both_correct": (plus & minus).sum().item(),
    }


def probe(checkpoint, tokenizer=ROOT / "tokenized/pilot/tokenizer.json"):
    model, tok = load_model(checkpoint, tokenizer)
    result = {"sha256": digest(checkpoint), "arithmetic": arithmetic(model, tok)}
    for method, settings in [
        ("greedy", Sampling()),
        (
            "sampled",
            Sampling(temperature=0.75, top_k=40, top_p=0.9, repetition_penalty=1.1),
        ),
    ]:
        samples = []
        for prompt in PROMPTS:
            ids = continuation(model, tok, prompt, 64, settings)
            samples.append(
                {
                    "prompt": prompt,
                    "continuation": tok.decode(ids),
                    "tokens": len(ids),
                    "repeated_4grams": repeat_rate(ids),
                }
            )
        result[method] = {
            "settings": asdict(settings),
            "mean_repeated_4grams": sum(s["repeated_4grams"] for s in samples)
            / len(samples),
            "samples": samples,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--tokenizer", type=Path, default=ROOT / "tokenized/pilot/tokenizer.json"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(probe(args.checkpoint, args.tokenizer), indent=2, ensure_ascii=False))
