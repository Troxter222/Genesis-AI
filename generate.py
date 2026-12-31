"""Continue a prompt using a local Genesis checkpoint."""

import argparse
from pathlib import Path

import torch

from genesis.config import ROOT
from genesis.corpus import digest
from genesis.decoding import Sampling, continuation
from genesis.model import Genesis
from genesis.tokenizer import GenesisTokenizer


def load_model(checkpoint, tokenizer_path):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if digest(tokenizer_path) != state["files"]["tokenizer.json"]:
        raise ValueError("This tokenizer does not match the checkpoint.")
    tokenizer = GenesisTokenizer.load(tokenizer_path)
    model = Genesis(**state["config"]["model"])
    model.load_state_dict(state["model"])
    return model.eval(), tokenizer


def complete(checkpoint, tokenizer_path, prompt, max_tokens, sampling=None):
    model, tokenizer = load_model(checkpoint, tokenizer_path)
    tokens = continuation(model, tokenizer, prompt, max_tokens, sampling or Sampling())
    return prompt + tokenizer.decode(tokens)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "runs/pilot/latest.pt"
    )
    parser.add_argument(
        "--tokenizer", type=Path, default=ROOT / "tokenized/pilot/tokenizer.json"
    )
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument(
        "--temperature", type=float, default=0, help="Zero keeps greedy decoding."
    )
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1)
    parser.add_argument("--repetition-penalty", type=float, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        sampler = Sampling(
            args.temperature, args.top_k, args.top_p, args.repetition_penalty, args.seed
        )
        print(
            complete(
                args.checkpoint, args.tokenizer, args.prompt, args.max_tokens, sampler
            )
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
