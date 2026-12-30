"""Continue a prompt using a local Genesis checkpoint."""

import argparse
from pathlib import Path

import torch

from genesis.config import ROOT
from genesis.corpus import digest
from genesis.model import Genesis
from genesis.tokenizer import GenesisTokenizer


@torch.inference_mode()
def complete(checkpoint, tokenizer_path, prompt, max_tokens):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if digest(tokenizer_path) != state["files"]["tokenizer.json"]:
        raise ValueError("This tokenizer does not match the checkpoint.")
    tokenizer = GenesisTokenizer.load(tokenizer_path)
    model = Genesis(**state["config"]["model"])
    model.load_state_dict(state["model"])
    model.eval()
    ids = tokenizer.encode(prompt, bos=True)
    for _ in range(max_tokens):
        scores = model(torch.tensor([ids[-model.context :]]))[0, -1]
        scores[:2] = -torch.inf
        token = scores.argmax().item()
        if token == tokenizer.eos_id:
            break
        ids.append(token)
    return tokenizer.decode(ids)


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
    args = parser.parse_args()
    print(complete(args.checkpoint, args.tokenizer, args.prompt, args.max_tokens))
