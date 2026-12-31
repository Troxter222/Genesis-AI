"""Check an experiment configuration without loading any training data."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Reviewed corpora: directory -> (source list, approved snapshot). The pilot
# config predates the keys, so v0.1 accepts them missing.
CORPORA = {
    "dataset/approved": (None, None),
    "dataset/v0.2": ("tools/corpus/sources-v0.2.json", "tools/corpus/approved-v0.2.json"),
}


def validate(config):
    experiment = config["experiment"]
    if experiment["random_init"] is not True:
        raise ValueError("The experiment requires random initial weights.")
    corpus = config["corpus"]
    if corpus["directory"] not in CORPORA:
        raise ValueError(f"The corpus must be one of {sorted(CORPORA)}.")
    if (corpus.get("sources"), corpus.get("snapshot")) != CORPORA[corpus["directory"]]:
        raise ValueError("Each corpus pins its own source list and snapshot.")
    model = config["model"]
    for key in ("vocab_size", "width", "heads", "layers", "context", "ffn"):
        if type(model[key]) is not int or model[key] <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    if model["width"] % model["heads"]:
        raise ValueError(
            "Model width must be divisible by the number of attention heads."
        )
    if (model["width"] // model["heads"]) % 2:
        raise ValueError("RoPE requires an even head dimension.")
    if model["vocab_size"] < 259:
        raise ValueError("The tokenizer needs 256 bytes and three special tokens.")
    training = config["training"]
    for key in ("steps", "batch_size", "accumulation", "eval_interval", "eval_batches"):
        if type(training[key]) is not int or training[key] <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    if training.get("precision", "fp32") not in ("fp32", "bf16"):
        raise ValueError("precision must be fp32 or bf16.")
    if type(training.get("compile", False)) is not bool:
        raise ValueError("compile must be true or false.")
    if training["clip"] <= 0 or training["weight_decay"] < 0:
        raise ValueError("Invalid gradient clipping or weight decay.")
    if (
        not 0 <= training["warmup"] < 1
        or not 0 < training["min_lr"] <= training["learning_rate"]
    ):
        raise ValueError("Invalid learning rate schedule.")


def load_config(path=ROOT / "configs/pilot.toml"):
    with path.open("rb") as file:
        config = tomllib.load(file)
    validate(config)
    return config
