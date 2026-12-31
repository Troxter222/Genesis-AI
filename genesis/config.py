"""Check the pilot configuration without loading any training data."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def validate(config):
    experiment = config["experiment"]
    if experiment["random_init"] is not True:
        raise ValueError("The experiment requires random initial weights.")
    if config["corpus"]["directory"] != "dataset/approved":
        raise ValueError("Only dataset/approved is allowed.")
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
