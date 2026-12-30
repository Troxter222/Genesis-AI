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
    for key in ("vocab_size", "width", "heads", "layers", "context"):
        if type(model[key]) is not int or model[key] <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    if model["width"] % model["heads"]:
        raise ValueError("Model width must be divisible by the number of attention heads.")


def main():
    with (ROOT / "configs/pilot.toml").open("rb") as file:
        config = tomllib.load(file)
    validate(config)
    print(f"{config['experiment']['name']} — valid configuration")


if __name__ == "__main__":
    main()
