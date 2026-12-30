import math
import os
import time

import torch
from torch.nn import functional as F

from .model import Genesis


def learning_rate(step, cfg):
    total = cfg["steps"]
    warmup = round(total * cfg["warmup"])
    peak = cfg["learning_rate"]
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup - 1)
    return (
        cfg["min_lr"] + (peak - cfg["min_lr"]) * (1 + math.cos(math.pi * progress)) / 2
    )


def loss(model, x, y):
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())


@torch.no_grad()
def evaluate(model, val, cfg, device):
    model.eval()
    rng = torch.Generator().manual_seed(0)
    values = [
        loss(model, *val.sample(cfg["batch_size"], rng, device))
        for _ in range(cfg["eval_batches"])
    ]
    model.train()
    return torch.stack(values).mean().item()


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def train(
    config, train_set, val, run, fingerprints, device, resume=False, stop_after=None
):
    cfg = config["training"]
    seed = config["experiment"]["seed"]
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = Genesis(**config["model"]).to(device)
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for p in params if p.ndim > 1],
                "weight_decay": cfg["weight_decay"],
            },
            {"params": [p for p in params if p.ndim == 1], "weight_decay": 0.0},
        ],
        lr=cfg["learning_rate"],
        betas=(0.9, 0.95),
    )
    checkpoint = run / "latest.pt"
    start = 0
    if resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["config"] != config or state["files"] != fingerprints:
            raise ValueError("Checkpoint configuration or tokenized data changed.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        start = state["step"]
        del state
    else:
        run.mkdir(parents=True, exist_ok=False)

    end = cfg["steps"] if stop_after is None else min(cfg["steps"], start + stop_after)
    tokens = cfg["batch_size"] * cfg["accumulation"] * model.context
    print(
        f"{device} | {sum(p.numel() for p in params):,} parameters | {tokens} tokens/update"
    )
    if start == end:
        print("Schedule complete.")
        return
    since = time.monotonic()
    previous = start
    for step in range(start, end):
        lr = learning_rate(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for _ in range(cfg["accumulation"]):
            x, y = train_set.sample(cfg["batch_size"], rng, device)
            value = loss(model, x, y) / cfg["accumulation"]
            value.backward()
            total += value.detach()
        torch.nn.utils.clip_grad_norm_(params, cfg["clip"], error_if_nonfinite=True)
        optimizer.step()
        done = step + 1
        if (
            done == 1
            or done % 10 == 0
            or done == end
            or done % cfg["eval_interval"] == 0
        ):
            current = total.item()
            speed = tokens * (done - previous) / (time.monotonic() - since)
            print(
                f"step {done} | loss {current:.4f} | lr {lr:.3g} | {speed:.0f} tokens/s",
                flush=True,
            )
            previous = done
            since = time.monotonic()
        if done % cfg["eval_interval"] == 0 or done == end:
            score = evaluate(model, val, cfg, device)
            print(f"validation loss {score:.4f}", flush=True)
            save_checkpoint(
                checkpoint,
                {
                    "step": done,
                    "config": config,
                    "files": fingerprints,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "rng": rng.get_state(),
                    "val_loss": score,
                },
            )
            since = time.monotonic()
    if device == "cuda":
        print(
            f"Peak CUDA allocation: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB"
        )
