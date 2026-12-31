import math
import os
import time
from contextlib import nullcontext

import torch
from torch.nn import functional as F

from .corpus import digest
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
    return F.cross_entropy(model(x).flatten(0, 1).float(), y.flatten())


def autocast(cfg, device):
    """bf16 autocast for GPUs with bf16 tensor cores; the default stays fp32."""
    if cfg.get("precision", "fp32") == "bf16":
        return torch.autocast(device_type=device, dtype=torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def evaluate(model, val, cfg, device):
    model.eval()
    rng = torch.Generator().manual_seed(0)
    with autocast(cfg, device):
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
    config,
    train_set,
    val,
    run,
    fingerprints,
    device,
    resume=False,
    stop_after=None,
    extend_from=None,
):
    cfg = config["training"]
    seed = config["experiment"]["seed"]
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = Genesis(**config["model"]).to(device)
    params = list(model.parameters())
    fast = cfg.get("precision", "fp32") == "bf16" and device == "cuda"
    if fast:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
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
        fused=fast,
    )
    checkpoint = run / "latest.pt"
    start = offset = 0
    parent = None
    if resume and extend_from is not None:
        raise ValueError("Choose resume or extend_from, not both.")
    if resume or extend_from is not None:
        source = checkpoint if resume else extend_from
        state = torch.load(source, map_location="cpu", weights_only=True)
        old = state["config"]
        if state["files"] != fingerprints or old["model"] != config["model"]:
            raise ValueError("Model configuration or tokenized data changed.")
        if resume:
            if old != config:
                raise ValueError("Checkpoint configuration changed.")
            start = state["step"]
            offset = state.get("schedule_start", 0)
            parent = state.get("parent_sha256")
        else:
            if (
                old["experiment"] != config["experiment"]
                or old["corpus"] != config["corpus"]
            ):
                raise ValueError("Experiment or corpus changed.")
            if old["training"]["weight_decay"] != cfg["weight_decay"]:
                raise ValueError("Cannot change optimizer weight decay.")
            start = offset = state["step"]
            parent = digest(source)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        del state
    if not resume:
        run.mkdir(parents=True, exist_ok=False)
    # The compiled wrapper shares weights with model; checkpoints keep plain keys.
    forward = torch.compile(model) if cfg.get("compile", False) else model

    end = offset + cfg["steps"]
    if stop_after is not None:
        end = min(end, start + stop_after)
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
        lr = learning_rate(step - offset, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for _ in range(cfg["accumulation"]):
            x, y = train_set.sample(cfg["batch_size"], rng, device)
            with autocast(cfg, device):
                value = loss(forward, x, y) / cfg["accumulation"]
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
            score = evaluate(forward, val, cfg, device)
            print(f"validation loss {score:.4f}", flush=True)
            save_checkpoint(
                checkpoint,
                {
                    "step": done,
                    "schedule_start": offset,
                    "parent_sha256": parent,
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
