import json
import math
import os
import random

import torch

from data import add_plain, add_scratch, get_batch, load_splits, vocab
from model import GPT

device = (
    "cuda"
    if torch.cuda.is_available()
    else ("mps" if torch.backends.mps.is_available() else "cpu")
)

FORMATS = {"plain": add_plain, "scratch": add_scratch}

DEFAULT_CONFIG = {
    # experiment
    "task": "add",
    "format": "plain",
    "seed": 0,
    # model
    "block_size": 32,
    "n_embd": 128,
    "num_heads": 4,
    "n_layer": 4,
    "dropout": 0.0,
    "random_pos": False,
    # training
    "max_steps": 20000,
    "batch_size": 128,
    "max_lr": 1e-3,
    "min_lr": 1e-4,
    "warmup": 500,
    "eval_every": 1000,
    # paths
    "data_path": "data/addition.json",
    "out_dir": "runs",
}


def get_lr(step, cfg):
    if step < cfg["warmup"]:
        return cfg["max_lr"] * (step + 1) / cfg["warmup"]
    progress = (step - cfg["warmup"]) / (cfg["max_steps"] - cfg["warmup"])
    return cfg["min_lr"] + 0.5 * (cfg["max_lr"] - cfg["min_lr"]) * (
        1 + math.cos(math.pi * progress)
    )


@torch.no_grad()
def estimate_loss(model, split, batch_size, fmt, iters=20):
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = get_batch(split, batch_size, device, fmt)  # (B, T), (B, T)
        loss = model(x, y)[-1]
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def train(cfg):
    # 0. format
    fmt = FORMATS[cfg["format"]]

    # 1. seed
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])

    # 2. data
    train_data, val_data, _ = load_splits(cfg["data_path"])

    # 3. model
    model = GPT(
        vocab_size=len(vocab),
        block_size=cfg["block_size"],
        n_embd=cfg["n_embd"],
        num_heads=cfg["num_heads"],
        n_layer=cfg["n_layer"],
        dropout=cfg["dropout"],
        random_pos=cfg.get("random_pos", False),
    ).to(device)

    # 4. optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["max_lr"])

    # 5. loop
    log = []
    for step in range(cfg["max_steps"]):
        lr = get_lr(step, cfg)
        for g in optimizer.param_groups:
            g["lr"] = lr

        x, y = get_batch(train_data, cfg["batch_size"], device, fmt)  # (B, T), (B, T)
        loss = model(x, y)[-1]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if (step + 1) % cfg["eval_every"] == 0:
            train_loss = estimate_loss(model, train_data, cfg["batch_size"], fmt)
            val_loss = estimate_loss(model, val_data, cfg["batch_size"], fmt)
            print(
                f"step {step + 1} | lr {lr:.2e} | train {train_loss:.4f} | val {val_loss:.4f}"
            )
            log.append(
                {"step": step + 1, "lr": lr, "train": train_loss, "val": val_loss}
            )

    # 6. save
    os.makedirs(cfg["out_dir"], exist_ok=True)
    tag = "_randpos" if cfg.get("random_pos") else ""
    name = f"{cfg['task']}_{cfg['format']}{tag}_seed{cfg['seed']}"
    torch.save(
        {"model": model.state_dict(), "config": cfg},
        os.path.join(cfg["out_dir"], f"{name}.pt"),
    )
    with open(os.path.join(cfg["out_dir"], f"{name}.json"), "w") as f:
        json.dump({"config": cfg, "log": log}, f, indent=2)
    print(f"saved {name}")

    return model, log


if __name__ == "__main__":
    train(DEFAULT_CONFIG)
