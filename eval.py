import json
import os

import torch

from data import decode, encode, stoi, vocab
from model import GPT

device = (
    "cuda"
    if torch.cuda.is_available()
    else ("mps" if torch.backends.mps.is_available() else "cpu")
)


def load_model(path):
    """Rebuild a model from a checkpoint → (model, cfg)."""
    ckpt = torch.load(path, map_location=device)
    cfg = ckpt["config"]
    model = GPT(
        vocab_size=len(vocab),
        block_size=cfg["block_size"],
        n_embd=cfg["n_embd"],
        num_heads=cfg["num_heads"],
        n_layer=cfg["n_layer"],
        dropout=cfg["dropout"],
        random_pos=cfg.get("random_pos", False)
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


def parse_answer(text, fmt_name):
    """'425$' or '7+8+0=15|...>425$' → 425, or None if malformed."""
    out = text.split("$")[0]  # cut at first $
    if fmt_name == "scratch":
        out = out.split(">")[-1]  # final answer comes after >
    try:
        return int(out)
    except ValueError:
        return None


@torch.no_grad()
def generate_answer(model, a, b, fmt_name="plain", max_new=120):
    """One problem → (generated text, parsed answer). For demos and testing."""
    prompt = f"{a}+{b}="
    idx = torch.tensor([encode(prompt)], device=device)  # (1, T)
    block_size = model.pos_embd_table.num_embeddings
    for _ in range(max_new):
        if idx.shape[1] >= block_size:
            break
        logits, _ = model(idx)  # (1, T, V)
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # (1, 1)
        idx = torch.cat([idx, next_id], dim=1)  # (1, T+1)
        if next_id.item() == stoi["$"]:
            break
    text = decode(idx[0, len(prompt) :].tolist())
    return text, parse_answer(text, fmt_name)


@torch.no_grad()
def generate_batch(model, pairs, fmt_name="plain", max_new=120, return_text=False):
    """Many problems at once → parsed answers (or raw generated text). Prompts must be equal length."""
    prompts = [encode(f"{a}+{b}=") for a, b in pairs]
    T0 = len(prompts[0])
    assert all(len(p) == T0 for p in prompts), "prompts must be equal length"

    idx = torch.tensor(prompts, device=device)  # (B, T0)
    done = torch.zeros(len(pairs), dtype=torch.bool, device=device)  # (B,)
    block_size = model.pos_embd_table.num_embeddings

    for _ in range(max_new):
        if idx.shape[1] >= block_size:
            break
        logits, _ = model(idx)  # (B, T, V)
        next_id = logits[:, -1, :].argmax(dim=-1)  # (B,)
        next_id[done] = stoi["$"]  # finished rows repeat $
        idx = torch.cat([idx, next_id[:, None]], dim=1)  # (B, T+1)
        done |= next_id == stoi["$"]
        if done.all():
            break

    texts = [decode(row) for row in idx[:, T0:].tolist()]
    if return_text:
        return [t.split("$")[0] for t in texts]  # generated text, cut at first $
    return [parse_answer(t, fmt_name) for t in texts]


def evaluate(model, test, fmt_name="plain", n_per_len=1000, chunk=500):
    """Exact-match accuracy per digit length → {n: acc}."""
    results = {}
    for n, pairs in test.items():
        pairs = pairs[:n_per_len]
        correct = 0
        for i in range(0, len(pairs), chunk):
            batch = pairs[i : i + chunk]
            preds = generate_batch(model, batch, fmt_name)
            correct += sum(p == a + b for p, (a, b) in zip(preds, batch))
        results[n] = correct / len(pairs)
    return results


if __name__ == "__main__":
    from data import load_splits

    _, _, test = load_splits("data/addition.json")
    if os.path.exists("results.json"):
        with open("results.json") as f:
            results = json.load(f)
    else:
        results = {}

    for tag in ["", "_randpos"]:
        for fmt in ["plain", "scratch"]:
            for seed in [0, 1, 2]:
                name = f"add_{fmt}{tag}_seed{seed}"
                if name in results:
                    continue                      # already evaluated
                model, cfg = load_model(f"runs/{name}.pt")
                res = evaluate(model, test, fmt)
                results[name] = {str(n): a for n, a in res.items()}
                print(name, {n: f"{a:.1%}" for n, a in res.items()})

    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)