import json
import os
import random

import torch

# -----------------------vocab-----------------------

vocab = list(
    "0123456789+=$_|>"
)  # $ is end, _ is pad, | is seperator, > is final answer
stoi = {char: i for i, char in enumerate(vocab)}
itos = {i: s for s, i in stoi.items()}
PAD = stoi["_"]

encode = lambda string: [stoi[char] for char in string]
decode = lambda ids: "".join([itos[num] for num in ids if num != PAD])

# ------------------sample-helpers------------------


# rand number of digit n length
def rand_n_digit(n):
    if n < 1:
        raise ValueError("Error: Number has to be greater than 0.")
    if n == 1:
        out = random.randint(0, 9)
    else:
        out = random.randint(10 ** (n - 1), 10 ** (n) - 1)
    return out


# returns plain string form of addition of two nums
def add_plain(a, b):
    return f"{a}+{b}={a + b}$"


# returns string form of addition of two nums with intermediate steps (scratch)
def add_scratch(a, b):
    ra = str(a)[::-1]
    rb = str(b)[::-1]
    carry = 0
    steps = []
    for i in range(max(len(ra), len(rb))):
        da = int(ra[i]) if i < len(ra) else 0
        db = int(rb[i]) if i < len(rb) else 0
        total = da + db + carry
        steps.append(f"{da}+{db}+{carry}={total}")
        carry = total // 10

    return f"{a}+{b}=" + "|".join(steps) + f">{a + b}$"


# generates two random numbers between lo and hi and uses them as num digits, returns two rand nums with num digit length
def sample_add(lo, hi):
    return rand_n_digit(random.randint(lo, hi)), rand_n_digit(random.randint(lo, hi))


# makes k unique pairs of n digit numbers, returns list of tuples
def make_unique_pairs(n, k):
    if n == 1:
        possible = 10**2
    else:
        possible = (9 * 10 ** (n - 1)) ** 2
    k = min(k, possible)
    out = set()
    while len(out) < k:
        pair = (rand_n_digit(n), rand_n_digit(n))
        out.add(pair)
    return list(out)


# -----------------------splits-----------------------


# making the train, val, test , 200k train (mixed lengths 1-5 digits), 1k val (mixed), 7100 (nxn) test pairs for n=1-8 digits, no overlap between splits
def build_splits(seed=0, n_train=200000, n_val=1000, n_test=1000):
    random.seed(seed)
    test = {n: make_unique_pairs(n, n_test) for n in range(1, 9)}
    exclude = {pair for n in range(2, 9) for pair in test[n]}
    val = set()
    while len(val) < n_val:
        pair = sample_add(1, 5)
        if pair not in exclude:
            val.add(pair)
    exclude.update(val)
    train = []
    while len(train) < n_train:
        pair = sample_add(1, 5)
        if pair not in exclude:
            train.append(pair)
    val = list(val)
    return train, val, test


# saving splits to json file
def save_splits(path, train, val, test):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"train": train, "val": val, "test": test}, f)


# loading splits from json file
def load_splits(path):
    with open(path) as f:
        d = json.load(f)
    train = [tuple(p) for p in d["train"]]
    val = [tuple(p) for p in d["val"]]
    test = {int(n): [tuple(p) for p in ps] for n, ps in d["test"].items()}
    return train, val, test


# -----------------------batching-----------------------


def get_batch(split, batch_size, device="cpu", fmt=add_plain):
    batch_pairs = random.choices(split, k=batch_size)
    encoded = [encode(fmt(a, b)) for a, b in batch_pairs]
    max_len = max(map(len, encoded))
    padded = [row + [PAD] * (max_len - len(row)) for row in encoded]
    tokens = torch.tensor(padded)
    x = tokens[:, :-1]
    y = tokens[:, 1:].clone()
    for row in range(len(y)):
        eq_index = y[row].tolist().index(stoi["="])
        y[row, : eq_index + 1] = -100
    y[y == PAD] = -100

    return x.to(device), y.to(device)
