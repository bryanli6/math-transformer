# Experiment notes

## Dec 18
- Skeleton (embeddings + head, no attention), 10k steps: loss plateaus ~2.2 ≈ ln(10). Can't see operands → guesses digits. Confirms answer-only masking works.

- Full GPT (4L/4H/128d, 0.8M params), direct addition, 5k steps, lr 1e-3 constant: loss 2.64 → 0.35, train ≈ val (no overfitting). Still decreasing → needs more steps + LR schedule.

- Generation (greedy) after 5k steps:
  - 3-digit: ~1/10 exact match. Errors almost all in the **tens digit**; ones digit always right, hundreds/thousands mostly right.
    → Tens needs a₁+b₁ + carry from ones; MSB-first output forces the model to compute carry implicitly. Undertrained at 5k.
  - 8-digit (OOD): 0/10. Answers wrong length (too short or runaway), often copies leading digits of `a`.
    → Expected with learned absolute positions: positions >19 never trained, max training answer is 6 digits.

- Run 2: 20k steps, warmup 500 + cosine 1e-3→1e-4, batch 128, seed 0. Final loss train 0.0036 / val 0.0062.
  Accuracy (200/length): 1–3d 100%, 4d 98.5%, 5d 99.0%, 6–8d 0%.
  → Sharp cliff at training boundary (5d). Warmup likely fixed slow convergence vs run 1.

- 6d failures: model outputs a single digit (= leading digit of a) then `$`. Falls back to surface heuristic at untrained positions.

- 4–5d failures (5 total): all single digit off by ±1 → carry errors.
  3/5 = phantom carry next to a column summing to 9; 2/5 = missed carry (incl. end of a chain).
  → Hypothesis: errors concentrate where carry depends on a "9" column. Scratchpad/reversed should fix (carry written explicitly).


## Dec 19
- plain, 3 seeds (train.py, vocab 16, 20k steps, ~12 min each on T4). Final val loss: 0.032 / 0.003 / 0.024.
  Seed variance ~10×; seed1 outlier-good. Seed2 slowest early (0.74 at 2k vs 0.30–0.48).

- plain vs scratch, 3 seeds each
Exact-match accuracy (%), 1000 test problems per length:

| | 1–2d | 3d | 4d | 5d | 6–8d |
|---|---|---|---|---|---|
| plain seed 0 | 100 | 98.7 | 94.1 | 16.6 | 0 |
| plain seed 1 | 100 | 98.9 | 96.2 | 97.9 | 0 |
| plain seed 2 | 100 | 99.0 | 95.4 | 53.1 | 0 |
| **plain mean ± std** | 100 | 98.9 ± 0.2 | 95.2 ± 1.1 | 55.9 ± 40.7 | 0 |
| **scratch (all 3 seeds)** | 100 | 100 | 100 | 100 | 0 |

- The scratchpad makes in-distribution addition reliable (100% vs 56 ± 41% at 5d) but doesn't fix length generalization (0% beyond training length for both).
- Plain 5d accuracy swings 17–98% across seeds and tracks val loss (seed1 lowest loss → best).