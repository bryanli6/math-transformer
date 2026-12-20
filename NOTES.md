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


## Dec 20: random position offsets (Ruoss et al. 2023)
- Added `random_pos`: during training, each sequence's positions start at a random offset k ∈ [0, block_size − T], so every position embedding gets trained. Eval uses positions 0..T−1. block_size 64 (plain) / 256 (scratch).
- 3 seeds each on Kaggle T4, same settings otherwise.

Exact-match accuracy (%), mean ± std over 3 seeds:

| | 5d | 6d | 7d | 8d |
|---|---|---|---|---|
| plain | 55.9 ± 40.7 | 0 | 0 | 0 |
| scratch | 100 | 0 | 0 | 0 |
| plain + random offset | 93.4 ± 2.2 | 29.4 ± 11.8 | ~0 | 0 |
| scratch + random offset | 99.9 ± 0.2 | 78.1 ± 18.1 | 9.1 ± 14.5 | 0 |

- **Interaction effect:** the scratchpad alone gives no length generalization, offsets alone give a little; together → 78% at 6d (one digit beyond training).
- Offsets also stabilize plain at 5d (93 ± 2 vs 56 ± 41) → supports the hypothesis that end positions were undertrained.
- Large seed variance beyond training length (scratch + offset at 7d: 26 / 1.5 / 0%).
- Overflow check (6d, randpos): accuracy similar for 6- vs 7-digit answers (plain 28/24/39 vs 16/25/46; scratch 97/78/63 vs 96/77/59).
  → Answer length is NOT the bottleneck. Hypothesis ruled out; padded-format experiment dropped.

- Next: digit-position error analysis at 6d; carry-chain / 9-column analysis.

- Digit-position errors at 6d (randpos): plain errors start at tens/hundreds (low digits, written last, MSB-first); scratch (seed2) errors at positions 4–6 (high columns, written last, LSB-first). Ones digit almost always right for plain.
  → Hypothesis: errors concentrate in the last-generated part of the output (longest attention distances). Scratch seed0 is an exception (errors at pos 0, n=36).

- Generation-order check (6d, randpos):
  - plain: first error at write index ≥3 in 86/69/60% of wrong answers → errors start late (low digits, MSB-first). Supports "late in output".
  - scratch: first wrong step mostly early/middle (seed0: step 0; seed1: steps 1–2; seed2: peak step 4), rarely step 5 (new column). Final-answer copy errors rare (1/4/8).
  → "Late in output" holds for plain, NOT for scratch. Scratch hypothesis: operand-digit lookup errors at new lengths. Next: classify wrong steps (digits vs sum vs carry).

  - Step-error classification (scratch + randpos, 6d, first wrong step):
  wrong digit 599/645 (93%), wrong sum 42, wrong carry 1. Seeds 1–2: 97–99% wrong digit. Seed0 exception: 32/35 wrong sum (step 0), small n.
  → At new lengths, scratchpad failures are operand-digit LOOKUP errors, not arithmetic or carries.
  → The scratchpad solves carrying; the remaining bottleneck is positional indexing → motivates Abacus embeddings (McLeish et al. 2024).