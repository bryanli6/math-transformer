# Experiment notes


## Dec 17
- Skeleton (embeddings + head, no attention), 10k steps: loss plateaus ~2.2 ≈ ln(10). Can't see operands → guesses digits. Confirms answer-only masking works.


## Dec 18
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

## Dec 20: random position offsets (Ruoss et al. 2023)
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

  - Carry-chain analysis (4–5d, base models): plain accuracy flat across chain length 1–4 (~73–78%); chain 0 lowest (67%); scratch 100% in every group.
  → Long carry chains do NOT explain plain's errors. Chain-0 dip suggests 9-columns (digit sum = 9) instead. Large std from 5d seed variance → redo per length.

  - 9-column analysis (4d, base models): plain acc by # columns with digit sum = 9:
  0 → 98.3 ± 0.2 (n=669), 1 → 92.5 ± 2.9 (n=276), 2 → 72.5 ± 3.9 (n=51). Scratch 100% everywhere.
  Error rate ~×4 per extra 9-column; 9-column problems (~1/3 of problems) ≈ 3/4 of plain errors.
  → Plain's in-distribution errors come from sum-9 columns (carry ambiguity), not long carry chains. Consistent with Quirke & Barez (2024). Scratchpad removes it.

  - Carry-error mechanism (plain, 4d, 143 errors over 3 seeds): 100% are ±1 (carry errors, no other kind).
  63–67% of first errors are immediately left of a 9-column (vs ~10% chance, ~6.5×).
  Phantom 66 vs missed 77 → unbiased guessing at 9-columns, not a systematic rule.

## Dec 21: attention (exploratory, not in README)
- scratch+randpos seed1: head (L2,H3) attends 62% to correct b-digit on correct 4d steps (others ≤11%); a-lookup diffuse (best 27%).
- On 155 wrong-db errors at 6d: head on neighbor column in 61% (−1: 40%, +1: 19%); 44/155 copied the attended digit.
- Missing control: attention on correct 6d steps. Not claimed.