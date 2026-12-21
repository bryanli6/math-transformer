# Scratchpad Reasoning and Length Generalization in Small Transformers

**Does showing its work help a tiny transformer do math?** I trained small GPT-style models (0.8M parameters) from scratch on multi-digit addition, comparing direct answers against a step-by-step scratchpad. Finally I tested on numbers longer than any previously seen in training to check for generalization.

![Demo](figures/demo.gif)

*Interactive demo (`python app.py`): the scratchpad model shows its work column by column. It solves ~78% of 6-digit problems, one digit beyond training.*

**Key findings:**
- **The scratchpad makes addition reliable:** 100% on 1–5 digits across all seeds, vs 56 ± 41% at 5 digits for direct, non-scratchpad answers. Direct-answer errors are carry mistakes concentrated at columns whose digits sum to 9.
- **Neither format generalizes to longer numbers** with standard learned positions (0% beyond 5 digits).
- **Scratchpad + randomized position offsets reach 78% at 6 digits** (vs 29% for direct answers): the scratchpad's benefit for length only appears once positions are trained. 93% of its remaining errors are digit-lookup failures, pointing to positional indexing as the next bottleneck.

![Main result](figures/main_plot.png)

*Exact-match accuracy vs. number of digits, mean ± std over 3 seeds. Shaded region: longer than anything seen in training.*


## Method

### Data 
The task is adding two non-negative integers.

- Each operand's digit count is drawn uniformly from 1–5, then a random number of that length is chosen, so short and long problems are equally common. (Sampling uniformly over 0–99,999 instead would make ~90% of operands 5 digits.) 

- **Train:** 200k problems, operands of 1–5 digits (mixed lengths).
- **Val:** 1k problems from the same distribution, used to monitor loss.
- **Test:** 1,000 problems per length n = 1–8, both operands exactly n digits (only 100 exist for n = 1). Lengths 6–8 are longer than anything seen in training.

- Test and val problems are excluded from training, except 1-digit problems, as there are too few. Splits are generated once with a fixed seed and saved to `data/addition.json`, so every run uses identical data.

### Formats

- `$` means end of sequence, `>` marks start of final answer for scratch. `|` acts as a divider between steps for scratch
- **plain:** Adding just outputs answer, ex: `35+47=82$`
- **scratch:** Adding shows intermediate steps starting at ones, `a+b+carry=sum`, ex: `35+47=5+7+0=12|3+4+1=8>82$`
- loss only on tokens after the first `=`, so the model learns to write the steps too

### Model
- Decoder-only GPT (Karpathy-style), trained from scratch: 4 layers, 4 heads, 128-dim embeddings, ~0.8M parameters, no dropout.
- Learned absolute position embeddings; character-level vocab of 16 tokens (digits, `+ = $ | >`, and a pad token).
- Same architecture for both formats; only `block_size` differs (32 plain, 128 scratch) to fit the longer scratchpad sequences.

### Training
- AdamW, lr 1e-3 with 500-step linear warmup and cosine decay to 1e-4, 20k steps, batch size 128.
- Loss is cross-entropy on tokens after the first `=` (prompt and padding masked).
- 3 seeds per format; each run takes ~12 min on a Kaggle/Colab T4.

### Evaluation
- Prompt with `a+b=`, greedy-decode until `$`, decode the answer (after `=` for plain, after `>` for scratch), score exact match.
- 1,000 test problems per length (100 for 1-digit); report mean ± std (sample std) over 3 seeds.
- **Random position offsets** (variant, following Ruoss et al. 2023): during training, each sequence's positions start at a random offset within `block_size` (64 plain / 256 scratch), so every position embedding is trained; evaluation uses positions from 0.


## Results

*Exact-match accuracy (%) for the figure above, mean ± std over 3 seeds (sample std). Training covers 1–5 digits.*

| | 5 digits | 6 digits | 7 digits | 8 digits |
|---|---|---|---|---|
| Plain | 55.9 ± 40.7 | 0 | 0 | 0 |
| Scratchpad | **100** | 0 | 0 | 0 |
| Plain + random positions | 93.4 ± 2.2 | 29.4 ± 11.8 | ~0 | 0 |
| Scratchpad + random positions | **99.9 ± 0.2** | **78.1 ± 18.1** | 9.1 ± 14.5 | 0 |

All models reach ~100% on 1–3 digits (plain: 95–99% at 3–4 digits). Std = sample std over 3 seeds.

- **In distribution**, the scratchpad is perfect on every seed; plain is unreliable at 5 digits, ranging 17–98% depending on the seed.
- **With learned absolute positions, nothing generalizes**: 0% beyond 5 digits for both formats.
- **Random position offsets** help a little alone (plain: 29% at 6 digits) and stabilize plain in distribution (93 ± 2% at 5 digits).
- **Together, scratchpad + random positions reach 78% at 6 digits**: the scratchpad's benefit for longer numbers only appears once positions are trained randomly.


## Findings

### 1. Plain's errors are carry mistakes at sum-9 columns

![sum-9 columns](figures/nine_columns.png)

*A column whose digits sum to 9 (e.g. 4+5) carries only if a carry arrives from the column to its right, so the correct output digit depends on more than one neighboring column. Plain accuracy drops from 98% to 72% as such (sum-9) columns increase. The scratchpad, which writes each carry explicitly stays at 100%.*

- On 4-digit problems, **every** plain error (143 across 3 seeds) is a single digit off by ±1, i.e. a carry mistake.
- ~65% of first errors sit immediately left of a sum-9 column, vs ~10% expected by chance.
- Phantom and missed carries are roughly balanced (66 vs 77): the model appears unsure rather than biased.
- Longest carry-chain length (greatest number of consecutive carries between columns) does **not** predict errors as accuracy is flat across chain lengths 1–4. Carry-chain length doesn't matter but sum-9 columns do. This is consistent with the "sum-9 cascade" difficulty described by Quirke & Barez (2024).

### 2. Beyond the training length, scratchpad errors are digit-lookup failures

For scratchpad + random positions at 6 digits, I classified the first wrong step of each failed problem:

| Error type | Count | Share |
|---|---|---|
| Wrong operand digit (looked up the wrong column) | 599 | 93% |
| Wrong sum (right inputs, bad arithmetic) | 42 | 7% |
| Wrong carry | 1 | <1% |

The model has learned to add and carry; what fails is **finding the right digits** in a longer number than it trained on. This points to positional indexing as the remaining bottleneck.

### 3. Hypotheses ruled out

- **Answer length:** at 6 digits, problems with 6- vs 7-digit answers fail at similar rates, so never having produced a 7-digit answer is not the bottleneck.
- **"Errors happen late in generation":** true for plain (60–86% of errors start in the second half of the answer), but not for the scratchpad, whose first wrong step is usually early or in the middle.


## Limitations
- **One small model and one task:** a 4-layer, 0.8M-parameter GPT on addition only; results may differ at larger scale or for other operations.
- **3 seeds:** enough to show large effects and seed variance, but std estimates are rough; beyond the training length, seed variance is large (e.g. 26 / 1.5 / 0% at 7 digits).
- **Compute is not matched:** scratchpad sequences are ~3–5× longer, so the scratchpad model processes more tokens for the same number of steps.
- **Per-token loss isn't comparable across formats** (the scratchpad has many easy tokens), so formats are compared on exact-match accuracy only.
- **Error analyses** use 4- and 6-digit test sets with greedy decoding. They show where errors happen, not why. Findings are correlational but not direct proof.


## Prior work
This project reproduces and extends:
- Nye et al. (2021), *Show Your Work: Scratchpads for Intermediate Computation with Language Models*: scratchpads for multi-step computation.
- Lee et al. (2023), *Teaching Arithmetic to Small Transformers*: the closest prior work; small nanoGPT-style models, data formats, length generalization.
- Ruoss et al. (2023), *Randomized Positional Encodings Boost Length Generalization of Transformers*: the random position offset method used here.
- Quirke & Barez (2024), *Understanding Addition in Transformers*: mechanistic analysis of addition, including the sum-9 carry cascade.
- McLeish et al. (2024), *Transformers Can Do Arithmetic with the Right Embeddings* (Abacus embeddings), and Zhou et al. (2024), *Transformers Can Achieve Length Generalization But Not Robustly* (index hints): explicit digit alignment, the natural next step given the digit-lookup errors found here.
- Model code follows Karpathy's *Let's build GPT* / nanoGPT.

**Future work:** 93% of remaining scratchpad errors beyond the training length are digit-lookup failures, which suggests trying explicit column alignment (Abacus embeddings or index hints).


## How to run
```bash
pip install -r requirements.txt
python train.py                 # trains one model with DEFAULT_CONFIG; edit/override the config for other runs
python eval.py                  # evaluates checkpoints in runs/ → results.json
```
Figures and error analyses are in `analysis.ipynb`. Fixed data splits are in `data/addition.json` (regenerate with `build_splits(seed=0)` in `data.py`). Runs were trained on a single T4 GPU (~12 min each).