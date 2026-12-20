# math-transformer
Reproducing and extending scratchpad results for small transformers on integer arithmetic, with carry-chain error analysis and length generalization.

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
- Prompt with `a+b=`, greedy-decode until `$`, parse the answer (after `=` for plain, after `>` for scratch), score exact match.
- 1,000 test problems per length (100 for 1-digit); report mean ± std (sample std) over 3 seeds.
