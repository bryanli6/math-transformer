import torch
import torch.nn.functional as F
from torch import nn


class Head(nn.Module):
    def __init__(self, block_size, n_embd, head_size, dropout):
        super().__init__()
        self.query = nn.Linear(
            n_embd, head_size, bias=False
        )  # takes in B x T x C, input part of the GPT forward pass
        self.key = nn.Linear(
            n_embd, head_size, bias=False
        )  # B x T x C ---> B x T x head_size, once ran in forward
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q = self.query(x)  # B x T x head_size for all 3
        k = self.key(x)
        v = self.value(x)
        score = (
            q @ k.transpose(-2, -1)
        )  # B x T x head_size @ B x _headsize x T ------> B x ( (T x head_size) @ (head_size x T) ) ------> B x T x T
        score /= k.shape[-1] ** 0.5
        wei = score.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # (B, T, T)
        wei = F.softmax(wei, dim=-1)
        self.last_wei = wei.detach()  # (B, T, T), saved for analysis
        wei = self.dropout(wei)
        out = wei @ v  # B x T x T @ B x T x head_size ------> B x T x head_size
        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, block_size, n_embd, num_heads, dropout):
        super().__init__()
        assert n_embd % num_heads == 0
        head_size = n_embd // num_heads
        self.heads = nn.ModuleList(
            [Head(block_size, n_embd, head_size, dropout) for _ in range(num_heads)]
        )  # num_heads number of B x T x head_size ---> B x T x n_embds after concat
        self.proj = nn.Linear(n_embd, n_embd)  # C x C
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # concats to B x T x C
        out = self.dropout(self.proj(out))  # B x T x C ---> B x T x C
        return out


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )  # simple 2 layer MLP, expand for calculations in middle

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, block_size, n_embd, num_heads, dropout):
        super().__init__()
        self.sa = MultiHeadAttention(block_size, n_embd, num_heads, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        block_size=32,
        n_embd=128,
        num_heads=4,
        n_layer=4,
        dropout=0.0,
        random_pos=False,
    ):
        super().__init__()
        # each token reads off lookup table
        self.token_embd_table = nn.Embedding(
            vocab_size, n_embd
        )  # Vocab_size x Channels (n_embd)
        self.pos_embd_table = nn.Embedding(block_size, n_embd)  # block_size x C
        self.random_pos = random_pos
        self.block_size = block_size
        self.blocks = nn.Sequential(
            *[Block(block_size, n_embd, num_heads, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)  # final layer norm
        self.to_logits = nn.Linear(
            n_embd, vocab_size
        )  # how likely next token is, needs to flatten to vocab_size x vocab_size ----> C x V

        # better init
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # idx and targets are both B (batch size) x T (sequence length, num tokens) tensor of integers
        token_embd = self.token_embd_table(
            idx
        )  # geting row of token embedding at each of B x T --> B x T x C
        if self.training and self.random_pos:
            k = torch.randint(
                0, self.block_size - T + 1, (B, 1), device=idx.device
            )  # (B, 1): one offset per sequence
            pos = k + torch.arange(T, device=idx.device)  # (B, 1) + (T,) → (B, T)
            pos_embd = self.pos_embd_table(pos)  # (B, T, C)
        else:
            pos_embd = self.pos_embd_table(torch.arange(T, device=idx.device))  # (T, C)
        x = ( 
            token_embd + pos_embd   # updated after random position selection: # (B,T,C) + (T,C) or (B,T,C) → (B,T,C)
        )  # broadcast T x C to each batch so positions across batches same (0 position in one batch should be same as other) --> B x T x C
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.to_logits(
            x
        )  # B x T x C ---> B x T x V , a score for each possible next token

        if targets is None:
            loss = None
        else:
            B, T, V = logits.shape
            logits = logits.view(
                B * T, V
            )  # Combine batch and tokens, vocab prediction for each across vocab_size nums
            targets = targets.view(
                B * T
            )  # Combine batch and tokens, correct answer for each
            loss = F.cross_entropy(logits, targets, ignore_index=-100)

        return logits, loss
