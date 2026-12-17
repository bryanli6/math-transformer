import torch
from torch import nn
from torch.nn import functional as F


class GPT(nn.Module):
    def __init__(self, vocab_size, block_size=32, n_embd=128):
        super().__init__()
        # each token reads off lookup table
        self.token_embd_table = nn.Embedding(
            vocab_size, n_embd
        )  # Vocab_size x Channels (n_embd)
        self.pos_embd_table = nn.Embedding(block_size, n_embd)  # block_size x C
        self.to_logits = nn.Linear(
            n_embd, vocab_size
        )  # how likely next token is, needs to flatten once called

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
        pos_embd = self.pos_embd_table(
            torch.arange(T, device=idx.device)
        )  # getting row of pos embd at each position 0 - T ---> T x C
        x = (
            token_embd + pos_embd
        )  # broadcast T x C to each batch so positions across batches same (0 position in one batch should be same as other) --> B x T x C
        logits = self.to_logits(
            x
        )  # B x T x C ---> B x T x V , flatten to predict prob of next token for each of V (vocab_size)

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
