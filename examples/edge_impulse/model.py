"""Classification head and the full exported model (frozen Timestral encoder + head).

`Head` is the `timestral+stats` head of `examples/esc50/train.py`, with variates in place of
mel bins. Per-axis mean/std are kept as extra inputs: the Timestral scaler removes each
row's level, which for accelerometer data carries orientation.
"""

import torch
from torch import Tensor, nn

from static_encoder import StaticEncoder


class Head(nn.Module):
    def __init__(self, n_layers: int, n_vars: int, feat_dim: int, k: int, n_classes: int, dropout: float,
                 use_stats: bool) -> None:
        super().__init__()
        self.use_stats = use_stats
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        self.norm = nn.LayerNorm(feat_dim)
        self.proj = nn.Linear(feat_dim, k)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(n_vars * k + (2 * n_vars if use_stats else 0), n_classes)

    def forward(self, feats: Tensor, stats: Tensor) -> Tensor:
        """`feats` `(B, L, V, F)`, normalized `stats` `(B, V, 2)` to logits `(B, classes)`."""
        x = (feats * self.layer_logits.softmax(0)[None, :, None, None]).sum(1)
        parts = [self.proj(self.norm(x)).flatten(1)]  # (B, V * k): variate identity kept
        if self.use_stats:
            parts.append(stats.flatten(1))
        return self.out(self.drop(torch.cat(parts, dim=-1)))


def row_stats(x: Tensor) -> Tensor:
    """`(B, V, T)` to per-variate `(mean, std)` `(B, V, 2)`."""
    return torch.stack([x.mean(-1), x.std(-1, unbiased=False)], dim=-1)


class Classifier(nn.Module):
    """Edge Impulse Raw-block features `(B, T * V)` (axes interleaved) to class probabilities."""

    def __init__(self, encoder: StaticEncoder, head: Head, mu: Tensor, sd: Tensor) -> None:
        super().__init__()
        self.encoder, self.head = encoder, head
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)

    def forward(self, x: Tensor) -> Tensor:
        x = x.reshape(x.shape[0], -1, self.encoder.n_vars).transpose(1, 2)  # (B, V, T)
        stats = (row_stats(x) - self.mu) / self.sd
        return self.head(self.encoder(x), stats).softmax(-1)
