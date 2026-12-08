"""Train pooling + classification heads on cached ESC-50 features (see features.py).

Variants, all on the same split and seeds:

- `stats`: linear head on per-bin log-mel mean/std only (the baseline to beat).
- `timestral`: per-bin Timestral embeddings -> shared Linear(F, k) per bin -> flatten -> linear.
- `timestral+stats`: both, concatenated.

The held-out fold is never used for model selection: training runs a fixed number of
epochs and the final-epoch accuracy is reported (mean +- std over seeds).

    uv run python examples/esc50/train.py data/esc50/cache/<tag>.npz --test-folds 5
    uv run python examples/esc50/train.py data/esc50/cache/<tag>.npz --test-folds 1,2,3,4,5
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

VARIANTS = ("stats", "timestral", "timestral+stats")


class Head(nn.Module):
    def __init__(self, n_layers: int, n_bins: int, feat_dim: int, k: int, n_classes: int, use_feats: bool,
                 use_stats: bool, dropout: float, layer: int | None) -> None:
        super().__init__()
        self.use_feats, self.use_stats, self.layer = use_feats, use_stats, layer
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        self.norm = nn.LayerNorm(feat_dim)
        self.proj = nn.Linear(feat_dim, k)
        in_dim = (n_bins * k if use_feats else 0) + (n_bins * 2 if use_stats else 0)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(in_dim, n_classes)

    def forward(self, feats: Tensor, stats: Tensor) -> Tensor:
        parts = []
        if self.use_feats:
            if self.layer is None:
                x = (feats * self.layer_logits.softmax(0)[None, :, None, None]).sum(1)
            else:
                x = feats[:, self.layer]
            parts.append(self.proj(self.norm(x)).flatten(1))  # (B, M * k): bin identity kept
        if self.use_stats:
            parts.append(stats.flatten(1))
        return self.out(self.drop(torch.cat(parts, dim=-1)))


def run(variant: str, feats: Tensor, stats: Tensor, labels: Tensor, train: Tensor, test: Tensor, args,
        seed: int) -> float:
    torch.manual_seed(seed)
    mu, sd = stats[train].mean(0), stats[train].std(0).clamp_min(1e-6)
    s = (stats - mu) / sd
    head = Head(feats.shape[1], feats.shape[2], feats.shape[3], args.k, int(labels.max()) + 1,
                use_feats=variant != "stats", use_stats=variant != "timestral", dropout=args.dropout,
                layer=args.layer)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    tr = train.nonzero().squeeze(1)
    for _ in range(args.epochs):
        head.train()
        for idx in tr[torch.randperm(len(tr))].split(args.batch):
            opt.zero_grad()
            loss_fn(head(feats[idx], s[idx]), labels[idx]).backward()
            opt.step()
    head.eval()
    with torch.no_grad():
        pred = head(feats[test], s[test]).argmax(-1)
    return (pred == labels[test]).float().mean().item()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cache", type=Path)
    p.add_argument("--test-folds", default="5", help="comma list; each is held out in turn")
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--layer", type=int, default=None, help="index into cached layers; default learns a mix")
    p.add_argument("--k", type=int, default=16, help="per-bin projection width")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--seeds", type=int, default=3)
    args = p.parse_args()

    d = np.load(args.cache)
    feats = torch.from_numpy(d["feats"].astype(np.float32))  # (N, L, M, F)
    stats = torch.from_numpy(d["stats"])  # (N, M, 2)
    labels = torch.from_numpy(d["labels"]).long()
    folds = torch.from_numpy(d["folds"])
    print(f"{args.cache.name}: feats {tuple(feats.shape)}, cached layers {d['layers'].tolist()}")

    test_folds = [int(f) for f in args.test_folds.split(",")]
    for variant in args.variants.split(","):
        assert variant in VARIANTS, f"unknown variant {variant!r}"
        accs = np.array([[run(variant, feats, stats, labels, folds != f, folds == f, args, seed)
                          for seed in range(args.seeds)] for f in test_folds])
        per_fold = " ".join(f"f{f}={a.mean():.3f}" for f, a in zip(test_folds, accs))
        print(f"{variant:>16}: {accs.mean():.3f} +- {accs.mean(0).std():.3f} over seeds  [{per_fold}]")


if __name__ == "__main__":
    main()