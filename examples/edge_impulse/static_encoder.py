"""ONNX-traceable Timestral encoder for fully observed, fixed-shape `(B, V, T)` windows.

Equals `TimestralEncoder` when no value is missing, to float32 rounding: the scaler runs in float32 on
values shifted by each row's first sample, so the graph has no float64 and converts to plain TFLite.
Like it, the window is cut to the last `context_length`
steps and left-padded to a patch multiple (zeros, unobserved). The padding is
shorter than a patch, so every patch still has an observed value: the encoder masks reduce to
plain causal attention over time and "same sample" over variates, and no `torch.unique` or
data-dependent mask building is needed.
"""

from types import MethodType

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from timestral import TimestralModel
from timestral.layers import Attention
from timestral_encoder import pool_time


def asinh(x: Tensor) -> Tensor:
    """`torch.asinh` from basic ops (TFLite has no Asinh); stable for negative x."""
    a = x.abs()
    y = (a + (a * a + 1).sqrt()).log()
    return torch.where(x < 0, -y, y)


def scale(rows: Tensor, observed: Tensor, pad: int, ps: int, config) -> Tensor:
    """`TimestralModel.scale` for rows whose first `pad` steps are unobserved, in float32.

    Causal per-patch mean/std (Welford increments) at each patch end, then `asinh((x - loc) / scale)`.
    Shifting by the first observed value leaves the result unchanged and keeps float32 cumulative sums accurate.
    """
    assert config.use_asinh and not config.stabilize_with_global, "scaler variant not supported"
    r, t = rows.shape
    w = observed.to(rows.dtype)
    x = (rows - rows[:, pad : pad + 1]) * w
    den = w.cumsum(-1).clamp_min(1.0)
    mean = (w * x).cumsum(-1) / den
    prev = F.pad(mean[:, :-1], (1, 0))
    m2 = ((x - prev) * (x - mean) * w).cumsum(-1)
    std = (m2 / (den - 1.0).clamp_min(1.0)).clamp_min(0.0).sqrt().clamp_min(config.minimum_scale)  # m2 can round below 0
    n = t // ps
    loc = mean[:, ps - 1 :: ps].unsqueeze(-1).expand(r, n, ps).reshape(r, t)  # statistics at each patch end
    scl = std[:, ps - 1 :: ps].unsqueeze(-1).expand(r, n, ps).reshape(r, t)
    z = (x - loc) / scl.clamp_min(torch.finfo(x.dtype).eps)
    return torch.where(observed, asinh(z), torch.zeros_like(z))


def qkv_4d(self: Attention, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """`Attention._qkv` without the 5D permute + unbind, which onnx2tf lays out wrongly (same values)."""
    b, s, _ = x.shape
    return tuple(
        c.reshape(b, s, self.head_dim, self.num_heads).transpose(2, 3).contiguous()
        for c in self.wQKV(x.contiguous()).chunk(3, dim=-1)
    )


class StaticEncoder(nn.Module):
    def __init__(self, model: TimestralModel, n_vars: int, layers: list[int], pool: tuple[str, ...]) -> None:
        super().__init__()
        self.model, self.n_vars, self.layers, self.pool = model, n_vars, layers, pool
        assert max(layers) < len(model.transformer.layers)
        for mod in model.modules():  # rebinds the shared model's attention modules; outputs are unchanged
            if isinstance(mod, Attention):
                mod._qkv = MethodType(qkv_4d, mod)

    def forward(self, x: Tensor) -> Tensor:
        """`(B, V, T)` to pooled hidden states `(B, len(layers), V, D * len(pool))`."""
        m, tr = self.model, self.model.transformer
        b, v, _ = x.shape
        ps = m.config.patch_size
        rows = x[..., -m.config.context_length :].reshape(b * v, -1)
        pad = -rows.shape[-1] % ps  # static: only the batch size is dynamic
        observed = F.pad(torch.ones_like(rows, dtype=torch.bool), (pad, 0), value=False)
        rows = F.pad(rows, (pad, 0))
        scaled = scale(rows, observed, pad, ps, m.config)
        h = m.representation(scaled, observed)  # (R, N, D)
        n = h.shape[1]
        sample = torch.arange(b * v, device=x.device) // v
        variate_mask = (sample[:, None] == sample[None, :])[None, None].expand(n, 1, -1, -1)
        cos, sin = tr.rope(h, torch.arange(n, device=x.device)[None])
        wanted, out = set(self.layers), {}
        for i, layer in enumerate(tr.layers):
            h = layer(h, None, variate_mask, cos, sin)  # mask None: time attention is causal
            if i in wanted:
                out[i] = tr.out_norm(h).reshape(b, v, n, -1)
            if i == max(self.layers):
                break
        valid = torch.ones(b, v, n, dtype=torch.bool, device=x.device)
        return torch.stack([pool_time(out[i], valid, self.pool) for i in self.layers], dim=1)
