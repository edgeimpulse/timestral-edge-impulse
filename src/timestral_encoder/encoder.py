"""Context-only Timestral encoder for representation learning (for example classification).

`TimestralEncoder` runs the scaler, patch embedding and transformer over the context
patches only: no forecast-query tokens and no quantile head. It returns hidden states of
selected layers, `(B, V, N, D)` each, with `N` the number of patches.

In the forecast path, context tokens never read decoder tokens (time attention splits
context and horizon queries; variate attention only mixes rows at the same slot), so these
states equal the context states of a forecast pass with the same input.

Notes for downstream use:

- Each row is normalized on its own (causal per-patch location/scale, then `asinh`), so
  the relative level of rows is largely removed. Add row statistics back as features if
  they matter for the task.
- Variate attention has no positional encoding: the model is permutation-equivariant
  across rows. Pooling across rows discards row identity.
- Context tokens are causal: token `j` summarizes patches `<= j` only.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from timestral.forecaster import ArrayLike, ffill_with_mask, pad_to_patch
from timestral.loading import load_model
from timestral.masks import (
    build_forecast_positions,
    build_two_stream_variate_mask,
    compute_enc_key_validity,
    enc_causal_mask,
    group_first_observed_patch,
)
from timestral.model import TimestralModel
from timestral_encoder.revisions import WEIGHTS

POOL_MODES = ("mean", "max", "last")


@dataclass(frozen=True)
class EncoderOutput:
    """Context hidden states.

    Attributes:
        hidden_states: One `(B, V, N, D)` tensor per entry of `layer_indices`.
        layer_indices: Zero-based layer indices of `hidden_states`.
        valid_mask: `(B, V, N)` True for tokens of a started series (left padding is False).
    """

    hidden_states: tuple[Tensor, ...]
    layer_indices: tuple[int, ...]
    valid_mask: Tensor


class TimestralEncoder(nn.Module):
    """Context-only encoder around a :class:`TimestralModel`.

    Args:
        model: The network.
        max_context: Context cap in time steps (most recent kept); defaults to the trained
            context length.
        normalize: Apply the transformer's final RMSNorm to every returned layer. The last
            layer then equals the transformer output exactly.
    """

    def __init__(self, model: TimestralModel, max_context: int | None = None, normalize: bool = True) -> None:
        super().__init__()
        self.model = model
        self.config = model.config
        self.max_context = max_context if max_context is not None else model.config.context_length
        self.normalize = normalize

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo_id: str | Path,
        device: str | torch.device = "cpu",
        max_context: int | None = None,
        normalize: bool = True,
        **load_kwargs,
    ) -> "TimestralEncoder":
        """Load a checkpoint like :meth:`TimestralForecaster.from_pretrained`."""
        if str(path_or_repo_id) in WEIGHTS:  # pinned checkpoint unless the caller passes `revision`
            load_kwargs.setdefault("revision", WEIGHTS[str(path_or_repo_id)])
        model = load_model(path_or_repo_id, device=device, **load_kwargs)
        return cls(model.eval(), max_context=max_context, normalize=normalize)

    @property
    def num_layers(self) -> int:
        return len(self.model.transformer.layers)

    @property
    def d_model(self) -> int:
        return self.config.d_model

    @property
    def patch_size(self) -> int:
        return self.config.patch_size

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def prepare(self, context: ArrayLike, observation_mask: ArrayLike | None = None) -> tuple[Tensor, Tensor]:
        """`(B, V, T)` forward-filled, capped and left-padded inputs and their observation mask.

        Matches the preprocessing of the forecaster: NaN marks a missing value.
        """
        x = torch.as_tensor(context, dtype=torch.float32, device=self.device)
        if x.dim() == 1:
            x = x[None, None]
        elif x.dim() == 2:
            x = x[:, None]
        assert x.dim() == 3, f"context must be (T,), (B, T) or (B, V, T), got {tuple(x.shape)}"
        mask = torch.isfinite(x)
        if observation_mask is not None:
            user_mask = torch.as_tensor(observation_mask, dtype=torch.bool, device=self.device).reshape(x.shape)
            mask = mask & user_mask
        x = ffill_with_mask(torch.where(mask, x, torch.zeros_like(x)), mask)
        if x.shape[-1] > self.max_context:
            x, mask = x[..., -self.max_context :], mask[..., -self.max_context :]
        return pad_to_patch(x, mask, self.patch_size)

    def _layer_indices(self, layers: int | list[int] | tuple[int, ...] | None) -> tuple[int, ...]:
        n = self.num_layers
        if layers is None:
            return tuple(range(n))
        if isinstance(layers, int):
            layers = [layers]
        out = []
        for i in layers:
            assert -n <= i < n, f"layer index {i} out of range for {n} layers"
            out.append(i % n)
        return tuple(out)

    def forward(
        self,
        context: ArrayLike,
        observation_mask: ArrayLike | None = None,
        layers: int | list[int] | tuple[int, ...] | None = None,
        independent_rows: bool = False,
    ) -> EncoderOutput:
        """Encode a context.

        Args:
            context: `(B, V, T)`, `(B, T)` or `(T,)`; NaN marks a missing value.
            observation_mask: Optional boolean mask shaped like `context`.
            layers: Layer indices to return (negative allowed); None returns all layers.
            independent_rows: Give every row its own series id, which disables variate
                attention across the `V` rows of a sample.

        Returns:
            An :class:`EncoderOutput`.
        """
        indices = self._layer_indices(layers)
        c = self.config
        ps = c.patch_size
        x, mask = self.prepare(context, observation_mask)
        b, v, t = x.shape
        n = t // ps
        rows = x.reshape(b * v, t)
        observed = mask.reshape(b * v, t)
        if independent_rows:
            group_ids = torch.arange(b * v, device=x.device)
        else:
            group_ids = torch.arange(b, device=x.device).repeat_interleave(v)

        scaled, _, _ = self.model.scale(rows, observed)
        h = self.model.representation(scaled, observed)

        obs_per_patch = observed.unflatten(-1, (n, ps)).any(dim=-1)
        key_valid = compute_enc_key_validity(obs_per_patch, c.attend_missing_patches)
        time_mask = enc_causal_mask(key_valid).unsqueeze(1)
        variate_mask = build_two_stream_variate_mask(group_ids, key_valid, 0)
        unique_ids, inverse = torch.unique(group_ids, return_inverse=True)
        first_obs = group_first_observed_patch(obs_per_patch, inverse, unique_ids.numel())[inverse]
        positions = build_forecast_positions(n, 0, first_obs)

        transformer = self.model.transformer
        cos, sin = transformer.rope(h, positions)
        wanted = set(indices)
        last = max(indices)
        collected: dict[int, Tensor] = {}
        for i, layer in enumerate(transformer.layers):
            h = layer(h, time_mask, variate_mask, cos, sin)
            if i in wanted:
                out = transformer.out_norm(h) if self.normalize else h
                collected[i] = out.reshape(b, v, n, -1)
            if i == last:
                break
        return EncoderOutput(
            hidden_states=tuple(collected[i] for i in indices),
            layer_indices=indices,
            valid_mask=key_valid.reshape(b, v, n),
        )


def pool_time(hidden: Tensor, valid_mask: Tensor, modes: tuple[str, ...] = ("mean",)) -> Tensor:
    """Pool `(..., N, D)` hidden states over valid patches; returns `(..., D * len(modes))`.

    Modes: `mean` (masked mean), `max` (masked max), `last` (final patch, the one that has
    read the whole context). Rows without a valid patch pool to 0.
    """
    for m in modes:
        assert m in POOL_MODES, f"unknown pooling mode {m!r}; expected one of {POOL_MODES}"
    valid = valid_mask.unsqueeze(-1)
    any_valid = valid.any(dim=-2)
    parts = []
    for m in modes:
        if m == "mean":
            w = valid.to(hidden.dtype)
            parts.append((hidden * w).sum(dim=-2) / w.sum(dim=-2).clamp_min(1.0))
        elif m == "max":
            neg = torch.finfo(hidden.dtype).min
            pooled = hidden.masked_fill(~valid, neg).amax(dim=-2)
            parts.append(torch.where(any_valid, pooled, torch.zeros_like(pooled)))
        else:
            last = hidden[..., -1, :]
            parts.append(torch.where(any_valid, last, torch.zeros_like(last)))
    return torch.cat(parts, dim=-1)