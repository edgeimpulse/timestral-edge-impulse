# ESC-50 classification with frozen Timestral features

This experiment tests whether representations from Timestral, a forecasting model, transfer to audio classification. It encodes [ESC-50](https://github.com/karolpiczak/ESC-50) clips with a frozen Timestral backbone and trains a small classification head on top.

## Summary

| Model | Accuracy |
|---|---|
| Timestral-5M | 43.6% |
| Timestral-28M | **58.5%** |

All numbers are 5-fold cross-validation accuracy (ESC-50's predefined folds, 3 seeds per fold), except the random-init row. Chance is 2% (50 classes). For reference, humans reach about 81% and audio-pretrained models such as PANNs and AST about 94–95%.

- **Forecasting pretraining transfers.** On fold 5, pretrained Timestral-28M features score 57.2% against 20.3% for the same architecture and head with random weights.
- **Scale matters.** Going from 5M to 28M adds about 15 points.

## Approach

### Mel bins as variates

A clip's log-mel spectrogram `(n_mels, frames)` maps onto Timestral's `(V, T)` input: each mel bin is one row (variate) of a single series. Time attention models each band's trajectory and variate attention models relations between bands. Raw waveform was not an option, since 5 s at 16 kHz is 80k samples, well beyond the 32,768-step context.

Two properties of the architecture shaped the design. Both were checked in the code and are covered by tests:

1. **Variate attention has no positional encoding.** The model is permutation-equivariant across rows (see `Attention` in `layers.py`). Pooling across bins would discard which band carries the energy, so pooling is over time only and the bin axis is kept.
2. **Context tokens are causal and never read forecast tokens.** Token `j` summarizes patches `<= j`. A context-only pass therefore gives the same states as the context part of a forecast pass.

One limitation is worth knowing: `TimestralModel.scale()` normalizes each row on its own (causal per-patch location and scale, then `asinh`), so the relative energy between mel bins is largely removed before the transformer sees it.

### Pipeline

```text
wav (5 s, 44.1 kHz)
  → log-mel: 64 bins, 0–8 kHz, 25 ms window, 10 ms hop, −80 dB floor   (64, 501)
  → left-pad to a patch multiple (patch size 32)                        (64, 512) → 16 patches
  → frozen Timestral encoder, all rows targets, one series per clip
  → hidden states of the middle and last layers                         (2, 64, 16, D)
  → masked mean over patches, per bin                                   (2, 64, D)
  → cached in fp16
  → classification head                                                 50 logits
```

The spectrogram is computed at the native 44.1 kHz with the mel range capped at 8 kHz, which gives the same content as resampling to 16 kHz first. The log-mel uses plain PyTorch (`torch.stft` plus an HTK mel filterbank with Slaney normalization), so the only extra dependency is `soundfile`.

### Classification head

Defined as `Head` in `train.py` (the `timestral` variant). The backbone stays frozen; only the head trains.

```text
feats (B, 2 layers, 64 bins, D)
  → learned layer mix: softmax(layer_logits) weighted sum   (B, 64, D)
  → LayerNorm(D), shared across bins
  → Linear(D → 16), shared across bins                      (B, 64, 16)
  → flatten (keeps bin identity)                            (B, 1024)
  → Dropout(0.3)
  → Linear(1024 → 50)                                       logits
```

- The head has no hidden activation. Apart from the LayerNorm and the softmax layer weights, it is a linear classifier with a factorized weight matrix: a shared per-bin projection, then per-bin-position output weights.
- It has about 58k parameters for 28M (D = 384) and about 55k for 5M (D = 192).

**Training:** AdamW (learning rate 1e-3, weight decay 0.05), batch size 64, cross-entropy with 0.1 label smoothing, a fixed 100 epochs. The held-out fold is never used for tuning or early stopping; the final-epoch accuracy is reported.

## Detailed results

| Model | Mean | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Timestral-5M (8 layers, d_model 192; cached layers 3 and 7) | 43.6% | 45.3 | 39.5 | 47.6 | 44.2 | 41.6 |
| Timestral-28M (12 layers, d_model 384; cached layers 5 and 11) | 58.5% | 60.5 | 56.1 | 59.2 | 59.4 | 57.2 |

Random-init control for 28M on fold 5, with the same architecture, head and seeds: 20.3%.

### Notes on the measurements

- Seed-to-seed spread is under 1 point. Fold-to-fold spread is larger: 56.1–60.5% for 28M and 39.5–47.6% for 5M.
- The random-init control was run on fold 5 only, and only for 28M.

## Code

| Path | Contents |
|---|---|
| `src/timestral_encoder/encoder.py` | `TimestralEncoder`: context-only pass (no forecast tokens, no quantile head) returning hidden states of chosen layers and a valid-patch mask. `independent_rows=True` disables attention across rows. `pool_time`: masked `mean`, `max` or `last` pooling over patches. |
| `tests/test_encoder.py` | Encoder states match the context states of a forecast pass; batch isolation; permutation equivariance across rows; independent-rows mode equals encoding each row alone; pooling respects masks. |
| `examples/esc50/features.py` | Downloads ESC-50, computes log-mel, embeds with Timestral and caches time-pooled features. |
| `examples/esc50/train.py` | Trains the classification head over any set of test folds. |

The upstream `timestral` package is used unchanged; `timestral_encoder` is built on top of it.

## Reproducing

```bash
# Install with the audio extra (soundfile)
uv sync --frozen --extra audio

# Download ESC-50 (~600 MB), compute log-mel, embed and cache (~2 min on CPU for 28M)
uv run --frozen --extra audio python examples/esc50/features.py --model mistralai/Timestral-28M

# 5-fold cross-validation
uv run --frozen python examples/esc50/train.py \
  data/esc50/cache/Timestral-28M_m64_hop10_f8000_db80_L5-11_mean_joint_pre.npz \
  --test-folds 1,2,3,4,5 --variants timestral

# Random-init control
uv run --frozen --extra audio python examples/esc50/features.py --model mistralai/Timestral-28M --random-init
uv run --frozen python examples/esc50/train.py \
  data/esc50/cache/Timestral-28M_m64_hop10_f8000_db80_L5-11_mean_joint_rand.npz \
  --test-folds 5 --variants timestral
```

For Timestral-5M, pass `--model mistralai/Timestral-5M` to `features.py` and use the cache `data/esc50/cache/Timestral-5M_m64_hop10_f8000_db80_L3-7_mean_joint_pre.npz`.

Data, caches and logs go to `data/esc50/`, which is git-ignored.

Useful `features.py` options: `--n-mels`, `--hop-ms`, `--fmax`, `--top-db`, `--layers` (indices or `first`/`mid`/`last`), `--pool` (`mean`, `max`, `last`), `--independent-rows`, `--random-init`. Useful `train.py` options: `--layer` (a single cached layer instead of the learned mix), `--k`, `--epochs`, `--seeds`.

### Environment notes

- **Apple GPU (MPS) is not supported.** Timestral's scaler computes statistics in float64, which MPS doesn't support; this also affects the forecaster. The scripts default to CUDA if available, otherwise CPU.
- **Custom TLS root certificates.** Behind a proxy with a custom root CA, add `--system-certs` to `uv` commands. `features.py` uses `truststore` for its own downloads (GitHub and the Hugging Face Hub).

## Possible follow-ups

- **Larger models:** `--model mistralai/Timestral-123M` or `mistralai/Timestral-209M`, given the clear gain from 5M to 28M.
- **Cross-bin attention ablation:** `--independent-rows`, to test whether variate attention helps.
- **Time resolution:** `--hop-ms 5` (32 patches) or `--hop-ms 20` (8 patches).
- **Layers and pooling:** `--layers first,mid,last --pool mean,max`.
- **Full controls:** random-init on all 5 folds, and for 5M.
- **Stronger heads:** an MLP, attention pooling over per-patch states (needs uncached states), or fine-tuning the last Timestral layers with SpecAugment.