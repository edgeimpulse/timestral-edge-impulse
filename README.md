# Timestral encoder, ESC-50 and Edge Impulse blocks

Code built on top of [Timestral](https://github.com/mistralai/timestral), which is **not** part of this repo: clone it
next to the sources, where `pyproject.toml` and `push.sh` expect it.

```bash
git clone https://github.com/mistralai/timestral.git timestral    # git-ignored
git -C timestral checkout a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff  # the pinned commit
uv sync --frozen
uv run pytest                                                      # needs the Timestral-5M weights (HF Hub)
```

To use another checkout, change `[tool.uv.sources]` in `pyproject.toml` and set `TIMESTRAL_DIR` for `push.sh`.

| Path | Contents |
|---|---|
| `src/timestral_encoder/` | `TimestralEncoder` (context-only pass, hidden states of chosen layers) and `pool_time`. Uses the upstream package unchanged. |
| `tests/test_encoder.py` | Encoder tests. |
| `examples/esc50/` | ESC-50 classification on log-mel features. |
| `examples/edge_impulse/` | Edge Impulse custom learning block (embedding + trained head, exports `model.tflite`). |
| `examples/edge_impulse_dsp/` | Edge Impulse custom DSP block that outputs the embedding. |

Pins, in `src/timestral_encoder/revisions.py`: the upstream code commit (checked by `tests/test_pins.py`) and the Hugging Face
revision of each checkpoint, which `TimestralEncoder.from_pretrained` and the Docker images use. `timestral_encoder` imports
`forecaster`, `loading`, `masks` and `model` from upstream.
