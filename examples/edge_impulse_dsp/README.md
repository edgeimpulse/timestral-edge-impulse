# Timestral embedding as an Edge Impulse custom DSP block

Outputs only the frozen Timestral embedding of a sensor window; no classifier. Follow it with any learn block that takes flat features (for example EI's built-in classifier). The learn block in `../edge_impulse` expects raw windows, so it does not sit after this one.

A window is the Raw-block layout `(T·V)` with axes interleaved; each axis is one Timestral variate. Features are the time-pooled hidden states, flattened as `(layers, axes, D·pools)`:

| Model | D | default features (last layer, mean pool, 3 axes) |
|---|---|---|
| Timestral-5M | 192 | 576 |
| Timestral-28M | 384 | 1152 |

Per-axis level is not included: the Timestral scaler removes it (see `src/timestral_encoder/encoder.py`).

## Files

| File | Role |
|---|---|
| `server.py` | DSP HTTP API (`GET /parameters`, `POST /run`, `POST /batch`) over `TimestralEncoder`; no export step. |
| `parameters.json` | Block definition and parameters (model, layers, pooling). |
| `Dockerfile`, `requirements.txt` | CPU image with the weights baked in (no network at runtime). |
| `push.sh` | Vendors `timestral` (the upstream clone) and `timestral_encoder` into the build context, then `edge-impulse-blocks push`. |
| `test_server.py` | Server output equals pooled `TimestralEncoder` states, for `/run` and `/batch`, on a window length that is not a multiple of the patch size. |

## Use

```bash
uv run pytest examples/edge_impulse_dsp                       # needs the Timestral-5M weights (HF Hub)

cd examples/edge_impulse_dsp
edge-impulse-blocks init        # once; a processing (DSP) block, keeping this folder's parameters.json
./push.sh
```

## Limits

- **No on-device implementation.** There is no C++ port, so a library deployment cannot include this block; Studio feature generation and live classification go through the server.
- **Window length** may be any value (left-padded to the patch size, 32); NaN is treated as missing. Axes come from the request.
- **One model resident per server.** A request that changes the model reloads it.
- **Not verified:** how Studio itself calls the block (`POST /run`, `/batch`, `GET /parameters` follow EI's example block), and `edge-impulse-blocks push` for a DSP block.
