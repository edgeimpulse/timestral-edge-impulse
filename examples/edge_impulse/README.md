# Timestral as an Edge Impulse custom learning block

Time-series classification on Raw-block windows: a frozen Timestral encoder embeds each window and only a small head is trained. The block writes one float32 `model.tflite` (raw features in, class probabilities out, batch 1) for **cloud inference**. It does not target MCUs: even Timestral-5M is about 18 MB.

```text
Raw-block features (T·V, axes interleaved)  →  (V, T)  →  frozen Timestral encoder (mid + last layer)
  → mean/max pool over patches, per axis  →  learned layer mix → LayerNorm → shared Linear(→k) → flatten
  → (+ per-axis mean/std) → Dropout → Linear → softmax
```

The head is the `timestral+stats` head from `examples/esc50/train.py`, with sensor axes in place of mel bins. Per-axis mean/std are on by default because the Timestral scaler removes each row's level, which on accelerometer data carries orientation.

## Files

| File | Role |
|---|---|
| `train.py` | Entrypoint: adapts EI data, embeds once, trains the head, exports TFLite (PyTorch → ONNX → onnx2tf), checks it against PyTorch. |
| `static_encoder.py` | `TimestralEncoder` for fully observed fixed-shape windows, traceable to ONNX/TFLite: float32 scaler, no float64 or custom ops (equal to `TimestralEncoder` to float32 rounding). |
| `model.py` | `Head` and the exported `Classifier`. |
| `parameters.json` | Block parameters shown in Studio (model, axes, layers, pooling, stats, k, epochs, lr, dropout). |
| `Dockerfile`, `requirements.txt` | CPU image with the weights baked in (no network at training time). |
| `push.sh` | Vendors `timestral` (the upstream clone) and `timestral_encoder` into the build context, then `edge-impulse-blocks push`. |
| `test_block.py` | Synthetic end-to-end test: training, TFLite export, TFLite-vs-PyTorch parity. |

## Use

```bash
uv run --extra edge-impulse pytest examples/edge_impulse     # local check, needs the 5M weights (HF Hub)

cd examples/edge_impulse
edge-impulse-blocks init        # once; a machine-learning (learning) block, keeping this folder's parameters.json
./push.sh
```

In Studio, add the block to the impulse after a **Raw data** block (set scaling to 1 so values keep their units).

## Constraints

- **Window length** can be any value: like `TimestralEncoder`, windows are left-padded to a multiple of the patch size (32) with unobserved zeros, and cut to the last 32,768 samples. Windows must have no missing values.
- **Axes** (`--axes`) must match the Raw block. The block takes it as a parameter; I did not check whether `train_input.json` also exposes it.
- **Train/test split:** EI splits by sample. With overlapping windows from the same subject on both sides, test accuracy is inflated; upload with a subject-based train/test split.
- **Why the block writes TFLite itself:** EI's own ONNX to TFLite conversion (older onnx2tf / onnx-tf) fails on this graph (IR version, `LayerNormalization`). The exported file is plain float32 TFLite: no custom or Flex ops, so it loads in a stock interpreter. `train.py` runs it with `ai_edge_litert` and fails if it differs from PyTorch by more than 1e-2 in probability. `static_encoder.py` splits the fused QKV projection without a 5D permute (onnx2tf lays that tensor out wrongly); the `timestral` package itself is untouched.
- **Converter version matters:** `requirements.txt` pins `onnx2tf==1.28.8`, the version `uv.lock` uses. onnx2tf 2.6.9 (new `flatbuffer_direct` backend) produced a TFLite whose scaler divisor became 0, giving NaN on windows with a constant axis (found in Studio on PPG-DaLiA; the ONNX was fine). `train.py` prints the first bad op and window when the TFLite-vs-PyTorch check fails.
- **Not verified here:** `edge-impulse-blocks push` and EI Studio's handling of the file.
- No validation set is used: the head trains for a fixed number of epochs and the test-split accuracy is reported, as in the ESC-50 experiment.
