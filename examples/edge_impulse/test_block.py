"""End-to-end check of the block on synthetic 3-axis data in Edge Impulse's file layout.

    uv run pytest examples/edge_impulse        (needs onnx, onnxruntime, onnxscript)
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
T, V, CLASSES = 250, 3, 3  # not a multiple of the patch size (32): exercises left-padding


def make(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Classes differ in tone frequency and in the gravity axis; axes are interleaved like the Raw block."""
    y = rng.integers(0, CLASSES, n)
    t = np.arange(T) / 32.0
    x = rng.normal(0, 0.3, (n, T, V))
    for i, c in enumerate(y):
        x[i] += np.sin(2 * np.pi * (1 + 2 * c) * t + rng.uniform(0, 6.28))[:, None] * rng.uniform(0.5, 1.5)
        x[i, :, c] += 1.0
    return x.reshape(n, T * V).astype(np.float32), np.eye(CLASSES, dtype=np.float32)[y]


def test_block(tmp_path):
    rng = np.random.default_rng(0)
    for split, n in (("train", 120), ("test", 60)):
        x, y = make(n, rng)
        np.save(tmp_path / f"X_split_{split}.npy", x)
        np.save(tmp_path / f"Y_split_{split}.npy", y)
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(HERE / "train.py"), "--data-directory", str(tmp_path),
                        "--out-directory", str(out), "--epochs", "30", "--axes", str(V)],
                       capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:])
    assert r.returncode == 0, r.stderr[-2000:]
    acc = float(r.stdout.split("test accuracy:")[1].split()[0])
    assert acc > 0.9, f"synthetic task should be easy, got {acc}"
    assert [p.name for p in out.iterdir()] == ["model.tflite"]  # EI would try (and fail) to convert any ONNX file


def test_static_encoder_matches_encoder_with_padding():
    from timestral_encoder import TimestralEncoder, pool_time
    from static_encoder import StaticEncoder

    enc = TimestralEncoder.from_pretrained("mistralai/Timestral-5M")
    x = torch.from_numpy(make(4, np.random.default_rng(1))[0]).reshape(4, T, V).transpose(1, 2)
    with torch.inference_mode():
        out = enc(x, layers=[3, 7])
        ref = torch.stack([pool_time(h, out.valid_mask, ("mean", "max")) for h in out.hidden_states], 1)
        got = StaticEncoder(enc.model, V, [3, 7], ("mean", "max")).eval()(x)
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)
