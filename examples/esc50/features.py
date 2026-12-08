"""ESC-50 log-mel features and cached, time-pooled Timestral embeddings.

Mel bins are the variates: a clip's log-mel spectrogram `(n_mels, frames)` is encoded as
one series with `n_mels` rows. Hidden states are pooled over time per bin (the bin axis is
kept, since variate attention has no positional encoding) and cached in fp16.

    uv run --system-certs --extra audio python examples/esc50/features.py \
        --model mistralai/Timestral-28M

Outputs, under `--root` (default `data/esc50`):

- `logmel_<config>.npz`: log-mel `(2000, n_mels, frames)` fp16, labels, folds.
- `cache/<tag>.npz`: embeddings `(2000, L, n_mels, D * len(pool))` fp16, per-bin log-mel
  mean/std `(2000, n_mels, 2)`, labels, folds, layer indices.
"""

import argparse
import csv
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch

from timestral import TimestralModel
from timestral_encoder import TimestralEncoder, pool_time

ESC50_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
SAMPLE_RATE = 44100


def use_system_certs() -> None:
    """Verify TLS against the OS trust store (needed behind proxies with a custom root CA)."""
    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass


def download_esc50(root: Path) -> Path:
    base = root / "ESC-50-master"
    if (base / "meta" / "esc50.csv").exists():
        return base
    root.mkdir(parents=True, exist_ok=True)
    zpath = root / "esc50.zip"
    if not zpath.exists():
        tmp = root / "esc50.zip.part"
        with urllib.request.urlopen(ESC50_URL) as r, open(tmp, "wb") as f:
            done = 0
            while chunk := r.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                print(f"\rdownloading ESC-50: {done / 2**20:.0f} MB", end="", flush=True)
        print()
        tmp.rename(zpath)
    print("extracting ESC-50")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(root)
    zpath.unlink()
    return base


def read_meta(base: Path) -> list[dict]:
    with open(base / "meta" / "esc50.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: r["filename"])
    return rows


def mel_filterbank(n_fft: int, sr: int, n_mels: int, fmin: float, fmax: float) -> torch.Tensor:
    """`(n_mels, n_fft // 2 + 1)` HTK-scale triangular filters with Slaney area normalization."""
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mels = np.linspace(2595 * np.log10(1 + fmin / 700), 2595 * np.log10(1 + fmax / 700), n_mels + 2)
    hz = 700 * (10 ** (mels / 2595) - 1)
    lo, ce, hi = hz[:-2, None], hz[1:-1, None], hz[2:, None]
    fb = np.maximum(0, np.minimum((freqs[None] - lo) / (ce - lo), (hi - freqs[None]) / (hi - ce)))
    fb *= 2 / (hi - lo)
    return torch.from_numpy(fb).float()


def log_mel(wave: torch.Tensor, fb: torch.Tensor, n_fft: int, win: int, hop: int, top_db: float) -> torch.Tensor:
    """`(n_mels, frames)` log-mel in dB, floored at `top_db` below the clip maximum."""
    spec = torch.stft(wave, n_fft, hop_length=hop, win_length=win, window=torch.hann_window(win),
                      center=True, return_complex=True)
    db = 10 * torch.log10((fb @ spec.abs().pow(2)).clamp_min(1e-10))
    return torch.maximum(db, db.amax() - top_db)


def compute_logmel(base: Path, out: Path, n_mels: int, hop_ms: float, fmax: float, top_db: float) -> dict:
    if out.exists():
        d = np.load(out)
        return {k: d[k] for k in d.files}
    import soundfile as sf

    meta = read_meta(base)
    hop = round(SAMPLE_RATE * hop_ms / 1000)
    win = round(SAMPLE_RATE * 0.025)
    fb = mel_filterbank(2048, SAMPLE_RATE, n_mels, 0.0, fmax)
    mels = []
    t0 = time.time()
    for i, row in enumerate(meta):
        wave, sr = sf.read(base / "audio" / row["filename"], dtype="float32", always_2d=True)
        assert sr == SAMPLE_RATE, f"{row['filename']}: expected {SAMPLE_RATE} Hz, got {sr}"
        mels.append(log_mel(torch.from_numpy(wave.mean(axis=1)), fb, 2048, win, hop, top_db))
        if (i + 1) % 200 == 0:
            print(f"log-mel {i + 1}/{len(meta)} ({time.time() - t0:.0f}s)")
    d = {
        "logmel": torch.stack(mels).numpy().astype(np.float16),
        "labels": np.array([int(r["target"]) for r in meta]),
        "folds": np.array([int(r["fold"]) for r in meta]),
        "filenames": np.array([r["filename"] for r in meta]),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **d)
    return d


def resolve_layers(spec: str, n: int) -> list[int]:
    named = {"first": 0, "mid": n // 2 - 1, "last": n - 1}
    return sorted({named[s] if s in named else int(s) % n for s in spec.split(",")})


@torch.inference_mode()
def embed(encoder: TimestralEncoder, mels: torch.Tensor, layers: list[int], modes: tuple[str, ...], batch: int,
          independent_rows: bool) -> np.ndarray:
    out = []
    t0 = time.time()
    for i in range(0, len(mels), batch):
        x = mels[i : i + batch].float().to(encoder.device)
        enc = encoder(x, layers=layers, independent_rows=independent_rows)
        pooled = torch.stack([pool_time(h, enc.valid_mask, modes) for h in enc.hidden_states], dim=1)
        out.append(pooled.half().cpu())
        if (i // batch + 1) % 10 == 0:
            print(f"embedded {i + len(x)}/{len(mels)} ({time.time() - t0:.0f}s)")
    return torch.cat(out).numpy()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=Path("data/esc50"))
    p.add_argument("--model", default="mistralai/Timestral-28M")
    # Not MPS: the Timestral scaler computes statistics in float64, which MPS does not support.
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--n-mels", type=int, default=64)
    p.add_argument("--hop-ms", type=float, default=10.0)
    p.add_argument("--fmax", type=float, default=8000.0)
    p.add_argument("--top-db", type=float, default=80.0)
    p.add_argument("--layers", default="mid,last", help="comma list of indices or first/mid/last")
    p.add_argument("--pool", default="mean", help="comma list of mean/max/last")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--independent-rows", action="store_true", help="disable cross-bin variate attention")
    p.add_argument("--random-init", action="store_true", help="same architecture, untrained weights")
    args = p.parse_args()

    use_system_certs()
    base = download_esc50(args.root)
    mel_tag = f"m{args.n_mels}_hop{args.hop_ms:g}_f{args.fmax:g}_db{args.top_db:g}"
    data = compute_logmel(base, args.root / f"logmel_{mel_tag}.npz", args.n_mels, args.hop_ms, args.fmax, args.top_db)
    logmel = data["logmel"].astype(np.float32)
    stats = np.stack([logmel.mean(-1), logmel.std(-1)], axis=-1).astype(np.float32)
    print(f"log-mel {logmel.shape}, range [{logmel.min():.1f}, {logmel.max():.1f}] dB")

    encoder = TimestralEncoder.from_pretrained(args.model, device=args.device)
    if args.random_init:
        torch.manual_seed(0)
        encoder = TimestralEncoder(TimestralModel(encoder.config).to(args.device).eval())
    layers = resolve_layers(args.layers, encoder.num_layers)
    modes = tuple(args.pool.split(","))
    print(f"{args.model}: {encoder.num_layers} layers, d_model {encoder.d_model}, patch {encoder.patch_size}; "
          f"layers {layers}, pool {modes}, device {args.device}")

    feats = embed(encoder, torch.from_numpy(logmel), layers, modes, args.batch, args.independent_rows)
    tag = "_".join([
        args.model.split("/")[-1], mel_tag, "L" + "-".join(map(str, layers)), "-".join(modes),
        "indep" if args.independent_rows else "joint", "rand" if args.random_init else "pre",
    ])
    out = args.root / "cache" / f"{tag}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, feats=feats, stats=stats, labels=data["labels"], folds=data["folds"], layers=np.array(layers))
    print(f"saved {out} feats {feats.shape} ({feats.nbytes / 2**20:.0f} MB)")


if __name__ == "__main__":
    main()