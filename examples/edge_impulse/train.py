"""Edge Impulse custom learning block: frozen Timestral embedding + trained classification head.

Time-series classification on Raw-block features. Each window is `(T * V)` with the `V`
axes interleaved; it is reshaped to `(V, T)` (axes are Timestral variates), embedded once by
the frozen encoder, and only the head is trained on the cached features. Writes a single
`model.tflite` (float32; raw features in, class probabilities out; batch 1) for cloud inference.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from ai_edge_litert.interpreter import Interpreter, OpResolverType
from torch import nn

from timestral_encoder import TimestralEncoder

from model import Classifier, Head, row_stats
from static_encoder import StaticEncoder


def resolve_layers(spec: str, n: int) -> list[int]:
    named = {"first": 0, "mid": n // 2 - 1, "last": n - 1}
    return sorted({named[s] if s in named else int(s) % n for s in spec.split(",")})


def to_series(x: np.ndarray, n_vars: int) -> torch.Tensor:
    """`(N, T * V)` interleaved features to `(N, V, T)`."""
    assert x.shape[1] % n_vars == 0, f"{x.shape[1]} features is not a multiple of axes={n_vars}"
    assert np.isfinite(x).all(), "features contain NaN or inf"
    return torch.from_numpy(x).float().reshape(len(x), -1, n_vars).transpose(1, 2).contiguous()


@torch.inference_mode()
def embed(enc: StaticEncoder, x: torch.Tensor, device: str, batch: int = 32) -> torch.Tensor:
    return torch.cat([enc(x[i : i + batch].to(device)).cpu() for i in range(0, len(x), batch)])


def train_head(head: Head, feats, stats, labels, args) -> None:
    opt = torch.optim.AdamW(head.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    for epoch in range(args.epochs):
        head.train()
        total = 0.0
        for idx in torch.randperm(len(labels)).split(args.batch):
            opt.zero_grad()
            loss = loss_fn(head(feats[idx], stats[idx]), labels[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"epoch {epoch + 1}/{args.epochs} loss {total / len(labels):.4f}", flush=True)
    head.eval()


def export_tflite(clf: Classifier, x: torch.Tensor, path: Path) -> None:
    """PyTorch to ONNX (batch 1) to float32 TFLite via onnx2tf.

    Edge Impulse converts ONNX itself with older tools that fail on this graph, so the block
    writes the TFLite file directly.
    """
    clf = clf.cpu().eval()
    with tempfile.TemporaryDirectory() as tmp:
        onnx_path, tf_dir = Path(tmp) / "model.onnx", Path(tmp) / "tf"
        with torch.no_grad():
            torch.onnx.export(clf, (x[:1],), str(onnx_path), input_names=["features"],
                              output_names=["probabilities"], dynamo=True, external_data=False)
        env = {**os.environ, "PATH": os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]])}
        subprocess.run([sys.executable, "-m", "onnx2tf", "-i", str(onnx_path), "-o", str(tf_dir), "-n"],
                       check=True, env=env)  # env: onnx2tf calls the `onnxsim` executable
        shutil.copy(tf_dir / "model_float32.tflite", path)


def run_tflite(path: Path, x: np.ndarray, delegates: bool = True) -> np.ndarray:
    """Probabilities of each row of `x` `(N, T * V)` from the TFLite model, one window at a time."""
    kind = OpResolverType.AUTO if delegates else OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES  # no XNNPACK
    it = Interpreter(model_path=str(path), experimental_op_resolver_type=kind)  # fails on custom/flex ops
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    out = []
    for row in x:
        it.set_tensor(i["index"], row[None])
        it.invoke()
        out.append(it.get_tensor(o["index"])[0])
    return np.stack(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-directory", type=Path, required=True)
    p.add_argument("--out-directory", type=Path, required=True)
    p.add_argument("--info-file", default=None, help="train_input.json; unused")
    p.add_argument("--model", default="Timestral-5M")
    p.add_argument("--axes", type=int, default=3, help="sensor axes (variates) in the Raw block")
    p.add_argument("--layers", default="mid,last", help="comma list of indices or first/mid/last")
    p.add_argument("--pool", default="mean,max", help="comma list of mean/max/last")
    p.add_argument("--stats", default="yes", choices=["yes", "no"], help="add per-axis mean/std to the head")
    p.add_argument("--k", type=int, default=16, help="per-axis projection width")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--batch", type=int, default=64)
    args, _ = p.parse_known_args()  # EI may add arguments we do not use

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"  # not MPS: the scaler needs float64
    d = args.data_directory
    x_tr, x_te = (to_series(np.load(d / f"X_split_{s}.npy"), args.axes) for s in ("train", "test"))
    y_tr, y_te = (torch.from_numpy(np.load(d / f"Y_split_{s}.npy")).argmax(-1) for s in ("train", "test"))
    n_classes = int(np.load(d / "Y_split_train.npy").shape[1])
    print(f"train {tuple(x_tr.shape)}, test {tuple(x_te.shape)}, {n_classes} classes, device {device}")

    encoder = TimestralEncoder.from_pretrained(f"mistralai/{args.model}", device=device)
    layers = resolve_layers(args.layers, encoder.num_layers)
    pool = tuple(args.pool.split(","))
    enc = StaticEncoder(encoder.model, args.axes, layers, pool).eval()
    print(f"{args.model}: layers {layers}, pool {pool}, patch {encoder.patch_size}, d_model {encoder.d_model}")

    f_tr, f_te = embed(enc, x_tr, device), embed(enc, x_te, device)
    s_tr, s_te = row_stats(x_tr), row_stats(x_te)
    mu, sd = s_tr.mean(0), s_tr.std(0).clamp_min(1e-6)
    head = Head(len(layers), args.axes, f_tr.shape[-1], args.k, n_classes, args.dropout, args.stats == "yes")
    train_head(head, f_tr, (s_tr - mu) / sd, y_tr, args)

    with torch.no_grad():
        acc = (head(f_te, (s_te - mu) / sd).argmax(-1) == y_te).float().mean().item()
    print(f"test accuracy: {acc:.4f}")

    args.out_directory.mkdir(parents=True, exist_ok=True)
    clf = Classifier(enc, head, mu, sd)
    flat = lambda x: x.transpose(1, 2).reshape(len(x), -1)  # back to EI's interleaved layout
    out = args.out_directory / "model.tflite"
    export_tflite(clf, flat(x_te), out)

    # Parity: the exported model must agree with the PyTorch model on held-out windows.
    xs = flat(x_te[:64])
    got = run_tflite(out, xs.numpy())
    with torch.no_grad():
        ref = clf(xs).numpy()
    err = np.abs(got - ref).max()
    print(f"tflite vs torch: max |dp| {err:.2e}, argmax agree {(got.argmax(-1) == ref.argmax(-1)).mean():.3f}")
    if not err < 1e-2:  # also true for nan
        report_mismatch(out, xs.numpy(), got, ref, args.axes)
        raise AssertionError("TFLite export does not match the PyTorch model")


def report_mismatch(path: Path, xs: np.ndarray, got: np.ndarray, ref: np.ndarray, n_vars: int) -> None:
    """Say which windows differ and whether the XNNPACK delegate is to blame."""
    plain = run_tflite(path, xs, delegates=False)
    per_window = np.abs(got - ref).max(-1)
    print(f"non-finite rows: torch {np.flatnonzero(~np.isfinite(ref).all(-1)).tolist()}, "
          f"tflite {np.flatnonzero(~np.isfinite(got).all(-1)).tolist()}, "
          f"tflite without XNNPACK {np.flatnonzero(~np.isfinite(plain).all(-1)).tolist()}")
    print(f"tflite without XNNPACK vs torch: max |dp| {np.abs(plain - ref).max():.2e}")
    for i in np.flatnonzero(~(per_window < 1e-2))[:5]:
        w = xs[i].reshape(-1, n_vars)
        print(f"window {i}: err {per_window[i]:.2e}, torch {ref[i].round(4).tolist()}, tflite {got[i].round(4).tolist()}, "
              f"min {w.min(0).round(4).tolist()}, max {w.max(0).round(4).tolist()}, std {w.std(0).round(6).tolist()}")
    for i in np.flatnonzero(~np.isfinite(plain).all(-1))[:2]:
        first_nonfinite_op(path, xs[i])
    bad = np.flatnonzero(~(per_window < 1e-2))
    if len(bad):  # the full window, to reproduce the failure offline: np.array(<values>, dtype=np.float32)
        print(f"window {bad[0]} values ({xs.shape[1]} floats, axes interleaved): " + ",".join(f"{v:.9g}" for v in xs[bad[0]]))


def first_nonfinite_op(path: Path, x: np.ndarray) -> None:
    """Run one window keeping every tensor and print the first op whose output is non-finite."""
    it = Interpreter(model_path=str(path), experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
                     experimental_preserve_all_tensors=True)
    it.allocate_tensors()
    it.set_tensor(it.get_input_details()[0]["index"], x[None])
    it.invoke()
    names = {t["index"]: t["name"] for t in it.get_tensor_details()}

    def stats(idx: int) -> str:
        try:
            a = np.asarray(it.get_tensor(idx))
        except ValueError:
            return "?"
        if not np.issubdtype(a.dtype, np.floating):
            return f"{a.dtype}"
        f = a[np.isfinite(a)]
        return f"{a.shape} nonfinite {int((~np.isfinite(a)).sum())} range [{f.min() if f.size else 'n/a'}, {f.max() if f.size else 'n/a'}]"

    for op in it._get_ops_details():
        outs = [o for o in op["outputs"] if o >= 0]
        if any(stats(o).split("nonfinite ")[-1].split(" ")[0] not in ("0", "?") and "nonfinite" in stats(o) for o in outs):
            print(f"first non-finite op #{op['index']} {op['op_name']}")
            for i in op["inputs"]:
                if i >= 0:
                    print(f"  in  {names[i]}: {stats(i)}")
            for o in outs:
                print(f"  out {names[o]}: {stats(o)}")
            return
    print("no op output is non-finite when run alone")

if __name__ == "__main__":
    main()
