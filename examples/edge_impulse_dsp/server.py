"""Edge Impulse custom DSP block: the frozen Timestral embedding of a sensor window as features.

Serves the DSP-block HTTP API (`GET /parameters`, `POST /run`, `POST /batch`). A window is the
Raw-block layout `(T * V)` with the `V` axes interleaved; each axis is one Timestral variate.
Features are the time-pooled hidden states, flattened as `(layers, axes, D * pools)`.
Windows may have any length (left-padded to the patch size) and may contain NaN.
"""

import json
import os
import traceback
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

from timestral_encoder import TimestralEncoder, pool_time

HERE = Path(__file__).parent


@lru_cache(maxsize=1)  # ponytail: one model resident; a request that switches models reloads
def load(model: str) -> TimestralEncoder:
    return TimestralEncoder.from_pretrained(f"mistralai/{model}")


def resolve_layers(spec: str, n: int) -> list[int]:
    named = {"first": 0, "mid": n // 2 - 1, "last": n - 1}
    return sorted({named[s] if s in named else int(s) % n for s in spec.split(",")})


@torch.inference_mode()
def embed(windows, n_axes: int, model: str = "Timestral-5M", layers: str = "last", pool: str = "mean",
          batch: int = 16) -> np.ndarray:
    """`N` interleaved windows `(T * V)` to features `(N, len(layers) * V * D * len(pool))`."""
    enc = load(model)
    ls, modes = resolve_layers(layers, enc.num_layers), tuple(pool.split(","))
    x = torch.as_tensor(np.asarray(windows, dtype=np.float32))
    assert x.dim() == 2 and x.shape[1] % n_axes == 0, f"window of {x.shape[-1]} values is not a multiple of {n_axes} axes"
    x = x.reshape(len(x), -1, n_axes).transpose(1, 2)  # (N, V, T)
    out = []
    for i in range(0, len(x), batch):
        e = enc(x[i : i + batch], layers=ls)
        out.append(torch.stack([pool_time(h, e.valid_mask, modes) for h in e.hidden_states], dim=1).flatten(1))
    return torch.cat(out).numpy()


class Handler(BaseHTTPRequestHandler):
    def reply(self, obj, code: int = 200, ctype: str = "application/json") -> None:
        body = obj.encode() if isinstance(obj, str) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/":
            self.reply("Edge Impulse DSP block: Timestral embedding", ctype="text/plain")
        elif self.path == "/parameters":
            self.reply({**json.loads((HERE / "parameters.json").read_text()), "version": 1})
        else:
            self.reply(f"Invalid path {self.path}\n", 404, "text/plain")

    def do_POST(self) -> None:
        if self.path not in ("/run", "/batch"):
            return self.reply(f"Invalid path {self.path}\n", 404, "text/plain")
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body.get("features") and "params" in body and body.get("axes"), "need features, axes and params"
            p = {k.replace("-", "_"): v for k, v in body["params"].items()}  # EI may send dashed names
            opts = {k: str(p[k]) for k in ("model", "layers", "pool") if k in p}
            windows = [body["features"]] if self.path == "/run" else body["features"]
            feats = embed(windows, len(body["axes"]), **opts)
            cfg = {"type": "flat", "shape": {"width": feats.shape[1]}}
            if self.path == "/run":
                self.reply({"success": True, "features": feats[0].tolist(), "graphs": [], "fft_used": [],
                            "output_config": cfg})
            else:
                self.reply({"success": True, "features": feats.tolist(), "labels": [], "output_config": cfg,
                            "state": None})
        except Exception as e:  # EI reads failures from a 200 response
            traceback.print_exc()
            self.reply({"success": False, "error": str(e)})

    def log_message(self, *args) -> None:
        pass


if __name__ == "__main__":
    host, port = os.environ.get("HOST", "0.0.0.0"), int(os.environ.get("PORT", 4446))
    print(f"Listening on {host}:{port}", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()
