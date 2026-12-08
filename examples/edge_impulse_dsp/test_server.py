"""The DSP server returns exactly the pooled `TimestralEncoder` states, for `/run` and `/batch`.

    uv run pytest examples/edge_impulse_dsp        (needs the Timestral-5M weights)
"""

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import torch

from server import Handler
from timestral_encoder import TimestralEncoder, pool_time

V = 3


def call(port: int, path: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data)) as r:
        return json.loads(r.read())


def test_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        info = call(port, "/parameters")
        assert info["type"] == "dsp" and info["info"]["port"] == 4446

        rng = np.random.default_rng(0)
        t = 250  # not a multiple of the patch size: exercises left-padding
        windows = rng.normal(0, 1, (5, t, V)).cumsum(1).astype(np.float32)
        x = windows.reshape(5, t * V)  # axes interleaved, as the Raw block emits
        params = {"model": "Timestral-5M", "layers": "mid,last", "pool": "mean,max"}
        base = {"axes": ["accX", "accY", "accZ"], "sampling_freq": 32, "draw_graphs": False,
                "implementation_version": 1, "params": params}

        enc = TimestralEncoder.from_pretrained("mistralai/Timestral-5M")
        with torch.inference_mode():
            out = enc(torch.from_numpy(windows).transpose(1, 2), layers=[3, 7])
            ref = torch.stack([pool_time(h, out.valid_mask, ("mean", "max")) for h in out.hidden_states], 1).flatten(1)

        batch = call(port, "/batch", {**base, "features": x.tolist()})
        assert batch["success"] and batch["output_config"] == {"type": "flat", "shape": {"width": ref.shape[1]}}
        np.testing.assert_allclose(np.array(batch["features"]), ref.numpy(), atol=1e-4)

        run = call(port, "/run", {**base, "features": x[2].tolist()})
        np.testing.assert_allclose(np.array(run["features"]), ref[2].numpy(), atol=1e-4)

        bad = call(port, "/run", {**base, "features": x[2].tolist()[:-1]})  # not a multiple of the axes
        assert bad["success"] is False and "axes" in bad["error"]
    finally:
        srv.shutdown()
