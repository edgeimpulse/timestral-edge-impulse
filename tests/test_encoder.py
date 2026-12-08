import pytest
import torch

from timestral import TimestralConfig, TimestralModel
from timestral_encoder import TimestralEncoder, pool_time

KNOTS = (0.05, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.95)
PS = 8


def tiny_model() -> TimestralModel:
    config = TimestralConfig(
        patch_size=PS,
        d_model=32,
        num_heads=4,
        mlp_hidden_dim=64,
        block_schedule=("time", "time_variate", "time", "time_variate"),
        quantile_knots=KNOTS,
        block_size=4,
        context_length=256,
    )
    torch.manual_seed(0)
    model = TimestralModel(config)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.05)
    return model.eval()


def data(b: int, v: int, t: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, v, t, generator=g).cumsum(-1)


@torch.inference_mode()
def test_shapes_layers_and_padding_mask() -> None:
    enc = TimestralEncoder(tiny_model())
    x = data(2, 3, 61)  # not a patch multiple: left-padded to 64
    x[0, 1, 20:30] = float("nan")
    out = enc(x)
    assert out.layer_indices == (0, 1, 2, 3)
    assert len(out.hidden_states) == 4
    for h in out.hidden_states:
        assert h.shape == (2, 3, 64 // PS, 32)
        assert torch.isfinite(h).all()
    assert out.valid_mask.shape == (2, 3, 8)
    assert out.valid_mask.all()  # 3 padded steps share the first patch with observed ones

    x2 = torch.cat([torch.full((2, 3, 20), float("nan")), data(2, 3, 44)], dim=-1)  # late start
    out2 = enc(x2, layers=[-1, 1])
    assert out2.layer_indices == (3, 1)
    assert not out2.valid_mask[..., :2].any() and out2.valid_mask[..., 3:].all()


@torch.inference_mode()
def test_last_layer_matches_forecast_path_context_states() -> None:
    model = tiny_model()
    enc = TimestralEncoder(model)
    x = data(2, 3, 64, seed=1)
    x[1, 0, 10:17] = float("nan")
    rows, mask = enc.prepare(x)
    b, v, t = rows.shape

    captured = {}
    handle = model.transformer.register_forward_hook(lambda m, i, o: captured.__setitem__("h", o))
    try:
        group_ids = torch.arange(b).repeat_interleave(v)
        model.predict_block(rows.reshape(b * v, t), mask.reshape(b * v, t), group_ids, horizon_patches=3)
    finally:
        handle.remove()
    n = t // PS
    expected = captured["h"][:, :n].reshape(b, v, n, -1)
    torch.testing.assert_close(enc(x, layers=-1).hidden_states[0], expected, rtol=1e-5, atol=1e-5)


@torch.inference_mode()
def test_batch_isolation_and_independent_rows() -> None:
    enc = TimestralEncoder(tiny_model())
    x = data(2, 3, 48, seed=2)
    base = enc(x).hidden_states[-1]
    y = x.clone()
    y[1] = 100 * data(1, 3, 48, seed=9)[0]
    torch.testing.assert_close(enc(y).hidden_states[-1][0], base[0], rtol=0, atol=1e-6)
    assert not torch.allclose(enc(y).hidden_states[-1][1], base[1])

    # Joint mode: rows of a sample interact. Independent mode: each row encodes as if alone.
    z = x.clone()
    z[0, 2] = 50 * data(1, 1, 48, seed=5)[0, 0]
    assert not torch.allclose(enc(z).hidden_states[-1][0, 0], base[0, 0], atol=1e-4)
    indep = enc(x, independent_rows=True).hidden_states[-1]
    alone = enc(x[0, 0]).hidden_states[-1][0, 0]
    torch.testing.assert_close(indep[0, 0], alone, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(enc(z, independent_rows=True).hidden_states[-1][0, 0], indep[0, 0], rtol=0, atol=1e-6)


@torch.inference_mode()
def test_permutation_equivariance_across_rows() -> None:
    """Variate attention has no positional encoding, so permuting rows permutes the states."""
    enc = TimestralEncoder(tiny_model())
    x = data(1, 4, 40, seed=3)
    perm = torch.tensor([2, 0, 3, 1])
    torch.testing.assert_close(
        enc(x[:, perm]).hidden_states[-1], enc(x).hidden_states[-1][:, perm], rtol=1e-5, atol=1e-5
    )


def test_pool_time() -> None:
    h = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    valid = torch.tensor([[False, True, True, True], [False, False, False, False]])
    out = pool_time(h, valid, ("mean", "max", "last"))
    assert out.shape == (2, 9)
    torch.testing.assert_close(out[0, :3], h[0, 1:].mean(0))
    torch.testing.assert_close(out[0, 3:6], h[0, 1:].amax(0))
    torch.testing.assert_close(out[0, 6:], h[0, -1])
    assert (out[1] == 0).all()
    with pytest.raises(AssertionError):
        pool_time(h, valid, ("median",))