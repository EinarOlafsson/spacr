"""1186: one fast batched path for every embedding encoder.

The paper benchmark found ``embed_array`` with OpenPhenom at 52.5 cells/s
against 415 for a hand-written loop, whatever the batch size. On the
workstation the cause was outside the forward pass: a caller that embeds a
plate in many small calls reloaded the backbone on every call (about 80
cells/s at any batch size), and each call copied every channel twice on the
host. These tests pin the repaired path on a small CPU model:

* float32 results equal, bit for bit, the per-batch loop the encoders used
  before (scale and clip on the host, transpose, forward, copy back);
* the result does not depend on the batch size or the host block size;
* the forward pass runs ceil(n / batch_size) times per channel, so batching
  happens (a speed check that cannot be flaky);
* the backbone is loaded once for many calls with the same spec;
* ``precision`` is a setting: float32 by default and outside the fingerprint,
  bfloat16 close to float32 and inside it.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import spacr.embeddings as emb


class _Tiny(torch.nn.Module):
    """A small channel-agnostic encoder: per-plane conv, mean over planes."""

    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.conv = torch.nn.Conv2d(1, 8, 3, padding=1)
        with torch.no_grad():
            self.conv.weight.copy_(torch.randn(self.conv.weight.shape,
                                               generator=generator))
            self.conv.bias.copy_(torch.randn(8, generator=generator))
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        n, k, h, w = x.shape
        y = torch.relu(self.conv(x.reshape(n * k, 1, h, w)))
        return y.mean((-2, -1)).reshape(n, k, 8).mean(1)


@pytest.fixture
def tiny(monkeypatch):
    """OpenPhenom's name served by the tiny model, on the CPU."""
    model = _Tiny()
    loads = []

    def hub(name, info, torch_module):
        loads.append(name)
        return model, lambda net, x: net(x)

    monkeypatch.setattr(emb, "_hub_model", hub)
    monkeypatch.setitem(emb._FOUNDATION_MODELS, "openphenom",
                        dict(emb._FOUNDATION_MODELS["openphenom"], size=24))
    monkeypatch.setattr(emb, "_WORKER_ENCODERS", {})
    model.loads = loads
    return model


def _crops(n=37, side=20, channels=3):
    rng = np.random.default_rng(1186)
    return (rng.random((n, side, side, channels)) * 900).astype(np.float32)


def _before_1186(model, crops, scale, policy, batch_size):
    """The loop every encoder ran before 1186, kept here as the reference."""
    def run(stack):
        out = []
        with torch.no_grad():
            for start in range(0, stack.shape[0], batch_size):
                chunk = torch.from_numpy(np.ascontiguousarray(
                    stack[start:start + batch_size].transpose(0, 3, 1, 2)
                )).float().to("cpu")
                if chunk.shape[-2:] != (24, 24):
                    chunk = torch.nn.functional.interpolate(
                        chunk, size=(24, 24), mode="bilinear",
                        align_corners=False)
                out.append(model(chunk).detach().float().cpu().numpy())
        return np.concatenate(out, axis=0)

    planes = [np.clip(crops[..., c] / s, 0.0, 1.0)
              for c, s in enumerate(scale)]
    if policy == emb.CHANNEL_PROJECT:
        return run(np.stack(planes, axis=-1))
    return np.concatenate([run(np.repeat(p[..., None], 1, axis=-1))
                           for p in planes], axis=1)


@pytest.mark.parametrize("policy", [emb.CHANNEL_PER_CHANNEL,
                                    emb.CHANNEL_PROJECT])
def test_float32_equals_the_loop_before_1186_bit_for_bit(tiny, policy):
    crops = _crops()
    scale = (500.0, 700.0, 300.0)
    spec = emb.EmbeddingSpec(backbone="openphenom", channel_policy=policy,
                             batch_size=8, device="cpu", channel_scale=scale)
    result = emb.embed_array(crops, spec)
    expected = _before_1186(tiny, crops, scale, policy, 8)
    np.testing.assert_array_equal(result.values, expected)


def test_the_result_does_not_depend_on_batch_or_block_size(tiny, monkeypatch):
    crops = _crops()
    scale = (500.0, 700.0, 300.0)
    results = []
    for batch_size, block_pixels in ((1, emb._EMBED_BLOCK_PIXELS),
                                     (5, emb._EMBED_BLOCK_PIXELS),
                                     (64, emb._EMBED_BLOCK_PIXELS),
                                     (4, 3 * 20 * 20 * 4)):
        monkeypatch.setattr(emb, "_EMBED_BLOCK_PIXELS", block_pixels)
        spec = emb.EmbeddingSpec(backbone="openphenom", batch_size=batch_size,
                                 device="cpu", channel_scale=scale)
        results.append(emb.embed_array(crops, spec).values)
    for values in results[1:]:
        np.testing.assert_allclose(values, results[0], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("batch_size", [1, 6, 16, 100])
def test_the_forward_pass_runs_once_per_batch(tiny, monkeypatch, batch_size):
    monkeypatch.setattr(emb, "_EMBED_BLOCK_PIXELS", 16 * 20 * 20)
    crops = _crops(n=37)
    spec = emb.EmbeddingSpec(backbone="openphenom", batch_size=batch_size,
                             device="cpu", channel_scale=(1.0, 1.0, 1.0))
    emb.embed_array(crops, spec)
    assert tiny.calls == 3 * math.ceil(37 / batch_size)


def test_many_small_calls_load_the_backbone_once(tiny):
    crops = _crops(n=40)
    spec = emb.EmbeddingSpec(backbone="openphenom", batch_size=8,
                             device="cpu", channel_scale=(1.0, 2.0, 3.0))
    whole = emb.embed_array(crops, spec).values
    parts = [emb.embed_array(crops[i:i + 10], spec).values
             for i in range(0, 40, 10)]
    assert tiny.loads == ["openphenom"]
    np.testing.assert_allclose(np.concatenate(parts), whole,
                               rtol=1e-6, atol=1e-6)
    emb.embed_array(crops[:4], emb.EmbeddingSpec(
        backbone="openphenom", batch_size=4, device="cpu",
        channel_scale=(1.0, 2.0, 3.0)))
    assert tiny.loads == ["openphenom", "openphenom"]


def test_an_encoder_returning_a_view_of_its_input_is_copied(monkeypatch):
    monkeypatch.setattr(emb, "_EMBED_BLOCK_PIXELS", 2 * 4 * 4)
    crops = _crops(n=7, side=4, channels=2)

    def encoder(stack):
        return stack.reshape(len(stack), -1)[:, :2]

    encoder.in_channels = None
    spec = emb.EmbeddingSpec(batch_size=2, normalize=False)
    values = emb.embed_array(crops, spec, encoder=encoder).values
    expected = np.concatenate(
        [crops[..., c].reshape(7, -1)[:, :2] for c in range(2)], axis=1)
    np.testing.assert_array_equal(values, expected)


def test_precision_is_a_setting_and_float32_keeps_the_fingerprint(tiny):
    assert emb.EmbeddingSpec().precision == emb.PRECISION_FLOAT32
    assert emb.EmbeddingSpec().fingerprint() == "c023bbbf4fba87d0"
    bf16 = emb.EmbeddingSpec(precision=emb.PRECISION_BFLOAT16)
    assert bf16.fingerprint() != emb.EmbeddingSpec().fingerprint()
    with pytest.raises(emb.EmbeddingError, match="unknown precision"):
        emb.EmbeddingSpec(precision="int8")

    crops = _crops()
    scale = (500.0, 700.0, 300.0)
    exact = emb.embed_array(crops, emb.EmbeddingSpec(
        backbone="openphenom", batch_size=8, device="cpu",
        channel_scale=scale)).values
    half = emb.embed_array(crops, emb.EmbeddingSpec(
        backbone="openphenom", batch_size=8, device="cpu",
        channel_scale=scale, precision=emb.PRECISION_BFLOAT16)).values
    assert half.dtype == np.float32
    assert not np.array_equal(half, exact)
    cosine = (half * exact).sum(1) / (np.linalg.norm(half, axis=1)
                                      * np.linalg.norm(exact, axis=1))
    assert cosine.min() > 0.999


def test_every_encoder_loop_is_the_shared_one():
    import inspect

    for loader in (emb._timm_encoder, emb._foundation_encoder,
                   emb._dino_encoder):
        source = inspect.getsource(loader)
        assert "_encode_batches(" in source, loader.__name__
        assert ".cpu().numpy()" not in source, loader.__name__
