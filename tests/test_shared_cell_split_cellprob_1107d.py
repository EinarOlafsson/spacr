"""Item 1107d (B): the OPS phenotype path hands the cell model's cellprob map
to the shared_cell_split 'evidence' test, in memory, as an independent
boundary signal (ops_ph_shared_cell_split_cellprob, off by default).

Before, no Measure or OPS caller had a cellprob map at pairing time, so real
'evidence' runs judged every cut by the nucleus stain alone
(boundary_signal 'none').
"""
import numpy as np
import pytest
from scipy import ndimage

from spacr import _mask_tracing, ops_engine
from spacr.ops_sample import _pair_nuclei_with_cells
from spacr.ops_settings import OPS_DEFAULTS, OPS_TOOLTIPS

SIZE = 64


class _ProbModel:
    """A stand-in for Cellpose that also returns flows with a cellprob map."""

    def __init__(self, grow=0, prob=7.0):
        self.grow, self.prob = grow, prob

    def eval(self, image, batch_size=8, resample=True, channels=None,
             channel_axis=None, z_axis=None, normalize=True, rescale=None,
             diameter=None, flow_threshold=0.4, cellprob_threshold=0.0,
             do_3D=False, anisotropy=None, flow3D_smooth=0,
             stitch_threshold=0.0, min_size=15, max_size_fraction=0.4,
             niter=None, augment=False, tile_overlap=0.1, bsize=None,
             compute_masks=True, progress=None):
        plane = np.asarray(image, float)
        if plane.ndim == 3:
            plane = plane[..., -1]
        labels, _n = ndimage.label(plane > plane.max() / 2.0)
        if self.grow:
            from skimage.segmentation import expand_labels

            labels = expand_labels(labels, self.grow)
        prob = np.where(labels > 0, self.prob, -self.prob).astype(np.float32)
        prob[0, 0] = 1.5   # one marked pixel to follow through the upscale
        return labels, [None, None, prob], None


def _stack():
    yy, xx = np.mgrid[:SIZE, :SIZE]
    dapi = np.full((SIZE, SIZE), 1.0)
    body = np.full((SIZE, SIZE), 1.0)
    for cy, cx in ((16, 16), (46, 46)):
        dapi[(yy - cy) ** 2 + (xx - cx) ** 2 <= 25] = 10
        body[(yy - cy) ** 2 + (xx - cx) ** 2 <= 100] = 10
    return np.stack([dapi, body], axis=-1).astype(np.float32)


def _segment(monkeypatch, settings):
    seen = {}
    real = ops_engine._ph_pair_raw

    def spy(*args, **kwargs):
        seen["cellprob"] = kwargs.get("cellprob")
        return real(*args, **kwargs)

    monkeypatch.setattr(ops_engine, "_ph_pair_raw", spy)
    ops_engine._ph_segment_field(_stack(), ("DAPI", "AF750"),
                                 (_ProbModel(), _ProbModel(grow=3)), settings)
    return seen["cellprob"]


def test_setting_is_registered_and_off():
    assert OPS_DEFAULTS["ops_ph_shared_cell_split_cellprob"] is False
    assert "ops_ph_shared_cell_split_cellprob" in OPS_TOOLTIPS
    assert not ops_engine._ph_wants_split_cellprob(OPS_DEFAULTS)
    assert not ops_engine._ph_wants_split_cellprob(
        {"ops_ph_shared_cell_split_cellprob": True,
         "ops_ph_shared_cell_split": "watershed"})
    assert ops_engine._ph_wants_split_cellprob(
        {"ops_ph_shared_cell_split_cellprob": True,
         "ops_ph_shared_cell_split": "evidence"})


@pytest.mark.parametrize("factor", [1, 2])
def test_segment_field_passes_the_cell_cellprob(monkeypatch, factor):
    on = {"ops_ph_shared_cell_split": "evidence",
          "ops_ph_shared_cell_split_cellprob": True,
          "ops_ph_downsample": factor}
    prob = _segment(monkeypatch, on)
    assert prob is not None and prob.shape == (SIZE, SIZE)
    assert prob.dtype == np.float32
    assert prob[46, 46] == 7.0 and prob[30, 2] == -7.0
    assert np.all(prob[:factor, :factor] == 1.5)
    off = dict(on, ops_ph_shared_cell_split_cellprob=False)
    assert _segment(monkeypatch, off) is None
    assert _segment(monkeypatch, {"ops_ph_downsample": factor}) is None


def test_split_cellprob_resizes_a_network_scale_map():
    prob = np.zeros((16, 16), np.float32)
    prob[:, 8:] = 4.0
    out = ops_engine._ph_split_cellprob([None, None, prob], (32, 32), 2,
                                        (63, 65))
    assert out.shape == (63, 65)
    assert out[10, 5] == 0.0 and out[10, 60] == 4.0
    assert out[10, 64] == out.min()
    assert ops_engine._ph_split_cellprob([None, None], (8, 8), 1, (8, 8)) is None


def test_tracer_hands_back_the_flows(monkeypatch):
    prob = np.ones((4, 4), np.float32)

    def network(**options):
        return np.zeros((4, 4), np.int32), [None, None, prob], None

    tracer = _mask_tracing._DeferredTracer(trace=lambda *a: np.ones((4, 4)))
    out = {}
    done = tracer.eval(object(), np.zeros((4, 4)), network, flows_out=out)
    assert done.result().sum() == 0 and out["flows"][2] is prob
    monkeypatch.setattr(_mask_tracing, "_can_defer", lambda *a: True)
    monkeypatch.setattr(_mask_tracing, "_single_trace_api", lambda: None)
    monkeypatch.setattr(tracer, "_stream", lambda device: None)
    out = {}
    future = tracer.eval(object(), np.zeros((4, 4)), network, flows_out=out)
    assert future.result().sum() == 16 and out["flows"][2] is prob
    tracer.close()


def test_pairing_uses_the_cellprob_as_boundary_signal():
    """The 1107c 'distinct' field: two nuclei with a DAPI gap. A flat
    cellprob (no boundary between them) now refuses the cut."""
    from tests.test_shared_cell_split_1107c import _field, _options, CELL

    nuclei, cells, dna = _field("distinct")
    opts = _options(shared_cell_split="evidence")
    flat = np.full(cells.shape, 4.0, np.float32)
    _n, c, _counts, rec = _pair_nuclei_with_cells(nuclei, cells, opts, dna=dna,
                                                  cellprob=flat)
    audit = rec["shared_cell_split"]
    assert audit["boundary_signal"] == "cellprob"
    assert audit["kept_whole"] == {CELL: "binucleate_or_lobed_kept"}
    _n, c, _counts, rec = _pair_nuclei_with_cells(nuclei, cells, opts, dna=dna)
    assert rec["shared_cell_split"]["boundary_signal"] == "none"
    assert set(rec["shared_cell_split"]["split"]) == {CELL}
