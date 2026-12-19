"""The layout a new project gets when its settings do not choose one.

OPS runs default to v2 (1.6.0.1); the classic modules stay v1 until they
write v2 too (1.6.0.2). The test session pins SPACR_OUTPUT_LAYOUT=v1 for
older tests (conftest.py); this file checks the defaults without it.
"""
from spacr import project_layout as pl


def test_ops_runs_default_to_v2_and_classic_modules_to_v1(monkeypatch):
    monkeypatch.delenv(pl.LAYOUT_ENV, raising=False)
    assert pl.DEFAULT_OPS == pl.V2
    assert pl.requested({}, pl.DEFAULT_OPS) == pl.V2
    assert pl.requested({}) == pl.V1
    assert pl.requested({pl.LAYOUT_SETTING: "v1"}, pl.DEFAULT_OPS) == pl.V1


def test_the_environment_wins_over_a_module_default_but_not_over_settings(monkeypatch):
    monkeypatch.setenv(pl.LAYOUT_ENV, "v1")
    assert pl.requested({}, pl.DEFAULT_OPS) == pl.V1
    assert pl.requested({pl.LAYOUT_SETTING: "v2"}, pl.DEFAULT_OPS) == pl.V2


def test_a_new_ops_project_is_marked_v2(tmp_path, monkeypatch):
    monkeypatch.delenv(pl.LAYOUT_ENV, raising=False)
    layout = pl.start(str(tmp_path / "run"), {}, pl.DEFAULT_OPS)
    assert layout.is_v2 and pl.Layout.of(str(tmp_path / "run")).is_v2
    old = tmp_path / "old"
    (old / "fov.ome.zarr").mkdir(parents=True)
    assert not pl.start(str(old), {}, pl.DEFAULT_OPS).is_v2
