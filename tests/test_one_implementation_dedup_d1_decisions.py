"""D1 decision clusters: each former copy now calls the OPS owner and gives
the values the copy gave (item D1, 2026-12-24)."""
import inspect
import io
import os
import types

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")


def _crop_bytes(with_mask=True):
    image = np.arange(2 * 5 * 6, dtype=np.uint16).reshape(2, 5, 6)
    mask = (np.arange(30, dtype=np.uint16).reshape(5, 6) % 3)
    buffer = io.BytesIO()
    with tifffile.TiffWriter(buffer) as writer:
        writer.write(image)
        if with_mask:
            writer.write(mask)
    return buffer.getvalue(), image, mask


def test_every_crop_reader_decodes_with_the_ops_run_decoder(tmp_path):
    from spacr import gene_class_images, ops_engine
    from spacr.ops_run_infra import _decode_crop

    data, image, mask = _crop_bytes()
    shard = tmp_path / "shard.tar"
    shard.write_bytes(b"x" * 7 + data)
    got_image, got_mask = _decode_crop(data)
    assert np.array_equal(got_image, image) and np.array_equal(got_mask, mask)
    engine_image, engine_mask = ops_engine._ph_read_crop(str(shard), 7, len(data))
    assert np.array_equal(engine_image, image) and np.array_equal(engine_mask, mask)
    handles = {}
    try:
        crop = gene_class_images.read_shard_crop(str(shard), 7, len(data), handles)
    finally:
        for fd in handles.values():
            os.close(fd)
    assert np.array_equal(crop, image) and crop.dtype == image.dtype
    for reader in (ops_engine._ph_read_crop, gene_class_images.read_shard_crop):
        source = inspect.getsource(reader)
        assert "_decode_crop" in source and "TiffFile" not in source


def test_a_crop_without_a_mask_reads_as_none(tmp_path):
    from spacr import ops_engine

    data, image, _mask = _crop_bytes(with_mask=False)
    shard = tmp_path / "shard.tar"
    shard.write_bytes(data)
    got_image, got_mask = ops_engine._ph_read_crop(str(shard), 0, len(data))
    assert np.array_equal(got_image, image) and got_mask is None


@pytest.fixture
def images(tmp_path):
    from PIL import Image

    array = np.arange(4 * 5 * 3, dtype=np.uint16).reshape(4, 5, 3)
    np.save(tmp_path / "a.npy", array)
    tifffile.imwrite(tmp_path / "a.tif", array)
    rgb = (np.arange(4 * 5 * 3) % 251).astype(np.uint8).reshape(4, 5, 3)
    Image.fromarray(rgb).save(tmp_path / "a.png")
    return tmp_path, array, rgb


def test_the_small_image_readers_give_the_image_store_pixels(images):
    from spacr import _merge_pairs, foreign, utils
    from spacr.image_store import read_image

    folder, array, rgb = images
    for name in ("a.npy", "a.tif"):
        path = str(folder / name)
        assert np.array_equal(utils._load_image(path), array)
        assert utils._load_image(path).dtype == array.dtype
        assert np.array_equal(_merge_pairs._read_image(path), array)
    assert utils._load_image(str(folder / "a.png")) is None
    assert np.array_equal(foreign._imread(str(folder / "a.tif")), array)
    assert np.array_equal(_merge_pairs._read_image(str(folder / "a.png")), rgb)
    assert np.array_equal(read_image(folder / "a.png"), rgb)
    for reader in (utils._load_image, foreign._imread, _merge_pairs._read_image):
        source = inspect.getsource(reader)
        assert "read_image" in source and "tifffile.imread" not in source


def test_the_restored_channel_is_the_ops_flat_field_correction():
    from functools import partial

    from spacr.illumination import IlluminationField, NuclearIlluminationField
    from spacr.ops_flatfield import correct_field

    rng = np.random.default_rng(0)
    field = rng.integers(90, 4000, size=(6, 7, 2)).astype(np.uint16)
    flats = rng.uniform(0.6, 1.3, size=(2, 6, 7)).astype(np.float32)
    darks = np.array([100.0, 95.5], dtype=np.float32)
    model = types.SimpleNamespace(
        index_of=lambda channel: channel, flatfield=flats, dark=darks, darkfield=None)
    model._corrected = partial(IlluminationField._corrected, model)
    out = NuclearIlluminationField.correct_field(model, field, [0, 1])
    work = field.astype(np.float32)
    expected0 = (work[..., 0] - darks[0]) / flats[0] + darks[0]
    expected1 = (work[..., 1] - darks[1]) / flats[1] + darks[1]
    assert out.dtype == np.float32
    assert np.array_equal(out[..., 0], expected0.astype(np.float32))
    assert np.array_equal(out[..., 1], expected1.astype(np.float32))
    ops = correct_field(field[..., :1], {"c": flats[0]}, {"c": darks[0]}, ["c"])
    assert np.array_equal(out[..., 0], ops[..., 0])
    assert "correct_field(" in inspect.getsource(IlluminationField._corrected)


def test_the_volcano_reads_its_file_with_the_one_table_reader():
    from spacr import plot

    source = inspect.getsource(plot.volcano_plot)
    assert "read_table(path, canonicalise=False" in source
    assert "pd.read_csv" not in source and "pd.read_excel" not in source


def test_relabelling_numbers_in_raster_order_with_the_ops_owner():
    """Cluster 7: utils._relabel_sequential and zstack.relabel_volume call
    ops_large_sites.relabel_raster; utils keeps uint16 while N fits."""
    from spacr import utils, zstack
    from spacr.ops_large_sites import relabel_raster

    labels = np.zeros((6, 6), np.int32)
    labels[0, 4:] = 9
    labels[3:, :2] = 4
    labels[5, 5] = 70000
    raster = relabel_raster(labels)
    assert raster[0, 4] == 1 and raster[3, 0] == 2 and raster[5, 5] == 3
    out = utils._relabel_sequential(labels)
    assert out.dtype == np.uint16 and np.array_equal(out, raster)
    volume = zstack.relabel_volume(labels[np.newaxis].astype(np.uint32))
    assert volume.dtype == np.uint32 and np.array_equal(volume[0], raster)
    many = np.arange(70001, dtype=np.int64).reshape(1, -1)
    assert utils._relabel_sequential(many).dtype == np.uint32
    for fn in (utils._relabel_sequential, zstack.relabel_volume):
        assert "relabel_raster(" in inspect.getsource(fn)


def test_the_device_cache_release_is_one_live_probe(monkeypatch):
    """Cluster 16: every release goes through accelerator.empty_cache, which
    asks torch.cuda.is_available() at each call (the governor contract)."""
    from unittest.mock import Mock

    from spacr import _gpu_governor, _mask_batches, accelerator

    cuda = types.SimpleNamespace(is_available=lambda: True, empty_cache=Mock())
    torch = types.SimpleNamespace(cuda=cuda, version=types.SimpleNamespace(hip=None, cuda="12"))
    assert accelerator.empty_cache(torch) == "torch.cuda.empty_cache()"
    cuda.empty_cache.assert_called_once_with()
    cuda.is_available = lambda: False
    assert accelerator.empty_cache(torch) == ""
    assert cuda.empty_cache.call_count == 1
    for fn in (_gpu_governor._release, _mask_batches._empty_cache):
        assert "empty_cache(" in inspect.getsource(fn)
        assert "torch.cuda.empty_cache()" not in inspect.getsource(fn)


def test_every_settings_csv_reader_is_the_cli_reader(tmp_path):
    """Cluster 15: utils.load_settings, the GUI import and the run journal
    read with cli._load_settings_csv: text-typed settings stay text and
    scientific notation is a float."""
    from spacr import cli, run_journal, utils
    from spacr.qt.screens.app_screen import AppScreen

    path = tmp_path / "settings.csv"
    path.write_text("Key,Value\nome_zarr_ngff_version,0.6\nlearning_rate,1e-05\n"
                    "channels,\"[0, 1]\"\nsave,True\nname,well_E1\n", encoding="utf-8")
    want = cli._load_settings_csv(str(path))
    assert want["ome_zarr_ngff_version"] == "0.6"
    assert want["learning_rate"] == 1e-05 and want["channels"] == [0, 1]
    assert utils.load_settings(str(path)) == want
    assert AppScreen._load_settings_csv(str(path)) == want
    assert run_journal._read_settings_csv(path) == want
    assert AppScreen._CSV_COLUMNS is cli._CSV_COLUMNS
    custom = tmp_path / "custom.csv"
    custom.write_text("setting_key,setting_value\nsave,False\n", encoding="utf-8")
    assert utils.load_settings(str(custom)) == {"save": False}


def test_profile_mad_robustize_uses_the_ops_mad_factor():
    """Cluster 17: mad_robustize divides by MAD_SCALE_ROUNDED (the OPS robust
    z constant); the other methods stay as named options."""
    import pandas as pd

    from spacr import sp_stats
    from spacr.batch_correction import MAD_SCALE_ROUNDED

    frame = pd.DataFrame({"plateID": ["p"] * 5, "f": [1.0, 2.0, 4.0, 7.0, 11.0]})
    out = sp_stats._normalize_profiles(frame, ["f"], method="mad_robustize")
    median, mad = 4.0, 3.0
    expected = (frame["f"] - median) / (MAD_SCALE_ROUNDED * mad + 1e-18)
    assert np.allclose(out["f"], expected, rtol=0, atol=1e-15)
    assert set(sp_stats._PROFILE_NORMALIZATIONS) >= {
        "mad_robustize", "standardize", "robustize", "ljosa_percentile", "none"}


def test_align_registers_strips_with_the_ops_phase_correlation():
    """Cluster 4: Align and Stitch (legacy engine) measures strip shifts with
    ops_register.phase_correlate, whitened and plain, refined by
    overlap_shift; skimage phase_cross_correlation is gone from align."""
    from spacr import align, ops_register

    source = inspect.getsource(align._register_pair)
    assert "phase_correlate(" in source and "phase_cross_correlation" not in source
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:400, :400]
    big = np.zeros((400, 400))
    for cy, cx in rng.integers(0, 400, size=(300, 2)):
        big += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 8.0)
    a, b = big[50:150, 50:250], big[53:153, 48:248]
    plain = ops_register.phase_correlate(a, b, gpu=False, whiten=False)
    assert (plain.dy, plain.dx) == (3, -2)
    whitened = ops_register.phase_correlate(a, b, gpu=False)
    again = ops_register.phase_correlate(a, b, gpu=False, whiten=True)
    assert (whitened.dy, whitened.dx, whitened.peak_ratio) == (again.dy, again.dx, again.peak_ratio)



# ---------------------------------------------------------------------------
# The duplicate groups merged on 2026-12-30
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("columns, label", [(["v1"], "v1"), (["v1", "v2"], "Value")])
def test_every_grouped_plot_names_the_y_axis_the_same_way(columns, label):
    import matplotlib.pyplot as plt
    import pandas as pd
    from spacr.plot import spacrGraph

    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"g": np.repeat(["a", "b"], 8), "v1": rng.normal(5, 1, 16),
                          "v2": rng.normal(6, 1, 16)})
    graph = spacrGraph(frame, "g", columns, graph_type="bar")
    graph.create_plot()
    for kind in ("bar", "box", "violin", "jitter", "jitter_box", "jitter_bar"):
        fig, ax = plt.subplots()
        getattr(graph, f"_create_{kind}_plot")(ax)
        assert (kind, ax.get_ylabel(), ax.get_xlabel()) == (kind, label, "g")
        plt.close(fig)
    plt.close("all")


def test_a_repeated_json_key_is_refused_in_the_words_of_its_file():
    import json
    from functools import partial

    from spacr.cli import _unique_keys

    for what in ("metadata field", "YOLO annotation key", "saved-plan key"):
        hook = partial(_unique_keys, what)
        assert json.loads('{"a": 1, "b": {"a": 2}}', object_pairs_hook=hook) == {"a": 1, "b": {"a": 2}}
        with pytest.raises(ValueError, match=f"^duplicate {what}: a$"):
            json.loads('{"a": 1, "a": 2}', object_pairs_hook=hook)


@pytest.mark.parametrize("module, name", [
    ("gene_function", "get_gene_function_default_settings"),
    ("gene_graph", "get_gene_graph_default_settings"),
    ("gene_knowledge", "get_gene_knowledge_default_settings")])
def test_gene_defaults_keep_what_is_set_and_are_copies(module, name):
    import importlib
    import json

    owner = importlib.import_module(f"spacr.{module}")
    fill = getattr(owner, name)
    first, given = next(iter(owner._DEFAULTS)), {}
    assert fill(given) == json.loads(json.dumps(owner._DEFAULTS)) and given == {}
    assert fill({first: "mine"})[first] == "mine"
    for value in fill().values():
        if isinstance(value, (list, dict)):
            value.clear()
    assert fill() == json.loads(json.dumps(owner._DEFAULTS))


def test_an_outlier_policy_wrapper_finds_the_settings_by_place_or_name(monkeypatch):
    from functools import partial

    from spacr import assay_panels, submodules

    seen = []

    class Policy:
        def __init__(self, method):
            seen.append(method)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(assay_panels, "outlier_policy", Policy)
    monkeypatch.setattr(submodules, "_outlier_points_method", lambda settings: settings["m"])
    run = partial(submodules._under_outlier_policy, lambda *a, **k: (a, k), 1)
    assert run("x", {"m": "one"}, 3) == (("x", {"m": "one"}, 3), {})
    assert run("x", settings={"m": "two"}) == (("x",), {"settings": {"m": "two"}})
    assert seen == ["one", "two"]


def test_the_issue_report_reads_a_version_afresh(monkeypatch):
    from importlib import metadata

    from spacr import run_journal
    from spacr.qt.ai.issue_report import _optional_version

    name = "a-package-installed-later"
    assert _optional_version(name) == run_journal._pkg_version(name) == "not installed"
    monkeypatch.setattr(metadata, "version", lambda _name: "1.2")
    assert _optional_version(name) == "1.2"
    assert run_journal._pkg_version(name) == "not installed"
    run_journal._pkg_version.cache_clear()
