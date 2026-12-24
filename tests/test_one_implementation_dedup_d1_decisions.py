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
    from spacr.illumination import NuclearIlluminationField
    from spacr.ops_flatfield import correct_field

    rng = np.random.default_rng(0)
    field = rng.integers(90, 4000, size=(6, 7, 2)).astype(np.uint16)
    flats = rng.uniform(0.6, 1.3, size=(2, 6, 7)).astype(np.float32)
    darks = np.array([100.0, 95.5], dtype=np.float32)
    model = types.SimpleNamespace(
        index_of=lambda channel: channel, flatfield=flats, dark=darks,
        _restored=lambda channel: channel == 0)
    out = NuclearIlluminationField.correct_field(model, field, [0, 1])
    work = field.astype(np.float32)
    expected0 = (work[..., 0] - darks[0]) / flats[0] + darks[0]
    expected1 = (work[..., 1] - darks[1]) * (1.0 / flats[1])
    assert out.dtype == np.float32
    assert np.array_equal(out[..., 0], expected0.astype(np.float32))
    assert np.array_equal(out[..., 1], expected1.astype(np.float32))
    ops = correct_field(field[..., :1], {"c": flats[0]}, {"c": darks[0]}, ["c"])
    assert np.array_equal(out[..., 0], ops[..., 0])
    assert "correct_field(" in inspect.getsource(NuclearIlluminationField.correct_field)


def test_the_volcano_reads_its_file_with_the_one_table_reader():
    from spacr import plot

    source = inspect.getsource(plot.volcano_plot)
    assert "read_table(path, canonicalise=False" in source
    assert "pd.read_csv" not in source and "pd.read_excel" not in source
