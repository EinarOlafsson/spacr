"""Item 1140: truncated or partially downloaded raw images are refused."""
import numpy as np
import pytest
import tifffile

from spacr.raw_integrity import (RawIntegrityError, check_raw_files,
                                 raise_for_problems, require_intact_raw,
                                 strict_tiff_read)


def _set(tmp_path, n=6):
    paths = []
    for i in range(n):
        p = tmp_path / f"20X_A1_DAPI_Site-{i}.tif"
        tifffile.imwrite(p, np.random.default_rng(i).integers(0, 60000, (4, 64, 64), dtype="uint16"))
        paths.append(str(p))
    return paths


def _truncate(path, keep):
    data = open(path, "rb").read()
    open(path, "wb").write(data[:keep])


def test_healthy_set_passes(tmp_path):
    paths = _set(tmp_path)
    assert check_raw_files(paths) == []
    assert check_raw_files(paths, deep=True) == []
    require_intact_raw(paths)


def test_partial_marker_refused(tmp_path):
    paths = _set(tmp_path)
    (tmp_path / "20X_A1_DAPI_Site-2.tif.lftp-pget-status").write_text("x")
    problems = check_raw_files(paths)
    assert [p.kind for p in problems] == ["partial_marker"]
    assert problems[0].path == paths[2]


def test_size_outlier_refused(tmp_path):
    paths = _set(tmp_path)
    _truncate(paths[3], 1448)
    problems = check_raw_files(paths)
    assert [(p.kind, p.path) for p in problems] == [("size_outlier", paths[3])]


def test_small_group_not_size_checked(tmp_path):
    """A group of 4 has no size check; since item 1214 the header read finds the cut."""
    paths = _set(tmp_path, 4)
    _truncate(paths[0], 100)
    assert [(p.kind, p.path) for p in check_raw_files(paths)] == [("unreadable", paths[0])]


def test_deep_flags_truncated_file(tmp_path):
    paths = _set(tmp_path)
    full = len(open(paths[1], "rb").read())
    _truncate(paths[1], int(full * 0.85))
    problems = check_raw_files(paths, deep=True)
    assert [p.path for p in problems] == [paths[1]]


def test_one_error_lists_every_bad_file(tmp_path):
    paths = _set(tmp_path)
    _truncate(paths[0], 1448)
    (tmp_path / "20X_A1_DAPI_Site-4.tif.part").write_text("x")
    with pytest.raises(RawIntegrityError) as caught:
        require_intact_raw(paths)
    text = str(caught.value)
    assert paths[0] in text and paths[4] in text and "re-fetch" in text
    with pytest.raises(ValueError):
        raise_for_problems(check_raw_files(paths))


def test_runtime_read_of_truncated_tiff_raises(tmp_path):
    from spacr.ops_engine import _load_tiff

    paths = _set(tmp_path)
    full = len(open(paths[1], "rb").read())
    _truncate(paths[1], int(full * 0.85))
    with pytest.raises(RawIntegrityError, match="Site-1"):
        _load_tiff(paths[1])
    array, _axes = _load_tiff(paths[0])
    assert array.shape == (4, 64, 64)


def test_strict_read_turns_a_logged_warning_into_an_error():
    import logging

    def read():
        logging.getLogger("tifffile").warning("invalid page offset")
        return 1

    with pytest.raises(RawIntegrityError, match="invalid page offset"):
        strict_tiff_read("x.tif", read)
    assert strict_tiff_read("x.tif", lambda: 7) == 7


def test_one_bad_file_in_a_thread_pool_fails_only_its_own_read(tmp_path):
    """Threaded reads do not see each other's warnings (item 1140b)."""
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import tifffile

    from spacr.raw_integrity import RawIntegrityError, strict_tiff_read

    paths = []
    for i in range(24):
        p = tmp_path / f"t{i}.tif"
        tifffile.imwrite(p, np.arange(4 * 64 * 64, dtype=np.uint16).reshape(4, 64, 64),
                         photometric="minisblack")
        paths.append(str(p))
    data = open(paths[7], "rb").read()
    open(paths[7], "wb").write(data[:int(len(data) * 0.9)])

    def read(path):
        """Read one file strictly, returning its error or None."""
        try:
            strict_tiff_read(path, lambda: tifffile.imread(path))
        except RawIntegrityError as caught:
            return caught
        return None

    for _ in range(5):
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(read, paths * 4))
        failed = [i % 24 for i, r in enumerate(results) if r is not None]
        assert set(failed) == {7} and len(failed) == 4


def test_a_100k_file_preflight_is_fast(tmp_path):
    """Recorded: 100k same-size files check in about 1 s of stat calls.

    Since item 1214 each distinct TIFF also has its tags read once
    (:func:`spacr.raw_integrity.tiff_header`); the listed file is one real
    TIFF, so that is one header read.
    """
    import time

    import numpy as np
    import tifffile

    from spacr.raw_integrity import check_raw_files

    base = tmp_path / "A1_DAPI_Site-0.tif"
    tifffile.imwrite(base, np.ones((8, 8), np.uint16))
    paths = [str(base)] * 100_000  # one real file listed 100k times: the cost is the per-path checks
    started = time.perf_counter()
    assert check_raw_files(paths) == []
    assert time.perf_counter() - started < 20


def test_a_small_but_complete_compressed_tile_is_not_refused(tmp_path):
    """A compressed TIFF of an empty field is far below the median size but whole."""
    rng = np.random.default_rng(1140)
    paths = []
    for i in range(8):
        image = (np.full((128, 128), 100, np.uint16) if i == 3
                 else rng.integers(0, 4000, (128, 128)).astype(np.uint16))
        path = tmp_path / f"20X_A1_DAPI_Site-{i}.tif"
        tifffile.imwrite(path, image, compression="zlib")
        paths.append(str(path))
    sizes = sorted(len(open(p, "rb").read()) for p in paths)
    assert sizes[0] < 0.5 * sizes[len(sizes) // 2]
    assert check_raw_files(paths) == []
    data = open(paths[5], "rb").read()
    _truncate(paths[5], len(data) // 3)
    assert [(p.kind, p.path) for p in check_raw_files(paths)] == [("size_outlier", paths[5])]


def test_resource_exhaustion_is_not_called_a_damaged_file():
    import errno

    def exhausted():
        raise OSError(errno.EMFILE, "too many open files")

    with pytest.raises(OSError) as caught:
        strict_tiff_read("x.tif", exhausted)
    assert not isinstance(caught.value, RawIntegrityError)
    assert caught.value.errno == errno.EMFILE
