"""A tifffile warning from a decoding thread refuses the damaged file, not its neighbours.

tifffile 2026.12 pads a tile that decodes short and only logs an error, and it
decodes compressed tiles on threads of its own. The strict read collects the
warnings of the calling thread, so a cut PackBits copy was read as whole.
"""
import logging
import threading

import numpy as np
import pytest
import tifffile

from spacr import raw_integrity as R


def _tile(path, seed=0):
    tifffile.imwrite(path, np.random.default_rng(seed).integers(1, 999, (64, 64)).astype(np.uint16))
    return str(path)


def _log_elsewhere(text="truncated tile padded"):
    worker = threading.Thread(target=logging.getLogger("tifffile").error, args=(text,))
    worker.start()
    worker.join()


def _read_with_thread_warning(path):
    def read():
        _log_elsewhere()
        return tifffile.imread(path)
    return read


def test_the_file_that_warns_on_its_own_decode_is_refused(tmp_path, monkeypatch):
    path = _tile(tmp_path / "a.tif")
    monkeypatch.setattr(R, "_decode_on_this_thread",
                        lambda p: logging.getLogger("tifffile").error("truncated tile padded"))
    with pytest.raises(R.RawIntegrityError, match="truncated tile padded"):
        R.strict_tiff_read(path, _read_with_thread_warning(path))


def test_a_whole_file_read_beside_a_damaged_one_is_not_refused(tmp_path):
    path = _tile(tmp_path / "a.tif")
    np.testing.assert_array_equal(R.strict_tiff_read(path, _read_with_thread_warning(path)),
                                  tifffile.imread(path))


def test_a_read_without_warnings_decodes_once(tmp_path, monkeypatch):
    path = _tile(tmp_path / "a.tif")
    monkeypatch.setattr(R, "_decode_on_this_thread", lambda p: pytest.fail("decoded twice"))
    R.strict_tiff_read(path, lambda: tifffile.imread(path))


def test_a_scan_that_warned_is_not_cached(tmp_path, monkeypatch):
    path = _tile(tmp_path / "a.tif")
    real, calls = R._stream_zero_tails, []

    def warned(p):
        calls.append(p)
        _log_elsewhere()
        return real(p)

    monkeypatch.setattr(R, "_stream_zero_tails", warned)
    with R._tifffile_warnings():
        R.scan_zero_tails(path)
        R.scan_zero_tails(path)
    assert len(calls) == 2
