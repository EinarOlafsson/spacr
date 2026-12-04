"""Item 1145: one shared progress line for raw-image loading loops."""
import logging

from spacr import raw_integrity
from spacr.raw_integrity import RawLoadProgress


class FakeClock:
    """A clock the test moves by hand."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_slow_reader_prints_counts_rate_and_eta():
    clock = FakeClock()
    lines = []
    progress = RawLoadProgress(10, "ph_segment P A1 raw read", every=1000,
                               interval=90.0, clock=clock, emit=lines.append)
    for _ in range(4):
        clock.now += 20.0
        progress.advance(nbytes=500_000_000)
    assert lines == [], "no line before the first interval"
    clock.now += 20.0
    progress.advance(nbytes=500_000_000)
    assert len(lines) == 1
    line = lines[0]
    assert "5/10 sites" in line
    assert "2.50 GB read" in line
    assert "25.0 MB/s" in line
    assert "ETA 0:01:40" in line


def test_every_n_sites_triggers_before_the_interval():
    clock = FakeClock()
    lines = []
    progress = RawLoadProgress(8, every=4, clock=clock, emit=lines.append)
    for _ in range(4):
        clock.now += 1.0
        progress.advance(nbytes=1_000_000)
    assert len(lines) == 1 and "4/8 sites" in lines[0]


def test_fast_tiny_run_prints_nothing(caplog):
    clock = FakeClock()
    with caplog.at_level(logging.DEBUG):
        progress = RawLoadProgress(5, clock=clock)
        for _ in range(5):
            clock.now += 0.1
            progress.advance(nbytes=1000)
        progress.finish()
    assert progress.lines == 0
    assert not [r for r in caplog.records if r.name == raw_integrity.PROGRESS_LOG.name]


def test_default_emit_goes_through_the_shared_logger(caplog, tmp_path):
    clock = FakeClock()
    path = tmp_path / "a.tif"
    path.write_bytes(b"x" * 2000)
    with caplog.at_level(logging.INFO, logger=raw_integrity.PROGRESS_LOG.name):
        progress = RawLoadProgress(3, clock=clock)
        clock.now += 61.0
        progress.advance(paths=[str(path), str(tmp_path / "missing.tif")])
    assert any("1/3 sites" in r.getMessage() for r in caplog.records)
    assert progress.bytes == 2000
