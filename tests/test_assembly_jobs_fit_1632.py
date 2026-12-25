"""The API catalog assembly starts only as many workers as the memory allows (train 1632)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import build_documentation_i18n as builder


def test_the_workers_that_fit_are_at_least_one_and_follow_the_free_memory(monkeypatch):
    assert builder._assembly_jobs_that_fit() >= 1
    gib = 2**30
    real = Path.read_text

    def small(self, *args, **kwargs):
        if str(self) == "/proc/meminfo":
            return f"MemAvailable: {6 * gib // 1024} kB\n"
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", small)
    assert builder._assembly_jobs_that_fit() <= 3
