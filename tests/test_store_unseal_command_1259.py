"""``spacr store unseal``: parts back, same rows, no later sealing, and a check of free space (item 1259)."""
from __future__ import annotations

import collections
import json
import os
import shutil

import pandas as pd
import pytest

from spacr import store, store_seal
from spacr.cli_store import main
from tests.test_store_seal import _build, _parts, _read


@pytest.fixture
def sealed(tmp_path):
    root = str(tmp_path / "run" / "measurements")
    _build(root)
    store_seal.seal(root)
    return root


@pytest.mark.parametrize("name", ["run", "measurements"])
def test_unseal_gives_the_parts_and_the_same_rows(sealed, name, capsys):
    before = {t: _read(sealed, t) for t in ("cells", "nucleus")}
    given = sealed if name == "measurements" else os.path.dirname(sealed)
    assert main(["unseal", given, "--json"]) == 0
    done = json.loads(capsys.readouterr().out)
    assert done["ok"] and {"cells", "nucleus"} <= set(done["unsealed"])
    assert not store_seal.is_sealed(sealed) and len(_parts(sealed)) == 12
    for table, frame in before.items():
        pd.testing.assert_frame_equal(_read(sealed, table), frame)
    assert main(["unseal", given]) == 0
    assert "not sealed" in capsys.readouterr().out


def test_too_little_free_space_is_refused_and_changes_nothing(sealed, monkeypatch, capsys):
    usage = collections.namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage(10, 9, 1))
    before = _read(sealed)
    assert main(["unseal", sealed]) == 1
    assert "nothing was changed" in capsys.readouterr().err
    assert store_seal.is_sealed(sealed) and _parts(sealed) == []
    pd.testing.assert_frame_equal(_read(sealed), before)


def test_the_catalog_file_is_small_again(tmp_path):
    import numpy as np

    root = str(tmp_path / "measurements")
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"object_key": np.arange(100_000), **{
        f"cell_f{i}": rng.random(100_000).astype(np.float32) for i in range(20)}})
    store.write_table(root, "cells", frame, plate="p1", well="A1")
    store.register(root)
    small = os.path.getsize(os.path.join(root, store.CATALOG))
    store_seal.seal(root)
    done = store_seal._unseal_for_good(root)
    assert done["bytes_before"] > 3 * small
    assert done["bytes_after"] < done["bytes_before"] / 2
    pd.testing.assert_frame_equal(_read(root)[list(frame)], frame)
    store.write_table(root, "cells", frame.head(5), plate="p1", well="B1")
    store.register(root)
    assert len(_read(root)) == 100_005
    assert not [n for n in os.listdir(root) if "tmp" in n]
