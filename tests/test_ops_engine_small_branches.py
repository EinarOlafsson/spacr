"""Refusal and fallback branches of small ops_engine helpers (synthetic data only)."""
from __future__ import annotations

from types import SimpleNamespace

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from spacr import ops_engine as engine
from spacr import store


@pytest.mark.parametrize("settings, message", [
    ({"ops_mitotic_source": "cell_cycle"}, "cell-cycle table or a classifier"),
    ({"ops_mitotic_model": "model.pkl"}, "cell-cycle table or a classifier"),
    ({"ops_flatfield": "analytic"}, "analytic flat field"),
])
def test_recover_rule_refuses_runs_whose_calls_the_store_cannot_reproduce(settings, message):
    columns = ["nucleus_dapi_mean_intensity", "nucleus_area"]
    with pytest.raises(engine.MitoticRecoveryError, match=message):
        engine._recover_rule(settings, columns)


def test_recover_rule_refuses_a_nucleus_table_without_dna_and_area_columns():
    with pytest.raises(engine.MitoticRecoveryError, match="holds no DNA mean and area columns"):
        engine._recover_rule({"ops_ph_channels": "DAPI,GFP"}, ["label", "site"])


def test_recover_rule_describes_the_dna_rule_with_a_digest_of_its_content():
    columns = ["nucleus_dapi_mean_intensity", "nucleus_area", "label"]
    rule = engine._recover_rule({"ops_ph_channels": "DAPI,GFP"}, columns)
    assert rule["dna"] == "nucleus_dapi_mean_intensity" and rule["area"] == "nucleus_area"
    assert "nucleus_area" in rule["inputs"] and len(rule["digest"]) == 16
    assert engine._recover_rule({"ops_ph_channels": "DAPI,GFP"}, columns)["digest"] == rule["digest"]


def _site_part(path, per_group, statistics=True):
    table = pa.table({"site": pa.array([s for s in per_group for _ in range(2)], pa.int64()),
                      "v": pa.array(range(2 * len(per_group)), pa.int64())})
    pq.write_table(table, path, row_group_size=2, write_statistics=statistics)
    return pq.ParquetFile(path)


def test_row_groups_are_kept_by_the_site_range_in_their_footer(tmp_path):
    reader = _site_part(str(tmp_path / "p.parquet"), [1, 5, 9])
    assert engine._ph_site_row_groups(reader, None) == [0, 1, 2]
    assert engine._ph_site_row_groups(reader, [5]) == [1]
    assert engine._ph_site_row_groups(reader, [1, 9]) == [0, 2]
    assert engine._ph_site_row_groups(reader, [4]) == []


def test_row_groups_are_all_kept_without_a_site_column_or_statistics(tmp_path):
    no_site = str(tmp_path / "n.parquet")
    pq.write_table(pa.table({"v": [1, 2, 3, 4]}), no_site, row_group_size=2)
    assert engine._ph_site_row_groups(pq.ParquetFile(no_site), [1]) == [0, 1]
    reader = _site_part(str(tmp_path / "s.parquet"), [1, 5], statistics=False)
    assert engine._ph_site_row_groups(reader, [99]) == [0, 1]


def test_prior_values_are_empty_without_a_catalog_or_with_an_unreadable_one(tmp_path):
    assert engine._ph_prior_values(str(tmp_path), "P", "A1") == {}
    duckdb.connect(str(tmp_path / store.CATALOG)).close()
    assert engine._ph_prior_values(str(tmp_path), "P", "A1") == {}


def test_prior_values_skip_registered_parts_that_are_not_on_disk(tmp_path, monkeypatch):
    conn = duckdb.connect(str(tmp_path / store.CATALOG))
    conn.execute("CREATE TABLE spacr_files (table_name TEXT, path TEXT, plate TEXT, well TEXT, kind TEXT)")
    conn.execute("INSERT INTO spacr_files VALUES ('nucleus', 'tables/nucleus/a.parquet', 'P', 'A1', 'parquet'),"
                 " ('nucleus', 'tables/nucleus/gone.parquet', 'P', 'A1', 'parquet')")
    conn.close()
    (tmp_path / "tables" / "nucleus").mkdir(parents=True)
    (tmp_path / "tables" / "nucleus" / "a.parquet").write_bytes(b"x")
    seen = {}
    monkeypatch.setattr(store, "_well_values", lambda project, paths: seen.setdefault("paths", paths) and {"c": (1, 1)})
    assert engine._ph_prior_values(str(tmp_path), "P", "A1") == {"nucleus": {"c": (1, 1)}}
    assert seen["paths"] == ["tables/nucleus/a.parquet"]


class _File:
    def seek(self, offset):
        self.offset = offset

    def read(self, count):
        return b"x" * count


def _tiled_page(decode, offsets=(0, 4), counts=(4, 4)):
    key = SimpleNamespace(samplesperpixel=1, imagedepth=1, imagelength=4, imagewidth=8,
                          is_tiled=True, tilelength=4, tilewidth=4, dtype=np.dtype("uint8"),
                          decode=decode, jpegtables=None)
    return SimpleNamespace(keyframe=key, dataoffsets=offsets, databytecounts=counts), SimpleNamespace(filehandle=_File())


def _decode_value(value):
    return lambda raw, index, jpegtables=None: (np.full((1, 4, 4, 1), value, np.uint8), None, None)


def test_page_window_assembles_the_tiles_it_overlaps():
    page, handle = _tiled_page(lambda raw, index, jpegtables=None: (
        np.full((1, 4, 4, 1), index + 1, np.uint8), None, None))
    got = engine._st_page_window(handle, page, (0, 4, 2, 6))
    assert got.tolist() == [[1, 1, 2, 2]] * 4


def test_page_window_leaves_zeros_for_a_missing_empty_or_undecodable_tile():
    page, handle = _tiled_page(_decode_value(7), offsets=(0,), counts=(4,))
    assert engine._st_page_window(handle, page, (0, 4, 0, 8)).tolist() == [[7] * 4 + [0] * 4] * 4
    page, handle = _tiled_page(_decode_value(7), counts=(4, 0))
    assert engine._st_page_window(handle, page, (0, 4, 0, 8))[0].tolist() == [7] * 4 + [0] * 4
    page, handle = _tiled_page(lambda raw, index, jpegtables=None: (None, None, None))
    assert not engine._st_page_window(handle, page, (0, 4, 0, 8)).any()


def test_page_window_skips_a_decoded_tile_that_does_not_reach_the_window():
    page, handle = _tiled_page(lambda raw, index, jpegtables=None: (np.ones((1, 1, 1, 1), np.uint8), None, None))
    assert not engine._st_page_window(handle, page, (2, 4, 0, 4)).any()


def test_page_window_reads_a_page_with_separate_sample_planes_whole():
    data = np.arange(3 * 4 * 5).reshape(3, 4, 5)
    page = SimpleNamespace(asarray=lambda: data, axes="SYX", samplesperpixel=3, planarconfig=2,
                           dataoffsets=(1, 2, 3), databytecounts=(1, 1, 1), imagedepth=1)
    got = engine._st_page_window(None, page, (1, 3, 2, 4))
    assert got.shape == (2, 2, 3)
    assert got[0, 0].tolist() == data[:, 1, 2].tolist()
