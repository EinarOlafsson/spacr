"""Item 1606: the v2 rescue measure creates ``measurements/wells/<well>/phenotype_rescue``.

Under layout v2 nothing created that folder, so ``ph_ownership`` crashed on a
well with seam-rescued cells ("Cannot save file into a non-existent
directory"). The writer, ``_ph_measure_field``, now makes the parent of the
table it writes. Also: ``reorganize`` of a v1 project holding a
``phenotype_rescue`` folder puts its tables and store in the v2 places with no
unmapped-path warning.
"""
from __future__ import annotations

import warnings

import pandas as pd
import pytest

from spacr import ops_engine as oe
from spacr import project_layout as pl
from spacr.project_layout import Layout


def test_rescue_measure_writes_into_a_missing_v2_folder(tmp_path, monkeypatch):
    project = tmp_path / "run"
    (project / "images" / "fov.ome.zarr").mkdir(parents=True)
    (project / "images" / "fov.ome.zarr" / "zarr.json").write_text("{}")
    assert Layout.of(str(project)).version == pl.V2
    folder = project / "measurements" / "wells" / "W6" / "phenotype_rescue"
    assert not folder.exists()
    monkeypatch.setattr(oe, "_ph_measure_table",
                        lambda task: (pd.DataFrame({"label": [1, 2]}), [], (4, 4)))
    cell_path = str(folder / "site-3.parquet")
    result = oe._ph_measure_field({"site": 3, "cell_path": cell_path})
    assert result["cells"] == 2
    assert (folder / "site-3.parquet").is_file()


@pytest.mark.usefixtures("project_moves_on")
def test_reorganize_places_v1_rescue_tables_with_no_unmapped_warning(tmp_path):
    root = tmp_path / "run"
    for rel in ("fov.ome.zarr/zarr.json", "A1/phenotype_rescue/rescue.ome.zarr/zarr.json",
                "A1/phenotype_rescue/site-1.parquet"):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = pl.reorganize(root, dry_run=False)
    assert not out.get("unmapped")
    assert (root / "images" / "labels" / "rescue" / "A1.ome.zarr").is_dir()
    assert (root / "measurements" / "wells" / "A1" / "phenotype_rescue"
            / "site-1.parquet").is_file()
