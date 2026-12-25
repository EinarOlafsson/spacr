"""AnnData export of a newly measured project (item 1250)."""
from __future__ import annotations

import pytest

pytest.importorskip("pyarrow")

from spacr import measurement_store, store  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh():
    """No open store outlives a test."""
    yield
    store.release_shared()
    measurement_store.forget_sessions()


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    """A plate imported with drawn masks and measured with the default settings."""
    from tests.test_golden_pipeline import CELLS_PER_WELL, WELLS, _import

    root = tmp_path_factory.mktemp("analyses1250")
    project = str(root / "plate1")
    _import(str(root / "in"), project, wells=WELLS, cells_per_well=CELLS_PER_WELL, extra={})
    names = measurement_store.tables(project)
    assert "png_list" not in names and "ssCell_Crops" in names
    return project


def test_the_export_has_one_unique_id_per_cell_and_the_measured_values(measured, tmp_path):
    ad = pytest.importorskip("anndata")
    from spacr.anndata_export import run_anndata_export

    result = run_anndata_export({"src": measured, "dst": str(tmp_path / "plate.h5ad")})
    data = ad.read_h5ad(result.path)
    cells = measurement_store.read(measured, "cell")
    assert data.n_obs == len(cells) and data.obs_names.is_unique
    assert "object_key" not in data.obs.columns and "object_key" not in data.var_names
    area = data.to_df()["cell_area"]
    wanted = cells.set_index(cells["prcf"] + "_" + cells["object_label"].astype(int).astype(str))["cell_area"]
    found = area.set_axis(data.obs["prcf"].astype(str) + "_"
                          + data.obs["object_label"].astype(int).astype(str))
    assert found.sort_index().tolist() == pytest.approx(wanted.sort_index().tolist())
