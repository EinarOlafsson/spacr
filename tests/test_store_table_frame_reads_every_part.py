"""``store._table_frame`` returns every row of a table stored in several parts.

DuckDB hands back one Arrow batch per part, so reading only the first batch
returned the rows of one well (2 of 36 crop rows in a twelve-well project:
the UMAP, the Graph builder and the training-set readers saw one well).
"""
from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("pyarrow")

from spacr import store


def test_a_table_written_well_by_well_reads_back_whole(tmp_path):
    project = str(tmp_path / "measurements")
    wells = [f"A{column:02d}" for column in range(1, 13)]
    for index, well in enumerate(wells):
        store.write_table(project, "cell", pd.DataFrame({
            "plate": "plate1", "well": well, "object_label": [1, 2, 3],
            "value": [float(index)] * 3}), plate="plate1", well=well)
    store.register(project)
    with store.open(project) as opened:
        frame = store._table_frame(opened, "cell")
        queried = opened.query(table="cell")
    assert len(frame) == len(queried) == 36
    assert sorted(frame["well"].unique()) == wells
