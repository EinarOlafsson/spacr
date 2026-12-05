"""The synthetic wells of the item 1139e equality test.

Each case writes a stored run (:mod:`tests.seam_well_1139d`, and the
two-field merged seams of :mod:`tests.test_seam_relink_1139c`) and returns
the owner table a ``reown-fields --dry-run`` would write. The expected
tables in ``tests/data/reown_1139e`` were written by the implementation
before item 1139e (nightly ``c1e8619a9f``) with ``make_golden.py``; the two
merged cases were written again by item 1139f, whose split pieces are
owned by their nearest field (only those rows changed). Item 1139g added
the columns ``rescue_clipped_fraction`` and ``rescue_unclipped`` and the
counts ``clipped_rescue`` and ``rescued_unclipped``; no other value moved.
"""
from __future__ import annotations

from spacr import ops_engine

CASES = ("rescue_3x5", "mixed_3x4", "mixed_3x4_zarr", "merged_linked",
         "merged_unlinked")


def _to_zarr(root, plate="P1", well="A1"):
    """Move the well's NPZ masks into an OME-Zarr plate store of the masks
    folder (the layout of a run on ome-zarr), field by field."""
    import numpy as np

    from spacr.image_store import PlateWriter

    folder = root / well / "phenotype_masks"
    writer = PlateWriter(folder, plate)
    for path in sorted(folder.glob("site-*.npz")):
        with np.load(path) as saved:
            labels = {name: saved[name] for name in saved.files}
        writer.write_field(well, int(path.stem[5:]), None, labels)
        path.unlink()


def owner_table(name, root, prefetch=None):
    """``(table, result)`` of the dry run of case ``name`` built in ``root``;
    ``prefetch`` sets ``ops_label_prefetch`` (item 1139e) when given."""
    settings = None
    if name == "rescue_3x5":
        from tests.seam_well_1139d import build

        settings = build(root, rows=3, cols=5)[0]
    elif name in ("mixed_3x4", "mixed_3x4_zarr"):
        from tests.seam_well_1139d import build

        settings = build(root, rows=3, cols=4, drop_every=2, bare_every=2,
                         shift_every=2, seed=1)[0]
        if name == "mixed_3x4_zarr":
            _to_zarr(root)
            settings = dict(settings, ops_ph_image_format="ome-zarr")
    else:
        from tests.test_seam_relink_1139c import _merged_seam, _run

        root.mkdir(parents=True, exist_ok=True)
        _run(root, _merged_seam(linked=name == "merged_linked"))
        settings = ops_engine.ops_defaults({"ops_align_model": "similarity",
                                            "ops_ph_image_format": "npz"})
    if prefetch is not None:
        settings = dict(settings, ops_label_prefetch=int(prefetch))
    tables = []
    keep = ops_engine._ph_cross_field_table

    def capture(*args, **kwargs):
        """Keep the table the dry run would write."""
        table = keep(*args, **kwargs)
        tables.append(table)
        return table

    ops_engine._ph_cross_field_table = capture
    try:
        result = ops_engine.reown_cross_field(str(root), dry_run=True,
                                              settings=settings)
    finally:
        ops_engine._ph_cross_field_table = keep
    return tables[-1], result
