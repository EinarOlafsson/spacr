"""Which fields are lost when one object lies over several cells (train 1643)."""
import re
import numpy as np
import pytest


def _field(kind, cells, pieces):
    d = np.zeros((140, 200, 6), np.uint16)
    d[..., :2] = np.random.default_rng(1).integers(1, 5000, (140, 200, 2))
    for c in range(3):
        d[10:70, 10 + 55 * c:65 + 55 * c, 2] = c + 1
        d[14:24, 25 + 55 * c:35 + 55 * c, 3] = c + 1
        d[60:66, 20 + 55 * c:26 + 55 * c, 4] = c + 1
        d[52:56, 20 + 55 * c:24 + 55 * c, 5] = c + 1
    plane = {"nucleus": 3, "pathogen": 4, "organelle": 5}[kind]
    if pieces:
        for c in range(cells):
            d[34:44, 30 + 55 * c:40 + 5 * c + 55 * c, plane] = 9
    else:
        d[34:44, 40:75 if cells == 2 else 150, plane] = 9
    return d


@pytest.mark.parametrize("merge", [True, False])
@pytest.mark.parametrize("extra", ["drop_exclude", "drop", "merge", "keep_all"])
def test_no_field_is_lost_to_an_object_over_several_cells(tmp_path, capfd, extra, merge):
    from spacr.measure import measure_crop
    from spacr.settings import get_measure_crop_settings

    merged = tmp_path / "merged"
    merged.mkdir()
    names, n = {}, 0
    for kind in ("nucleus", "pathogen", "organelle"):
        for cells in (2, 3):
            for pieces in (False, True):
                n += 1
                names[f"plate1_A01_{n}"] = (kind, cells, "pieces" if pieces else "connected")
                np.save(merged / f"plate1_A01_{n}.npy", _field(kind, cells, pieces))
    s = get_measure_crop_settings({})
    s.update(src=str(tmp_path), channels=[0, 1], cell_mask_dim=2, nucleus_mask_dim=3,
             pathogen_mask_dim=4, organelle_mask_dim=5, cell_min_size=0, nucleus_min_size=0,
             pathogen_min_size=0, cytoplasm_min_size=0, organelle_min_size=0, save_png=False,
             save_arrays=False, plot=False, verbose=False, n_jobs=1, uninfected=True,
             homogeneity=False, radial_dist=False, calculate_correlation=False, zernike=False,
             distance_gaussian_sigma=0, merge_edge_pathogen_cells=merge, extra_nuclei=extra)
    measure_crop(s)
    out = "".join(capfd.readouterr())
    lost = sorted(set(re.findall(r"\[measure\] (plate1_A01_\d+)\.npy failed", out)),
                  key=lambda v: int(v.split("_")[-1]))
    kinds = sorted(set(re.findall(r"(\w+Error)\b", out)))
    assert not lost, (f"extra={extra} merge={merge} " + str([names[v] for v in lost]) + str(kinds))
    assert "Successfully completed run" in out
