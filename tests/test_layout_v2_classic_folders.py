"""Every classic working folder: reorganize puts it where classic_dir looks.

One table (project_layout.CLASSIC_FOLDERS) names the v2 place of each folder;
``spacr store reorganize`` must move a v1 folder to exactly that place, and a
v1 folder is read where it is.
"""
import os

import pytest

from spacr import project_layout as pl


ALL = sorted(set(pl.CLASSIC_FOLDERS) | set(pl.ROUTED_OUTPUTS))


@pytest.mark.usefixtures("project_moves_on")
@pytest.mark.parametrize("name", ALL)
def test_reorganize_moves_each_routed_name_to_its_v2_place(tmp_path, name):
    project = tmp_path / "p"
    is_file = bool(os.path.splitext(name)[1]) and name not in ("annotated_reads.h5",) or name.endswith(".h5")
    if is_file:
        (project).mkdir()
        (project / name).write_text("x")
    else:
        (project / name).mkdir(parents=True)
        (project / name / "a.txt").write_text("x")
    assert pl.classic_dir(project, name) == str(project / name)
    pl.reorganize(project, dry_run=False)
    target = os.path.join(str(project), *pl._v2_parts(name))
    if name != "illumination":
        assert not (project / name).exists()
    assert pl.classic_dir(project, name) == target
    assert open(target if is_file else os.path.join(target, "a.txt")).read() == "x"


def test_a_v1_project_keeps_every_name_where_it_is(tmp_path):
    for name in ALL:
        assert pl.classic_dir(tmp_path, name) == str(tmp_path / name)


def test_classic_file_makes_the_folder_in_a_v2_project(tmp_path):
    pl.start(str(tmp_path / "p"), {"output_layout": "v2"})
    path = pl.classic_file(tmp_path / "p", "sites.csv")
    assert path == str(tmp_path / "p" / "reports" / "sites.csv")
    assert os.path.isdir(os.path.dirname(path))


@pytest.mark.usefixtures("project_moves_on")
def test_an_older_crop_root_stays_where_the_readers_look(tmp_path):
    project = tmp_path / "p"
    (project / "crops" / "plate=P1").mkdir(parents=True)
    pl.reorganize(project, dry_run=False)
    assert (project / "crops" / "plate=P1").is_dir()
