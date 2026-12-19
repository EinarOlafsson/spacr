"""Every classic working folder: reorganize puts it where classic_dir looks.

One table (project_layout.CLASSIC_FOLDERS) names the v2 place of each folder;
``spacr store reorganize`` must move a v1 folder to exactly that place, and a
v1 folder is read where it is.
"""
import os

import pytest

from spacr import project_layout as pl


@pytest.mark.parametrize("name", sorted(pl.CLASSIC_FOLDERS))
def test_reorganize_moves_each_classic_folder_to_its_v2_place(tmp_path, name):
    project = tmp_path / "p"
    (project / name).mkdir(parents=True)
    (project / name / "a.txt").write_text("x")
    assert pl.classic_dir(project, name) == str(project / name)
    pl.reorganize(project)
    assert not (project / name).exists()
    assert pl.classic_dir(project, name) == os.path.join(str(project), *pl.CLASSIC_FOLDERS[name])
    assert (project / pl.CLASSIC_FOLDERS[name][0]).is_dir()
    assert open(os.path.join(pl.classic_dir(project, name), "a.txt")).read() == "x"


def test_an_older_crop_root_stays_where_the_readers_look(tmp_path):
    project = tmp_path / "p"
    (project / "crops" / "plate=P1").mkdir(parents=True)
    pl.reorganize(project)
    assert (project / "crops" / "plate=P1").is_dir()
