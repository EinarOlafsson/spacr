"""The decode cache of a v2 run is found from either per-well folder name (item 43).

The engine writes the cache through ``<run>/<well>/decode_cache``; the
revote, the prefix decode and the auto genotype read it through the
per-well folder of the layout, ``<run>/measurements/wells/<well>/decode_cache``
in ``v2``. Both names must reach ``<run>/cache/decode.zarr``; before item 43
the second reached ``measurements/wells/decode_cache.zarr``, which no run
writes, so those readers found no fields.
"""
import os

import numpy as np

from spacr import project_layout
from spacr.ops_field_cache import cache_location, field_cache_sites, save_field_arrays


def test_both_folder_names_of_a_v2_well_reach_the_one_cache(tmp_path):
    run = str(tmp_path / "run")
    layout = project_layout.start(run, {"output_layout": "v2"})
    written = os.path.join(run, "A1", "decode_cache")
    save_field_arrays(written, 3, {"values": np.arange(4, dtype=np.float32)})
    read = os.path.join(project_layout.well_dir(run, "A1"), "decode_cache")
    assert read != written
    assert cache_location(read) == cache_location(written) == (layout.decode_cache(), "A1")
    assert field_cache_sites(read) == field_cache_sites(written) == [3]


def test_a_v1_well_folder_keeps_its_cache_beside_the_wells(tmp_path):
    run = str(tmp_path / "run")
    project_layout.start(run, {"output_layout": "v1"})
    folder = os.path.join(project_layout.well_dir(run, "A1"), "decode_cache")
    assert cache_location(folder) == (os.path.join(run, "decode_cache.zarr"), "A1")


def test_a_folder_named_wells_outside_measurements_is_not_taken_for_v2(tmp_path):
    folder = str(tmp_path / "wells" / "A1" / "decode_cache")
    assert cache_location(folder) == (str(tmp_path / "wells" / "decode_cache.zarr"), "A1")
