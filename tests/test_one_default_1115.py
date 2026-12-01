"""Item 1115: a setting has one default, ``spacr.ops_settings.OPS_DEFAULTS``."""
import pytest

from spacr import ops_decode
from spacr.ops_settings import OPS_DEFAULTS

#: Internal fallback dicts of ops_* defaults; each must agree with the registry.
_INTERNAL = ("_DEFAULTS", "RING_OWNER_DEFAULTS", "NUCLEUS_FIRST_DEFAULTS")


@pytest.mark.parametrize("name", _INTERNAL)
def test_internal_defaults_equal_registry(name):
    table = getattr(ops_decode, name)
    assert table
    differ = {k: (v, OPS_DEFAULTS[k]) for k, v in table.items()
              if k in OPS_DEFAULTS and OPS_DEFAULTS[k] != v}
    assert not differ
    assert all(k in OPS_DEFAULTS for k in table), "key missing from the registry"


def test_partial_mapping_gets_registry_ring_and_pixel_quality():
    assert ops_decode._number({}, "ops_pixel_quality") == OPS_DEFAULTS["ops_pixel_quality"]
    assert ops_decode.RING_OWNER_DEFAULTS["ops_ring_owner"] is OPS_DEFAULTS["ops_ring_owner"]
