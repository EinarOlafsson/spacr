"""Item 1129: one false-discovery-rate scale for both decode paths."""
import json

import pytest

from spacr import ops_decode, ops_prefix
from spacr.ops_settings import OPS_DEFAULTS, ops_defaults

K = 4


def test_the_default_is_auto_and_is_declared_once():
    assert OPS_DEFAULTS["ops_fdr_scale"] == "auto"
    assert "ops_prefix_fdr_scale" not in OPS_DEFAULTS and "ops_auto_fdr_scale" not in OPS_DEFAULTS
    assert ops_decode.RULE_A_S2["ops_fdr_scale"] == "auto"


@pytest.mark.parametrize("path", ["barcode", "prefix"])
def test_auto_is_the_plain_decoy_ratio_on_both_paths(path):
    out = ops_decode.fdr_scale_resolution({}, path, K)
    assert out["mode"] == "auto" and out["scale"] == 1.0 and out["k"] == K
    assert out["factor"] == pytest.approx(1 / 4)
    assert ops_decode.fdr(1000, 10, K, out["scale"]) == pytest.approx(100 * 10 / (4 * 1000))
    assert not hasattr(ops_decode, "FDR_SCALE_REFERENCE")


def test_both_decoders_read_the_same_setting():
    rule = ops_decode.decode_rule({})
    chosen = ops_prefix.prefix_settings(ops_defaults({"ops_library": "Barcodes.csv"}))
    assert rule["fdr_scale"] == chosen["ops_fdr_scale"] == 1.0
    assert rule["fdr_scale_derivation"]["mode"] == chosen["ops_fdr_scale_derivation"]["mode"] == "auto"


@pytest.mark.parametrize("path", ["barcode", "prefix"])
def test_a_number_overrides(path):
    out = ops_decode.fdr_scale_resolution({"ops_fdr_scale": 1.7}, path, K)
    assert out["scale"] == 1.7 and out["mode"] == "entered"
    assert ops_decode.decode_rule({"ops_fdr_scale": "1.5"})["fdr_scale"] == 1.5
    with pytest.raises(ValueError, match="ops_fdr_scale"):
        ops_decode.fdr_scale_resolution({"ops_fdr_scale": "big"}, path, K)


def _fold(settings, version):
    from spacr.settings import _fold_older_defaults

    _fold_older_defaults(settings, version, known=set(OPS_DEFAULTS))
    return settings


def test_an_old_file_replays_each_path_its_old_scale():
    old = _fold({}, 1002)
    assert ops_decode.fdr_scale_resolution(old, "barcode", K)["scale"] == 1.268
    assert ops_decode.fdr_scale_resolution(old, "prefix", K)["scale"] == 1.0
    assert ops_decode.fdr_scale_resolution(old, "prefix", K)["mode"] == "replayed"
    assert ops_decode.decode_rule(old)["fdr_scale"] == 1.268
    assert ops_prefix.prefix_settings(ops_defaults({**old, "ops_library": "Barcodes.csv"}))["ops_fdr_scale"] == 1.0
    current = _fold({}, 1003)
    assert ops_decode.fdr_scale_resolution(current, "prefix", K)["scale"] == 1.0


def test_the_schema_row_is_1003():
    from spacr.settings import DEFAULT_CHANGES, SETTINGS_SCHEMA_VERSION

    assert SETTINGS_SCHEMA_VERSION >= 1003
    assert DEFAULT_CHANGES[1003] == {"ops_fdr_scale": 1.268, "_meta_prefix_fdr_scale": 1.0}


def test_the_removed_keys_map():
    old = _fold({"ops_prefix_fdr_scale": 1.4}, 1002)
    assert "ops_prefix_fdr_scale" not in old and old["_meta_prefix_fdr_scale"] == 1.4
    assert ops_decode.fdr_scale_resolution(old, "prefix", K)["scale"] == 1.4
    # unfolded (current stamp, direct caller): the retired key is still honoured
    assert ops_decode.fdr_scale_resolution({"ops_prefix_fdr_scale": 1.4}, "prefix", K)["scale"] == 1.4
    from spacr.validate import RETIRED_SETTINGS

    assert RETIRED_SETTINGS["ops_prefix_fdr_scale"] == RETIRED_SETTINGS["ops_auto_fdr_scale"] == "ops_fdr_scale"


def test_the_report_records_scale_and_derivation():
    import pandas as pd

    stats = pd.DataFrame([{"nuclei": 100, "assigned_real": 80, "assigned_decoy": 2}])
    derivation = ops_decode.fdr_scale_resolution({}, "barcode", K)
    report = ops_decode.fdr_report(stats, plate="P", well="A1", k=K, scale=derivation["scale"],
                                   derivation=derivation)
    assert report["fdr_scale"] == 1.0 and report["fdr_scale_derivation"]["mode"] == "auto"
    assert report["fdr_scale_derivation"]["k"] == K
    assert report["fdr_per_100"] == pytest.approx(round(100 * 2 / (4 * 80), 3))
    json.dumps(report)


def test_auto_genotyping_reads_the_same_scale():
    from spacr import ops_auto_genotype
    import inspect

    source = inspect.getsource(ops_auto_genotype.run_auto_genotype)
    assert "fdr_scale_resolution" in source and "ops_auto_fdr_scale" not in source
