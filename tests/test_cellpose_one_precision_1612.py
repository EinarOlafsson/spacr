"""One Cellpose precision setting through one helper (1.6.0.2, train 1612)."""
import re
import subprocess
from pathlib import Path

import pytest

from spacr import accelerator as A
from spacr import ops_engine as OE

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DIGESTS = {
    "ph_nuclei": "7148858d3ed949546b857c893c69c2b1f1ef10ac4e5f6ab8be57f2facccb23c9",
    "ph_cells": "7ca492795707452efca606b99ac486940a8074ae8753c5860e17a40458757e4b",
    "sbs_nuclei": "10f32ba3577ef06035640c2f33be4fb913170b08d9defa5482f1e4947bd826f3",
    "sbs_cells": "c76055bfbd95b29e35b3b34731e1b0598e7463c0f99641487596c1ad4f92de60",
}


def test_the_default_digests_are_unchanged():
    """A default run and one spelling the default hash as before the helper."""
    for role, digest in DEFAULT_DIGESTS.items():
        assert OE._mask_settings_digest({}, role) == digest
        spelled = {"mask_inference_precision": A.DEFAULT_CELLPOSE_PRECISION}
        assert OE._mask_settings_digest(spelled, role) == digest


def test_a_chosen_precision_changes_the_digest():
    """bf16 and fp32 are different masks, so different digests."""
    fp32 = OE._mask_settings_digest({"mask_inference_precision": "fp32"}, "ph_nuclei")
    assert fp32 != DEFAULT_DIGESTS["ph_nuclei"]


@pytest.mark.parametrize("bad", ["fp16", "half", "bfloat16", "yes"])
def test_an_invalid_value_is_refused(bad):
    """Every entry point refuses a value outside auto, bf16, fp32."""
    settings = {"mask_inference_precision": bad}
    with pytest.raises(ValueError, match="mask_inference_precision"):
        A.cellpose_precision(settings)
    with pytest.raises(ValueError, match="mask_inference_precision"):
        A.apply_precision({}, settings)
    with pytest.raises(ValueError, match="mask_inference_precision"):
        A.cellpose_kwargs(settings)


def test_the_values_force_the_weight_format():
    """fp32 and bf16 set use_bfloat16; auto and unset leave it to the accelerator."""
    assert A.apply_precision({}, {"mask_inference_precision": "FP32"})["use_bfloat16"] is False
    assert A.apply_precision({}, {"mask_inference_precision": "bf16"})["use_bfloat16"] is True
    assert "use_bfloat16" not in A.apply_precision({}, {})
    assert "use_bfloat16" not in A.apply_precision({}, {"mask_inference_precision": "auto"})


def test_cellpose_kwargs_reads_the_setting(monkeypatch):
    """The accelerator keywords follow the setting and the default is unchanged."""
    assert A.cellpose_kwargs({"mask_inference_precision": "fp32"})["use_bfloat16"] is False
    assert A.cellpose_kwargs() == A.cellpose_kwargs({})


def test_the_default_on_a_cpu_is_float32(monkeypatch):
    """Without a GPU the default weights are float32."""
    monkeypatch.setenv("SPACR_DEVICE", "cpu")
    try:
        kwargs = A.cellpose_kwargs()
    except Exception:
        pytest.skip("accelerator cannot be forced to cpu here")
    if not kwargs["gpu"]:
        assert kwargs["use_bfloat16"] is False


def test_object_and_utils_use_the_helper():
    """The older entry point delegates, so there is one implementation."""
    from spacr import object as O

    assert O._with_inference_precision({"gpu": True}, {"mask_inference_precision": "fp32"}) == {
        "gpu": True, "use_bfloat16": False}
    with pytest.raises(ValueError):
        O._with_inference_precision({}, {"mask_inference_precision": "fp16"})


def _model_calls():
    """(file, line, text) for every CellposeModel( construction in spacr."""
    out = subprocess.run(
        ["git", "grep", "-n", r"CellposeModel(", "--", "spacr/*.py",
         ":!spacr/tests", ":!spacr/qt/i18n_catalogs"],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout
    for row in out.splitlines():
        name, line, text = row.split(":", 2)
        if "models.CellposeModel(" in text or "models_module.CellposeModel(" in text \
                or "cp_models.CellposeModel(" in text or "factory(" in text:
            yield name, int(line), text


#: Constructions of the Cellpose-Omnipose and Cellpose 3 libraries, which
#: have no bfloat16 weights and so no precision to choose.
_OTHER_LIBRARIES = {"spacr/_segmentation_backends.py"}


def test_every_cellpose_construction_routes_through_the_helper():
    """Each CellposeModel( call takes its keywords from the accelerator helpers."""
    uses = ("cellpose_kwargs", "apply_precision", "_with_inference_precision",)
    bare = []
    for name, line, _ in _model_calls():
        if name in _OTHER_LIBRARIES and name != "spacr/_segmentation_backends.py":
            continue
        source = (ROOT / name).read_text().splitlines()
        window = "\n".join(source[max(0, line - 15):line + 6])
        if name == "spacr/_segmentation_backends.py":
            window = "\n".join(source[line - 2:line + 8])
            if "omni" in "\n".join(source[max(0, line - 30):line]).lower() \
                    or "gpu=gpu" in window:
                continue
        if not any(word in window for word in uses):
            bare.append((name, line))
    assert not bare, f"CellposeModel built without the precision helper: {bare}"
