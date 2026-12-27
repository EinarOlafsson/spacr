"""Every module writes a project only into the six v2 folders.

Maintainer rule (layout v2): a project holds only images/, measurements/,
settings/, logs/, reports/ and cache/, and cache/ is gone after a successful
run. OPS writes v2 fully; its run is checked end to end in
test_project_layout_v2_ops.py (six folders, cache/ removed).

The classic modules (mask, measure, crops and the others) still write v1
folders at the project root. Each such root folder name is listed per source
file in layout_v1_root_gaps.json, the known v1 gaps. This test fails when a
file joins a NEW top-level name onto a project root that is neither one of
the six folders nor a listed gap, and when a listed gap is gone from the
source (so the list only shrinks). 1.6.0.2 ships when the list is empty.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GAPS = Path(__file__).with_name("layout_v1_root_gaps.json")
SIX = {"images", "measurements", "settings", "logs", "reports", "cache"}
JOIN = re.compile(
    r"os\.path\.join\(\s*(?:settings\[['\"](?:src|dst)['\"]\](?:\[0\])?|src|dst|source|"
    r"root|project_dir|project|destination)\s*,\s*['\"]([A-Za-z0-9_.]+)['\"]")


#: Files whose roots are not projects: the installer and GPU governor (program
#: folders), and the store modules (their root is measurements/ itself).
NOT_PROJECTS = {
    "spacr/install_cleanup.py": "installer program folders",
    "spacr/_gpu_governor.py": "Windows system folder",
    "spacr/store.py": "root is the store folder measurements/",
    "spacr/store_seal.py": "root is the store folder measurements/",
    "spacr/measurement_store.py": "root is the store folder measurements/",
}


#: Names joined onto a root that is not a project: a folder the user picks
#: as the destination of an export or a training run, a program folder, or a
#: folder of an image store. ``{file: {name: reason}}``. A name listed here
#: is not a project output, so layout v2 does not place it.
NOT_PROJECT_NAMES = {
    "spacr/classifier_evaluation.py": {"crop_index.csv": "beside the crops of a dataset the user names, only read"},
    "spacr/convert.py": {".spacr_conversion.checkpoint.json":
                         "beside the converted raw images: the folder Mask reads, not a project"},
    "spacr/project_layout.py": {n: "the layout implementation itself" for n in ("merged", "results")},
    "spacr/core.py": {n: "joined onto an image store folder (fov.ome.zarr), not a project"
                      for n in ("zarr.json", "spacr_commits.jsonl")},
    "spacr/cpg_cropped.py": {n: "export destination chosen by the user"
                             for n in ("cpg_channels.json", "cpg_index.csv", "cpg_missing.csv")},
    "spacr/deep_spacr.py": {n: "training-run destination and train/test sets chosen by the user"
                            for n in ("evaluation", "ml_eval", "model", "settings.csv",
                                      "tensorboard", "test", "train",
                                      "train_test_leakage_audit.json",
                                      "train_validation_leakage_audit.json")},
    "spacr/object.py": {"cell_mask_stack": "joined onto the project's masks folder, not onto its root"},
    "spacr/gene_measurement_compare.py": {n: "input files of an outside analysis"
                                          for n in ("cells_E.npy", "cells_meta.parquet")},
    "spacr/io.py": {n: "dataset / training-set export destination, vvvv export, a mask "
                    "test-mode sub-project, or a user-supplied input file"
                    for n in (".spacr_split.json", "crop_index.csv", "crop_scales.json",
                              "spacr_plate_split.json", "spacr_plate_split_plan.tsv", "temp_tars", "test", "train",
                              "train.csv", "validation.csv", "vvvv")},
    "spacr/measure.py": {"nvidia": "folder of the installed CUDA libraries, not a project",
                         "imgs": "export of images and masks for annotation (user destination)",
                         "object_dataset": "dataset export destination chosen by the user"},
    "spacr/ops_engine.py": {"STOP": "control file the user creates to stop a run"},
    "spacr/ops_field_store.py": {"labels": "the NGFF labels group of one image inside an image store, not a project"},
    "spacr/ops_modules.py": {n: "input tables of the module step (user-given folder)"
                             for n in ("genes.parquet", "guides.parquet")},
    "spacr/plaque_papers.py": {n: "reference-set folders of a paper corpus"
                               for n in ("heldout", "vlm_index_all")},
    "spacr/plugins.py": {n: "plugin site and recipe folders of the program"
                         for n in ("recipes", "site")},
    "spacr/screen_staging.py": {n: "export folders chosen in the settings"
                                for n in ("parquet", "tables")},
    "spacr/sequencing_qc.py": {n: "written inside the barcode_qc report folder the sequencing module routes"
                               for n in ("barcode_collisions.csv", "collision_summary.csv",
                                         "position_effects.csv", "reads_per_well.csv",
                                         "starved_wells.csv", "threshold_recommendation.txt",
                                         "threshold_sweep.csv")},
    "spacr/sim.py": {"simulations.db": "simulation database chosen by the user"},
    "spacr/submodules.py": {"models": "model save folder chosen in the settings",
                            "test": "test split of a training set"},
    "spacr/utils.py": {**{n: "augmentation or class-split folders of a training set"
                          for n in ("aug", "aug_nc", "aug_pc", "test")},
                       **{str(i): "class folders of a dataset" for i in range(1, 11)}},
}

#: ``os.path.join(root, NAME)`` where NAME is a module constant holding a file name.
JOIN_CONSTANT = re.compile(
    r"os\.path\.join\(\s*(?:settings\[['\"](?:src|dst)['\"]\](?:\[0\])?|src|dst|source|"
    r"root|project_dir|project|destination)\s*,\s*([A-Z][A-Z0-9_]+)\s*[,)]")


def _joined_names(text):
    found = set(JOIN.findall(text))
    for constant in JOIN_CONSTANT.findall(text):
        value = re.search(rf"^{constant}\s*=\s*['\"]([A-Za-z0-9_.]+)['\"]", text, re.M)
        if value:
            found.add(value.group(1))
    return found


def scan():
    found = {}
    for path in sorted((ROOT / "spacr").rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith("spacr/qt/") or rel in NOT_PROJECTS:
            continue
        names = sorted(m for m in _joined_names(path.read_text(encoding="utf-8"))
                       if m not in SIX and m not in NOT_PROJECT_NAMES.get(rel, ()))
        if names:
            found[rel] = names
    return found


def test_no_module_adds_a_new_root_folder_outside_the_six():
    listed = json.loads(GAPS.read_text(encoding="utf-8"))
    new = {f: sorted(set(n) - set(listed.get(f, ()))) for f, n in scan().items()}
    new = {f: n for f, n in new.items() if n}
    assert not new, ("new top-level names joined onto a project root; write them "
                     f"under one of {sorted(SIX)} (project_layout helpers): {new}")


def test_the_gap_list_only_shrinks():
    listed = json.loads(GAPS.read_text(encoding="utf-8"))
    found = scan()
    stale = {f: sorted(set(n) - set(found.get(f, ()))) for f, n in listed.items()}
    stale = {f: n for f, n in stale.items() if n}
    assert not stale, f"routed gaps still listed; remove them from {GAPS.name}: {stale}"
