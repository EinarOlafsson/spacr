"""Item 1093: the modules phase keeps its consensus arrays in store tables, legacy .npz still reads."""
import numpy as np
import pandas as pd

from spacr import ops_modules as om
from spacr.ops_clusters import module_coherence


def _data(n=30):
    rng = np.random.default_rng(0)
    genes = np.array([f"G{i}" for i in range(n - 4)] + [f"NTpseudo{i}" for i in range(4)])
    ref = {"pcs": rng.normal(size=(n, 5)).astype(np.float32),
           "labels": {r: rng.integers(0, 6, n).astype(np.int32) for r in om.MODULE_RESOLUTIONS.values()}}
    labels = rng.integers(-1, 5, (6, n)).astype(np.int32)
    return genes, ref, labels


def test_reference_and_partitions_round_trip_with_dtypes(tmp_path):
    from spacr.ops_clusters import write_cluster_arrays
    genes, ref, labels = _data()
    om.write_reference(str(tmp_path), ref, genes)
    write_cluster_arrays(str(tmp_path), om.PARTITION_TABLE, "consensus_partitions", genes, {"labels": labels})
    got = om.read_reference(str(tmp_path))
    assert np.array_equal(got["pcs"], ref["pcs"])
    for r, v in ref["labels"].items():
        assert np.array_equal(got[f"r{r}"], v)
    part = om.read_partitions(str(tmp_path))
    assert np.array_equal(part["labels"], labels) and part["labels"].dtype == np.int32
    assert list(part["genes"]) == list(genes)
    assert not list(tmp_path.glob("*.npz"))


def test_runs_round_trip_and_no_npz(tmp_path):
    full = np.array([0, 1, -1, 2], np.int32)
    assert om._read_run(str(tmp_path), 0) is None
    om._write_run(str(tmp_path), 0, full, 3, 3)
    labels, res, clusters = om._read_run(str(tmp_path), 0)
    assert np.array_equal(labels, full) and (res, clusters) == (3, 3)
    assert not list(tmp_path.glob("*.npz"))


def test_legacy_npz_still_reads_and_coherence_matches(tmp_path):
    genes, ref, labels = _data()
    store_dir, legacy_dir = tmp_path / "s", tmp_path / "l"
    store_dir.mkdir(); legacy_dir.mkdir()
    from spacr.ops_clusters import write_cluster_arrays
    om.write_reference(str(store_dir), ref, genes)
    write_cluster_arrays(str(store_dir), om.PARTITION_TABLE, "consensus_partitions", genes, {"labels": labels})
    np.savez(legacy_dir / "reference.npz", pcs=ref["pcs"], **{f"r{r}": v for r, v in ref["labels"].items()})
    np.savez_compressed(legacy_dir / "consensus_partitions.npz", labels=labels, genes=genes)
    np.savez(legacy_dir / "run_000.npz", labels=labels[0], resolution=2, clusters=4)
    assert om._read_run(str(legacy_dir), 0)[1:] == (2, 4)
    rows = pd.DataFrame({"gene": genes, "n_cells": np.arange(len(genes)) + 5})
    for d in (store_dir, legacy_dir):
        rows.to_parquet(d / "rows_reference.parquet", index=False)
    members = [f"G{i}" for i in range(6)]
    a = module_coherence(str(store_dir), members, np.random.default_rng(1), n_null=20)
    b = module_coherence(str(legacy_dir), members, np.random.default_rng(1), n_null=20)
    assert a == b and a is not None and "comembership" in a
    assert module_coherence(str(tmp_path), members, np.random.default_rng(1)) is None
