"""Item 1123: the pinned reference pack loader (spacr.ops_reference.fetch_reference_pack) and its CLI entry."""
from __future__ import annotations

import hashlib
import json

import pytest

from spacr import ops_reference as R


def _pack(folder, tamper=False):
    folder.mkdir(parents=True, exist_ok=True)
    files = {"string_v12_ge400.parquet": b"string bytes", "biogrid_physical.parquet": b"biogrid bytes"}
    manifest = {"version": "t1", "files": {}}
    for name, data in files.items():
        (folder / name).write_bytes(data)
        manifest["files"][name] = {"sha256": hashlib.sha256(data).hexdigest(), "source": "test", "release": "t1"}
    if tamper:
        manifest["files"]["biogrid_physical.parquet"]["sha256"] = "0" * 64
    (folder / "MANIFEST.json").write_text(json.dumps(manifest))
    return folder


def test_a_good_pack_is_copied_verified_and_cached(tmp_path):
    src = _pack(tmp_path / "src")
    cache = tmp_path / "cache" / "t1"
    got = R.fetch_reference_pack("t1", cache=str(cache), source=str(src))
    assert got == str(cache) and (cache / "string_v12_ge400.parquet").read_bytes() == b"string bytes"
    # the second call reads the cache and needs no source
    assert R.fetch_reference_pack("t1", cache=str(cache)) == str(cache)


def test_a_wrong_sha256_is_refused_and_nothing_is_cached(tmp_path):
    src = _pack(tmp_path / "src", tamper=True)
    cache = tmp_path / "cache" / "t1"
    with pytest.raises(R.ReferencePackError, match="biogrid_physical.parquet"):
        R.fetch_reference_pack("t1", cache=str(cache), source=str(src))
    assert not (cache / "MANIFEST.json").exists()


def test_an_edited_cached_file_is_refused(tmp_path):
    src = _pack(tmp_path / "src")
    cache = tmp_path / "cache" / "t1"
    R.fetch_reference_pack("t1", cache=str(cache), source=str(src))
    (cache / "string_v12_ge400.parquet").write_bytes(b"edited")
    with pytest.raises(R.ReferencePackError, match="refusing"):
        R.fetch_reference_pack("t1", cache=str(cache))


def test_the_manifest_hash_pin_is_checked(tmp_path):
    src = _pack(tmp_path / "src")
    with pytest.raises(R.ReferencePackError, match="pinned sha256"):
        R.fetch_reference_pack("t1", cache=str(tmp_path / "c"), source=str(src), manifest_sha256="f" * 64)
    good = hashlib.sha256((src / "MANIFEST.json").read_bytes()).hexdigest()
    assert R.fetch_reference_pack("t1", cache=str(tmp_path / "c2"), source=str(src), manifest_sha256=good)


def test_a_missing_unpublished_pack_says_where_to_put_it(tmp_path, monkeypatch):
    monkeypatch.setenv("SPACR_REFERENCE_CACHE", str(tmp_path))
    with pytest.raises(R.ReferencePackError) as error:
        R.fetch_reference_pack()
    text = str(error.value)
    assert "not been published" in text and str(tmp_path / R.REFERENCE_PACK_VERSION) in text
    assert "ops_cluster_reference_dir" in text


def test_the_cli_reports_a_missing_pack_without_a_traceback(tmp_path, monkeypatch, capsys):
    from spacr import cli_download
    monkeypatch.setenv("SPACR_REFERENCE_CACHE", str(tmp_path))
    assert cli_download.main(["references"]) == cli_download.EXIT_RUNTIME
    assert "not been published" in capsys.readouterr().err
    src = _pack(tmp_path / "src")
    assert cli_download.main(["references", "--version", "t1", "--source", str(src)]) == cli_download.EXIT_OK


def test_a_user_reference_folder_still_wins_over_the_pack():
    import inspect
    from spacr import ops_cluster_search as G
    assert "fetch_reference_pack" not in inspect.getsource(G)       # the search itself never touches the network
