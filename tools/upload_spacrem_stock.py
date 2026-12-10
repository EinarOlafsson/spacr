"""Stage, and on request publish, the stock spaCRem weights on Hugging Face (item 1204).

The stock spaCRem weights are the label-free PT encoder (Einar, 2026-12-10),
published under spaCR's licence. This script copies the encoder and its side
files into a staging folder, writes the model card (from
``tools/spacrem_stock_model_card.md``), spaCR's ``LICENSE`` and
``LICENSE-BSD-3-Clause``, and a digest manifest (``SHA256SUMS`` and
``manifest.json``), then prints the constants to paste into
``spacr/embedder.py``.

It is a dry run unless ``--push`` is given: nothing leaves the machine. With
``--push`` (and ``--repo``) it creates the model repository if needed and
uploads the staged folder through ``huggingface_hub``, then prints the commit
it made, which is the revision to pin. Push only after Einar's explicit OK.

Usage::

    python tools/upload_spacrem_stock.py --encoder PT/encoder.pt \\
        --transform PT/transform.json --scales crops/scales.json \\
        --config PT/config.json --stains dna,gfp,a594,af750 --out /tmp/stock
    python tools/upload_spacrem_stock.py ... --repo <account>/spacrem-stock --push
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import shutil
import string
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
CARD_TEMPLATE = ROOT / "tools" / "spacrem_stock_model_card.md"
LICENCE_FILES = ("LICENSE", "LICENSE-BSD-3-Clause")


def sha256(path: Path) -> str:
    """The SHA-256 of a file, read a block at a time."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 23), b""):
            digest.update(block)
    return digest.hexdigest()


def read_config(path: Path) -> Dict[str, Any]:
    """The architecture config: a JSON file, or the ``config`` of a classifier ``model.pt``."""
    if path.suffix == ".pt":
        import torch

        saved = torch.load(str(path), map_location="cpu", weights_only=True)
        if not isinstance(saved, dict) or not isinstance(saved.get("config"), dict):
            raise SystemExit(f"{path} holds no 'config' mapping to read the architecture from")
        return dict(saved["config"])
    with open(path, encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise SystemExit(f"{path} is not a JSON object")
    return config


def spacr_commit() -> str:
    """The spaCR commit the staging ran from, or ``unknown``."""
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def stage(encoder: Path, transform: Path, scales: Path, config: Path, out: Path, *, repo: Optional[str],
          stains: List[str]) -> Dict[str, Any]:
    """Write the folder to upload: encoder, side files, licence, model card and digest manifest.

    :returns: the manifest (file name to SHA-256, plus the record fields).
    """
    for path in (encoder, transform, scales, config):
        if not path.is_file():
            raise SystemExit(f"no file {path}")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; stage into a new folder")
    shutil.copyfile(encoder, out / "encoder.pt")
    shutil.copyfile(transform, out / "transform.json")
    shutil.copyfile(scales, out / "scales.json")
    with open(out / "arch.json", "w", encoding="utf-8") as handle:
        json.dump(read_config(config), handle, indent=2, sort_keys=True)
    for name in LICENCE_FILES:
        shutil.copyfile(ROOT / name, out / name)
    files = ["encoder.pt", "arch.json", "transform.json", "scales.json", *LICENCE_FILES]
    digests = {name: sha256(out / name) for name in files}
    record = {"repo": repo or "(set with --repo before --push)", "config_source": config.name,
              "spacr_commit": spacr_commit(),
              "prepared": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
              "stains": ", ".join(stains) if stains else "as in arch.json"}
    card = string.Template(CARD_TEMPLATE.read_text(encoding="utf-8")).substitute(
        encoder_sha256=digests["encoder.pt"], arch_sha256=digests["arch.json"],
        transform_sha256=digests["transform.json"], scales_sha256=digests["scales.json"],
        licence_sha256=digests["LICENSE"], **record)
    (out / "README.md").write_text(card, encoding="utf-8")
    (out / "SHA256SUMS").write_text("".join(f"{digests[n]}  {n}\n" for n in files), encoding="utf-8")
    manifest = {"item": 1204, "kind": "spacrem stock encoder (label-free PT)", "files": digests, **record}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def constants(manifest: Dict[str, Any], revision: Optional[str]) -> str:
    """The lines to paste into ``spacr/embedder.py`` once the upload has a revision."""
    files = manifest["files"]
    side = {name: files[name] for name in ("arch.json", "transform.json", "scales.json", "LICENSE")}
    return "\n".join([
        f"SPACREM_STOCK_REPO: Optional[str] = {manifest['repo']!r}",
        f"SPACREM_STOCK_REVISION: Optional[str] = {revision or '<the commit --push prints>'!r}",
        f"SPACREM_STOCK_SHA256: Optional[str] = {files['encoder.pt']!r}",
        f"SPACREM_STOCK_FILE_SHA256: Optional[Dict[str, str]] = {json.dumps(side, indent=4)}",
    ])


def push(out: Path, repo: str, private: bool) -> str:
    """Create the model repository when needed and upload the staged folder; the commit it made."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    commit = api.upload_folder(folder_path=str(out), repo_id=repo, repo_type="model",
                               commit_message="spaCRem stock encoder (label-free PT), item 1204")
    return str(commit.oid)


def main(argv: Optional[List[str]] = None) -> int:
    """Stage the stock weights; push them only with ``--push``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--encoder", type=Path, required=True, help="the PT encoder.pt (a bare state dict)")
    parser.add_argument("--transform", type=Path, required=True, help="the E2 transform.json")
    parser.add_argument("--scales", type=Path, required=True, help="the per-stain scales.json")
    parser.add_argument("--config", type=Path, required=True,
                        help="the architecture: a config JSON or a model.pt whose 'config' describes it")
    parser.add_argument("--stains", default="", help="the stains in model order, comma separated, for the card")
    parser.add_argument("--out", type=Path, required=True, help="a new, empty staging folder")
    parser.add_argument("--repo", default=None, help="the Hugging Face model repository, <account>/<name>")
    parser.add_argument("--private", action="store_true", help="create the repository private")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", dest="push", action="store_false", default=False,
                      help="stage and print only (the default)")
    mode.add_argument("--push", dest="push", action="store_true", help="upload the staged folder")
    args = parser.parse_args(argv)
    if args.push and not args.repo:
        parser.error("--push needs --repo")
    stains = [s.strip() for s in args.stains.split(",") if s.strip()]
    manifest = stage(args.encoder, args.transform, args.scales, args.config, args.out, repo=args.repo,
                     stains=stains)
    print(f"staged {len(manifest['files'])} files + README.md, SHA256SUMS, manifest.json in {args.out}")
    for name, digest in manifest["files"].items():
        print(f"  {digest}  {name}")
    revision = None
    if args.push:
        revision = push(args.out, args.repo, args.private)
        print(f"pushed to https://huggingface.co/{args.repo} at revision {revision}")
    else:
        print("dry run: nothing was uploaded (give --push and --repo to publish, after Einar's OK)")
    print("\nconstants for spacr/embedder.py:\n" + constants(manifest, revision))
    return 0


if __name__ == "__main__":
    sys.exit(main())
