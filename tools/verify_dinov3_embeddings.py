#!/usr/bin/env python
"""Check spaCR's DINOv3 embeddings against reference embeddings of the same crops (item 1204).

The paper's 2026-11-24 DINOv3 embeddings (item 1167f) were made with a private
transformers 4.57.6 and the ``facebook/dinov3-*`` weights. spaCR loads the same
weights into timm (``timm/vit_*_patch16_dinov3.lvd1689m``, SHA-256 pinned in
``spacr.embedder.DINOV3_VARIANTS``) and embeds through
``spacr.embeddings.embed_array``. This tool embeds the crops the reference was
made from, in the reference's row order, and compares row by row with
``spacr.embedder.verify_embeddings``.

    python tools/verify_dinov3_embeddings.py crops.npy reference.npy \\
        --channels 0,1,2,3 --scale 10000.02,2454,4273,1935 \\
        [--variant vitb16] [--pool cls|patch_mean] [--policy per_channel|project] \\
        [--size 224] [--weights FILE --weights-sha256 HEX] \\
        [--device cuda] [--batch-size 256] [--min-cosine 0.9999] [--max-abs 1e-3] \\
        [--out ours.npy]

``crops.npy`` is ``(n, height, width, channels)``, raw intensities; each chosen
channel is divided by its ``--scale`` value and clipped to [0, 1] (without
``--scale`` the scale is estimated from these crops, as the 99th percentile of
each channel, and printed). Per channel (default), each channel is encoded alone
as a grey three-plane image and the vectors are joined in ``--channels`` order;
``--policy project`` encodes up to three channels as one RGB image. Crops are
resized to ``--size`` (bilinear, antialiased) and standardised by ImageNet
statistics, as the official DINOv3 image processor does; the vector is the CLS
token (``--pool cls``) or the mean patch token.

It prints rows and dims, cosine min, mean and median, the largest absolute
difference, and ``PASS`` (exit 0) when every row's cosine is at least
``--min-cosine`` (and, with ``--max-abs``, no difference is larger); otherwise
``FAIL`` with the worst rows (exit 1).
"""
from __future__ import annotations

import argparse
import sys
from typing import List, Optional

import numpy as np


def _numbers(text: Optional[str], kind: type) -> Optional[tuple]:
    """A comma-separated list, or None."""
    if not text:
        return None
    return tuple(kind(part) for part in text.split(",") if part.strip())


def main(argv: Optional[List[str]] = None) -> int:
    """Command line; returns the exit status (0 on a pass, 1 on a fail)."""
    from spacr.embedder import (DINOV3_DEFAULT_VARIANT, DINOV3_VARIANTS, EmbedderChoice,
                                verify_embeddings)

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("crops", help="(n, h, w, c) crops, .npy")
    parser.add_argument("reference", help="(n, d) reference embeddings, .npy")
    parser.add_argument("--channels", required=True, help="crop channels, comma-separated")
    parser.add_argument("--scale", help="one scale per channel, comma-separated")
    parser.add_argument("--variant", default=DINOV3_DEFAULT_VARIANT,
                        choices=sorted(DINOV3_VARIANTS))
    parser.add_argument("--pool", default="cls", choices=("cls", "patch_mean"))
    parser.add_argument("--policy", default="per_channel", choices=("per_channel", "project"))
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--weights")
    parser.add_argument("--weights-sha256")
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--min-cosine", type=float, default=0.9999)
    parser.add_argument("--max-abs", type=float)
    parser.add_argument("--out", help="save spaCR's embeddings here, .npy")
    args = parser.parse_args(argv)
    choice = EmbedderChoice(
        "dinov3", variant=args.variant, weights=args.weights,
        weights_sha256=args.weights_sha256, channels=_numbers(args.channels, int),
        channel_scale=_numbers(args.scale, float), channel_policy=args.policy,
        batch_size=args.batch_size, device=args.device,
        options={"pool": args.pool, "size": args.size})
    found = verify_embeddings(args.crops, args.reference, choice,
                              min_cosine=args.min_cosine, max_abs=args.max_abs)
    if args.out:
        np.save(args.out, found["values"])
    print(f"spec fingerprint {found['fingerprint']}, channel scale {found['channel_scale']}")
    print("\n".join(found["lines"]))
    return 0 if found["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
