#!/usr/bin/env python
"""Compare two embedding matrices row by row (item 1194 acceptance).

Paper runs this on Home after 1194 lands, on the same 20,480 plate A crops:
``ref.npy`` comes from the E2 glue loop, ``ours.npy`` from spaCR's shared
embedding path through the ``spacr_channel_vit_enc:`` prefix with sha256 pins.

1. Produce ours.npy (crops raw, channels last, in the checkpoint's stain order
   DAPI, GFP, A594, AF750; a crop store goes through
   ``spacr.embeddings.embed_store`` with the same spec). The E2 transform names a
   ``scales_file`` that no longer exists (its md5 2164b1f8... cannot be
   reproduced), so both commands give paper's rebuilt scales.json (md5
   2aee671e..., values [10000.02, 2454, 4273, 1935]) with ``scales=``, which
   supersedes it; the load info records both.

   A classifier V1 or V1s ``model.pt`` (its own config and transform)::

       python - <<'EOF'
       import numpy as np
       from spacr import embeddings as emb
       crops = np.load("crops.npy", mmap_mode="r")      # (20480, 96, 96, 4)
       spec = emb.EmbeddingSpec(
           backbone=("spacr_channel_vit_enc:/path/V1/model.pt#sha256=<sha256 of model.pt>"
                     "&scales=/path/crops/scales.json&scales_sha256=<sha256 of scales.json>"),
           channel_policy=emb.CHANNEL_PROJECT, normalize=False,
           device="cuda", batch_size=256)                 # float32 by default
       np.save("ours.npy", emb.embed_array(crops, spec).values)
       print(emb._loaded_encoder(spec).checkpoint["scales_override"])
       EOF

   The bare PT ``encoder.pt``: architecture and transform (identical to V1's)
   from V1_model_for_architecture.pt::

       backbone = ("spacr_channel_vit_enc:/path/PT/encoder.pt#sha256=<sha256 of encoder.pt>"
                   "&arch_from=/path/PT/V1_model_for_architecture.pt"
                   "&arch_from_sha256=<sha256 of V1_model_for_architecture.pt>"
                   "&transform_from=/path/PT/V1_model_for_architecture.pt"
                   "&transform_from_sha256=<sha256 of V1_model_for_architecture.pt>"
                   "&scales=/path/crops/scales.json&scales_sha256=<sha256 of scales.json>")

   Two sources that disagree on a value are refused, and nothing is defaulted.

2. Compare::

       python tools/compare_embeddings_1194.py ref.npy ours.npy [--min-cosine 0.9999] [--max-abs 1e-4]

   Pass: same shape, every row's cosine >= 0.9999 and max |ref - ours| <= 1e-4
   (about 0 for a float32 reference). Expected output on a pass::

       rows 20480, dims 768
       cosine: min 0.99999994 mean 1.00000000 median 1.00000000 rows below 0.9999: 0
       max |diff|: 1.2e-06 (row 1234, dim 56); mean |diff| 1.1e-07
       PASS: every row cosine >= 0.9999 and max |diff| <= 0.0001

   The exit status is 0 on a pass and 1 on a fail; a fail line names the worst rows.
"""
from __future__ import annotations

import argparse
import sys
from typing import Dict, List, Optional

import numpy as np


def compare(ref: np.ndarray, ours: np.ndarray, *, min_cosine: float = 0.9999,
            max_abs: float = 1e-4) -> Dict[str, object]:
    """Per-row cosine and absolute differences of two ``(n, d)`` matrices.

    The one implementation is :func:`spacr.embedder.compare_embeddings` (item 1204).

    :param ref: the reference embeddings.
    :param ours: spaCR's embeddings of the same crops, in the same order.
    :param min_cosine: the smallest per-row cosine that passes.
    :param max_abs: the largest absolute difference that passes.
    :returns: ``rows``, ``dims``, ``cosine`` (per row), ``max_abs``, ``argmax``
        (row, dim), ``mean_abs``, ``below`` (rows under ``min_cosine``) and ``passed``.
    :raises ValueError: when the shapes differ or a matrix is not 2-D.
    """
    from spacr.embedder import compare_embeddings

    return compare_embeddings(ref, ours, min_cosine=min_cosine, max_abs=max_abs)


def report(found: Dict[str, object]) -> List[str]:
    """The printed lines for one :func:`compare` result, the pass/fail line last."""
    from spacr.embedder import agreement_report

    return agreement_report(found)


def main(argv: Optional[List[str]] = None) -> int:
    """Command line: ``compare_embeddings_1194.py ref.npy ours.npy``; returns the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("ref", help="reference embeddings, (n, d) .npy")
    parser.add_argument("ours", help="spaCR embeddings of the same crops, (n, d) .npy")
    parser.add_argument("--min-cosine", type=float, default=0.9999)
    parser.add_argument("--max-abs", type=float, default=1e-4)
    args = parser.parse_args(argv)
    found = compare(np.load(args.ref), np.load(args.ours), min_cosine=args.min_cosine,
                    max_abs=args.max_abs)
    print("\n".join(report(found)))
    return 0 if found["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
