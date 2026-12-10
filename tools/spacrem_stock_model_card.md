---
license: other
license_name: spacr-bsd-3-clause-additional-terms
license_link: LICENSE
library_name: spacr
tags:
- spacr
- cell-painting
- optical-pooled-screen
- vision-transformer
- self-supervised
---

# spaCRem stock encoder

The stock weights of spaCRem, the per-cell embedder of spaCR (item 1204).
It is the label-free PT encoder: a SpacrChannelViT encoder trained on cell
crops without any gene label. The gene fine-tune (V1) is not published here;
it stays a per-experiment option that each project trains on its own plates.

## Training data

- Recipe: the label-free PT recipe of the E2 bench (self-supervised
  pretraining on the plate crops, no labels), with the E2 transform
  (version 2) in `transform.json`.
- Plates: the crops of the 1167f plates (the optical pooled screen plates of
  the spaCR paper comparison).
- Stains, in model order: $stains.
- Not yet recorded here: whether the PT objective was MAE or DINO, its
  hyperparameters, the number of crops and epochs, and the training run id
  (item 1204 open question 5). They are added to this card when the training
  record is published with the weights.

## Intended use

Turn single-cell crops of the same stains into one vector per cell
(`2 * dim` values: the CLS token joined with the channel attention pool),
for gene and guide profiles next to the measured spaCR features (S+E) or
alone (E). It is a research tool for image-based screens. It is not a
diagnostic and was not checked on other stains, magnifications or cell types.

## Licence

spaCR's licence (`LicenseRef-spaCR-BSD-3-Clause-Additional-Terms`, see
`LICENSE` and `LICENSE-BSD-3-Clause`): a BSD 3-Clause licence with additional
noncommercial terms. Read `LICENSE` before use.

## Load it in spaCR

spaCR fetches these files at the pinned revision and checks every SHA-256
before it reads them:

```python
from spacr import embedder

choice = embedder.EmbedderChoice("spacrem", variant="stock", channels=(0, 1, 2, 3))
spec = embedder.embedder_spec(choice)
```

or set `embedder` to `spacrem` and `embedder_variant` to `stock` in the OPS or
Measure settings. The files go to the item 1194 loader
(`spacr_channel_vit_enc:encoder.pt` with `arch=arch.json`,
`transform=transform.json` and `scales=scales.json`).

## Provenance

| field | value |
| --- | --- |
| repository | $repo |
| encoder | encoder.pt |
| encoder sha256 | $encoder_sha256 |
| arch.json sha256 | $arch_sha256 |
| transform.json sha256 | $transform_sha256 |
| scales.json sha256 | $scales_sha256 |
| LICENSE sha256 | $licence_sha256 |
| source config | $config_source |
| spaCR commit of the upload | $spacr_commit |
| prepared | $prepared |

`SHA256SUMS` and `manifest.json` list the same digests.
