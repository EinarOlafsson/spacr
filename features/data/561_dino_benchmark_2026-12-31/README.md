# Item 561: does DINO on a screen's own crops beat ImageNet features?

2026-12-31, workstation GPU. Nothing uploaded, committed, or changed in spaCR. The plan (`PLAN.md`, sha256 in `out/receipt.json`)
was written before any score was computed; nothing in it was changed afterwards except two repairs to my own scoring code,
both named below.

## Short answer

**It depends on the architecture, and the plan's own main comparison fails.**

* resnet18 at 64 px, the architecture the lost run used and the one PLAN.md names as the main comparison: DINO on the
  screen's own crops **does not beat** ImageNet features at the same input size. +0.003 balanced kNN accuracy, 95%
  interval -0.022 to +0.029, three seeds on a held-out plate; one of four held-out plates is negative. It is far better
  than the same architecture with random weights (+0.113), so the training does learn the images; it just does not pass
  ImageNet.
* ViT-small/16 at 128 px, the secondary architecture: DINO from random weights **does beat** ImageNet at the same input
  size, by +0.072 balanced kNN (95% interval +0.047 to +0.094), all three seeds positive (+0.068, +0.075, +0.072), and it
  also beats spaCR's default 224 px ImageNet arm (0.754 against 0.703). The caveat is in the control: the same features
  also separate two neighbouring library columns that should not differ, by +0.028 (+0.004 to +0.070), so part of that
  gain is position or batch, not genotype.
* Starting DINO from ImageNet weights never helped: +0.000 (resnet18, 3 seeds) and +0.002 (ViT, 1 seed).

By the success rule written before any score, the done-when is **not met**: the rule fixes resnet18 at 64 px as the main
comparison and says a secondary architecture cannot turn a failed main comparison into a success. What the ViT run does
show is that the item's claim is probably true for a transformer at a larger input, and that is the run worth repeating
properly.

On a second label that only counts objects in the crop (how many nuclei, how many parasites), DINO wins by a wide margin
with resnet18 (+0.16 kNN, +0.11 mAP over ImageNet, every seed, every held-out plate).

## What the labels are

| label | what it is | how independent |
|---|---|---|
| **genotype** (main) | the parasite strain the well was infected with: column 1 = RH Cas9 DsRed delta-sag1 (negative control), column 2 = delta-gra14 (positive control, recruits less TSG101). 16 wells each on the held-out plate, 60 cells per well. | From the plate layout, not from the images. No person and no program looked at a crop to set it. It is **not** a per-cell annotation: a cell in a delta-gra14 well that happens to look normal still carries that label, which caps how high any backbone can score. Genotype and plate column are the same thing here. |
| **counts** (secondary) | 4 classes: one or several nuclei x one or several parasites, from spaCR's own object counts (the crop folder it was written to). | Not a human call either, and not independent of the pixels: the number of objects is visible in the crop. Treat it as a measure of how well features read object number, not of phenotype. |
| **position control** | column 24 against column 23, both filled with library mutants (no deliberate phenotype difference). | Says how much of a gain is the outer-column position rather than the genotype. |

No human-annotated single-cell class exists for this screen, and none was invented. The maintainer's own annotation of
crops (item 470) is still open, so the honest best available labels are the two above.

## Data

TSG101 recruitment screen of this lab, four 384-well plates, HeLa GFP-TSG101 infected with a pooled Toxoplasma mutant
library. Read-only from `/media/carruthers/mnt3/claude/toxoplasma_projects/tsg101_screen/plate{1..4}/measurements/measurements.db`
(sha256 of all four in the receipt; identical to the NAS copies by the record of 2026-09-12). Crops are spaCR's own
`cell_png` files, 224 px, 16 bit, three planes (DsRed parasite, GFP-TSG101, Hoechst), reduced once to 128 px and read at
64 px by area averaging, the same pixels for every backbone.

* **Pretraining pool**: 4,000 cells per plate, spread evenly over all wells, **only from the three plates that are not held out**
  (12,000 crops, 36,000 one-stain images, no labels).
* **Evaluation**: 60 cells per well of columns 1, 2, 3, 23, 24; scores use only the held-out plate, so no scored cell was in
  the pool. 33,140 crops were read in all; 1,920 carry the genotype label on each held-out plate.
* Not PERISCOPE (CP257F/H/J/L/N untouched), not Funk. This screen does not crop uninfected cells, so infected against
  uninfected could not be a label.

## Runs

spaCR's own `_dino_pretrain` (frozen copy of worktree 1723-small at `1ec07f459f`, `PYTHONPATH` set, `spacr.__file__` printed
in every log). resnet18, 64 px, spaCR's defaults (batch 64, lr 5e-4, 2 global + 4 local views, one stain per image),
40 epochs, about 15 min per run on the RTX 3090 Ti, through `sched --prio P2` with 6 threads, 8 GB RAM, 6 GB VRAM declared
(0.6 GB used). Loss 6.81 to about 1.5. 12 runs: 3 seeds x 2 starts on the plate-4 split, plus plates 1, 2, 3 held out in turn
at seed 0. ViT-small/16 at 128 px: 4 runs on the plate-4 split (3 seeds from random weights, 1 from ImageNet), 40 epochs,
about 70 min each, 14 GB RAM and 10 GB VRAM declared, 4.0 GB used. Loss 6.9 to 1.85. 16 checkpoints in all, every one
resumable and hashed in the receipt. PERISCOPE production kept priority throughout: every job queued behind it, and the
first run waited 1.5 min for the P1 plate job to free memory.

## Results, held-out plate 4, genotype label

Balanced kNN accuracy (k = 10), cells of the query's own well never neighbours, 95% interval over query wells, three seeds
where the arm has three.

| features | kNN balanced | 95% interval | per seed | mAP | linear probe | probe trained on the other plates | plate kNN | well kNN |
|---|---|---|---|---|---|---|---|---|
| chance | 0.500 | | | 0.502 | 0.500 | 0.500 | 0.250 | 0.063 |
| random weights (control) | 0.527 | 0.510-0.546 | 0.532 / 0.529 / 0.521 | 0.491 | 0.528 | 0.567 | 0.254 | 0.067 |
| ImageNet, 64 px (equal size) | 0.636 | 0.614-0.658 | 0.637 | 0.510 | 0.684 | 0.693 | 0.276 | 0.060 |
| **DINO from random init** | **0.640** | 0.620-0.661 | 0.635 / 0.642 / 0.642 | 0.519 | 0.706 | 0.730 | 0.289 | 0.070 |
| **DINO from ImageNet init** | **0.636** | 0.618-0.655 | 0.643 / 0.626 / 0.639 | 0.514 | 0.713 | 0.742 | 0.276 | 0.064 |
| ImageNet at 224 px (not equal size, spaCR's default) | 0.669 | 0.645-0.693 | 0.669 | 0.523 | 0.769 | 0.755 | 0.285 | 0.055 |
| ImageNet read through the DINO route, untrained | 0.576 | 0.554-0.597 | 0.576 | 0.500 | 0.640 | 0.680 | 0.264 | 0.070 |

Paired differences on the same cells (balanced kNN, and mAP):

| comparison | plate 4 (3 seeds) | plate 1 | plate 2 | plate 3 |
|---|---|---|---|---|
| DINO (random init) - ImageNet 64 px | **+0.003 (-0.022 to +0.029)** | +0.031 (+0.011 to +0.050) | -0.004 (-0.034 to +0.023) | +0.027 (+0.004 to +0.049) |
| DINO (ImageNet init) - ImageNet 64 px | -0.000 (-0.027 to +0.025) | +0.028 (+0.004 to +0.052) | +0.017 (-0.013 to +0.045) | +0.045 (+0.018 to +0.071) |
| DINO (random init) - random weights | +0.113 (+0.088 to +0.138) | +0.124 | +0.093 | +0.139 |
| DINO (random init) - ImageNet, mAP | +0.009 (+0.007 to +0.011) | +0.012 | +0.014 | +0.013 |

Averaged over the four held-out plates: DINO from random init 0.652, DINO from ImageNet init 0.660, ImageNet at 64 px 0.638,
ImageNet at 224 px 0.685, random weights 0.534.

### Counts label and the position control, plate 4

| features | counts kNN (4 classes, chance 0.25) | counts mAP (chance 0.354) | counts probe | column 24 vs 23 kNN (chance 0.5) |
|---|---|---|---|---|
| random weights | 0.394 | 0.280 | 0.404 | 0.479 |
| ImageNet 64 px | 0.523 | 0.333 | 0.613 | 0.466 |
| DINO from random init | 0.688 | 0.441 | 0.708 | 0.470 |
| DINO from ImageNet init | 0.712 | 0.445 | 0.739 | 0.462 |
| ImageNet 224 px | 0.606 | 0.371 | 0.698 | 0.455 |

No feature set separates columns 23 and 24 (every value at or below chance), so the genotype numbers are not simply the
outer-column position. DINO's large counts gain comes with no gain there.

## Results, ViT-small/16 at 128 px, held-out plate 4, genotype label

Same crops, same splits, same pool (12,000 crops of plates 1-3), 40 epochs, about 70 min per run, 4 GB VRAM. spaCR's
ImageNet route always enlarges a ViT input to its own 224 px, so the equal-size arm uses a small encoder of ours with
timm's own mean and SD at 128 px; the 224 px row is spaCR's default route.

| features | kNN balanced | 95% interval | per seed | mAP | linear probe | probe trained on the other plates | plate kNN | column 24 vs 23 |
|---|---|---|---|---|---|---|---|---|
| random weights (control) | 0.560 | 0.541-0.577 | 0.555 / 0.557 / 0.568 | 0.499 | 0.674 | 0.687 | 0.266 | 0.472 |
| ImageNet, 128 px (equal size) | 0.683 | 0.665-0.701 | 0.683 | 0.528 | 0.788 | 0.824 | 0.293 | 0.474 |
| **DINO from random init** | **0.754** | 0.734-0.774 | 0.751 / 0.757 / 0.755 | 0.557 | 0.828 | 0.858 | 0.312 | 0.501 |
| DINO from ImageNet init (1 seed) | 0.684 | 0.661-0.707 | 0.684 | 0.537 | 0.879 | 0.896 | 0.291 | 0.481 |
| ImageNet at 224 px (spaCR's default) | 0.703 | 0.686-0.719 | 0.703 | 0.532 | 0.831 | 0.865 | 0.318 | 0.455 |
| ImageNet through the DINO route, untrained | 0.675 | 0.654-0.697 | 0.675 | 0.528 | 0.789 | 0.832 | 0.283 | 0.453 |

Paired differences, three seeds: DINO (random init) - ImageNet 128 px = **+0.072 (+0.047 to +0.094)** kNN and
+0.029 (+0.025 to +0.032) mAP; - random weights = +0.194 (+0.180 to +0.208). On the position control the same arm gains
+0.028 (+0.004 to +0.070), every seed positive, while on resnet18 it gained nothing there (+0.004, -0.021 to +0.041). So for the ViT the
genotype gain is real but not clean: roughly a third of its size shows up where no biological difference exists.
DINO from ImageNet init at ViT (one seed) gains nothing over ImageNet (+0.002) even though its linear probes are the best
of any arm (0.879 and 0.896), which says the two metrics disagree for that arm.

### Batch effect

Telling the four plates apart from the control cells, own well excluded (chance 0.250): random weights 0.254, ImageNet
0.276, DINO from random init 0.289 for resnet18; 0.266, 0.293 and 0.312 for the ViT. Telling the well apart inside one
genotype on the held-out plate: 0.055 to 0.080 against a chance of about 0.063, so no arm memorises wells. DINO features
therefore carry a little more plate identity than ImageNet features, and the ViT, which gains most on the genotype, also
gains most here. That is the direction the brief warns about, and together with the column 24 against 23 control it is
the main reason not to read the ViT gain as purely biological.

## Is the done-when met?

**No, not by the rule written before the scores.** The item says the self-supervised features must beat ImageNet features
for kNN classification of phenotypes. On resnet18 at 64 px, the architecture PLAN.md fixes as the main comparison, the
difference on the genotype label is +0.003 with an interval that includes 0 and one of four held-out plates negative, so
the rule (interval above 0 and every seed positive) fails, and the plan says a secondary architecture cannot overturn it.

Four things are nevertheless true and worth recording:

* DINO clearly learns the lab's own images: +0.113 (resnet18) and +0.194 (ViT) over the identical architecture with
  random weights, every seed.
* On ViT-small at 128 px, DINO from random weights beats ImageNet at equal size by +0.072 with every seed positive, and
  beats spaCR's default 224 px ImageNet arm as well. Whoever wants the item closed should repeat that configuration on
  more plates and more crops; on this evidence it is the promising one, with the position-control caveat above.
* For resnet18, mAP and both linear probes are consistently a little better than ImageNet at equal size (mAP +0.009,
  interval above 0; probe 0.706 against 0.684; probe trained on other plates 0.730 against 0.693). The kNN tie is not a
  complete wash.
* spaCR's own default route for ImageNet features (224 px) beats both resnet18 DINO arms (0.669 against 0.640). At 40
  epochs on 12,000 crops, DINO at 64 px does not make up for the smaller input; at 128 px with a ViT it does.

The 2026-09-30 note in the item file reported a much larger win (6-class kNN 0.687 against 0.573) on 307 crops of
`datasets_/plate1`, with the labelled crops inside the pretraining pool and labels derived from object counts. Those
original records were never recovered. This run reproduces that kind of gain only for the count-derived label
(+0.16 kNN), not for a label the images did not come from. That is the most likely explanation of the difference between
the two results, and it means the old number should not be read as evidence for phenotypes.

## What the numbers do not show

* No human phenotype annotation was used anywhere, because none exists for this screen. The genotype label is a
  well-level fact, so part of the gap to 1.0 is cells that genuinely do not show the phenotype, and no backbone can close it.
* One screen, one cell line, one microscope, one crop size per architecture. Nothing here says how DINO behaves on a
  different assay, on more crops, or after many more epochs. 40 epochs on 12,000 crops is small for DINO; a longer run
  on the whole plate was not tried.
* Architecture and input size are tied together here: resnet18 was run at 64 px and the ViT at 128 px, as the plan set
  out. So the difference between the two verdicts cannot be split into "transformer" and "larger input". A resnet18 at
  128 px and a ViT at 64 px would settle that and were not run.
* The ViT result rests on the plate-4 split only; the other three plates were held out for resnet18 alone. Between-plate
  spread was the largest source of movement for resnet18, so the ViT gain should be expected to move as well.
* DINO from ImageNet weights was run at one seed for the ViT, so its apparent failure there is a single draw.
* The pretraining pool is 12,000 of about 170,000 available cells per plate set. The result does not say what 10x more
  unlabelled data would do, which is the usual reason to pretrain at all.
* kNN, mAP and probe are retrieval and linear separability. They do not say whether a fine-tuned classifier from the DINO
  backbone (the item's third use) would do better; that was not run.
* Intervals are over query wells of one held-out plate. They do not cover plate-to-plate variation, which the four
  hold-out runs show is larger than the interval (+0.031 to -0.004 between plates).
* The ImageNet arm is one architecture's weights. A stronger ImageNet backbone, or one of item 560's foundation models,
  was not part of this comparison.

## Two repairs to my own code, after the plan and before the final table

1. `torch.argsort(x, 1, stable=True)` is rejected by torch 2.10; it is now `dim=1` as a keyword. No number was produced
   by the broken call.
2. The planned "shuffled label" chance mAP was wrong: it regrouped the same per-cell average precisions, so it returned
   the overall mean rather than a null. It is replaced by spaCR's own exact expected average precision of a random
   ranking (`chance_map` from `_retrieval_scorecard`), which the run already recorded. That value does not exclude the
   query's own well, about 3% of candidates, so it is a very slightly optimistic chance line.

Every scored arm also runs spaCR's own `_retrieval_scorecard` on the same features and labels, and the run stops unless
our own kNN accuracy and mAP match it to 2e-3 when the well exclusion is switched off. They matched for all 30 arms.

## No spaCR bug found

`_dino_pretrain`, `_dino_encoder` and `_retrieval_scorecard` behaved as documented: resuming returned at once from a
finished checkpoint, the per-channel policy was enforced on embedding, and the scorecard agreed with an independent
implementation. One thing worth a maintainer's eye, not a bug: `_dino_encoder` resizes crops to the training size, so a
checkpoint trained at 64 px cannot use a larger crop later, and spaCR's ImageNet route always enlarges to the backbone's
own 224 px. The honest equal-size comparison therefore needs `input_size` set by hand, as here; the program's defaults
compare 64 px DINO against 224 px ImageNet, which flatters ImageNet.

## Files

In `/media/carruthers/mnt3/claude/briefs/item561/` (7.2 GB, under the 10 GB allowance):

* `PLAN.md`, `PLAN.sha256` - the plan and when it was written.
* `prep.py` (read the crops), `train.py` (one DINO run), `evaluate.py` (one arm), `aggregate.py` (table and receipt),
  `common.py`, `gpu.sh`, `chain.sh`, `evalchain*.sh` - every step resumable and detached.
* `data/manifest.csv` (33,140 rows: source path, plate, well, field, role, sha256 of each source PNG), `data/crops128.npy`.
* `runs/dino_*.pt` + `.json` (16 checkpoints, loss per epoch), `runs/start_*.pt` (the exact random and ImageNet starting weights).
* `out/figure_561.png` + `.pdf` + `figure_561_legend.md`, drawn by `figure.py` in the maintainer's house style.
* `out/table.csv`, `out/differences.csv`, `out/<arm>.json` + `.parquet` (per-cell results), `out/receipt.json`.
* `logs/` - every training and scoring log, with the spaCR path and commit printed at the top.

`out/receipt.json` carries the spaCR commit, the plan's sha256, sha256 of the crop array, the manifest and every
checkpoint, sha256 of all four source databases, the sha256 of all 33,140 source PNG checksums, all 40 scored arms, the torch/timm/sklearn
versions and the GPU.
