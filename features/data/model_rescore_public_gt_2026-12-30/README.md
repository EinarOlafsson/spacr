# Item 370, WS step 1: five published segmenters against stock cpsam_v2 on unseen fields

2026-12-30. Results only: nothing uploaded, committed or changed in a model card.

## State before this work
The item file still lists all five models as open, but two were done on 2026-11-10 (commit 0a4e481a9d, receipt
`features/data/model_rescore_unseen_20261110/`). They were checked here, not run again. That receipt also says that
no curated nucleus or cell masks exist. That is right for the lab's own images, but not for public data on this disk.

## Results
Each cell: model / stock (difference). Pooled over fields. "default" is the protocol of 2026-10-11 and is the main result.
"scaled" is an extra run with one diameter per dataset, for model and stock alike (see Protocol).

| Model | Fields from | Run | Fields | Objects | Object F1 | Boundary F1 (2 px) | Precision | Recall | AJI | Dice |
|---|---|---|---|---|---|---|---|---|---|---|
| toxoplasma_from_cellmask_v1 | lab plates, other experiments | default | 80 | 1,332 | 0.355 / 0.012 (+0.342) | 0.298 / 0.023 (+0.275) | 0.683 / 0.007 (+0.676) | 0.239 / 0.042 (+0.197) | 0.220 / 0.008 (+0.212) | 0.387 / 0.027 (+0.360) |
| toxoplasma_from_hoechst_v1 | lab plates, other experiments | default | 224 | 13,474 | 0.446 / 0.001 (+0.445) | 0.428 / 0.037 (+0.391) | 0.441 / 0.001 (+0.440) | 0.452 / 0.003 (+0.449) | 0.384 / 0.011 (+0.373) | 0.606 / 0.029 (+0.577) |
| nuclei_from_cellmask_v1 | HeLaCytoNuc test | default | 265 | 17,823 | 0.051 / 0.002 (+0.049) | 0.106 / 0.060 (+0.046) | 0.305 / 0.002 (+0.303) | 0.028 / 0.002 (+0.026) | 0.068 / 0.094 (-0.026) | 0.131 / 0.207 (-0.076) |
| nuclei_from_cellmask_v1 | HeLaCytoNuc test | scaled | 265 | 17,823 | 0.122 / 0.007 (+0.114) | 0.209 / 0.075 (+0.134) | 0.412 / 0.008 (+0.404) | 0.071 / 0.007 (+0.064) | 0.117 / 0.112 (+0.005) | 0.213 / 0.216 (-0.003) |
| cell_from_hoechst_v1 | HeLaCytoNuc test | default | 265 | 19,425 | 0.577 / 0.020 (+0.557) | 0.644 / 0.156 (+0.488) | 0.607 / 0.020 (+0.587) | 0.549 / 0.020 (+0.530) | 0.487 / 0.138 (+0.349) | 0.747 / 0.261 (+0.486) |
| cell_from_hoechst_v1 | HeLaCytoNuc test | scaled | 265 | 19,425 | 0.282 / 0.017 (+0.264) | 0.299 / 0.151 (+0.149) | 0.648 / 0.018 (+0.631) | 0.180 / 0.017 (+0.163) | 0.190 / 0.134 (+0.056) | 0.359 / 0.255 (+0.104) |
| cell_from_hoechst_v1 | HPA cell segmentation v2 | default | 266 | 6,442 | 0.152 / 0.089 (+0.063) | 0.030 / 0.024 (+0.006) | 0.189 / 0.079 (+0.111) | 0.127 / 0.103 (+0.025) | 0.146 / 0.162 (-0.016) | 0.259 / 0.291 (-0.032) |
| cell_from_hoechst_v1 | HPA cell segmentation v2 | scaled | 266 | 6,442 | 0.292 / 0.137 (+0.155) | 0.055 / 0.029 (+0.025) | 0.321 / 0.147 (+0.174) | 0.267 / 0.128 (+0.140) | 0.303 / 0.231 (+0.072) | 0.477 / 0.382 (+0.095) |
| live_cell_v1 | own test split, all | recorded, not re-run | 2,199 | 362,707 | 0.694 / 0.738 (-0.044) | not recorded | 0.849 / 0.839 (+0.010) | 0.586 / 0.658 (-0.071) | not recorded | not recorded |
| live_cell_v1 | own test split, sources not known to be in stock training | recorded, not re-run | 1,039 | 18,088 | 0.960 / 0.885 (+0.075) | not recorded | 0.971 / 0.924 (+0.047) | 0.949 / 0.850 (+0.100) | not recorded | not recorded |
| live_cell_v1 | own test split, sources stock trained on | recorded, not re-run | 1,160 | 344,619 | 0.677 / 0.729 (-0.052) | not recorded | 0.840 / 0.834 (+0.006) | 0.567 / 0.648 (-0.080) | not recorded | not recorded |

95% intervals of the differences are in `table.csv`.

## Where the images came from, and how independent they are

| Model | Trained on, and checkpoint chosen on | Unseen fields used | How we know they are unseen | Independence |
|---|---|---|---|---|
| toxoplasma_from_cellmask_v1 | 12 plates of the CSA, MTOC and THP1 screens: 2,567 training fields, 463 fields that chose the checkpoint; masks drawn by the PV model | 80 fields with curated vacuoles, one plate (anuRep Replication09182026 plate 1) | none of the 12 experiments in `split_by_well.csv` | other experiment, same lab. 60 fields have a "done" curation record, 20 are frozen copies |
| toxoplasma_from_hoechst_v1 | same | 224 fields with curated vacuoles, five plates | same | other experiments, same lab |
| nuclei_from_cellmask_v1 | same 12 plates (453 fields chose the checkpoint); automatic spaCR masks, never curated | HeLaCytoNuc test split, 265 fields | public images of another lab | other lab, microscope, scale and cell stain (phalloidin, not CellMask). HeLa is also a training host |
| cell_from_hoechst_v1 | same 12 plates (451 fields chose the checkpoint); automatic spaCR masks, never curated | HeLaCytoNuc test split, 265 fields; HPA v2, 266 fields | public images of other labs | other lab, microscope and scale (DAPI in HeLaCytoNuc). HPA is confocal, many cell lines |
| live_cell_v1 | 14 public sets: 6,778 training, 2,030 validation fields | its own test split, 2,199 fields (recorded, not run again) | split by acquisition; checkpoint (epoch 37) fixed 13:04, first test score 13:30 on 2026-09-21 | same public sets, other acquisitions |

Sources: HeLaCytoNuc, doi 10.14278/rodare.3001 ("the test subset was annotated manually by a specialist").
HPA cell segmentation v2, zenodo 4665863 ("annotated with polygons"; the page does not say if by hand).

## live_cell_v1: not run, for a decision
* The maintainer took it out of this re-score on 2026-11-10. No later note names it, so it was not run.
* The premise in the item file does not hold for it: its recorded numbers already come from a test split that did not
  choose the checkpoint. Boundary F1, AJI and Dice were never recorded.
* To add them: `run_370.py` of 2026-11-10 has a ready manifest of 6,904 fields (2,199 test fields and 4,705 fields from
  sources the model never saw; the masks of the 4,705 were not checked here). `--models live_cell_v1` runs it, after its
  entry in `REMOVED` is taken out.

## Not used
* The recorded test fields of the four cross-channel models: they chose the checkpoint.
* `ground_truth_crops/` (item 470): crops of the training and test fields with automatic masks, no nucleus or cell calls yet.
* HeLaCytoNuc training and validation splits: CellProfiler masks, not hand annotation.
* HeLaCytoNuc test fields 2495, 2497, 2608: the 8-bit masks ran out of labels at 255. Left out for every model.
* Cellpose cyto test images (16 with a second channel): few, and the content of that channel is not documented here.
* Curated vacuole fields of the 4hMEF, cellmaskESCRT and mospd2 experiments (200 fields): their other channels were not
  found on this machine. If `cellmaskESCRT` holds a CellMask channel (only its name suggests it), its 50 fields would give
  toxoplasma_from_cellmask_v1 a second plate.

## Protocol
* `spacr.model_zoo.benchmark` with defaults, frozen spaCR b0baf8b0e7, cellpose 4.2.1.1 (env spacr-cp421), as on 2026-11-10.
* Metric code and checkpoint check imported from the 2026-11-10 script. Objects match at IoU 0.5.
* Stock is loaded from the full path `~/.cellpose/models/cpsam_v2`. All sha256 were checked and are in `table.csv`.
* Scaled run: diameter 7.5 for HeLaCytoNuc (4 times larger), 120 for HPA (4 times smaller). Set from object sizes before any
  score was seen. Nuclei are 14 px wide in HeLaCytoNuc and 49 to 103 px in training; cells are 33 px and 392 px in
  the two public sets and 83 to 195 px in training.
* Intervals: 2,000 bootstrap resamples, by field for HeLaCytoNuc (its wells are not published, so these are too narrow),
  by plate number for HPA, by well for the vacuole models.
* GPU through sched (label 370:public-gt).

## What the numbers do not show
* The public scores mix several changes at once: lab, microscope, object size and, for nuclei_from_cellmask_v1, the stain.
  They do not say how these models do on new CellMask or Hoechst plates of this lab. For that, curated nucleus and
  cell masks are needed on fields of an experiment outside the 12 training plates; anuRep plate 1 has both stains.
* HeLaCytoNuc hand masks look like corrected CellProfiler masks, and parts of crowded fields are not annotated, so
  precision may be somewhat too low there. Both models and stock are affected alike.
* Beating stock is a low bar: stock outlines the stain it is shown, which is not the target. No comparison was made with a
  simple rule such as growing each nucleus by a fixed distance.
* We found no sign that stock was trained on HeLaCytoNuc or HPA, but could not read its full list of training sets.
* toxoplasma_from_cellmask_v1 is measured on one plate only.

## Files
`table.csv`, `table.md`, `make_table.py`; `run_370_public.py`, `run_gpu.sh`, `chain.sh`;
`model_rescore_public_gt_2026-12-30/` (receipt.json, scores_long.csv, per_field.csv, manifest.json with pixel hashes,
weights.json, preds/). To file it beside the 2026-10-11 receipt, copy that folder without `preds/` to `features/data/`.
