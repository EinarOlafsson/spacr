# Item 561: plan, written before any score was computed (2026-12-30)

Question: do features from spaCR's DINO pretraining on a screen's own unlabelled single-cell crops classify phenotypes
better than ImageNet features at the same input size?

## Data
* TSG101 recruitment screen of this lab, four 384-well plates: HeLa GFP-TSG101 cells infected with pooled Toxoplasma mutants.
  Crops: `png_path` in each plate's `measurements.db` (224 px, 16 bit, background masked; planes DsRed, GFP-TSG101, Hoechst).
  Read-only. Reduced once to 128 px by area averaging; 64 px is the 2 x 2 mean of that. Every backbone reads the same pixels.
* Not PERISCOPE, not Funk. Uninfected cells were not cropped in this screen, so infected/uninfected cannot be a label.
* Main label, "genotype": parasite strain put into the well. Column 1 = RH Cas9 DsRed delta-sag1 (negative control), column 2 =
  delta-gra14 (positive control, less TSG101 at the vacuole); 16 wells each per plate. It comes from the plate layout and agrees
  with the guide reads of these wells; no person or program looked at the images to assign it. It is not a human annotation of
  single cells: a cell without the typical phenotype still carries the label of its well.
* Second label, "counts": 4 classes, one or several nuclei x one or several parasites. From spaCR's own object counts (crop folder).
* Known weakness: genotype and plate column are the same thing on every plate, and column 1 is the outer column.
  Negative control for this: column 24 (outer) against column 23, both filled with library mutants. A backbone that separates
  these reads position, not genotype.
* Sample (fixed seed, `prep.py`): evaluation 60 random cells per well (fewer if the well has fewer) of columns 1, 2, 3, 23, 24;
  pretraining pool 4,000 cells per plate, spread evenly over all wells.

## Split
* Main: plate 4 is held out. Pretraining sees only plates 1-3; every score is on plate 4.
* Repeat for generality: plates 1, 2 and 3 held out in turn, seed 0 only.

## Runs
* resnet18, 64 px, spaCR `_dino_pretrain` defaults (batch 64, lr 5e-4, 4 local views, one stain per image), 12,000 crops x 3 stains,
  40 epochs (about 22,500 steps; the lost run had about 10,300). Seeds 0, 1, 2. Last epoch is used; no checkpoint is chosen by score.
* Arms: ImageNet weights (spaCR's normal route, input size 64), random weights (the exact start of the scratch run of that seed),
  DINO from random weights, DINO from ImageNet weights.
* Then, if time allows, ViT-small/16 at 128 px (64 px gives only 16 patches), same arms and seeds, plate 4 only. spaCR's ImageNet
  route always enlarges a ViT input to 224 px, so the equal-size arm is a small encoder of ours with timm's own mean and SD.
* For reference only, not equal size: ImageNet weights with the crops enlarged to 224 px (the program's default); and
  ImageNet weights read through the DINO route without training (shows the effect of the input scaling).

## Metrics
* spaCR's similarity (median-centred, SD-scaled, row-normalised, cosine), statistics from all scored cells of the plate, no labels.
* Cells of the query's own well are never neighbours or ranked. kNN with k = 10: accuracy and balanced accuracy; mAP over all other wells;
  balanced chance 0.5 (genotype) and 0.25 (counts); chance mAP by shuffling labels between wells.
* Linear probe: logistic regression (C = 1, standardised on training folds), 8 folds of whole wells, balanced accuracy.
  Second probe: trained on columns 1 and 2 of the three other plates, tested on the held-out plate.
* Batch: kNN accuracy for telling the plate (columns 1 and 2, all plates, own well excluded, chance 0.25), and for telling the well inside
  one genotype on the held-out plate (own cell excluded, chance about 1/16). Lower is better.
* Intervals: 95%, 2,000 bootstrap resamples of query wells within class, on per-cell results averaged over seeds, paired between arms.
* spaCR's own `_retrieval_scorecard` (own well not excluded) is reported beside these and used to check our code.

## Success rule
Main comparison: resnet18, 64 px, plate 4, genotype label, balanced kNN accuracy, DINO from random weights (the program's default) minus
ImageNet. Done-when is met if the lower end of the 95% interval is above 0 AND the difference is above 0 for each of the 3 seeds AND the
same DINO features also beat random weights. DINO from ImageNet weights is judged by the same rule and reported separately.
Everything else is secondary and cannot turn a failed main comparison into a success.
The gain is called specific only if the column 24 against 23 control does not rise by a similar amount.
