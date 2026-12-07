# Item 1193: a residual encoder that learns only what the engineered features miss

Design card, SIGNED by the maintainer on 2026-12-07 with one change: plate
B (LaC024B) is the training plate, one well of it (decision 7 replaced, see
section 9). No GPU (graphics processing unit) training until the plate B
well arrives on the WS (data spec: `proposals/1193_data_spec.md`).

Requested by the maintainer on 2026-12-07: build a spaCR image model that
captures ONLY the image variance the engineered (CellProfiler-style) features
miss. It replaces retraining the earlier "V1" model, which (1) used gene labels
in training, so gene identity leaked into the gene-level evaluation, and (2)
largely repeated what the engineered features already measure.

Status: signed 2026-12-07; code and CPU tests on synthetic data in progress
(branch ws-1193b); GPU pilot waits for the data. Checked against nightly
0cefea9073.

Terms used throughout:

| Term | What it does here |
|---|---|
| OPS | optical pooled screen: one guide RNA per cell, read out by in-situ sequencing |
| engineered features | the 2,701 per-cell measurements of the spaCR OPS profile (intensity, texture, shape, neighbours) |
| embedding | the vector the image model gives each cell |
| residual | the part of the embedding that cannot be predicted from the engineered features |
| ViT | vision transformer: cuts a crop into square patches ("tokens") and lets every patch attend to every other |
| MAE | masked autoencoder: hides most patches and trains the model to paint them back |
| DINO | self-distillation with no labels: a student network learns to match a slowly averaged copy of itself on two views of the same cell |
| CORUM / STRING | the protein-complex reference / the protein-interaction reference the gene profiles are scored against |
| mAP | mean average precision: how high the known partners of a gene rank among its nearest neighbours |
| CI | confidence interval (95 % percentile bootstrap unless stated) |
| SELECT / REPORT half | the two halves of every reference that spaCR splits by md5 hash (`spacr.ops_reference.pair_half`, `group_halves`); choices are made on SELECT, claims on REPORT |
| WS | the work station (this machine; RTX 3090 Ti, 24 GB) |

## 1. Goal and success metric

**Goal.** On genes the model never saw (it sees no gene at all, see the leak
rule) the gene profile built from **engineered features + embedding** beats
**features alone** on BOTH CORUM and STRING, for BOTH retrieval and
co-clustering, with CIs and permutation controls, on the held-out plate A.

**Primary estimand.** The paired difference D = score(features + embedding) -
score(features), per reference and per metric, on the REPORT half:

| Metric | spaCR function (confirmed in nightly) | Resampling unit for the CI | Built-in permutation controls |
|---|---|---|---|
| Retrieval mAP, CORUM and STRING >= 0.7 | `spacr.ops_reference.evaluate_gene_profiles(names, pcs, cells_per_guide, reference_dir, settings, arm=...)`, which calls `spacr.sp_stats.pair_map`, `summarize_pair_map`, `degree_matched_pair_test` | genes (paired bootstrap, 2,000 resamples, `spacr.sp_stats.bootstrap_ci`) | gene labels shuffled among targeting rows (seed 7); fitness-matched decoy partners (seed 3); degree-matched decoy pairs; pairs held out by gene |
| Pair AUPRC (area under the precision-recall curve), STRING | same call; also `spacr.ops_scoring.string_auprc` | genes | shuffled labels (seed 8) |
| Co-clustering of complexes | `spacr.ops_clusters.evaluate_consensus_defaults` (tool `tools/evaluate_consensus_defaults.py`, item 1178), scoring with `complex_coclustering_units` on the held-out half from `split_reference_complexes` | complexes (paired, 2,000 resamples, as 1178) | size-matched chance built into the units |
| Within-complex correlation (secondary) | `spacr.ops_scoring.corum_within_r` | complexes | random pairs; shuffled labels |

Settings: `ops_eval_split = 'report'` for the claim, `'select'` for every choice
made in the pilot (`spacr.ops_reference.evaluation_options`). The profile goes
through the same embedding as the paper comparison 1167f
(`spacr.ops_reference.embed_gene_profiles`, PCA (principal component analysis)
keeping 99 % of the variance), so 1193 is one more arm in that table, scored
by the same calls.

**Added-dimension null (new, cheap).** Adding any columns can move mAP. The
null arm is features + the SAME embedding with its gene rows permuted among the
targeting genes (1,000 permutations, `spacr.sp_stats.stratified_permutation`
within fitness bins from `fitness_bins`). The observed D must lie outside that
null distribution.

**How much of the embedding is new (conditional information).** Reported for
every arm, at the cell level (plate A, cross-fitted by well: fit on five wells,
predict the sixth) and at the gene level (fit on SELECT genes, predict REPORT
genes):

| Quantity | What it says | How |
|---|---|---|
| Residual share, linear | share of embedding variance NOT predictable from the features | 1 - R² (coefficient of determination) of a ridge regression features -> whitened embedding |
| Residual share, nonlinear | same, allowing curved relations | 1 - R² of a two-layer MLP (multilayer perceptron) or gradient boosting |
| Canonical correlations | how many embedding directions are near-copies of feature directions | CCA (canonical correlation analysis) of embedding PCA 64 vs feature PCA 256, cross-fitted; report all 64 correlations and how many exceed 0.9 |
| Reverse R² | how much of the features the embedding reproduces (V1 problem) | ridge embedding -> features |
| Conditional mutual information (secondary) | gene information in the embedding given the features | k-nearest-neighbour estimator on 16-dimensional projections; unstable in high dimension, so secondary only |

None of these exist in spaCR yet (no CCA, HSIC or mutual-information helper was
found in `spacr/`); they are written once, in the 1193 evaluation module, and
are evaluation code only. A high residual share alone proves nothing (random
weights give one): it is read together with D.

## 2. Architecture

**What exists** (`spacr/channel_models.py`):

- `SpacrChannelViT`: one shared one-channel patch embedding (a convolution
  with kernel = stride = patch) applied to every channel, plus a learned
  stain embedding looked up by stain name (`STAIN_VOCAB`; OPS order
  `DATASET_STAINS["ops"] = dna, tubulin, gh2ax, actin`), plus a fixed 2-D
  sine-cosine position. Tokens of all channels go into one sequence with a CLS
  token (a summary token in front). Output: CLS plus a gated attention pool
  over per-channel means, so the embedding is 2 x dim wide. Optional
  channel-availability mask and channel dropout (Hierarchical Channel
  Sampling). Sizes in `VIT_SIZES`: mini (96, 4 blocks, 3 heads), tiny (192,
  12, 3), small (384, 12, 6). The OPS native-resolution setting is img 96,
  patch 12.
- `ChannelMAE`: masks 75 % of all channel-patch tokens, and with probability
  0.5 one whole channel; shared decoder (dim 192, 4 blocks); loss = squared
  error on masked patches, each target patch normalised to zero mean and unit
  variance.
- `ChannelDINO` with `DINOHead`: student and EMA (exponential moving average)
  teacher, centred and sharpened teacher outputs.
- `spacr.architecture_training.pretrain_encoder(enc, crops, rows, scale, method='mae'|'dino', ...)`
  is the existing label-free training loop (AdamW, cosine schedule,
  gradient clipping at 3). `prepare_batch` augments by flips, 90-degree
  rotations and a per-channel gain within 10 %, and maps intensities by
  `((x / scale).clip(0, 1.5) - 0.5) / 0.25`.
- A separate own-DINO path in `spacr/embeddings.py` (`_dino_pretrain`,
  `_dino_encoder`, prefix `dino:`) trains timm backbones, not the channel ViT.

**Proposed model:** `SpacrChannelViT`, img 96, patch 12, 4 channels, all
channels in one sequence (the channel-adaptive "project" setting,
`CHANNEL_PROJECT`).

| | per channel | per crop |
|---|---|---|
| patches (tokens) | (96 / 12)² = 64 | 4 x 64 + 1 CLS = 257 |
| visible to the encoder at 75 % masking | | 65 |

Parameter counts (measured by building the modules on the CPU, nightly
0cefea9073):

| Size | Encoder | MAE decoder | DINO head | Embedding width |
|---|---|---|---|---|
| mini | 0.48 M | 1.83 M | 2.56 M | 192 |
| tiny | 5.40 M | 1.85 M | 2.76 M | 384 |
| small | 21.42 M | 1.89 M | 3.15 M | 768 |

**Size against data.** (Written before the signature; round 1 now trains on
one plate B well, about 1.3 M cells, which is the pilot size below.) Training plates would hold an estimated 50-60 M segmented
cells (section 5). At 96 x 96 x 4 that is 50 M x 36,864 = 1.8 x 10^12 pixels and
50 M x 256 = 1.3 x 10^10 patch tokens: about ten times the pixels of ImageNet
(1.28 M images x 224 x 224 x 3 = 1.9 x 10^11), on which MAE trains models of 86 M
parameters and more. Data will not limit a 21 M model; compute will. The pilot
uses one well (about 1.3 M cells, 3.3 x 10^8 tokens), which suits **tiny**
(5.4 M). The round-1 production run uses **small** (21.4 M) only if tiny wins
the pilot and a short tiny-versus-small check on the SELECT half favours
small.

## 3. Candidate objectives

All three arms share one design so they differ in one thing only: a
**global-bottleneck autoencoder**. The encoder sees 25 % of the patches; its
CLS and channel pool are projected to a bottleneck z of k numbers (k = 64 by
default). The decoder sees ONLY z, the mask tokens with their positions and
stains, and (arm a) the features; it does NOT receive the visible patch
tokens. In a standard MAE the decoder copies local detail from the visible
tokens and the summary vector need not carry anything; with a global
bottleneck everything the decoder paints must pass through z (or the
features). The embedding read out for profiles is z.

| | (a) feature-conditioned | (b) decorrelated | (c) plain (reference) |
|---|---|---|---|
| Decoder input | z + feature tokens (the per-cell feature vector through a small MLP into 4 decoder tokens) | z | z |
| Loss | masked-patch squared error | masked-patch squared error + lambda x HSIC(z, f) | masked-patch squared error |
| Why it should isolate the residual | the decoder already knows what the features say, so z is only rewarded for what they do not explain | z is penalised for statistical dependence on the features | none: the control for (a) and (b) |
| Failure modes | decoder ignores the features (check: shuffled-feature twin, section 8); z still repeats features when it is wide (bottleneck too large); a conditioning MLP that is too weak | penalty fights reconstruction, z collapses towards noise; HSIC on batches of 512 is noisy; lambda needs tuning | repeats the features (V1 problem) |
| Extra cost over (c) | +2 % (4 more decoder tokens) | negligible (a 512 x 512 kernel per batch) | - |

HSIC (Hilbert-Schmidt independence criterion) measures any dependence, linear
or curved, between two sets of variables in a batch, using Gaussian kernels
with the median distance as bandwidth. Alternatives for (b), chosen in the
pilot only if HSIC is unstable: a linear cross-covariance penalty
(off-diagonal block of the joint covariance of whitened z and features, cheaper,
linear only) or an adversary MLP that predicts the features from z and whose
success is penalised (stronger, but adds a second optimiser and is known to
oscillate).

DINO instead of the autoencoder: about six times the GPU time per sample
(section 6) and no natural place for conditioning. It stays a round-2 option
for (b) if the autoencoder arms fail.

**Leak rule (binding for every arm, every control, every pilot setting).** No
gene, guide, barcode or perturbation identity, and no control status
(nontargeting or not), enters any loss, batch sampling, normalisation
statistic, early stopping, checkpoint choice or hyperparameter choice.
Concretely: cells are drawn without reading their genotype, unassigned cells
included; feature normalisation uses all cells of a plate, never the
nontargeting cells; training stops on a fixed sample budget, and checkpoints
are compared on the reconstruction loss of held-out wells of the training
plates. The references are read only when the pilot picks an arm (SELECT
half, once) and for the final claim (REPORT half, once), never inside
training (lesson of item 1173). Plate A pixels and features never enter
training or any training statistic.

## 4. Training choices and how the pilot decides each

Knobs are settled by label-free criteria on the (c) arm first; the references
are only used to choose between arms. Label-free criteria: reconstruction loss
on held-out fields of the training well (section 6), residual share, and plate
prediction from z (lower is better).

| Choice | Default | Alternatives | Why it matters for the residual | Pilot decides by |
|---|---|---|---|---|
| Intensity gain jitter (`prepare_batch`, +/- 10 % per channel) | OFF | on | jitter makes absolute intensity useless to the model; in (a) it also contradicts the features, which were measured on unjittered pixels | (c) on vs off: residual share and plate prediction |
| Flips and 90-degree rotations | ON | - | cells have no preferred orientation; removes orientation-linked illumination shading | not varied |
| Random resized crop (scale 0.6-1) | OFF | - | changes apparent cell size, which the features hold and the decoder of (a) is told | not varied |
| Blur, noise, contrast change | OFF | - | destroys texture, the most likely residual | not varied |
| Translation | +/- 4 px | 0 | centring jitter; small | not varied |
| Intensity transform | clip at 1.5 x the 99th percentile, as now | asinh without clip | bright foci (gamma-H2AX) saturate at the clip and their structure is lost | (c) both: reconstruction loss of the brightest 1 % of patches |
| Target normalisation | per-patch (current `ChannelMAE`) | raw | per-patch normalisation removes patch brightness and contrast and leaves texture and shape, which suits a residual model | (c) both: residual share |
| Mask ratio | 0.75 (+ whole channel p 0.5) | 0.9 | higher is cheaper and forces more global content into z | (c) both: held-out loss and residual share |
| Bottleneck k | 64 | 32, 128 | a narrow z cannot hold copies of 2,701 features plus the residual | (a) at 32 / 64 / 128: residual share vs reconstruction gain over shuffled-(a) |
| Feature conditioning input | ALL cleaned features (2,701 on plate A; signed 2026-12-07), robust z per plate (median and MAD, the median absolute deviation, over all cells), clipped at +/- 10, missing = 0 plus a missing flag | the same through the per-block PCA keeping 99 % of the variance, fitted once on the training well (a linear map over all columns, never a subset) | raw features carry noise the decoder can overfit to | (a) both: loss gap between (a) and shuffled-(a) |
| Nuisance conditioning (plate, well, field position, distance to field edge) | ON in (a) | off | if the decoder is told where a cell sat, z need not encode illumination or position | (a) on vs off: plate prediction from z |
| Crop size | 96 px (`ops_crop_size` default) | 128 px (`crop_window` default of embedding profiles) | too small cuts off cytoplasm; too large adds neighbours | label-free: share of cells whose mask touches the crop edge (mask flag) on a 10,000-cell sample |
| Neighbours | masked crops (own cell only, `embedding_masked`) | unmasked | unmasked lets z learn local density, which is both biology and a plate artefact | (c) both: plate prediction and residual share |
| Channels | all four (DNA, tubulin, gamma-H2AX, actin) | - | | not varied |
| Precision | bfloat16 autocast | float32 | half the time (item 1186) | not varied |

## 5. Data

Round 1 is Funk et al. 2022 screen A only. Plate A (`20200202_6W-LaC024A`) is
held out entirely, for evaluation. **Signed 2026-12-07: training uses ONE
well of plate B (LaC024B, well A2), already processed on Home.** Home cuts its
crops with the public crop cutter (`spacr.crops.cut_project_crops`, item
1187c) and exports the per-cell feature rows (ALL cleaned features) and a
separate evaluation key file; they come to the WS by SSD (about 110-125 GB).
The exact files are in `proposals/1193_data_spec.md`. The other Funk plates
are not used in round 1. ParaScape data is round 2, after the objective is
chosen.

**Features: ALL of them (signed 2026-12-07).** Everywhere the engineered
features enter (decoder conditioning of arm (a), the HSIC penalty of arm (b),
the CCA and HSIC evaluation and the features-alone baseline), they are the
full per-cell set after spaCR's standard clean
(`spacr.ops_tvn.clean_cell_features`, rule `s13c`, missing share below 0.05,
median fill, constant columns dropped; 2,701 columns on plate A in the s48
parity check). No hand-picked or pre-reduced subset. Where (a) or (b) need a
compact input for compute, it is a fitted linear map over ALL columns: the
per-block PCA keeping 99 % of the variance
(`spacr.architecture_training.FeaturePreprocessor`), whose kept variance is
reported with every run.

The table below is the state before the signature (no Funk training data on
the WS); it is kept for the record.

**Where the pixels are (checked 2026-12-07).**

| Location | Funk holdings | Measured / estimated |
|---|---|---|
| Home NAS `/nas_mnt/data/ops/OpticalPooledScreens_data/screenA/` | all eight screen A plates: LaC024A-F, LaC025A-B | measured on the WS side: verified copies, per-file size fingerprints identical (`/media/carruthers/mnt2/spacr/FREED_1202.md`) |
| WS NAS `/nas_mnt/carruthers/public_datasets/OpticalPooledScreens_data/screenA/` | only a plate A well A1 subset: 54 phenotype tiles (about 13 fields) + sequencing, 6.2 GB. Plate A is held out, so this is evaluation material only | measured |
| WS NAS, former full plates | LaC024E, LaC024F and LaC025B deleted on 2026-12-02 after the verified copy to Home; LaC025A went to Home by SSD (solid-state drive) on 2026-11-21 | measured (deletion log) |
| WS mnt1 `ops_funk_well_raw/20200202_6W-LaC024F` | sequencing images only, 62 GB | measured |
| WS NAS `spacr_ws_results/20200202_6W-LaC024E`, `sync/handoffs/funk_ws/LaC024E`, `LaC024F` | WS run summaries labelled NOT_PAPER_DATA; no per-cell engineered features (measurements.db is 0.86 GB for 6.7 M objects) | measured |
| mnt3 `/media/carruthers/mnt3/claude` | no Funk images | measured |

So the WS holds **no training pixels and no per-cell engineered features**
for Funk today. Both must come from Home (crops and feature rows cut there and
carried by SSD; plate data never goes through sync) or be re-downloaded from
the BioImage Archive (S-BIAD394, about 450 GB of phenotype tiles per well,
about 7.5 h per well at the measured 17 MB/s Globus rate) and processed again
on the WS. See decision 2.

**Counts.**

| Quantity | Value | Source |
|---|---|---|
| Fields per well | 1,281 | measured: EBI file listings of LaC024F and LaC025A (5,124 phenotype tiles per well = 1,281 fields x 4 channels) |
| Wells per plate | 6 | measured: same listings |
| Phenotype tiles per plate | 30,744 (LaC024F, LaC025A), 30,743 (LaC025B) | measured |
| Segmented nuclei, LaC024E (5 wells processed on the WS) | 6,732,551 (1.26-1.47 M per well) | measured, WS run summary, NOT_PAPER_DATA |
| Segmented nuclei, LaC024F (6 wells) | 7,831,705 (1.24-1.46 M per well; 289 fields outside the sequencing footprint) | measured, WS run summary, NOT_PAPER_DATA |
| Cells with an exact barcode, LaC024E / LaC024F | 1,094,791 / 2,054,282 | measured, same |
| Plate A, all-genes profile | 2,211,265 cells x 2,701 features, 1,213 PCs | ledger, Home run |
| Plate A well A1 (Home) | 981,160 barcode calls | Home A1 reference, as recorded on the WS |
| Training pool, seven plates | about 50-60 M segmented cells (7 plates x 6 wells x 1.2-1.45 M) | estimate |
| Pilot (training) well, LaC024B A2 | 864,236 genotyped cells, 0 missing tiles (Home); about 1.3 M owned cells expected, all used (training is label-free) | Home record; estimate |
| Crop store size | 96 x 96 x 4 x 2 bytes = 73.7 KB per cell; 1.3 M cells = 96 GB; plate A 2.2 M cells = 163 GB, before compression | arithmetic |
| Feature rows | 2,701 x 4 bytes = 10.8 KB per cell; 1.3 M cells = 14 GB | arithmetic |

Training reads about 1,700 crops/s (section 6) x 73.7 KB = 125 MB/s, so the
crops sit on the WS scratch disk mnt2 (2.7 TB free), not on the NAS.

## 6. Pilot

**Subset (signed 2026-12-07).** One whole well of plate B, LaC024B A2 (every
owned cell, genotype not read). The LaC025A A2 control well of the unsigned
draft is dropped and no second plate B well is cut (recommendation below).
Evaluation: plate A, the profile 1167f scores.

**Controls without a second well.** The label-free checkpoint and knob
comparisons ("held-out wells of the training plates", sections 3 and 4) use
held-out FIELDS of A2: 5 % of the fields, chosen by a hash of (plate, well,
site), never read in training. The held-out-plate check is plate A (training
on B, embedding A is out-of-plate by design). Plate prediction from z is
plate A versus plate B cells, beside the same prediction from the features.
With one training well, plate and well are constant in training, so the
nuisance conditioning of arm (a) carries field position, distance to the
field edge and focus. A second plate B well would add a well-to-well
transfer check, but plate A already tests the stronger plate-to-plate
transfer, and it would cost another 110 GB cut on Home; it is added only if
the plate prediction or nuisance controls (section 8) show well-level
signal in z.

**Arms and runs.** (a), (b), (c) at two seeds each; one shuffled-feature (a);
the random-weights twin (no training); the knob screen of section 4 as short
runs on (c).

**Decision rule (effect size and CI, no pass marks).** For each arm, D (section
1) on the SELECT half with its paired CI, on CORUM and STRING, retrieval and
co-clustering, beside the random-weights twin, the added-dimension null and
the seed-to-seed spread. Each D is shown in two scales: mAP points, and as a
share of the signal the features already carry (features-alone mAP minus the
shuffled-label mAP), so a gain of 0.004 on a signal of 0.04 reads as 10 %. An
arm goes forward when its D is above zero on both references with the CI
clear of zero, and clear of the random twin; among those, the largest lower CI
bound wins; when the CIs overlap, the simpler arm wins in the order (c), (b),
(a). If (c) ties (a), conditioning is not needed. The REPORT half is opened
once, for the arm chosen.

**GPU-hour estimate per arm** (WS RTX 3090 Ti). Measured basis (item 1186):
OpenPhenom, a ViT-S/16 (dim 384, 12 blocks) at 256 x 256, runs 1,087 planes/s in
float32 and 2,045 planes/s in bfloat16, forward only; one plane is 256 tokens,
so a ViT-S block stack does 2,045 x 256 = 524,000 tokens/s in bfloat16. Call
that one "token unit".

Assumptions (stated, to be replaced by a timed first 1,000 steps): backward =
2 x forward, so training = 3 x forward; a dim-192 block costs 0.4/12 of a ViT-S
stack per token (0.25 by arithmetic, rounded up because small matrices use
the GPU less well); training reaches 60 % of the forward-only rate (optimiser,
loading, masking). Budget per pilot run: 20 M samples, about 15 passes over
1.3 M cells.

| Arm | Cost per sample (token units) | Samples/s = 524,000 x 0.6 / cost | 20 M samples |
|---|---|---|---|
| (c) plain, ViT-tiny | encoder 65 tokens x 3 x 0.4 = 78; decoder 257 x 3 x 0.133 = 103; total 181 | 1,740 | 3.2 h |
| (b) + HSIC | 181 + kernel per batch (< 2 %) | 1,710 | 3.3 h |
| (a) + 4 feature tokens and MLP | 181 + 4 x 3 x 0.133 + MLP (about 3 %) | 1,690 | 3.3 h |
| DINO (round-2 option), ViT-tiny | student 2 x 257 + 4 x 65 local tokens, x 3 x 0.4 = 929; teacher 514 x 0.4 = 206; total 1,135 | 277 | 20 h |
| Inference, any model, plate A 2.2 M cells | 257 x 0.4 = 103 per crop, at the 1186 shared-path rate (about 95 % of forward) | about 4,800 | 0.13 h |

Pilot total: (a), (b), (c) x 2 seeds = 6 x 3.3 = 20 h; shuffled-(a) 3.3 h; knob
screen 5 runs x 5 M samples = 5 x 0.8 = 4 h; inference of 9 models on plate A
(and the held-out fields of A2) 9 x 0.2 = 1.8 h. **About 29 GPU-hours, 1.2 days**; double it
if training reaches only 30 % of the forward rate. A later round-1 run with
ViT-small on 200 M samples: cost per sample 65 x 3 + 103 = 298 units, 1,055
samples/s, 53 h. All WS GPU jobs go through sched; the Home GPU stays reserved
for plates and 1167f.

## 7. Integration

- **Training** extends the one existing loop,
  `spacr.architecture_training.pretrain_encoder`, with one more method
  (proposed name `'residual_ae'`, options for arms a/b/c), rather than a new
  loop. The bottleneck autoencoder sits beside `ChannelMAE` in
  `spacr/channel_models.py`.
- **Embedding** goes through the shared path of item 1186: a checkpoint
  prefix (proposed `spacr_vit:`, beside the existing `dino:`) handled in
  `spacr.embeddings._backbone_encoder`, loaded once per process by
  `_loaded_encoder` (its cache key must take the checkpoint size and
  modification time for this prefix too, as it does for `dino:`), and run
  batch by batch by `_encode_batches`, with `EmbeddingSpec(backbone="spacr_vit:<path>",
  channel_policy=CHANNEL_PROJECT, precision="bfloat16", channel_scale=...)`.
  The registry operation `crop_embedding_forward` keeps one implementation
  (`tests/test_one_implementation_per_operation.py`). Inference needs pixels
  only: the features feed the decoder in training, not the encoder.
- **Profiles**: `spacr.embedding_profiles.embed_crop_shard` /
  `spacr.embeddings.embed_store` write the per-cell embedding; the gene table
  is aggregated as for every other backbone.
- **As a 1167f arm**: the features + embedding gene profile is the two gene
  tables side by side, each block first embedded by `embed_gene_profiles`
  (PCA 99 %) and scaled to equal total variance (decision 4), then passed to
  `evaluate_gene_profiles(..., arm="1193_<arm>")` and to
  `tools/evaluate_consensus_defaults.py`. Extra arms: embedding alone,
  features + random-twin embedding, features + permuted-embedding null.

## 8. Risks and controls

| Control | What it reveals | Result that kills the approach (or the arm) |
|---|---|---|
| Random-weights twin (same architecture, untrained, same readout) | how much of D comes from extra dimensions and raw pixel statistics rather than learning | twin D within the CI of the trained arm |
| Shuffled-feature conditioning (arm a trained with feature rows permuted across cells) | whether the decoder uses the features at all | same reconstruction loss and same residual share as real (a): conditioning is idle and (a) is (c) |
| Plate and batch prediction from z (logistic regression, cross-fitted, plate B training well + plate A; also field position) compared with the same prediction from the features | whether the "residual" is plate, illumination or position signal | z predicts plate clearly better than the features do AND D disappears after per-plate centring of z |
| Held-out-plate check (train on plate B A2, embed plate A; held-out-field vs plate A reconstruction loss; D on plate A is out-of-plate by design) | whether z transfers beyond the plates it saw | D present on the training plate, absent on plate A |
| Nuisance regression: R² of z from focus, field position, distance to field edge, local cell density | focus or vignetting learned as residual | a large nuisance R² together with a D that vanishes when those directions are projected out |
| Added-dimension null (gene rows of the embedding permuted) | gain from any extra columns | observed D inside the null |
| Seed-to-seed spread (2 seeds per arm) | training noise | arm differences smaller than the seed spread |

Other risks: features of different plates on slightly different scales
(robust z per plate handles it; checked by plate prediction from the features
themselves); the pilot well being atypical (the second well and plate A guard
against it); the decoder learning to ignore z when the features explain most
pixels (watch the gap between (a) and a decoder with z set to zero).

## 9. Decisions (signed by Einar, 2026-12-07)

1. **Base objective of all arms.** SIGNED 2026-12-07: the global-bottleneck
   autoencoder for (a), (b) and (c), so arms differ in one thing; DINO only in
   round 2. Alternative: standard `ChannelMAE` for (c) as the literature
   baseline.
2. **Where the pilot data comes from.** SIGNED 2026-12-07, CHANGED: Home cuts
   ONE well of plate B (LaC024B A2) with the public crop cutter (item 1187c),
   exports its feature rows (ALL cleaned features) and a separate evaluation
   key file, and sends them by SSD (about 110-125 GB;
   `proposals/1193_data_spec.md`). The LaC024F A2 / LaC025A A2 plan is
   withdrawn; the LaC025A control well is dropped (section 6).
3. **Model size.** SIGNED 2026-12-07: ViT-tiny for the pilot, small only after a
   tiny-versus-small check on SELECT.
4. **Joining features and embedding into one profile.** SIGNED 2026-12-07: each
   block PCA 99 % on its own, scaled to equal total variance, weight fixed
   before the pilot (no tuning on references). Alternative: one PCA over the
   joined columns.
5. **Nuisance conditioning in (a).** SIGNED 2026-12-07: yes (plate, well, field
   position, distance to field edge); these are not perturbation identities.
6. **Pilot budget.** SIGNED 2026-12-07: about 29 WS GPU-hours, two seeds per arm,
   re-estimated after the first 1,000 timed steps.
7. **Plate B.** REPLACED 2026-12-07: plate B is TRAINING (one well, A2), not
   a second held-out plate. Plate A stays the only held-out evaluation plate.
8. **Features.** SIGNED 2026-12-07: ALL engineered features after spaCR's
   standard clean, everywhere they enter (section 5); a compact input is
   only ever a fitted linear map over all columns (per-block PCA 99 %).
