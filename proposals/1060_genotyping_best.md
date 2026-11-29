# 1060: the best genotyping spaCR can do (lever register and design card)

Item 1060, P0. Approved by Einar via spaCR master on 2026-11-28. This card is a design only. Nothing is built until Einar signs section 11.

**Goal.** Call the most cells correctly at the lowest error. Beating Brieflow is the floor, not the target:

- the floor: more single-gene cells than Brieflow at a fair FDR of at most 0.0557 %, confirmed on held-out tiles;
- the target: past the floor, keep stacking levers until the knee (section 2.3).

Written on the WS by "spacr work", from nightly f03d6ed96c. The code was read in the worktree ws-land-1058 (nightly 8ed01bd0d9), and the decode code is the same on both.

---

## 0. Where we stand (current rules)

**Current rules.** These are the only ones used to judge a lever in this card:

- **Footing.** Single-gene cells divided by SBS objects. SBS objects are the nuclei the SBS tiles own: the `nuclei` that `field_calls` returns, 1,279,318 on the Home L6c A1.
- **Error cap.** Fair decoy FDR per 100 calls is at most 0.0557 %, the fair FDR of Brieflow.
- **Internal guards.** Split-read disagreement and the silver k0 wrong-guide rate. They are used only to compare spaCR arms with each other, never with Brieflow.
- **Ruler.** The L6c A1 rerun caches on Home (`/mnt/wd4tb/final_funk/a1_rerun_check_l6c`, code a8a4e06c0c).

| | Single gene | Fair FDR | Split-read | Silver k0 wrong | Spike-in misassignment / recovery |
|---|---|---|---|---|---|
| spaCR now (nucleus_reach, 1023 + 1044b + 1045 + pixel quality 0.2) | 60.8 % [60.6, 61.1] | 0.0552 % [0.0508, 0.0596] | 2.0 % [1.9, 2.1] | 1.2 % [0.9, 1.6] | 5.4 % / 86.9 % |
| Brieflow | 63.3 % | 0.0557 % | (2.8 %, not checked, not a guard) | - | - |
| Gap to the floor | -2.5 pts | | | | |

Source: `specs/1052_nucleus_first/l6c_a1/README.md` and master, 2026-11-28.

**Old rules.** A number marked **OLD-RULES** below was scored under an earlier ruler and must be scored again before it can count. That means any of:

- the frozen pre-L6 A1 26bc722c15 caches;
- the geometric unique-nuclei footing (1,170,079);
- the TUNE FDR cap.

### 0.1 The A1 gap, by reason (gap_diag, OLD-RULES)

Gap_diag matched calls within 8 px on the phenotype side. "Agrees" is the share of Brieflow-only calls that agree with split-read.

| Reason | Brieflow only (pts) | spaCR only (pts) | Net for spaCR | Agrees |
|---|---|---|---|---|
| (a) no nucleus within 8 px | 0.74 | 0.86 | +0.12 | - |
| (b) not owner / not linked | 0.13 | 2.71 | +2.58 | - |
| (c) linked, 0 reads within 3 px | 3.02 | 0 | -3.02 | 88.5 % |
| (d) reads below the threshold or quality | 0.78 | 2.22 | +1.44 | 89.9 % |
| (e) multi-guide / top share | 2.30 | 3.43 | +1.13 | 76.6 % |
| (f) pixel call refused (the old rule called it) | 3.48 | 0 | -3.48 | 88.9 % |

**What closes the gap.** (c) and (f) together cost -6.5 pts:

- 51,587 of those nuclei (4.4 pts) have exact reads above the threshold 3-10 px from the nucleus edge;
- those reads agree with split-read about 89 % of the time.

So the signal is in the cytoplasm ring. Taking it without taking the bleed of neighbouring cells is the whole problem (lever 1, lever 2).

---

## 1. Lever register

**How to read the gain column.** "Upper bound" is the most the lever could recover: the gap_diag points of the reasons it targets, times the share of those calls that agree with split-read. It is not a forecast.

| # | Lever | Status | Last result under the CURRENT rules | Last result under OLD-RULES (to re-score) | Targets | Upper bound (pts) |
|---|---|---|---|---|---|---|
| L0 | 1045 owner-copy linking | **LANDED** | in the 60.8 % | inherit_nn 61.01 % vs 53.59 % | (b) | done |
| P | pixel quality 0.2 (1049) | **LANDED** | 60.80 % at 0.0552 % (vs 60.99 % at 0.0646 % at 0.1) | 0.063 to 0.054 % for -0.18 pt | FDR | done |
| L4 | read threshold 315 / 280 / 250 | **CLOSED, no gain** | not re-run | +0.15 pt at FDR +0.004 | (d) | ≤ 0.7 |
| L2 | cell_mask read assignment | **FAILED** | 62.06 % (SBS) at 0.0520 %; split 2.52 % vs 2.01 %, silver 5.2 % vs 1.2 %, spike recovery -5.3 pt | - | (c)+(f) | - |
| 1052 | nucleus_first + bleed-curve gate | **FAILED** (Home acceptance) | guards worse beyond the CI | - | (c)+(f) | - |
| 1052b | nucleus_first, pixel path unchanged | **FAILED** | min_reads 1 arm 63.6-64.6 %, guards worse | - | (c)+(f) | - |
| 1033 | dataset threshold tuner | **FAILED** | guards worse at the yield past Brieflow | - | (d) | - |
| L3 | keep_all / merge_small nuclei | **CLOSED, no change** | 60.81 % | - | (a) | ≤ 0.7 |
| **1** | **cell-mask fallback that resists bleed** | **OPEN, this card, section 3** | WS feasibility in section 12 | emulated nucleus_first ceiling 67.4 % (guards fail) | (c)+(f) | **≤ 5.8** |
| **2** | **graded reach 5-7 px** | **OPEN** | **PENDING (Paper L6c)** | none, never scored | (c), part of (f) | ≤ 2.7 (included in lever 1) |
| **3** | **Bayesian caller (lever 1/5), hybrid** | **PAUSED 11-26** | **PENDING (Paper L6c)** | tau 0.999: 63.06 % (+2.0), FDR 0.062, split 2.23 vs 1.92, spike 5.28 | (e), weak-read (d) | ≤ 2.4 |
| **4** | **multi-guide resolution** | **OPEN, not started** | - | - | (e) | ≤ 1.8 |
| **5** | **L7 link radius 8 / 10 px** | **RUNNING** | **PENDING (Paper L6c)** | - | (a), (b) residue | ≤ 0.7 |
| **6** | **G4 SBS nucleus recall** | **RUNNING at Home** | **PENDING (Home G4)**, recorded only | - | (a) | ≤ 0.7 |
| **7** | **combinations of passing levers** | after 1-6 | - | - | all | sum of the passing levers, less overlap |

Notes on the upper bounds:

- **Lever 1.** (c)+(f) is 6.5 pts at about 89 % agreement, so the bound is 5.8 pts. The gap_diag ring subset alone is 4.4 pts × 0.89 = 3.9 pts.
- **Lever 2.** Only the share of (c) with reads 3-7 px out counts; the 3-10 px share is 15,383 / 35,390 of (c). So 3.02 × 0.435 × 0.885 ≈ 1.2 pts, plus the reads of (f) that lie within 7 px (bounded by 3.48 × 0.889 × 0.89 ≈ 2.7). Lever 2 is a special case of lever 1 (section 3.2, fix R0), so its gain is not added on top.
- **Lever 3.** (e) is 2.30 × 0.766 = 1.8 pts, plus the agreeing part of (d) (0.78 × 0.899 = 0.7). Its old +2.0 pts at tau 0.999 used up most of that.
- **Lever 4.** (e) only, 1.8 pts. It shares that pool with lever 3, so the two are not additive.
- **Levers 5 and 6.** (a) only, 0.74 pt, shared between them.

**The sum is not the stack.** The pools overlap:

- (c)+(f) 5.8 pts (levers 1 / 2);
- (e) 1.8 pts (levers 3 / 4);
- (d) 0.7 pt (levers 3 / L4);
- (a) 0.7 pt (levers 5 / 6).

The realistic ceiling of the stack is about 9 pts over 60.8 %, so about 69-70 % at the knee, before the error cap bites. Beating 63.3 % needs +2.5 pts. Lever 1 alone could do that if its guards hold.

---

## 2. One ruler for every lever

### 2.1 The metrics

Every arm is scored with these. All have a 95 % CI from 2,000 tile bootstraps, seed 20261125, paired with the control on the same draws.

1. **Yield.** Single-gene cells as a share of SBS objects, under the one_number_A1 definition (`specs/1052_nucleus_first/scripts/one_number_A1.py`; the gene map `pool10_design.csv`). Any-guide is reported beside it.
2. **Fair decoy FDR per 100 calls.** 100 × 1.2998 / 4 × decoys / real calls. It uses `decoy_library(k=4, seed=1)` and the audit-06 scale. In spaCR the count is `ops_decode.fdr` over `field_calls` `assigned_decoy` / `assigned_real`.
3. **Split-read disagreement.** 100 − `ops_decode.split_read_concordance(...)['min_reads_1']['pct']`.
   - It is scored against the FIXED reference of the L6c README: other-tile reads under nucleus reach at pixel quality 0.1.
   - Each arm uses `_split_reads` / `_well_split_concordance`. The value against the own reference of each arm is reported too.
4. **Silver k0 wrong-guide rate.** The silver cells come from `ops_decode_qc_panels.silver_field`: 2,767 cells on 166 REPORT tiles on L6c. The depth curve comes from `depth_field` + `depth_summary` at k = 0. The figure is the share of silver cells whose k = 0 call names another guide (wrong, not missing).
5. **Spike-in misassignment and recovery.**
   - 1,440 library targets on 20 tiles, transplanted into the L6c caches by the harness `l6c_pass2.py` (qc_v2 `qc2_arm45.py`).
   - Misassignment is a spike called in a cell other than the one it was planted in, over the spikes called. Recovery is the planted spikes called in their own cell.
   - Spike-ins are the only metric that sees a read moved to the wrong cell when the read itself is right.
6. **Bleed QC (diagnostic, not a guard).** `ops_decode_qc_panels.bleed_field` + `bleed_summary` (item 1042, the qc_v2 arm2 port) measures the minority-read neighbour-guide match rate against a ring-matched null, by distance and spot position. It must not rise in the ring an arm opens.

### 2.2 The controls (every lever)

- **The `nucleus_reach` control.** It runs with the lever off. It must be byte-identical to the stored run calls: `results/ops_decode/calls_A1.parquet` of the L6c A1 rerun, 794,544 rows with decoys included at pixel quality 0.1, as checked in L6c part 1. At 0.2 it must match the stored part-1 calls.
- **The null.**
  - A shuffled-barcode arm (`_shuffled_barcodes` / `_field_shuffle_counts`, seeds 1-3) shows the yield the procedure gives on nonsense guides.
  - A label-shuffle arm (`shuffle_calls_within_site`) moves calls between cells of the same tile; the split-read and silver guards must catch it.
  - A lever that gains yield on the shuffled library too is gaining false calls.
- **The Brieflow reference.** 63.3 % single gene at fair FDR 0.0557 %, from master 2026-11-28. Only the yield and FDR are compared with it.

### 2.3 The pass rule `beat_reference`, and stacking

A lever (or a stack of levers) PASSES when all of these hold on the REPORT half:

1. single gene > 63.3 % (the floor; for a single lever on top of a passed stack, single gene > the stack, beyond the paired CI);
2. fair FDR ≤ 0.0557 % (point estimate) and the upper CI below 0.0600 %;
3. split-read no worse than the control beyond the paired CI. The paired difference CI must include 0 or lie below it;
4. silver k0 wrong no worse than the control beyond the paired CI;
5. spike-in misassignment no worse than the control beyond the CI, and recovery no worse by more than 2 pts (the 1044 acceptance);
6. the shuffled null gains no yield beyond its CI.

**Held out.**

- **Splitting the tiles.** The parameters are picked on the TUNE half only and reported on the REPORT half. The halves come from `_tune_report_split(order, 0.5, seed)`, the `tune_sites` in `decode_fdr_A1.json` / `decode_thresholds_A1.json` of the run.
- **The silver set** sits on REPORT tiles only, so it is held out by construction.
- **Spike-in tiles.** If a lever has a free parameter, its spike-in tiles must also be split: 10 tiles tune, 10 report.

**Stacking (knee rule).**

- **Order.** Passing levers are added one at a time, in the order of section 9.
- **The frontier.** For each stack, the parameters give a sequence of steps, each with calls N and two error counts: decoy errors (decoys × scale) and silver k0 wrong-guide calls. Split-read is reported only (Q1, amended). The frontier is computed in code and listed in tables. It is NEVER drawn as one metric against another (AGENTS.md rule 48); figures show one bar panel per metric.
- **Knee on both errors (Q1, amended).** At each step, both the decoy error rate and the silver k0 rate must not rise faster than cells. The operating point is the most cells where neither does.
- **Where to stop.** The operating point is the last step before the marginal error rate exceeds the average error rate with the paired CI above 0. That is `ops_decode._marginal_steps` (`significant`), the rule `ops_decode_dataset_rule` 'knee' of item 1033d already uses.
- **The cap.** It is the fair FDR of Brieflow, 0.0557 %. If the knee lies past the cap, the point is the last step under the cap.

---

## 3. Lever 1: a cell-mask fallback that resists neighbour bleed

### 3.1 The failure mechanism, from the code

**The read path today under `ops_read_assignment` 'cell_mask'** (item 1025):

1. **The live decode.** `ops_decode.field_evidence(..., task['cell_labels'])` calls `ops_sbs._cell_mask_boundaries(points, cells)` for the reads and the fallback pixels.
2. **The replay.** `decode_cached_well(..., cell_store=...)` → `_cached_evidence` → `_stored_cell_evidence` → `_cell_mask_evidence(evidence, _stored_cells(site, cells))` does the same lookup on a nucleus-reach cache.
3. **The lookup.** `_cell_mask_boundaries` gives a point inside a cell `gap = [-1, inf]` and `index = [label - 1, -1]`. A point outside every cell gets `gap[0] = 1e30` (`_OUTSIDE_EVERY_CELL`).
4. **The one ownership rule.** `ops_decode._object_owners(gap, owned_first, rule, footprint)` computes:
   - `near = gap0 ≤ footprint`, which is always true inside a cell;
   - `ambiguous = near & (gap1 − gap0 < tie)`, which is `inf − (−1) < 1`, **always False**;
   - `own = near & owned_first & (territory | ~ambiguous)`.

   So **every read inside the cell label is the read of that cell, whatever its distance from the nucleus and however close it lies to a neighbour cell or a neighbour nucleus.** The tie rule (`ops_tie`, 1 px) and the footprint (`ops_footprint`, 3 px) are switched off by construction.
5. **The vote.** The owned reads vote in `_field_votes` → `ops_sbs.vote_mapped_reads`. Three steps that might defend against bleed are blind or weak here:
   - **Distance weight** (`_vote_weighting`, item 988). It reads `gap[rows, 0]`, which is −1 inside every cell, clipped to 0. Under the cell mask, every read weighs as if it sat on its own nucleus. The mode is off by default (`ops_read_distance_weight` 'off'), and it could not act even if it were on: **a bug.**
   - **Neighbour discount** (`ops_read_neighbour_discount` 0.25, `_discount_neighbour_bleed`). Under the cell mask, the neighbours are the touching cells (`ops_sbs._cell_neighbours`). The discount only scales a guide that is **strictly a minority** in the object and a top guide of a neighbour. When a cell with few reads of its own gets more bled reads than its own, the bled guide is the top guide and is not discounted.
   - **Top share** (`ops_min_top_share` 0.9). A single cytoplasm read of a second guide pushes a correct nucleus call under 0.9. This removed 51,565 correct nucleus calls (95 % right) in cm_diag.
6. **The pixels.** The fallback pixels follow the same lookup (`_cell_mask_pixels`). Then the 1044b gate (`_bleed_refusals`, reasons `bleed_read` / `bleed_pixel` / `radius_disagrees`) runs at the object level, against top read guides of the touching cells.

**Where neighbour bleed enters** (measured on L6c, cm_diag):

| Route | What happens | Evidence |
|---|---|---|
| B1: a ring read of a neighbour | An amplicon of cell B, optically spread or under a mis-drawn boundary, lies in the cytoplasm label of A within a few px of B. Nothing measures its distance to B. | Silver k0 wrong rises 1.2 % to 5.2 %: a silver cell stripped of its own reads takes a neighbour guide 4× as often. Added calls with ≥ 4 reads agree only 58 % (vs 80 % at 1 read), which is the signature of a dense neighbour bleeding many reads. |
| B2: dilution | A ring read of another guide puts a correct nucleus call under the top share. | 51,565 correct calls removed. |
| B3: label theft | A read of the nucleus of A lies in the cell label of B, or outside every cell. | 3,639 + 3,694 calls lost. |
| B4: cell-mask errors | The SBS cpsam_v2 cells are grown from the objects. Where two cells merge or a boundary is misplaced, the label is wrong, and nothing in the rule checks the label against the nucleus geometry. | Spike-in recovery −5.3 pts. |

**Why the nucleus_first gate (1052) did not fix it.**

- **What 1052 got right.** `_nucleus_first_calls` keeps every nucleus-reach call, which fixes B2 and B3. Only uncalled objects fall back on their cell reads.
- **Where the gate falls short.** The fallback call is then gated by `_bleed_gate(_bleed_probabilities(...), max_share 0.5, min_reads 1)`, and that gate is weak in three ways:
  1. **The test is per call, not per read.** The whole call passes when the bleed curve explains at most half of its agreeing reads. A call of two reads, each with bleed probability 0.45, passes.
  2. **It only sees a neighbour that carries the guide.** The carriers are the read tops of the two nearest nucleus discs (`ids[:, 0:2]`), or their pixel vote (`_nucleus_first_carriers`). If the neighbour that bled is itself uncalled, has no reads, or is the third-nearest nucleus, the bleed probability is 0 and the read counts as clean.
  3. **The excess rate is the average over a gap bin** (`bleed_rates`, `GAP_BINS` × `POSITION_BINS`). It is not conditional on how many reads the neighbour holds, so a dense neighbour, the case that does the harm, is under-weighted.
- **Result.** The 1052 emulation reaches 67.4 % single gene but keeps the error of the fallback: split-read 2.67 % and silver 5.35 %.

### 3.2 The candidate fixes

All fixes keep the frame of `nucleus_first`:

- the nucleus-reach calls stand, which fixes B2 and B3;
- the pixel path is the 1044b path;
- only an owned object with no read call and no pixel call takes a ring call.

Every fix is a rule **per ring read**: it decides whether a read 3 px or more from its own nucleus disc may vote for it, and with what weight. The geometry each rule needs is already in the field cache: `nuc_ids`, `nuc_centroids` and `nuc_areas` (`CACHE_NUCLEUS_KEYS`), `gap`/`id0`/`id1` (the two nearest discs), `peaks`, and the stored `sbs_cell` labels.

**Notation.** For a read r and its candidate owner A (the cell label r lies in, or under R0 its nearest disc):

- `g_A` is the gap from r to the disc of A (`_own_gaps`);
- `g_N` is the gap from r to the nearest disc of a nucleus other than A, and not a sister. It is taken from `nearest_boundaries(..., neighbours=8)`, which ranks 8, so it is not limited to the two nearest;
- `d_C` is the distance from r to the nearest pixel of another cell label (the EDT of the "other cell" mask; 0 if the read is outside A);
- `n_N(g)` is the number of reads of guide g within the 3 px core of any neighbour within 10 px.

| Fix | The exact rule | Parameters (default) | What it costs |
|---|---|---|---|
| **R0: graded reach with a margin** (= lever 2 with a guard; no cells) | A read with `ops_footprint` < `g_A` ≤ R votes for A only if `g_N − g_A ≥ U`. Nucleus geometry alone, with no cell label. | R = `ops_ring_reach_px` 7; U = `ops_ring_margin_px` 3 | Nothing new: `gap` is in the cache; one comparison per read. It does not use the cell masks, so B4 cannot occur. It cannot reach reads beyond 7 px. |
| **F1: exclusion zone** | A ring read in the cell of A is dropped (given to nobody) if `d_C < Z_c` or `g_N < Z_n`. | Z_c = `ops_ring_exclusion_cell_px` 2; Z_n = `ops_ring_exclusion_nucleus_px` 4 | One EDT of the other-cell mask per field (~0.1 s on a 2,048² tile); 2 floats per read. Loses true reads in crowded fields. |
| **F2: ownership-confidence weight** | Each ring read gets a weight w = (1 − b(g_N, pos_A)) · exp(−max(g_A − core, 0) / τ), floored at w_min. b is the bleed excess rate of the measured bleed model (`bleed_rates`, the 1042 curve) at the gap to the nearest non-sister neighbour, **whatever its guide**. The call needs weighted support ≥ S and the weighted top share ≥ 0.9. | τ = `ops_read_distance_decay_px` 4; w_min = `ops_read_distance_min_weight` 0.05; S = `ops_ring_min_weight` 1.0; bleed curve = `ops_nucleus_first_bleed_curve` 'fit' | A bleed-model fit per run (`_fit_bleed_model`, already built, minutes). Reuses `vote_mapped_reads(distance_weight=...)` once the −1 gap bug (3.1, step 5) is fixed. The weights are hard to explain per cell. |
| **F3: unambiguous owner (two owners agree)** | A ring read votes for A only if (i) it lies in the cell label of A, (ii) A is its nearest nucleus disc, and (iii) `g_N − g_A ≥ U`. The cell mask and the nucleus geometry must name the same owner, with a margin. | U = `ops_ring_margin_px` 3; reach = the cell label, capped at `ops_ring_reach_px` 10 | Free: the same arrays as R0 plus the label lookup it already does. Drops the reads of a correct but irregular cell whose nucleus lies off-centre. |
| **F4: give bleed reads to their true owner** | A ring read in A that names a guide g which a non-sister neighbour B within 10 px carries in its core (`n_N(g)` ≥ 1, the read tops of B), while the core reads of A do not name g, is moved to B. It adds to the support of B only if B is already called with g; otherwise it is dropped. It never creates a call. | reach 10 = `ops_read_neighbour_reach`; carrier = read tops (`_read_tops`) | One pass over the ring reads after the core vote. Order-dependent unless the carriers are fixed from the core vote first (they must be). Needs no curve. |
| **F5 (new): guide-aware per-read veto + density** | As F4, but the read is simply removed from A when any neighbour within 10 px carries g. Also, if no neighbour carries g but a neighbour within 10 px has ≥ D core reads (a dense uncalled neighbour), the ring read needs U-margin 4 instead of 3. It closes the two blind spots of the 1052 gate (route B1 from uncalled or third-nearest neighbours). | D = `ops_ring_dense_reads` 3 | Like F4. **The WS feasibility rejects the veto as written (section 12.3).** Neighbours mostly share the guide because they are sisters, so the veto removes calls that are 72 % right. It is usable only with a sister test the decode does not have today. |
| **F6 (new): ring calls only for empty cores, few reads** | A ring call is allowed only for an object with **no read at all** in its 3 px core, not merely no core call. The call is made on at most `ops_ring_max_reads` admitted ring reads; an object with more ring reads than that is refused as a likely dense-neighbour sink. | `ops_ring_max_reads` 2 | Free. Based on the WS and Home observation that ring calls get LESS right as their read count rises (12.4). |

**Recommended form for the build: R0 + F3 + F6 as one rule**, called `ring_owner` (revised after the WS feasibility, section 12):

- **Ring.** A read with `ops_footprint` < `g_A` ≤ `ops_ring_reach_px` is a ring read.
- **Admission.** A ring read votes for A only when all of these hold:
  - A is its nearest disc and `g_N − g_A ≥ ops_ring_margin_px` (default 4 px, the best ratio of gain to error on the WS);
  - where cells are stored, it lies in the cell label of A, or outside every cell (F3).
- **Who takes ring calls.** Only an owned object with no core read, no read call and no pixel call (the 1052 frame, made stricter by F6). The call needs 1 to `ops_ring_max_reads` admitted reads, all naming one guide.
- **Not in the build.**
  - The carrier veto (F4 / F5) waits for a sister test: mitotic labels or lineage geometry. It stays a measured arm.
  - F1 and F2 are kept as arms to measure. The F1 nucleus exclusion behaves like the R0 margin (12.2), so it adds nothing on its own.

Why this form:

- R0 is the lever 2 sweep made safe. On the WS, the margin raised the share of right added calls from 68 % (flat 7 px) to 80 % (margin 4 px).
- F3 stops B4, because the cell label must agree with the geometry.
- F6 removes the dense-neighbour sink, the B1 signature seen both at Home (cm_diag) and on the WS.
- **F4 is not built.** It adds support only to cells that are already called, so it cannot add yield. Its only other effect, removing the bled read from A, is the F5 veto, which the sister problem rules out for now.

### 3.3 Metrics, controls and pass rule for lever 1

- **Metrics and pass rule.** As section 2; the pass rule is beat_reference (section 2.3).
- **Diagnostics.**
  - The ring calls, with the split-read agreement of the added calls by read count. It must not fall with the read count, the B1 signature seen in cm_diag.
  - Bleed QC in the 3-10 px ring.
  - The recovery of the 51,587 gap_diag ring nuclei. This is an indication only, on the frozen footing.
- **Parameter grid, picked on TUNE.**
  - `ops_ring_reach_px` ∈ {5, 7, 10, cell};
  - `ops_ring_margin_px` ∈ {2, 3, 4};
  - with and without the cell-label agreement;
  - `ops_ring_max_reads` ∈ {1, 2, any}.
  - That is 4 × 3 × 2 × 3 = 72 arms, plus 2 carrier-veto arms with a sister test if one exists. Each replay is about 4 min at Home with 8 workers, so 72 arms take about 5 h and fit one overnight. Silver and spike-ins are scored for the 5 frontier points only.

### 3.4 Replay plan (Home, L6c A1, no re-segmentation)

**Inputs** (all read-only):

- the field caches `RUN/A1/decode_cache/site*.npz`. They hold:
  - `peaks`, `strength` and `values`;
  - `gap`, `id0`, `id1` and `owned0`;
  - the `pix_*` keys;
  - `nuc_ids`, `nuc_centroids` and `nuc_areas`;
  - `values_raw` (1050);
- the stored masks: `RUN/sbs/fov.ome.zarr` `labels/sbs_cell` (read by `_stored_cells`) and the nuclei in the cache;
- the run settings file, `settings/20200202_6W-LaC024A_A1.a8a4e06c.json`, stamp 982;
- the thresholds: 315 / 0.06 / pixel quality 0.2;
- `tune_sites` from `results/ops_decode/decode_fdr_A1.json`;
- the library: `pool10_prefixes.csv` and `pool10_design.csv`;
- the spike-in transplant and silver set of `l6c_pass2.py`.

**Entry points reused.**

- `ops_decode.decode_cached_well(cache, settings, library, read_threshold=315, single_read_quality=0.06, pixel_quality=0.2, tune_sites=..., workers=8, cell_store=RUN/sbs/fov.ome.zarr, well='A1')`. The new rule is reached through `_cached_evidence` (a new branch for `ops_ring_rule`), exactly as 'nucleus_first' is now.
- The Home scoring harness: `l6c_score.py`, `l6c_pass2.py` and `one_number_A1.py`.

**The command Home runs** (after the build lands; one arm):

```
/media/carruthers/mnt1/sched/sched run --threads 8 --ram 24 --prio P1 --label i1060:ring --owner "spacr work" -- \
  env CUDA_VISIBLE_DEVICES='' L6C_SPACR=<nightly worktree with 1060> \
  /home/carruthers/anaconda3/envs/spacr/bin/python l6c_ring.py --rule ring_owner --reach 7 --margin 4 --cells on --max-reads 2 --pxq 0.2
```

- `l6c_ring.py` is `l6c_part1.py` with the arm settings added. It writes `calls.parquet` + `summary.json`, then `l6c_score.py` and `l6c_pass2.py` score them.
- At Home, the sched paths differ: use the sched of Home.

**Expected cost.**

- **Run time.** A decode replay of 333 tiles is about 850 s CPU (L6c log `nr_pxq0.2.log`), so about 3-4 min wall with 8 workers. The WS feasibility replay took 48 s of decode with 6 workers. Silver plus spike-ins add about 10 min per arm.
- **RAM.** About 6 GB peak (frozen-run decode RSS 6.1 GB). Per-field cell labels add about 30 MB per worker.

### 3.5 WS feasibility (relative only)

See section 12.

---

## 4. Lever 2: graded reach 5-7 px

- **Mechanism.** Raise `ops_footprint` from 3 px to 5-7 px. The core read vote then sees ring reads under the existing tie rule (`ops_tie` 1 px) and neighbour discount.
- **Target.** (c) and part of (f). Upper bound 1.2-2.7 pts.
- **Status.** Never scored under the current rules. **PENDING (Paper L6c)**: graded-reach sweep, single gene ___ %, FDR ___ %, split ___ %, silver ___ %, spike ___ / ___ %.
- **Expected.**
  - On its own it should repeat a weaker form of the cell-mask failure: dilution (B2) and neighbour ring reads (B1), because `ops_tie` 1 px is a weak margin.
  - 1023 chose 3 px for exactly that reason (F2 in the L6c attribution: footprint 10 → 3 removed 107,532 calls at 48 % agreement).
  - The WS feasibility (section 12) gives the relative size.
- **Recommendation.** Score it as the R0 arm of lever 1 (graded reach plus the margin and the 1052 frame), not as a bare footprint change. A bare footprint change also dilutes the nucleus calls that stand today.
- **Metric, controls and pass rule.** As section 2.
- **Replay.** `decode_cached_well` with `ops_footprint` ∈ {4, 5, 6, 7}, no cell store. It runs today with no new code.

## 5. Lever 3: the Bayesian caller (lever 1/5), hybrid

- **Mechanism.** The caller runs only where 1044b makes no call.
  - It computes a posterior over guides from the reads of the object (core and ring) with a foreign-read rate λ and an unobserved-guide weight c.
  - It calls when the posterior exceeds τ.
- **Target.** (e) and the weak-read part of (d). Upper bound about 2.4 pts.
- **Status.** Paused on 11-26.
  - OLD-RULES: on the frozen caches at τ 0.999, 63.06 % (+2.0 pts), FDR 0.062, split 2.23 vs 1.92 (worse), spike misassignment 5.28.
  - On top of pixel quality 0.2 (OLD-RULES): 61.29 %, FDR 0.054, split 2.17 [2.07, 2.28].
  - **PENDING (Paper L6c)**: hybrid re-score, single gene ___ %, FDR ___ %, split ___ %, silver ___ %, spike ___ / ___ %.
- **Next step.**
  1. Add a decoy-aware FDR term: put the decoy barcodes in the candidate set, and use their posterior as the null, so that τ controls the FDR directly.
  2. Refit λ and c beyond the grid edge (v3 sat on the edge at λ 0.3, c 1).
  3. Score the split-read guard with the FIXED reference.
- **Expected.** The split-read rise (+0.3 pts) is the sign of bleed: the caller reads ring reads with no ownership rule. The caller should take the **admitted** reads of lever 1, not all the reads of the object. The two levers then stop competing for the same bled reads.
- **Pass rule.** As section 2.
- **Replay.** The caller runs on the `field_calls` evidence rows (`evidence_rows=True`, `_evidence_rows`) plus the `values_raw` of the cache. It needs no images.

## 6. Lever 4: multi-guide resolution

- **Mechanism.** A cell whose reads name two guides is refused today, by the top share 0.9 or the tie. Brieflow calls 2.30 pts of such cells, 76.6 % right.
- **The rule to test.** Among the refused objects, resolve the second guide when either:
  - (a) every read of the second guide lies in the ring, admitted by no lever-1 rule (it is bleed), and the core reads alone pass the top share; or
  - (b) the second guide is a carrier of a non-sister neighbour (the F5 veto; it needs the sister test, see 12.3).
- **Effect.** A real double infection keeps both guides in the core and stays refused, as it should.
- **Settings.** `ops_multi_guide_resolution` 'off' | 'core_majority'.
- **Target.** (e). Upper bound 1.8 pts, shared with lever 3.
- **Status.** Not started. No number exists.
- **Cost.** It reuses the lever 1 admission flags; one pass over the refused objects.
- **Pass rule.** As section 2. In addition, the share of calls at 76.6 % agreement must not drag the split-read guard; the guard is the arbiter.

## 7. Lever 5: L7 link radius 8 / 10 px

- **Mechanism.** The phenotype-to-SBS link radius goes from the current value to 8 or 10 px, to link the nuclei of (a).
- **Status.** **PENDING (Paper L6c)**: 8 px ___ %, 10 px ___ %, wrong-link rate ___ %.
- **Footing.** This is a phenotype-side lever. On the SBS-object footing it changes nothing, because the SBS calls are unchanged. It must therefore be scored on both footings:
  - the SBS-object footing, as the yield guard;
  - the linked phenotype cells, for the gain.
- **Guard.** Add the wrong-link rate from the 1045 physical-cell identity (`ops_merge._match_copies_by_centroid`).
- **Upper bound.** 0.7 pt.

## 8. Lever 6: G4 SBS nucleus recall

- **Status.** Running at Home. Recorded here only. **PENDING (Home G4)**: ___.
- **Target.** (a), 0.7 pt, shared with lever 5.
- **Replay.** It needs SBS re-segmentation, so it is the only lever outside the no-re-segmentation replay.

---

## 9. Ranked build order

1. **Lever 1, as `ring_owner` (R0 + F3 + F6).** WS feasibility: +1.9 to +3.9 pts (relative) at 72-80 % added-call accuracy (12.1).
   - It has the largest pool (5.8 pts).
   - Its signal is proven: 87 % of the gap_diag ring nuclei are recovered at 98 % agreement with Brieflow.
   - Its failure is understood from the code (3.1).
   - It needs no new model, only geometry already in the cache.
   - It is also the ownership rule levers 3 and 4 should read.
2. **Lever 2 as the R0 arm of lever 1.** It is free once lever 1 exists, and the bare footprint sweep is already running (PENDING).
3. **Lever 3, on the admitted reads of lever 1**, with the decoy-aware term. It is second in gain, and now separable from bleed.
4. **Lever 4.** It is small, and it shares a pool with lever 3. Build it only if the knee after levers 1-3 is not yet reached.
5. **Levers 5 and 6.** These are phenotype- and segmentation-side, and running at Home. Fold them in as results arrive.
6. **Lever 7, stacking.** Apply the knee rule (2.3) over the passed set.

---

## 10. One shared implementation (rule 43) and settings

**Today, one operation has four implementations** of "which object owns a point":

- `ops_decode._object_owners`, for the decode reads and pixels;
- `ops_sbs.attribute_reads`, for the ops_reads table: its own KD-tree and tie;
- the block in `ops_engine` near line 4274, a third copy under cell_mask;
- `ops_sbs.assign_reads_to_cells` and the label lookup in `measure._puncta`, for Measure spots per cell.

`tests/one_implementation_registry.json` has no entry for it, so the count is not enforced.

**The proposal.**

- **The module.** A new owner, `spacr/point_ownership.py`, with one function:

  ```
  point_owners(points, *, nuclei=(centroids, areas, ids), cells=None, rule) -> OwnerTable
  ```

  - It returns, per point: `owner`, `gap_own`, `gap_next` (the 8-nearest ranking), `in_cell`, `ring` (bool), `admitted` (bool), `reason` (core / ring_admitted / ring_margin / ring_cell_disagrees / ring_carrier / ring_too_many / outside), and `weight` (1, or the F2 weight).
  - `rule` carries `footprint`, `tie`, `territory`, `ring_rule`, `ring_reach_px`, `ring_margin_px` and the carrier set.
  - `nearest_boundaries` and `_cell_mask_boundaries` move in as private helpers.
- **The callers.** `ops_decode._object_owners`, `ops_sbs.attribute_reads`, the `ops_engine` block and `measure._puncta` (cell mode, no ring) all call it.
- **The registry.** A new entry `point_object_ownership`, owner `spacr/point_ownership.py`, `name_calls` [`nearest_boundaries`, `_cell_mask_boundaries`, `cKDTree.query` in the ownership files]. The baseline is lowered in the same commit.
- **Bug fixes that beat compatibility.**
  - The distance weight under the cell mask (3.1, step 5) reads `gap_own`, not the −1 cell gap.
  - `attribute_reads` and the `ops_engine` block keep their own KD-tree and tie code, with their own defaults (`footprint` 10 in `attribute_reads`, `territory` False in the block). After the change they take the owners of the decode rule. The parity test (section 11, test 7, and a reads-table parity test) shows whether the ops_reads table moves. If it moves, the decode rule wins, because a bug fix beats compatibility; the change is recorded in the release notes.

**Settings keys.** All are new, alpha, and off by default.

| Key | Values | Default |
|---|---|---|
| `ops_ring_rule` | 'off' \| 'ring_owner' \| 'exclusion' (F1) \| 'confidence' (F2) | 'off' |
| `ops_ring_reach_px` | float \| 'cell' | 7.0 |
| `ops_ring_margin_px` | float | 4.0 |
| `ops_ring_cells` | bool: require cell-label agreement where cells are stored | True |
| `ops_ring_carrier_veto` | bool (needs a sister test) | False |
| `ops_ring_max_reads` | int \| None | 2 |
| `ops_ring_min_reads` | int | 1 |
| `ops_ring_exclusion_cell_px` / `ops_ring_exclusion_nucleus_px` | float | 2 / 4 (F1 arms only) |
| `ops_multi_guide_resolution` | 'off' \| 'core_majority' | 'off' (lever 4) |

- **How the ring rule runs.** `ops_ring_rule` acts inside the `nucleus_first` frame: only objects the core and pixels leave uncalled. It needs no `ops_read_assignment` change; 'ring_owner' implies it.
- **Schema row.** None while the defaults are off. New keys whose default reproduces today need no `DEFAULT_CHANGES` row; `SETTINGS_SCHEMA_VERSION` stays 988. A row is needed only when Einar flips a default after acceptance. It takes the next number in landing order (989 or later), and it maps runs stamped earlier to `ops_ring_rule` 'off'.

---

## 11. Test plan

- **Synthetic bleed fixtures, where the truth is known** (`tests/test_ops_ring_owner.py`):
  1. Two nuclei 12 px apart. A carries guide g1 in its core. B has no core reads and 2 reads of g1 in its ring, 5 px from B and 7 px from A (margin 2 < 4). Expected: B is not called, reason `ring_margin`. With `ops_ring_carrier_veto` True and the two not sisters, the reason is `ring_carrier`; as sisters, the veto does not fire.
  2. As 1, but the ring reads of B name g2 (no carrier) and lie 5 px from B and 9 px from A. Expected: B is called g2 from the ring (`ring_admitted`).
  3. A margin fixture. A ring read at `g_A` 4, `g_N` 6 (margin 2 < 3) is not admitted. At `g_N` 7 it is admitted.
  4. Cell disagreement. A ring read nearest to the disc of A but inside the cell label of B is not admitted with `ops_ring_cells` True, and is admitted with it False.
  5. A sink: an empty-core object with 4 admitted ring reads of one guide is refused (`ring_too_many`) at `ops_ring_max_reads` 2, and called at None.
  6. Dilution guard. A called nucleus with a ring read of another guide keeps its call: the 1052 frame.
  7. Measure parity. `measure._puncta` and `point_owners(cells=..., ring_rule='off')` give the same owners on a random label image.
- **Byte-identical when off.**
  - `field_calls` / `decode_cached_well` with `ops_ring_rule` 'off' equal nightly on the stored fixture caches. That is the existing identity fixture of 1044b / 1052, all keys of `rule_a`, the parquet bytes of the calls.
  - The ops_reads table under nucleus_reach is unchanged.
- **Guard test.** The pass rule as code: `beat_reference(arm, control, reference)` on a small fixture returns FAIL when:
  - split or silver is worse beyond the paired CI;
  - the shuffled null gains;
  - the parameters were chosen on REPORT tiles. This is checked by recording the tune and report site lists in the arm summary.
- **The registry test.** `tests/test_one_implementation_per_operation.py` with the new entry. The baseline is lowered.

---

## 12. Feasibility on the WS (relative only)

**What was run.**

- **The data.** The WS A1 field caches of item 1031 (`/media/carruthers/mnt2/spacr/evidence/item1031/full/cache_paste`, 333 tiles). These are **LaC024E pixels decoded with LaC024A settings**: never compare their absolute counts with the Home A1. Only the differences between arms mean anything.
- **How it was run.**
  - `decode_cached_well` on nightly 8ed01bd0d9, under the current defaults (the settings stamp dropped, decoy k 4), thresholds 315 / 0.06 / pixel quality 0.2, nucleus reach.
  - Through sched: 6 threads, 20 GB declared. About 50 s of decode per arm, about 3 min wall with the start-up.
- **The arms.**
  - The flat footprint R ∈ {3, 5, 7, 10}.
  - **u** (the R0 margin rule): a read beyond 3 px kept only if `gap1 − gap0 ≥ U`.
  - **x** (the F1 nucleus exclusion zone): a read beyond 3 px kept only if the runner-up disc is at least Z px away.
  - The rules were emulated by wrapping `_object_owners`.
- **Scoring.**
  - On the REPORT tiles only (the `tune_sites` of the run excluded), 2,000 paired tile bootstraps, seed 20261125.
  - Split-read is scored against one fixed reference: 27,327 other-tile nuclei, the same for every arm.
  - The fair FDR uses the Home scale 1.2998 / 4, for the relative change only.
  - Silver and spike-ins were not run: the WS has no stored `sbs_cell` labels for a full A1, nor the spike harness.
- **Where the files are.** Scripts, calls and tables are in `/media/carruthers/mnt2/spacr/evidence/i1060_feas/` (`feas_v2.py`, `score2.py`, `veto.py`, `byreads.py`; `score2.csv`, `veto.csv`).

### 12.1 Two forms of each arm

- **"plain".** The arm as the decode runs it today. The ring reads join every vote, so nucleus calls can be lost by dilution (B2).
- **"frame".** The 1052 frame: every 3 px call stands, and the arm only adds calls to objects the 3 px rule left uncalled.

Split-read differences are given to two decimals because most are below 0.1 pt.

Control (3 px): any guide 60.5 % of SBS objects (WS units), split-read disagreement 2.11 % [1.92, 2.31].

| Arm | Form | Δ any guide (pts) [CI] | Fair FDR % (control 0.0849) | Δ split-read (pts) [paired CI] | Added calls right vs split-read |
|---|---|---|---|---|---|
| 5 px flat | plain | +2.5 [2.4, 2.6] | 0.0778 | +0.38 [0.29, 0.47] | - |
| 5 px flat | frame | +5.5 [5.4, 5.7] | 0.0839 | +0.41 [0.34, 0.48] | 70.2 % |
| 7 px flat | plain | +2.9 [2.8, 3.0] | 0.0756 | +0.49 [0.39, 0.60] | - |
| 7 px flat | frame | +7.0 [6.8, 7.2] | 0.0825 | +0.53 [0.44, 0.61] | 68.0 % |
| 10 px flat | frame | +7.2 [7.1, 7.4] | 0.0825 | +0.54 [0.45, 0.63] | 67.9 % |
| 7 px, margin 2 | frame | +3.9 [3.8, 4.0] | 0.0833 | +0.26 [0.20, 0.33] | 71.5 % |
| 7 px, margin 3 | frame | +2.7 [2.7, 2.8] | 0.0835 | +0.16 [0.12, 0.21] | 74.6 % |
| 7 px, margin 4 | frame | +1.9 [1.8, 1.9] | 0.0842 | +0.08 [0.05, 0.11] | 79.8 % |
| 10 px, margin 4 | frame | +1.9 [1.9, 1.9] | 0.0844 | +0.08 [0.05, 0.12] | - |
| 7 px, exclusion 6 | frame | +4.6 [4.5, 4.7] | 0.0830 | +0.30 [0.24, 0.37] | 70.9 % |
| 7 px, exclusion 8 | frame | +2.2 [2.1, 2.2] | 0.0835 | +0.12 [0.08, 0.16] | - |

The exclusion zones of 3 and 4 px change nothing: a ring read already lies more than 3 px from every disc, so those arms equal the flat ones. They are left out of the table.

### 12.2 What it says

1. **The ring holds most of the missing calls.**
   - The frame adds 5.5-7.2 pts at a flat 5-10 px.
   - That is the size of the (c)+(f) gap at Home (6.5 pts), and as large as the Home cell-mask emulation (+6.6 pts).
   - The fair FDR does not rise: the decoy FDR cannot see bleed, as at Home.
2. **The frame matters.** Flat reach without it ("plain") gains less than half as much. Ring reads dilute nucleus calls (B2), and the removed calls are mostly right.
3. **A margin buys accuracy at a steady price.**
   - The share of right added calls rises from 68 % (flat) to 80 % (margin 4 px).
   - The split-read cost per point gained falls from about 0.075 to 0.043.
   - The F1 nucleus exclusion behaves the same as the margin, point for point (exclusion 8 ≈ margin 3), so only one of them is needed. The margin is the simpler.
4. **No arm passes the guard as written.**
   - Even margin 4 raises split-read by +0.08 [0.05, 0.11] pts, beyond the paired CI.
   - The added calls are 70-80 % right, against 97.9 % for the 3 px calls, so any arm that adds calls raises the disagreement.
   - The Brieflow-only calls of gap_diag agree with split-read only 88.5 % of the time. Brieflow wins its points with calls of about that quality.
   - This is open question Q1.

### 12.3 The carrier veto (F4 / F5) fails

- **The emulation.** In the frame, an added call was dropped when its guide is the 3 px call of any nucleus whose disc lies within 10 px.
- **The result.** It removes 72-75 % of the added calls, and the removed calls are **more** often right (72 % at 7 px flat) than the kept ones (58 %).
- **Why.** Neighbours that share a guide are mostly sisters, not bleed. Guide identity alone cannot tell bleed from lineage. The 1052 gate has the same weakness: it exempts only sisters the rule supplies, and the decode supplies none.
- **The decision.** The veto waits for a sister test.

### 12.4 Ring calls with more reads are LESS right

Split-read agreement of the added calls by `n_reads` (frame, REPORT tiles; small n):

| Arm | 1 read | 2 reads | 3 reads | ≥ 4 reads |
|---|---|---|---|---|
| 7 px flat | 77.4 % (106) | 61.1 % (113) | 61.5 % (96) | 70.3 % (175) |
| 7 px, margin 4 | 85.7 % (28) | 86.7 % (30) | 71.4 % (21) | 75.0 % (40) |

- **Same pattern at Home.** cm_diag on the Home L6c caches agreed 80 % at 1 read, 71 % at 2-3 reads and 58 % at ≥ 4.
- **What it means.** An empty-core object that gathers many ring reads is a sink for a dense neighbour, or an object the 3 px rule refused for a second guide.
- **What follows.** That is the reason for F6. F6 itself (empty core, at most 2 reads) was **not** emulated: the WS calls do not hold the count of core reads per object. Home should score it first.


---

## 13. For Einar to sign

Each question is a choice. The recommended option comes first.

**Q1. The split-read and silver guards, as the rule for added calls.**

The WS shows that any lever that adds calls from the ring raises split-read beyond the CI (12.2), because the added calls are less right than the 3 px calls (70-80 % vs 98 %). Brieflow-only calls are about 88.5 % right.

- **(A) Recommended: a marginal guard.**
  - The added calls must agree with split-read at least as often as the Brieflow-only calls of gap_diag (88.5 %, lower CI bound).
  - The silver k0 wrong rate of the stack must stay within 1 pt of the control.
  - The knee rule (2.3) picks the point, and the FDR cap stays 0.0557 %.
- (B) Keep the guard as written: no worse than nucleus_reach beyond the CI. Probably nothing in the ring can pass, and the floor (63.3 %) then rests on levers 3-6.
- (C) Knee rule only, with no split-read or silver guard.

**Q2. The build of lever 1.**

- **(A) Recommended:** `ring_owner` = R0 margin + F3 cell agreement + F6 empty core, at most 2 reads. The carrier veto is off until a sister test exists.
- (B) R0 margin only, with no cell masks, so lever 1 does not depend on the SBS cpsam_v2 cells.
- (C) F2 confidence weights from the fitted bleed curve.

**Q3. The sister test, needed by the carrier veto (F4/F5) and the bleed gate of 1052.**

- **(A) Recommended:** defer it. Score the veto again only if `ring_owner` misses the floor.
- (B) Add a geometry sister test now: two nuclei within 6 px with similar area and the same guide count as sisters. It is a new item.

**Q4. The order of work.**

- **(A) Recommended:** Home scores F6 and the margin grid by emulation on L6c (the WS scripts, about 1 h) before anything is built. The build starts only if an arm reaches the floor under the Q1 rule.
- (B) Build `ring_owner` (alpha, off by default) now and tune it at Home after.

**Q5. The rule 43 clean-up (section 10).**

- **(A) Recommended:** in the same item, one `point_owners`, with `attribute_reads`, the `ops_engine` cell-mask block and the `measure._puncta` lookup moved onto it.
- (B) A separate item after 1060.


Signed: Einar, 2026-11-28, via the spacr work session. Decisions:
- Q1 (amended 2026-11-28, via master): the knee is judged on BOTH the decoy FDR and silver k0, because the decoy FDR is blind to bleed. The operating point is the most cells where NEITHER error rises faster than cells, with decoy FDR capped at 0.0557 %. Split-read is reported only.
- Q2: ring_owner.
- Q3: deferred.
- Q4: Home scores first, by emulation on L6c.
- Q5: the one shared point_owners is built inside 1060.

## L6c results, first batch (Paper via master, 2026-11-28; A1 half 2, held out)

| Arm | Single gene % | Fair FDR % | Split-read % | Silver k0 wrong % |
|---|---|---|---|---|
| reach 3 (current) | 61.02 | 0.0575 | 2.01 | 1.23 |
| hybrid tau 0.99 | 62.71 | 0.0569 | 2.74 | 1.23 |
| hybrid tau 0.999 | 61.62 | 0.0572 | 2.29 | - |
| reach 5 | 62.27 | 0.0550 | 2.41 | 3.98 |
| reach 10 | 61.97 | 0.0535 | 2.65 | 6.87 |

- The decoy-aware term of the caller removes only 21 of 21,528 calls.
- L7 link radius (cross-field 8 / 10 px, owner nearest-neighbour 5 / 8 px): no gain. It acts on the phenotype side only, and smaller cross-field radii only add unmerged duplicates. Lever 5 is closed.
- On this half, reach 3 has a fair FDR (0.0575 %) above the 0.0557 % cap. The cap is applied per half, with a CI.
- **The errors disagree.** As reach grows, fair FDR falls but silver k0 wrong-guide rises from 1.2 % to 4.0-6.9 %, so the knee depends on which error is used. The decoy FDR cannot see bleed, and silver k0 can. Einar decided both errors define it (Q1 amended above).
- Still pending: the ring_owner and empty-core emulation (Q4).

## L6c results, full lever set (Paper, 2026-11-28; A1 dev, SBS-object footing 1,279,318)

Half 1 is the TUNE tiles (166) and half 2 the REPORT tiles (167). CIs are 95 % tile-bootstrap. Values are half 2 unless marked "whole well". The rule is Q1 as amended: the knee on BOTH decoy FDR and silver k0 (d ln err / d ln cells ≤ 1), with FDR capped at 0.0557 %.

| Arm | Single gene % [CI] | Fair FDR % | Split-read % | Silver k0 % |
|---|---|---|---|---|
| current (1023 + 1044b fp5 + 1045 inherit_nn, pq 0.2, reach 3) | 61.02 [60.71, 61.34] | 0.0575 | 2.01 | 1.23 |
| caller hybrid τ 0.99 | 62.71 [62.39, 63.04] | 0.0569 | 2.74 | 1.23 |
| caller hybrid τ 0.995 | 62.32 | 0.0571 | 2.58 | - |
| caller hybrid τ 0.999 | 61.62 | 0.0572 | 2.29 | - |
| caller hybrid τ 0.9999 | 61.22 | 0.0574 | 2.07 | - |
| reach 4 px | 62.09 | 0.0562 | 2.24 | 2.39 |
| reach 5 px | 62.27 | 0.0550 | 2.41 | 3.98 |
| reach 6 px | 62.21 | 0.0540 | 2.50 | 5.24 |
| reach 7 px | 62.11 | 0.0539 | 2.58 | 6.11 |
| reach 10 px | 61.97 | 0.0535 | 2.65 | 6.87 |
| ring_owner M2 | 64.08 [63.73, 64.45] | 0.0564 | 2.11 | 2.75 |
| ring_owner M4 | 62.50 [62.16, 62.85] | 0.0572 | 2.07 | 1.66 |
| ring_owner M6 | 61.67 | 0.0574 | 2.03 | 1.45 |
| ring_owner without the margin rule | 66.33 [65.97, 66.70] | 0.0548 | 2.22 | 4.88 |
| ring_owner without the label rule | 62.61 | 0.0572 | 2.07 | 1.99 |
| ring_owner without the empty-core rule | 61.81 | 0.0566 | 2.11 | 1.66 |
| ring_owner M4 + caller τ 0.99 | 64.09 [63.74, 64.45] | 0.0567 | 2.80 | 1.66 |
| ring_owner M4 + caller τ 0.999 | 63.08 | 0.0569 | 2.35 | 1.66 |

- **Caller parameters.** The hybrid caller is v3 with its pre-L6 parameters, not refit. It adds calls only where the current rule makes none. Its decoy-aware term is negligible: it removes 21 of 21,528 calls. Silver is unchanged, because the caller makes no call on silver cells at p ≥ 0.99.
- **ring_owner.**
  - The cap of 2 reads never binds, so the variant without it equals M4.
  - Spike-in misassignment: current arm 5.69 % [3.89, 7.64]; M2 5.56; M4 5.56; M6 5.69; no margin rule 6.11; no empty-core rule 5.28. The spike-in CIs are wide, and no arm differs.
- **Link radius (lever 5) is closed.** It acts on the phenotype side only, so the SBS metrics are identical. Single-gene phenotype cells: control 719,060, cross-field 10 px 719,061, cross-field 8 px 719,061, owner nearest-neighbour 5 px 719,219, 8 px 719,278. Smaller cross-field radii only leave duplicates unmerged. Keep 24 px / 3 px.
- **Verdict under 1060.**
  - Reach: silver k0 rises faster than cells, so the operating point stays at reach 3.
  - ring_owner: the knee on silver k0 is the current arm in 100 % of draws. M2 and the variant without the margin rule beat the yield of Brieflow, but silver rejects them (2.75 / 4.88 vs 1.23). The extra cytoplasm reads carry bleed.
  - The ONLY lever that moves the operating point is the caller hybrid at τ 0.99. Whole well: 62.48 % / FDR 0.0543 % / split-read 2.75 %. That is +1.5 pts, still below the 63.30 % of Brieflow.
- **Next.** Build lever 3, the caller hybrid, as a spaCR mode. Refit its parameters (lambda, c, τ) on the TUNE half under the current rules, and use the one shared point_owners (Q5).
- **Files (Home).** qc_v2/l6c_a1/levers_1128/{out, l7_radius, ring_owner}/.

## Caller hybrid PAUSED; ring_owner ADOPTED (2026-11-28/29)

- **Step A (shared spacr/point_ownership.py point_owners)** is landed (nightly c8dcf3054e). It is byte-identical for every existing mode.
- **Step B (the Bayesian caller hybrid) is PAUSED** by master. Most of its gain came from the posterior single-gene definition of the caller.
  - On the matched exact-read definition that Brieflow uses, every caller arm is about +0.26 pt (old params 61.07 %, objective refit 61.06 %, against 60.80 % for the current arm), while split-read rises about 78 % (2.0 to 3.6 %).
  - The code is kept on branch ws-offload-ws-caller-1060 (7405a65620) and NOT landed. No caller parameters are a default.
- **The single-gene definition is MATCHED from now on:** all exact reads, including admitted ring reads, name one gene.
- **ring_owner ADOPTED** (Einar, via Paper, under the beat-Brieflow bar). On the L6c A1 unique-nuclei footing, ring M2 compares with Brieflow as follows:

| Metric | ring M2 | Brieflow |
|---|---|---|
| single gene | 750,986 nuclei, 64.00 % [63.62, 64.36] | 725,881 nuclei, 62.10 % |
| fair FDR | 0.0521 % | 0.0572 % |
| silver k0 | 2.75 % | 3.71 % (Brieflow rule on spaCR reads) |
| split-read | 2.13 % | 3.95 % |

- **The build is item 1061.** Acceptance: a replay on L6c A1 reproduces 64.00 % ± 0.1 on unique nuclei, then a second well is confirmed against Brieflow on the same footings.
