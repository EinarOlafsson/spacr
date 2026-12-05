Plate and batch-effect correction
=================================

spaCR can normalize acquisition-batch effects before Image UMAP, Classify
(ML), and phenotype regression. Correction is disabled by default because a
plate effect can be real biology when treatments and plates are confounded.

Choosing a method
-----------------

``none``
   Leave measurements unchanged.

``control_center``
   Recommended when every plate contains the same negative/reference control.
   For each feature, spaCR subtracts from every row of a plate the difference
   between that plate's control median and the median of all control rows.
   Treatment dispersion and treatment-to-control differences are retained.

``robust_zscore``
   Align plate medians and median absolute deviations (MAD, scaled by 1.4826)
   to the pooled median and MAD. This is less sensitive
   to outliers than ``zscore``, but can remove genuine differences if biological conditions are
   unevenly distributed across plates.

``center``
   Align plate means while preserving the overall mean.

``zscore``
   Align both plate means and standard deviations to the pooled values. Use
   it only when plate composition is comparable, because a difference in
   condition mix between plates is removed together with the batch effect.

``combat``
   Empirical-Bayes ComBat (Johnson, Li & Rabinovich, 2007). Each feature is
   modelled on batch *and* on the biology named in ``batch_covariate_column``,
   and only the batch part is removed; per-batch estimates are shrunk across
   features, which stabilizes the estimates for plates with few samples. It refuses to run until the
   covariate is answered: name the column(s) to preserve, or pass
   ``no_covariate`` to record that every batch holds the same mixture of
   conditions. ``batch_combat_mean_only=True`` corrects only the additive
   shift and leaves each batch's spread alone.

Settings
--------

Set ``batch_correction`` to a method above and use ``batch_column`` to name the
batch identifier (normally ``plateID``). ``batch_min_samples`` (default 3) is
the minimum number of rows per batch; a smaller batch stops the run with an
error.

For ``control_center``, ``batch_control_column`` identifies the metadata field
that contains the controls and ``batch_control_values`` selects one or more
reference values. When blank, Image UMAP follows ``col_to_compare``/``neg``
and Classify's ML family follows ``location_column`` (or
``annotation_column`` when annotations define the classes) and
``negative_control_id``.
Regression requires an explicit reference value.
``batch_missing_control=error`` (the default) stops the run when a plate has
fewer than ``batch_min_samples`` usable reference controls;
``skip`` leaves an affected plate unchanged and records a warning.

When correcting multiple batches, ``skip`` tolerates missing reference controls on individual plates; it does not bypass the minimum total rows per batch or the minimum matching controls across all plates. If only one batch is present, correction makes no adjustment and records a warning.

Every regression correction writes ``batch_correction.json`` next to the
regression outputs. Image UMAP and Classify print before/after batch-centroid
spread in the run log, while the reproducibility manifest records the exact
settings used.

Python API
----------

The shared implementation is :func:`spacr.batch_correction.correct_batch_effects`.
Most integrations use :func:`spacr.batch_correction.correct_from_metadata`
with separate feature and metadata frames. The adapter reads batch, control
and covariate columns from metadata; it does not remove metadata columns
already included in the feature frame. Select only measurement features for
that frame, excluding numeric identifiers and other metadata.

Keep ``features`` and ``metadata`` indexed by the same object identifiers. Metadata is aligned to ``features.index`` by label, not by row position. Preserve each object's index label when filtering or reordering either frame; independently resetting indexes can associate measurements with the wrong metadata.

.. code-block:: python

   from spacr.batch_correction import correct_from_metadata

   corrected, report = correct_from_metadata(
       features,
       metadata,
       batch_correction="control_center",
       batch_column="plateID",
       batch_control_column="columnID",
       batch_control_values="c1",
   )
   print(report.to_dict())

Large plates: OPS profiles out of core
--------------------------------------

The OPS gene profiles (:func:`spacr.ops_tvn.cells_to_profiles`) apply a
per-well centre-scale, a PCA fitted on a pooled 100,000-cell sample and a
TVN fitted on the control cells to every cell of the plate. With the
features of every cell in memory, a plate of 2.2 million cells and 2,701
features needs about 55 GB of RAM. The out-of-core path (item 1159, alpha)
gives bit-identical profiles. With ``scratch_dir``, neither the features
nor the cell embedding are held in memory:

* Each well is a float32 ``.npy`` file opened as a memory map
  (``numpy.load(path, mmap_mode="r")``). Inputs are read in blocks of rows
  and never written.
* With ``clean=True``, :func:`spacr.ops_tvn.clean_cell_features` cleans all
  wells together. It keeps the columns with less than 5 % missing values
  over all cells, fills the remaining gaps with the median of the column
  and drops constant columns. It works one block of columns at a time and
  writes the cleaned wells to ``scratch_dir``, which is deleted when the
  run ends. The in-memory path uses the same function. The default
  ``clean_rule='s13c'`` reproduces the disk-backed script of the plate A
  reanalysis: only NaN counts as missing, and a column is kept when the
  float32 standard deviation of its filled values, taken one column at a
  time, is above 0.
  ``clean_rule='finite'`` also treats infinite values as missing and drops
  a column only when all of its finite values are equal.
* The clean reads a block of columns of every cell at once. On a row-major
  file (a ``.npy`` per well) those columns are spread over every page, so
  the clean reads the whole file ``2 + ceil(columns / width)`` times: once
  to count the missing values, once per column block and once to write.
  The default ``clean_column_block='auto'`` therefore picks the widest
  block that fits in ``clean_memory_gb``, which defaults to half of the
  available memory less 8 GB. A block uses about all cells × width × 9
  bytes, so 2.2 million cells × 512 columns needs about 10 GB. The width
  never changes the result. On a slow disk, give the clean as much memory
  as you can spare. For example, 1.66 million cells × 2,900 columns on a
  hard disk takes about 6 minutes per pass.
* Each block of 50,000 rows is centre-scaled with the statistics of its
  well and projected into one embedding array. With ``scratch_dir``, this
  array is a float32 ``.npy`` memory map in a new subfolder of the scratch
  folder, and its pages are released after each block. The TVN fits on
  the control rows only and then runs on the array in place, one block of
  rows at a time (:func:`spacr.ops_tvn.tvn_on_controls` with ``block``).
  The trimmed means read the cells of each gene and guide directly from
  the array. The subfolder is deleted at the end. Without
  ``scratch_dir``, the embedding array is held in memory.

``info["mode"]`` records which path ran (``'in_memory'`` or
``'out_of_core'``). A memory-map input selects the out-of-core path
automatically, and ``out_of_core=True`` selects it for any input. From
settings, ``ops_profile_out_of_core`` writes every filtered well to a new
folder under ``ops_profile_scratch_dir`` and profiles the plate out of core,
with the embedding memory-mapped in that folder. ``info["embedding_on_disk"]``
records whether the embedding was a memory map.

.. code-block:: python

   import numpy as np
   from spacr import ops_tvn

   wells = [np.load(f"features_{w}.npy", mmap_mode="r") for w in ("A1", "A2", "A3")]
   genes, guides, info = ops_tvn.cells_to_profiles(
       wells, metas,
       ops_tvn.profile_recipe({"pca": "brieflow", "tvn": "brieflow",
                               "agg": "gene_trim", "nt": "pseudo"}),
       whiten_epsilon=0.0, control_guides=control_guides, min_cells=10,
       clean=True, scratch_dir="/large/local/disk/scratch")
   assert info["mode"] == "out_of_core"

The scratch folder needs space for the cleaned features (cells × kept
features × 4 bytes) and the embedding (cells × PCs × 4 bytes, or × 8 while
the TVN runs with ``whiten_epsilon`` above 0). What remains in memory is
the PCA fit on the 100,000-cell sample, the control cells' rows of the
embedding (the TVN fits on them), the cell labels and one block. For 2.2
million cells, 2,701 features and 1,213 PCs that is about 7 to 10 GB. This
estimate excludes the clean. With ``clean=True``, ``clean_memory_gb`` is
added while the clean runs. For example, plate A with 1.66 million cells
and ``clean_memory_gb=20`` peaked at 25.7 GB. Only the
``gene_trim`` aggregation reads the embedding directly. The median
aggregations still build a per-cell table in memory.
