# Item 1158: spaCR clusterings on Hugging Face and a "Datasets" section on the spaCR website

Requested by the maintainer on 2026-12-04 (relayed by the paper session). Status: alpha until the final spaCR clustering exists.

**Publishing gate:** nothing is published before (1) the 1151b re-score has finished and passed, and (2) the final spaCR clustering exists. Building, testing and private dry runs may start now.

## A. Hugging Face dataset "spaCR clusterings"

The dataset is public, and intermediate versions are allowed.

### One entry per screen dataset

- The first entries are Funk et al. 2022 (screen A) and PERISCOPE (Ramezani et al.).
- A newer clustering of a dataset replaces that dataset's entry. For example, Funk plate A now becomes Funk plates A+B later.
- There is always exactly one current entry per dataset. The Hugging Face commit history keeps the older ones.

### Contents of each entry

1. **One row per gene, with:**
   - the cluster id;
   - a 2D layout from every embedding method tested, one coordinate pair per method: today PHATE (the G9 primary), UMAP and PCA from the G9 runs, plus every method the item-1123 grid adds once it runs on all plates;
   - the co-cluster (consensus) confidence;
   - guide-level support (number of guides and cells; per-guide agreement).
2. **Gene–gene edges:** the kNN graph with its weights, plus overlay flags for STRING and CORUM membership, each with its source release.
3. **Provenance:**
   - the plates and wells used;
   - the spaCR SHA and the full settings file;
   - the recovery scores (complex/STRING/pathway recovery, with CIs from 1151b);
   - the versions and md5s of the reference sets.
4. **A dataset card:** citations for the original papers (Funk et al., with Brieflow for Funk; Ramezani et al. for PERISCOPE), the spaCR citation, the licence, and the column dictionary.

### One writer

- Everything is written by one spaCR function, e.g. `spacr.ops_clusters.export_clustering_dataset(store, out_dir, dataset_id, ...)`, plus a push helper.
- The next plate set reruns that function. No hand assembly.
- The format is Parquet tables (genes, edges, layouts, provenance as JSON).
- Settings: `ops_export_clustering` (alpha, off) and `ops_export_dataset_id`.

### Acceptance

- A round trip reproduces the cluster ids, layouts and confidences bit-identically from the store.
- Exporting the same plate set twice gives the same table content (up to timestamps).
- Replacing an entry leaves exactly one current version per dataset.
- A dry run on Funk plate A (current clustering) is reviewed by the maintainer before the first public push.

## B. spaCR website: new section "Datasets"

This works like ParaScape's gene network page.

### Network view

- **Landing view (Einar 2026-12-04):** clicking a dataset under "Datasets" opens straight to its full network (spaCR clustering layer on), with the gene search box at the TOP LEFT over the network. No intermediate page.
- Type a gene, and it is shown in the network with the spaCR clustering layer.
- A dataset picker chooses the dataset (Funk, PERISCOPE, ...).
- A layout picker switches between the embedding methods.
- STRING/CORUM edges can be toggled.
- **Backdrop panel (Einar 2026-12-04):** a rounded-corner window sits behind the network and in front of the site theme/background, at 60 % opacity by default. A slider sets its opacity from 0 to 100 %, so a distracting theme can be blocked out behind the network. The setting is remembered per browser.

### Gene card (ParaScape template)

1. **General information:** links out to UniProt, NCBI Gene, Ensembl and HGNC.
2. **spaCR cluster inference:**
   - the cluster members and the gene's confidence;
   - the enriched complexes and pathways;
   - the nearest neighbours;
   - guide-level support.
3. **External resources:** Human Protein Atlas (localization), OpenCell, DepMap essentiality, STRING, CORUM, BioGRID and GO.
4. **Structure:** the AlphaFold structure, linked from the latest AlphaFold DB release (by UniProt accession).
5. **Original papers:** Funk et al. (with Brieflow) and Ramezani et al. (PERISCOPE).

### Data source

The page reads the Hugging Face dataset (A), so the website and the dataset never disagree.

### Template

ParaScape's network and gene-card components are the design template. The ParaScape session owns that code, so request it through the master session; do not copy it directly.

### Acceptance

The page loads both datasets, the gene search works, the layout switch works, every link-out resolves for a sample of 50 genes, and the page has a working figure-free fallback.

## Order

1. A, the writer and the dry run, can be built now (P3).
2. B can be built against the dry-run export.
3. The public push of A and the go-live of B wait for the gate above.
