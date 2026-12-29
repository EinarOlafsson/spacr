[![spaCR website](https://img.shields.io/badge/Website-spaCR-0A7BBB)](https://einarolafsson.github.io/projects/spacr/)
[![Linux, macOS, and Windows](https://img.shields.io/badge/Linux%20OSX%20Win-lightgrey?logo=linux&logoColor=white)](https://github.com/EinarOlafsson/spacr/blob/main/docs/source/installers.rst)
[![Python 3.11 through 3.15](https://img.shields.io/badge/Python-3.11%E2%80%933.15-3776AB?logo=python&logoColor=white)](https://pypi.org/project/spacr/)
[![Qt interface](https://img.shields.io/badge/GUI-Qt-41CD52?logo=qt&logoColor=white)](https://einarolafsson.github.io/spacr/api/spacr/qt/index.html#module-spacr.qt)
[![tests passed/total](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2FEinarOlafsson%2Fspacr%2Fnightly%2Fdocs%2Fsource%2F_static%2Ftest-counts.json&cacheSeconds=300&logo=pytest&logoColor=white)](https://github.com/EinarOlafsson/spacr/actions/workflows/tests.yml)
[![conda-forge version](https://img.shields.io/conda/vn/conda-forge/spacr?label=Conda&logo=anaconda&logoColor=white)](https://anaconda.org/conda-forge/spacr)
[![PyPI version](https://img.shields.io/pypi/v/spacr?label=PyPI&logo=pypi&logoColor=white)](https://pypi.org/project/spacr/)
[![Docker images on GHCR](https://img.shields.io/badge/Docker-GHCR-2496ED?logo=docker&logoColor=white)](https://github.com/EinarOlafsson/spacr/pkgs/container/spacr)
[![PyPI Downloads](https://img.shields.io/pepy/dt/spacr?label=downloads&logo=pypi&logoColor=white)](https://pepy.tech/projects/spacr)
[![API Documentation](https://img.shields.io/github/actions/workflow/status/EinarOlafsson/spacr/pages%2Fpages-build-deployment?label=API&logo=readthedocs&logoColor=white)](https://einarolafsson.github.io/spacr/)
[![Interactive tutorials](https://img.shields.io/badge/Tutorials-4A9EFF)](https://einarolafsson.github.io/spacr/tutorials/)
[![bioRxiv preprint](https://img.shields.io/badge/bioRxiv-BF2636)](https://www.biorxiv.org/content/10.64898/2026.07.08.737057v1)
[![Zenodo DOI](https://img.shields.io/badge/DOI-blue?logo=zenodo&logoColor=white)](https://doi.org/10.5281/zenodo.21343316)
[![BSD 3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue)](https://github.com/EinarOlafsson/spacr/blob/main/LICENSE)

[<img src="https://raw.githubusercontent.com/EinarOlafsson/spacr/main/docs/source/_static/deck/slides/slide_01.jpg" width="920" alt="spaCR: spatial phenotype analysis of CRISPR screens">](https://einarolafsson.github.io/spacr/_static/deck/)

# spaCR

**Spatial phenotype analysis of CRISPR screens.**

spaCR finds and measures single cells in microscopy images, links them to the
guides found by sequencing, and estimates which genes change the phenotype. It
starts from plate images and FASTQ files and ends with a ranked list of genes.
It also works without sequencing, for any image-based screen.

spaCR runs as a desktop application, or without a window on a server or
cluster.

## Install

spaCR needs Python 3.11 or newer. Install it into a fresh environment:

```bash
conda create -n spacr python=3.12 -y
conda activate spacr
python -m pip install spacr
spacr
```

Installers for Windows, macOS and Linux bring their own Python: see the
[installer page](https://einarolafsson.github.io/spacr/installers.html). Conda-forge and Docker are described
in the [installation guide](https://einarolafsson.github.io/spacr/installer_guide.html).

## Quick start

`spacr` opens the desktop application. Use **Load test data…** in a module to
download example data. `spacr-run --list` prints the pipelines that run
without a window.

[<img src="https://raw.githubusercontent.com/EinarOlafsson/spacr/main/docs/source/_static/deck/slides/slide_10.jpg" width="920" alt="Mask: host cells and the masks found in them">](https://github.com/EinarOlafsson/spacr/blob/main/docs/source/_static/deck/pages/10.md)

## From images to genes

| Module | What it does |
|---|---|
| <img src="https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/mask.png" width="48" alt="Mask"><br>**Mask** | Finds and outlines every cell, nucleus, parasite and organelle. |
| <img src="https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/measure.png" width="48" alt="Measure"><br>**Measure** | Measures shape, intensity, texture and position of every object, and cuts out the crops. |
| <img src="https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/annotate.png" width="48" alt="Annotate"><br>**Annotate** | Labels cells by hand in a grid of crops, to train a classifier. |
| <img src="https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/classify_merged.png" width="48" alt="Classify"><br>**Classify** | Scores every cell, from its image or from its measurements. |
| <img src="https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/map_barcodes.png" width="48" alt="Map Barcodes"><br>**Map Barcodes** | Reads the sequencing files: which guides are in which well. |
| <img src="https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/regression.png" width="48" alt="Regression"><br>**Regression** | Finds the genes that change the phenotype and ranks them. |

[<img src="https://raw.githubusercontent.com/EinarOlafsson/spacr/main/docs/source/_static/deck/slides/slide_13.jpg" width="920" alt="Annotate: a grid of single-cell crops">](https://github.com/EinarOlafsson/spacr/blob/main/docs/source/_static/deck/pages/13.md)

## More modules

| Module | What it does |
|---|---|
| <img src="https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/apps/make_masks.png" width="48" alt="Make Masks"><br>**Make Masks** | Corrects masks by hand and trains Cellpose models on them. |
| <img src="https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/apps/umap.png" width="48" alt="Image UMAP"><br>**Image UMAP** | Places cells that look alike side by side, with their images. |
| <img src="https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/apps/gate_editor.png" width="48" alt="Gate Editor"><br>**Gate Editor** | Selects groups of cells with gates, as in flow cytometry. |
| <img src="https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/apps/graph_builder.png" width="48" alt="Graph Builder"><br>**Graph Builder** | Draws plots from the measurements, without code. |
| <img src="https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/apps/align.png" width="48" alt="Align & Stitch"><br>**Align & Stitch** | Joins image tiles into one mosaic. |
| <img src="https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/apps/toxoplasma.png" width="48" alt="Toxoplasma"><br>**Toxoplasma** | Plaque, recruitment, invasion and replication assays. |

[<img src="https://raw.githubusercontent.com/EinarOlafsson/spacr/main/docs/source/_static/deck/slides/slide_37.jpg" width="920" alt="Image UMAP: cells placed by similarity, with their images">](https://github.com/EinarOlafsson/spacr/blob/main/docs/source/_static/deck/pages/37.md)

[<img src="https://raw.githubusercontent.com/EinarOlafsson/spacr/main/docs/source/_static/deck/slides/slide_20.jpg" width="920" alt="Regression: pick a gene and see its cells">](https://github.com/EinarOlafsson/spacr/blob/main/docs/source/_static/deck/pages/20.md)

## Optical pooled screens

spaCR also processes optical pooled screens (OPS): it stitches the fields, reads
the barcodes in the cells, links them to the phenotype images and gives every
cell its guide and gene.

## Documentation and source

- [Documentation](https://einarolafsson.github.io/spacr/)
- [Tutorials](https://einarolafsson.github.io/spacr/tutorials/)
- [Overview in slides](https://einarolafsson.github.io/spacr/_static/deck/)
- [Source code and issues](https://github.com/EinarOlafsson/spacr)
- [Full README](https://github.com/EinarOlafsson/spacr/blob/main/README.rst)
- [Preprint](https://www.biorxiv.org/content/10.64898/2026.07.08.737057v1)
- [Citation (DOI)](https://doi.org/10.5281/zenodo.21343316)
