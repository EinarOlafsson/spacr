# Figure 561: DINO on a screen's own crops against ImageNet features

PRELIMINARY (one screen, one held-out plate for the ViT; see README.md "What the numbers do not show").

Features from six encoders, all reading the same single-cell crops of the TSG101 recruitment screen at the same input
size within a panel, scored on the held-out plate 4 by balanced accuracy of a 10-nearest-neighbour vote. Cells of the
query's own well are never neighbours. Error bars are 95% intervals over query wells (2,000 bootstrap resamples within
class); bars are the mean over seeds (three seeds for "random" and "DINO"; "DINO-IN" has three seeds in A and one in B;
the ImageNet arms carry no seed of their own). Dotted line: chance, 0.500 for a two-class balanced task in A and B,
0 in C.

**A** resnet18 at 64 px. **B** ViT-small/16 at 128 px. **C** the paired difference, DINO from random weights minus
ImageNet at the same input size, for the genotype label and for the position control.

x axis, A and B: random = the architecture's untrained weights (reference, grey); ImNet = ImageNet weights at the
panel's input size; DINO = spaCR `_dino_pretrain` on 12,000 unlabelled crops of the three plates not held out, from
random weights; DINO-IN = the same, started from ImageNet weights; ImNet-224 = ImageNet weights with the crops enlarged
to 224 px, which is spaCR's default route and is not an equal-size comparison; IN-route = ImageNet weights read through
the DINO route without any training. x axis, C: res. = resnet18, ViT = ViT-small; geno = genotype label, ctrl = the
position control.

y axis, A and B: balanced kNN accuracy on the genotype label, which is the parasite strain the well was infected with
(column 1 delta-sag1, column 2 delta-gra14), taken from the plate layout and not from the images. y axis, C: the
difference in that quantity, in the same units.

Blue marks the comparison of interest (DINO); everything else is grey, except the paired lighter tint for the
ImageNet-initialised DINO arm and navy for the 224 px reference. The position control (grey in C) is columns 24 against
23, two neighbouring library columns with no deliberate phenotype difference: a feature set that separates them is
reading plate position, not biology. It rises by +0.028 (+0.004 to +0.070) for the ViT DINO arm, about a third of that
arm's genotype gain, which is why the ViT result is reported as real but not clean.

Drawn by `figure.py`; data in `out/table.csv` and `out/differences.csv`; inputs and checksums in `out/receipt.json`.
