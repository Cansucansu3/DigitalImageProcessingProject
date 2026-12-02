# Sümeyra’s provisional V3 handoff

R166 uses cached Naz preprocessing and weighted CIELAB distances
with L/a/b weights **0.5 / 1.0 / 1.0**. It uses symmetric nearest-color
matching at **radius 3** (a 7 × 7 neighborhood) and marks a pixel when
its score is strictly greater than **max(16.25 LAB units, 1.15 × Otsu)**.
The same configuration applies to all pairs.

## Region processing contract

Every case uses Image A's native coordinate grid. Read `preprocessed_a.png`
and `preprocessed_b.png` as BGR uint8 (OpenCV default color order).
`binary_mask.png` and `valid_overlap.png` are single-channel uint8 at
that same resolution, with values 0 and 255. A valid mask pixel is 255.
Invalid pixels are excluded as matching queries and neighbors, from Otsu,
and from the final binary mask. `lab_difference.npy` is full-resolution
float32 evidence in weighted LAB units. Invalid positions contain zero.
`diagnostics.json` records both B→A and A→B transform directions as 3 × 3
matrices under `preprocessing`, along with thresholds and provenance.
`ground_truth/` contains the manual box metadata, ignore mask, and exact
pixel mask export. A box-only annotation's pixel mask is empty by design.
Use the annotation JSON for region evaluation.

Start with `binary_mask.png` and preserve the overlap mask and A-reference
grid. Aggressive minimum-component-area filtering can erase genuine small
changes, especially on Big Ben, Bird, and Beach. Review discarded components
against the annotation regions before choosing a minimum area. This
handoff contains raw detector masks and applies no morphological processing,
component filtering, or gameplay region extraction.

The dataset includes seven development pairs and the identical-image
control. Bird, Park, Big Ben, Harbor, and Underwater are the curated
demonstration subset. Dollhouse and Beach remain development cases.
Mountain Forest and Bakery remain in the challenging-case archive.

## Evaluation and matching

From the repository root, run `python -m evaluation.phase2 --check` to
verify annotations and `python -m evaluation.phase2` to evaluate the
detectors on the annotated pairs. The evaluation utilities are in
`evaluation/phase2.py`, `evaluation/annotation_data.py`, and
`evaluation/region_metrics.py`. Generate this package with
`python -m integration.release_v3 --output-dir PATH` using a fresh PATH.

Evaluation removes invalid-overlap and manual-ignore pixels before it labels
8-connected prediction fragments. Each fragment can be assigned to one box
only when at least 10% of the fragment overlaps it. Greatest overlap wins,
with ties broken by region ID. Assigned fragment support is pooled. A region
hits when its pooled overlap reaches the larger of a pixel minimum and the
ceiling of a fraction of valid box area. The main rule uses 8 pixels and
1%. Sensitivity alternatives use 1/0%, 4/0.5%, and 16/2%, respectively.
Unassigned fragments and fragments assigned to missed regions count as
unsupported. These are fragment counts rather than counts of distinct wrong
objects. Fragment labeling is used for evaluation only. Bounding boxes
are not used for exact pixel accuracy or IoU.

## Measured development results

The exploratory comparison covered **608 unique settings** and **45 manually
annotated regions**. Under the main rule, V2 hit **45/45** regions with
**3,927 unsupported fragments** (macro region F1 **48.81%**). R166 hit
**44/45** with **300 fragments** (macro F1 **56.68%**). R166's only miss was
Beach region 04. It hit all 15 Dollhouse regions and retained the Bird
tree-trunk edit, all five Big Ben regions, and the Underwater cloud. It
reduced Dollhouse fragments from 712 to 148 and Beach fragments from 3,119 to 129.

| Matching minimum | V2 hits / unsupported | R166 hits / unsupported |
|---|---:|---:|
| 1 pixel / 0% | 45 / 3,927 | 45 / 292 |
| 4 pixels / 0.5% | 45 / 3,927 | 45 / 292 |
| 8 pixels / 1% | 45 / 3,927 | 44 / 300 |
| 16 pixels / 2% | 45 / 3,927 | 40 / 343 |

The identical control returned an empty mask. Leave-one-pair-out
selection on the original 400-setting grid scored **40.79%** macro F1 under
the main rule. That is a result for the selection procedure, not a
held-out estimate for the fixed R166 configuration. Underwater box 05
covers the right claw and part of the added crab's body. It verifies
localization and does not establish full-object coverage.
No independent final test evidence is available. These results reflect
development on seven previously seen pairs.
