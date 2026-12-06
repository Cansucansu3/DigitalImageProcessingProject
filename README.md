# Visual Detective — classical Spot-the-Difference

Visual Detective is a two-image Spot-the-Difference game using classical digital image processing. It builds clickable targets from newly processed images. It uses no trained model.

| Responsibility | Team member |
| --- | --- |
| Registration, color correction and valid overlap | Naz |
| Fixed R166 V3 binary difference mask | Seray |
| Region cleanup, grouping and target extraction | Sümeyra |
| Image upload, interface and game mechanics | Cansu |
| System integration and validation | Tuğba |

**Active pipeline**: uploaded or demo PNGs → Naz’s ORB/RANSAC or ECC registration and LAB lightness correction → Seray’s R166 V3 mask → Sümeyra’s `extract_regions` → Cansu’s Streamlit game. Image A defines the coordinates at every stage.

See [the technical project summary](docs/TECHNICAL_SUMMARY.md) for measured results and remaining validation limits.

## Provisional V3 R166

The cached Naz BGR preprocessing remains the reference for V3.
R166 uses LAB weights `(0.5, 1.0, 1.0)`, symmetric matching radius `3`, an
Otsu multiplier of `1.15`, and a floor of `16.25` LAB units. The same
configuration applies to every pair. To regenerate the package, run
`python -m integration.release_v3 --output-dir PATH` with a fresh destination.
For preprocessed BGR arrays, call
`difference_detection.lab_v3.detect_lab_v3(a, b, valid_overlap=overlap)`.

- [Sümeyra's V3 handoff](outputs/sumeyra_handoff_v3/README.md) includes the
  annotated pairs, exact configuration, overlap, maps, transforms, and
  measured development comparisons.
- [Final masks](outputs/final_masks_v3/), [overlays](outputs/final_overlays_v3/),
  [curated preview](outputs/all_masks_preview_v3.png), and
  [V2 vs V3 comparison](outputs/v2_vs_v3_comparison.png) are available.

R166 detected 44 of 45 annotated development regions and left 300 unsupported
fragments, versus 45 regions and 3,927 fragments for V2. This provisional
release has no independent final test evidence. V1 and V2 remain available.

## Historical V2 integration CLI

These historical commands generate V2 results through the LAB V1 detector. For playback and final integration use the Streamlit instructions below. Run from the checkout root:

```powershell
python -m pytest -q
python main.py --release
python main.py --image-a data/pairs/01-bird/image_a.png --image-b data/pairs/01-bird/image_b.png --output-dir outputs/integration/01-bird
python main.py --batch data/pairs --output-dir outputs/integration
```

`--release` inventories both source sets, skips exact duplicate pairs, and
builds the V2 deliverables and routes challenging cases to the archive. It
refuses to overwrite existing V2 paths. Pass `--output-dir` to run into a
fresh directory, where challenging cases are written to `challenging_cases/`.
Generic `--batch`
takes arbitrary image folders and reports each failure. Use the manifest-driven
release for deduplication and the identical control. For individually supplied
unequal-size source images, pass `--allow-unequal` explicitly. The input
images are not resized before registration. Image A defines all output
dimensions and coordinates.

Naz's ORB/RANSAC estimates a moving-to-reference homography. An unsuccessful
or rejected warp falls through to Naz's ECC, which estimates an affine map.
For unequal images, ECC estimates on the shared top-left extent and applies the
result to the full native B image. Candidates must preserve plausible geometry,
cover at least 70% of A, and measurably improve grayscale agreement on common
support. A high-agreement equal-size pair with a verified near-identity
candidate may retain identity. If no candidate or identity passes, the pipeline
records both failure reasons and leaves that pair without a V2 mask. These
checks test registration plausibility. They cannot establish that all shared
objects align. The identical-image control bypasses warping and brightness
adjustment.

The accepted warp is applied once to BGR Image B. The overlap mask uses the same
warp and linear interpolation of a constant-one source support image with a
zero border. Only fully supported pixels are valid. Naz's global LAB lightness
mean/std correction uses valid overlap and retains both LAB chromatic channels.
The integration passes unchanged reference BGR A and aligned, brightness-corrected
BGR B to the detector. Grayscale is used only to estimate and check registration.
This path applies no CLAHE or spatial filtering. The legacy Naz demo still
exposes its filtered grayscale outputs.

The detector uses unweighted CIELAB, symmetric nearest-color matching at radius
1, and a strict cutoff `max(10, 1.15 × Otsu)` in LAB units. Invalid pixels enter
neither direction of the neighborhood search and are also excluded from Otsu and
the output mask. The integration does not perform region processing.

## Install and run the final game

The verified environment uses Windows and Python 3.13. From the repository root in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Select Easy (90 s), Medium (60 s), or Hard (45 s), then enter the arena. Choose **Choose a demonstration pair** and select Bird, Park, Big Ben, Harbor or Underwater. Alternatively upload two corresponding PNGs with similar aspect ratios. The game accepts different pixel dimensions and keeps Image A as its coordinate frame. The game computes live targets and enables Start once it finds at least one. Click changes on either image. Both panels show the same aspect ratio and use the coordinates of Image A, with Image B already aligned to A. A discovery marks both panels and earns points once. Click tolerance is defined in display pixels, separate from stored evaluation boxes. Green circles show discoveries, red circles identify missed targets after reveal or timeout, and a wrong-click notice is temporary. A round supports hints, score penalties, answer reveal, restart and an automatically updating timer. Difficulty changes timing and points, with the same detected regions across modes.

Sümeyra’s active region stage runs on the live V3 binary mask and valid overlap. It joins nearby fragments, removes noise and border slivers, and emits clickable rectangles with half-open bounds. See [Region Processing](region_processing/README.md) for its defaults. The winter lobby and visual design use the assets under `static/` and settings under `.streamlit/`.

Run the complete suite and the real-image evaluator from the same environment:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe region_processing/test_full_pipeline.py
```

### Logical gameplay targets

Separate scientific regions can correspond to one displacement. The game checks nearby regions of comparable size for similar change silhouettes and reciprocal LAB patch matches across the two panels, allowing horizontal reflection. Both appearances must match across the candidate sites substantially better than they match at the same site. The game leaves flat swaps, inconsistent matches, and ambiguous correspondences separate. An accepted pair shares one score and both sites remain clickable. The raw mask, scientific boxes, and detector settings stay unchanged.

Run `python -m evaluation.gameplay_targets` to compare regions and logical targets on the annotated development set. Each logical target earns at most one true positive. Its first eligible member is matched using the existing box rule. Any distinct annotation lost to a merge stays in the false-negative count. Across the seven development pairs, the scientific results remain **42 TP, 6 FP, 3 FN, F1 0.903**. Logical targets produce **42 TP, 5 FP, 3 FN, F1 0.913**. The sole grouping is the Bird worm-head displacement. The identical control has zero regions and targets. The rule can miss displacements across very different backgrounds and cannot distinguish visually indistinguishable swaps from true motion using two still frames. No independent validation set was available.

### Advanced Processing Settings

Open **Advanced Processing Settings** in the sidebar before starting a round. Set the **Morphological closing kernel size** to an odd value from 1 to 21 (default 11; 1 skips closing) or the **Minimum connected-component area** to an integer from 1 to 500 pixels (default 30). Both controls recompute the region proposals, logical game targets, and hints from the fixed R166 detector. The raw R166 mask is independent of these controls.

The settings and reset button lock during a round. **Reset to defaults** restores the published region configuration. Reported masks and evaluation metrics use the default settings.

### Dimension normalization for uploaded pairs

The equal-size path retains the original preprocessing and detection. For a different-size pair, the game checks the relative width-to-height discrepancy, defined as the larger aspect ratio divided by the smaller minus one. Differences above 3% are rejected with the input dimensions and a clear error. Accepted B images are fitted proportionally into A's canvas, rounded to pixels and centered. Area resampling is used for reduction and linear interpolation for enlargement. The existing ORB/ECC registration runs on the fitted canvas. Artificial padding and interpolation footprints without full source support are excluded before brightness correction, R166 and region extraction.

For detection on unequal pairs, a copy of A is projected through B's native sampling grid and back to A coordinates. This gives both detector inputs comparable sampling footprints and reduces false responses at unchanged thin edges. The original A is still shown. Both panels and all hitboxes remain in the A coordinate frame. The independent-test save operation preserves the two original PNGs, the exact detector inputs, the validity mask, and the original B-to-A transform and its inverse. The metadata includes the intermediate matrices and original dimensions for unequal pairs.

### Progressive Feature-Based Hint Generation Using Classical Digital Image Processing

The Hint button reveals a spatial clue first, a feature-based clue second, and (on Easy and Medium) broad yellow dashed outlines on both images third. The outlines preserve the existing hitboxes and award no score. The game chooses undiscovered logical targets in stable scientific region order. The current target remains selected until discovered. At its maximum stage, the player can explicitly request a hint for another eligible target. Each new stage uses one request and applies its own cost, with a zero score floor.

| Difficulty | Stage 1 | Stage 2 | Stage 3 | Requests per round |
| --- | ---: | ---: | ---: | ---: |
| Easy | 10 | 20 | 40 | 5 |
| Medium | 20 | 35 | 60 | 4 |
| Hard | 30 | 50 | unavailable | 3 |

The hint module derives location, actual changed area, LAB chroma and lightness residuals, and tolerant Canny edge evidence from the registered images. It reuses accepted reciprocal displacement groups and falls back to a general clue when evidence is weak or mixed. Features are cached together with the live detector result for the image pair. No annotation, question-specific text, or external service is used. See [the technical summary](docs/TECHNICAL_SUMMARY.md#progressive-feature-based-hint-generation-using-classical-digital-image-processing) for numerical thresholds and example results.

### Optional Chrome regression

With Streamlit running, install Playwright into the test environment and point the browser regression at the local game. The script checks both panels on Big Ben, Bird, Underwater, and an uploaded Dollhouse pair.

```powershell
.\.venv\Scripts\python.exe -m pip install playwright
.\.venv\Scripts\python.exe tools/check_game_canvas.py --chrome 'C:\Program Files\Google\Chrome\Application\chrome.exe'
.\.venv\Scripts\python.exe tools/check_game_hints.py --chrome 'C:\Program Files\Google\Chrome\Application\chrome.exe'
```

### Save an independent evaluation sample

In **Add this pair to the unseen test set**, choose a lowercase hyphenated pair name. Under `data/independent_test/pairs/<pair>/`, `image_a.png` and `image_b.png` preserve the submitted bytes. `preprocessed_a.png` and `preprocessed_b.png` are the color images used by the detector, including sampling-matched A for unequal pairs. `valid_overlap.png` is a 0/255 mask in Image A coordinates. `preprocessing.json` records the schema, shape, source checksums and both transform directions. Saved folders are never overwritten.

Evaluation and annotation load this processed snapshot directly and check that the source files match it. Re-save legacy raw-only folders under a new name before independent evaluation. Optional ground-truth boxes use zero-based inclusive `[x0, y0, x1, y1]` and are stored under `data/independent_test/annotations/<pair>/`. Enter them only from independent manual review. They are never used for gameplay target generation.

## Dataset and handoff

| Split | Pairs | Purpose |
|---|---|---|
| Demonstration | Bird, Park, Big Ben, Harbor, Underwater | Curated after visual inspection for showing the current pipeline. |
| Development | Dollhouse, Beach | Difficult cases for future development and optimization. No tuning was run for this release. |
| Challenging | Mountain Forest, Naz's Bakery | Archived V2 results while suitability and intended differences are verified. |
| Control | Bird identical | Negative control. Its mask must stay empty. |

The demonstration group is a selected showcase. It cannot serve as an
unbiased performance benchmark. Keep independent evaluation data separate.

- [Shared dataset manifest](data/dataset_manifest.json) records source paths,
  dimensions, SHA-256 fingerprints, exact decoded-pixel and file duplicates,
  input stage, crop alignment warnings, and available annotations.
- The Seray set contains eight distinct source puzzles and one exact Dollhouse
  duplicate. Naz contributed an additional bakery pair (908 × 462 and 909 × 452).
  The seven PNGs under Naz's demo outputs are presentation or processed exports.
  They remain in the repository and do not enter the raw batch.
- [Final masks](outputs/final_masks_v2/) and [overlays](outputs/final_overlays_v2/)
  cover the eight active cases. The [main preview](outputs/all_masks_preview_v2.png)
  shows only the five demonstration pairs. The
  [before/after comparison](outputs/preprocessing_comparison.png) retains the full
  historical batch, including the challenging cases.
- [Sümeyra's V2 handoff](outputs/sumeyra_handoff_v2/) contains the original-size
  BGR inputs after preprocessing, 0/255 mask and overlap PNGs, a float32 LAB
  map, and diagnostics including both transform directions. Use the overlap
  mask to exclude invalid borders. [Batch summary](outputs/sumeyra_handoff_v2/batch_summary.json)
  covers the five demonstration pairs, two development pairs, and the control.
  It includes pre/post counts on the common valid Image A grid. Each method run
  estimates Otsu on its own valid support.
- [Challenging case archive](archive/challenging_cases/) preserves the V2
  artifacts for Mountain Forest and Bakery. Their canonical originals stay
  in their existing source directories and are linked through the manifest.
- The feature branch contains no manual ground truth. The identical control is
  verified by using the same source twice. Marked-pixel counts are descriptive
  and no accuracy metrics were calculated.

## Phase 2 manual annotation and evaluation

From this checkout with the project environment active, run:

```powershell
python tools/annotate_ground_truth.py
python -m evaluation.phase2 --check
```

The annotation app opens Bird, Park, Big Ben, Harbor, Dollhouse, Beach,
Underwater and the read-only identical control. It loads the saved
preprocessed A and aligned B from the V2 handoff. Both panels use the
original Image A grid. Gray marks unsupported warp borders. The overlay
shows only manual difference marks (red) and ignore marks (blue).

1. In default **Box** mode, click and drag a tight rectangle on Image A.
   Each new box receives a unique ID. For intentional grouping, enter the
   shared **Region ID** and enable **Group boxes** while drawing its parts.
   Turn it off when starting the next independent difference. In **Polygon**
   mode click vertices, then press Enter or **Finish polygon**.
   Use **Brush** for fine detail and **Eraser** on the selected layer and region.
2. For an addition visible only in B, mark its corresponding location on A.
   For a moved object, mark its old and new footprints with the same ID.
3. Use the **ignore** layer for genuinely ambiguous pixels. Scroll to zoom,
   right or middle drag to pan both views, and use **Fit** to reset.
4. Use **Save draft** to pause and **Mark complete** only after reviewing the
   whole pair. **Next** and **Previous** navigate; the header shows progress.

The app saves original-resolution `ground_truth.png`, `ignore.png` and
`annotation.json` under `data/annotations/<pair>/`. Masks are single-channel
uint8 PNGs with values 0 and 255. Rectangles are stored as drawing actions
and stay out of `ground_truth.png`. A box-only pair therefore has an empty
pixel ground-truth PNG and a nonempty region annotation in JSON. Any pair
with genuine-difference boxes is eligible only for region metrics. Box
marks on the ignore layer still exclude their pixels from scoring.
Metadata stores original-pixel drawing
actions, region IDs, completion status and fingerprints of both input images,
their overlap mask, and the exported masks. Drafts are excluded from scoring.
The identical-pair ground truth is verified from identical source pixels.
It is excluded from development selection and reported separately in evaluation.

After manual annotation, run `python -m evaluation.phase2`. It compares V2,
V3, and symmetric radius-one LAB Otsu at multiplier 1 and no floor.
The reports include per-image and aggregate region precision, recall, F1,
missed IDs and false-positive region counts. Pixel precision, recall, F1,
and IoU are reported only for polygon/brush-only pairs and the separate
identical control. Invalid overlap
and manual ignore pixels are excluded from the confusion counts and all
region measures. Manual ignore marks affect evaluation only. The detector
and Otsu still use the entire geometrically valid overlap. Undefined
region recall is left blank. Both-empty pixel masks score precision, recall,
F1 and IoU of 1. With empty truth and nonempty prediction, recall is 1 and
F1 and IoU are 0. Empty prediction against nonempty truth has precision 0.

An 8-connected valid prediction fragment is assigned to at most one region,
using greatest overlap among regions covering at least 10% of that fragment.
Ties use region ID order. A box is hit when assigned fragments jointly cover
at least 8 pixels and 1% of its valid area by default. Override with
`--box-min-pixels` and `--box-min-fraction`. An exact
polygon/brush region requires the union of its assigned fragments to cover
at least one pixel and 10% of its valid area. Several assigned fragments
count as one hit, including disjoint marks sharing an ID. Unassigned
fragments and fragments assigned to a missed region count as false positives.
Region precision is hits divided by hits plus false-positive fragments.
These counts are evaluation diagnostics. No production masks are altered.
Optional external proposal scoring uses one-to-one matching at IoU ≥ 0.25.

Once **all seven** manual annotations have been saved and verified, run
`python -m evaluation.phase2_optimize`. It uses the saved V2 preprocessing
cache and a 400-setting grid. It reuses each radius/lightness map and valid
Otsu cutoff for all 25 multiplier/floor combinations. The radius grid is
0, 1, 2, 3; lightness weights are 0.25, 0.5, 0.75, 1.0; a and b stay at 1.0.
Multipliers are 0.9, 1.0, 1.15, 1.3, 1.5; floors are 5, 7.5, 10, 12.5, 15 LAB.
Leave-one-pair-out selection uses only the other pairs in each fold. The
objective maximizes macro region F1 and breaks ties by region recall, then
pixel IoU where exact annotations are available. Results go to
`outputs/optimization/` as separate preliminary
settings. The published V2 detector and artifacts stay fixed.

All seven existing pairs are development data for this purpose, including
the five curated showcase pairs. The showcase is not an unbiased benchmark.
Reserve unseen pairs in `data/independent_test/pairs/<pair>/` for final
testing. Supply Image A and its aligned Image B as `image_a.png` and
`image_b.png`, and supply `valid_overlap.png` whenever the acquisition or
registration leaves unsupported pixels. Use `--split independent` with
the annotation and evaluation commands. Grid search never reads this split.
Mountain Forest and Bakery remain in the challenging-case archive.

### Initial V2 visual review

Dollhouse's roof preview loses many repeated shared-edge responses. The Bird
eye crop drops from two marked pixels to zero and the tree knot remains. The
Big Ben aircraft, clock hands, spire ornament and flag remain visible, as do the
Underwater fish and clam recolorings. The small Underwater cloud becomes
slightly thinner. Beach retains substantial shared-contour responses.
Mountain Forest now has a plausible transform, but broad sky and forest
responses increased after preprocessing. Naz's bakery image aligned via ECC
after weak ORB matches. Many background and foreground contours still respond.
Treat Mountain Forest and the bakery mask as review cases. Global brightness
matching and subpixel interpolation can affect weak or luminance-only edits.

## Prior V1 detector, research and integration documentation

## Robust Multi-Feature Adaptive Difference Detection

This Python module detects pixel-level change candidates in aligned, preprocessed Spot-the-Difference image pairs. It combines classical CIELAB, SSIM, Sobel and local intensity evidence. Region validation, grouping and bounding boxes are downstream responsibilities.

### Selected LAB outputs and experiment archive

The published V1 handoff uses unweighted CIELAB, symmetric local matching within
one pixel, and a final cutoff of `max(10, 1.15 × Otsu)` in LAB units. It covers
seven real puzzle pairs and the Bird identical-image control. The outputs
use the existing crops without Naz's preprocessing.

- [All masks preview](outputs/all_masks_preview.png) shows both inputs, the binary mask, and the overlay for each case.
- [Final masks](outputs/final_masks/) and [final overlays](outputs/final_overlays/) use the pair name as the PNG filename.
- [Sümeyra handoff instructions](outputs/sumeyra_handoff_v1/README.txt) and [pair manifest](outputs/sumeyra_handoff_v1/manifest.csv) provide the inputs, masks, LAB maps, and diagnostics for region processing.

Earlier generated outputs are retained locally in `archive/experiments/`, including
`initial_tests`, `threshold_fix_tests`, `simple_detection_tests`,
`lab_refinement_tests`, `lab_threshold_sensitivity`, and the original
`sumeyra_handoff`. The Git checkout includes the handoff directory. The shareable ZIP
and historical output files are excluded. The matching sensitivity-run configuration is
`r1_m1p15_min10`. The multi-feature detector and experiment implementations
remain available in the project. Generate the sensitivity run with
`python -m evaluation.lab_threshold_sensitivity` from the activated environment,
then look in each pair's generated `masks/` directory for that configuration.

The source PNGs are in `data/raw/` and the lossless crops and crop reports
are in `data/pairs/`. The V1 handoff excludes the mountain/forest pair
and the duplicate dollhouse pair. Both source puzzles and crop sets are
included for provenance.

### Run on your images

From the repository root in PowerShell, create the environment if needed, install dependencies and run the tests.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Python 3.13.5 was used for development on Windows. If running under the Codex sandbox, use `.\.venv\Scripts\python.exe -m pytest -q --basetemp=work/pytest-run` to keep pytest scratch files in the workspace. Put real, aligned images in `data/` and run:

```powershell
.\.venv\Scripts\python.exe examples/run_detection.py --image-a data/image1.png --image-b data/image2.png --output-dir outputs/pair01 --baselines
```

The output directory contains `debug.png` (both inputs, all feature and SSIM scale maps, three masks, overlay and requested baseline masks), lossless PNG masks and overlay, float32 NPY maps and `diagnostics.json`. Scalar and spatial thresholds appear in diagnostics as numbers and summaries respectively. Spatial maps are also saved as NPY. The heatmaps use the same fixed 0–1 scale for each image pair. Use a separate output directory for each run.

Use `--show` with a Matplotlib GUI backend, `--no-figure` to skip saving the contact sheet or `--no-maps` to skip NPY exports. To change defaults, pass `--config path/to/config.json` with a JSON object of overrides such as `{"hysteresis_basis": "local", "gradient_tolerance": 1}`. The `--fusion` and `--threshold` flags override those fields on the command line.

### Integration

```python
from difference_detection import DifferenceConfig, DifferenceResult, detect_differences

result: DifferenceResult = detect_differences(
    preprocessed_a,
    preprocessed_b,
    config=DifferenceConfig(),
)
candidate_mask = result.binary_mask
```

**Naz:** Supply two NumPy arrays with the same nonempty `(height, width, 3)` shape, `uint8` dtype and BGR order. Use identical preprocessing and a common coordinate frame. The detector validates type, shape and dtype and leaves input buffers untouched. Channel order is a caller contract.

**Sümeyra:** In the shared coordinate frame, use `binary_mask` for region extraction and `combined_map` or individual feature maps for region-level evidence. Every spatial output has shape `(height, width)`.

| Field | Semantics |
|---|---|
| `binary_mask` | Final uint8 mask with 0 for background and 255 for accepted candidate pixels. |
| `combined_map` | Float32 fused evidence in [0,1]. |
| `feature_maps` | Float32 evidence in [0,1] under `lab`, `ssim`, `gradient` and `local_normalized`. |
| `ssim_maps` | Independently calibrated SSIM dissimilarity at each configured window, keyed by window size. Float32 in [0,1]. |
| `strong_mask` | Pixels with evidence strictly above the high threshold, encoded as 0/255 uint8. |
| `weak_mask` | All pixels strictly above the low threshold, including strong pixels, before propagation. Equal to the strong mask for single-cutoff methods. |
| `thresholds` | Method, basis and high/low cutoffs. Cutoffs are scalars or spatial arrays. |
| `diagnostics` | Elapsed detector time, feature min/mean/max, configuration, warnings and identical-input flag. Runtime varies across calls. |

### Evidence and provisional defaults

**Weighted CIELAB.** Float BGR in [0,1] is converted to CIELAB, with L* in [0,100] and signed a*/b*. The distance is the Euclidean norm of the channel differences multiplied by `(0.48, 1, 1)`. A brightness difference can still contribute, while equal-grayscale color changes can generate strong evidence from a*/b* alone.

**Multi-window SSIM.** Uniform windows of 3, 7 and 15 pixels measure local mean, variance and covariance with reflected sampling, even on singleton axes. Grayscale has data range 1, so the stabilizers are `0.01²` and `0.03²`. Dissimilarity is `(1 - clip(SSIM, -1, 1)) / 2`, preserving the distinction between zero and negative similarity. The finest active scale anchors the result. Each scale is capped at twice the finest-scale response before applying weights `(0.60, 0.30, 0.10)`. This limits the spread around tiny changes while allowing larger windows to alter supported scores. The ablation compares single-window configurations against this combination. [Original SSIM paper](https://live.ece.utexas.edu/publications/2004/zwang_ssim_ieeeip2004.pdf)

**Sobel vectors.** Unit grayscale and a 1/4 Sobel scale make a unit axis-aligned step produce a unit derivative. The norm of the vector difference responds to magnitude and direction. Additive shifts cancel in the derivatives except where clipping or other preprocessing alters local contrast. Optional symmetric nearest-vector matching within a radius of one or two pixels discounts nearby shifts and retains part of the exact residual. The default radius is zero to retain one-pixel changes. Test radius one on slightly misaligned validation pairs before enabling it.

**Local normalized intensity.** Each image is standardized using `(I - local_mean) / sqrt(local_variance + 0.035²)` in a 15-pixel reflected window, then compared by absolute difference. Box filtering computes moments efficiently. The denominator limits amplification in nearly uniform neighborhoods. The feature attenuates slowly varying offsets, and can also attenuate the interiors of large uniform edits. CIELAB provides independent evidence there.

**Normalization and fusion.** Each map uses `clip((raw - floor) / (scale - floor), 0, 1)`. These are per-feature calibration constants in raw feature units. They provide a fixed response to a fixed residual and avoid stretching nearly identical pairs. Values above the saturation point have the same normalized score.

| Feature | Raw unit | Noise floor | Saturation | Mean weight |
|---|---|---:|---:|---:|
| LAB | Weighted LAB units | 1.8 | 18 | 0.40 |
| SSIM | Half-distance from unit similarity | 0.015 | 0.27 | 0.25 |
| Gradient | Normalized Sobel vector distance | 0.045 | 0.48 | 0.18 |
| Local normalized | Regularized local standard-deviation units | 0.30 | 2.8 | 0.17 |

Mean fusion normalizes active weights. Max fusion takes the peak across active features. Hybrid fusion uses `0.4 × weighted mean + 0.6 × peak`. A zero feature weight excludes the feature from both terms. The default lets isolated, strong chromatic or structural evidence seed a detection. Feature-specific floors limit amplification of low-level residuals. Compared with plain maximum, the mean term discounts evidence supported by only one feature and can still favor structured misalignment. All values are provisional, including the relative merits of the three fusion strategies.

**Adaptive cutoffs.** Otsu uses an absolute floor and abstains on a constant map. MAD takes the larger of the floor and `median + 4.5 × 1.4826 × MAD`, capped at 1. MAD at or below `1e-6` contributes zero spread. If the global cutoff reaches or exceeds the observed maximum on a nondegenerate map with above-floor evidence, the cutoff falls back to the largest of the absolute floor, median plus one scaled MAD, and the empirical 95th percentile, capped at 1. Fallback hysteresis also floors its weak cutoff at the empirical 90th percentile. Both percentiles use the higher observed order statistic and thresholds remain strict, limiting fallback strong and weak coverage to at most 5% and 10% respectively. A tied upper plateau can still yield no seeds. Threshold metadata records the raw MAD cutoff and whether the fallback was selected. Local thresholding starts from the MAD cutoff, clips evidence at that cutoff for estimating local moments, and uses `mean + 1.5 × std` across a 31-pixel window. It clamps the local cutoff between the MAD cutoff and at most 0.12 above it. Hysteresis accepts strong pixels and weak pixels connected to them, with default 8-connectivity, MAD high cutoff, absolute high floor 0.23 and low/high ratio 0.62. Identical pairs always yield zero feature evidence and empty masks. Completely flat evidence cannot seed a detection, even when the entire image has changed uniformly.

### Evaluate real image pairs

Create `data/validation.json` with paths relative to the manifest. A ground truth is an aligned single-channel lossless image containing 0/1 or 0/255 values. Omit `ground_truth` for a runtime-only record.

```json
[
  {"image_a": "pair01/a.png", "image_b": "pair01/b.png", "ground_truth": "pair01/mask.png"},
  {"image_a": "pair02/a.png", "image_b": "pair02/b.png"}
]
```

```powershell
.\.venv\Scripts\python.exe -m evaluation.benchmark data/validation.json --ablation --output outputs/validation.json
```

The report contains per-pair runtimes and annotated pixel metrics for the detector, fixed and Otsu grayscale absolute difference, and single-window SSIM. Ablation also runs leave-one-feature-out, single SSIM scales, fusion variants and threshold variants. Use `--no-baselines` to omit comparison baselines. Detector timing excludes I/O and includes feature extraction, thresholding and diagnostic statistics. Baseline timing includes its share of grayscale conversion and shared absolute difference computation. Repeat timings after warm-up for reliable speed comparisons.

Precision is TP/(TP+FP), recall is TP/(TP+FN), F1 is 2TP/(2TP+FP+FN), IoU is TP/(TP+FP+FN), FPR is FP/(FP+TN), and FNR is FN/(FN+TP). If both masks contain no positive pixels, precision, recall, F1 and IoU are 1. If only the prediction is empty, precision is 0. Recall for empty truth is 1. Error rates with a zero denominator are 0. F1 and IoU are 0 when exactly one mask is empty.

With enough diverse annotations, optional Optuna search maximizes mean per-pair F1 on validation only. Use separate source images or scenes across validation and held-out test splits. Keep the held-out split untouched until the settings are frozen.

```powershell
.\.venv\Scripts\python.exe -m pip install optuna
.\.venv\Scripts\python.exe -m evaluation.optimize data/validation_labeled.json --trials 40 --output outputs/tuned.json
```

Pass `--config outputs/tuned.json` to the detector CLI. Score tuned settings on a separate held-out manifest with `python -m evaluation.benchmark data/test.json --config outputs/tuned.json` from the activated environment.

### Limitations and next evaluation steps

- Strong local illumination boundaries can look like real edits. LAB clipping or shadow chromaticity changes, along with contrast changes, can trigger a candidate. Rely on Naz's preprocessing and evaluate nuisance-only pairs as well as pairs with changes.
- JPEG and sensor noise can produce local evidence above the fixed floors, especially near edges in textured areas. Residual misalignment can affect all four features, even with gradient matching enabled. Small edits can fall below the calibration floors or lose strong seeds after adaptive thresholding.
- Large changes can dominate global robust statistics. Capping the local increment limits the extra suppression from local statistics, and very large or nearly uniform changes can still be missed. Window sizes are in pixels and the same settings may behave differently at very different game resolutions.
- Measure real precision, recall and IoU before favoring the hybrid or any SSIM scale. Inspect false positives on shadows and compression, and false negatives on thin, chromatic, brightness-only and border edits. Compare baselines and ablations using the same annotations. No real pairs or annotated accuracy results were available during implementation.

### Repository guide

- `difference_detection/` contains the integration API, configuration and result, feature extraction, calibration, fusion, thresholds, baseline algorithms, image I/O and debugging exports.
- `examples/run_detection.py` is the executable detector CLI.
- `evaluation/` contains mask metrics, pair manifest benchmarking, ablations and optional optimization.
- `tests/` contains deterministic numerical, validation and output-contract unit tests.
- `data/` is for manually supplied pairs and annotations. `outputs/` holds run artifacts. `requirements.txt` lists the development dependencies. `.gitignore` excludes the virtual environment, caches, temporary files, local archives, and generated outputs outside the selected delivery.

### Prepare combined puzzle images

Place the original puzzle files in `data/raw/` and run this command from the project root.

```powershell
.\.venv\Scripts\python.exe tools/split_image_pairs.py
```

Each accepted original produces `data/pairs/<filename-stem>/image_a.png`,
`image_b.png`, `preview.png`, and `crop.json`. The preview outlines both crop
rectangles on the original and shows the extracted panels. Open it to check
for slivers of border and missing edge content before using a pair.
Automatic order is left to right or top to bottom.

Automatic mode looks for a clear, mostly uniform separator at plausible panel
boundaries. It trims recognizable margins and matching thin black frames, and
requires equal-size rectangles with shared image structure. Tight seams, heavy
compression along the divider, hard-to-distinguish margins, unequal panel sizes,
and multiple plausible splits can require manual crops. The batch prints each
rejection, continues processing other images, and returns exit code 1 if any
image was rejected. It skips pairs it already saved.

For a rejected file, inspect the original at pixel scale and choose two
same-size rectangles around the picture interiors. The four integers are
`X0 Y0 X1 Y1` from the upper-left source corner. Left and top are included.
Right and bottom are excluded. For example, for a 420 × 150 source with a
20-pixel divider between two 200 × 150 pictures:

```powershell
.\.venv\Scripts\python.exe tools/split_image_pairs.py --file puzzle01.png --crop-a 0 0 200 150 --crop-b 220 0 420 150
```

Manual rectangles are taken exactly as entered. Existing output is protected.
Move an earlier result elsewhere before re-cropping the same source. Supported
inputs are decodable 8-bit PNG, JPEG, WebP, BMP and TIFF. Coordinates use the
decoded pixel orientation without applying EXIF rotation. A possible
misalignment or unverified alignment appears in the terminal and `crop.json`.
This is a diagnostic based on shared edges. PNG output uses direct pixel
slices. Pass the exported pair to Naz for preprocessing before detection.
