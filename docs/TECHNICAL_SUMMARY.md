# Technical project summary

This is a technical summary for the team. Course submission requirements were unavailable in the repository and this document has not been verified against an instructor rubric.

## System and preservation

The final Streamlit application runs ORB/RANSAC homography or ECC affine registration, followed by lightness correction in valid overlap. Pixels outside that overlap do not participate in the R166 LAB matching or thresholding. R166 uses weights (0.5, 1.0, 1.0), radius 3, and a strict cutoff above the larger of 16.25 LAB units and 1.15 times Otsu. The game sends the resulting uint8 0/255 mask and overlap into Sümeyra's region processing. The region module uses its published standalone defaults at every difficulty. The previous gameplay path added a 60, 200, or 500 changed-pixel floor depending on difficulty, which discarded genuine small targets. Preserved historical files include the V1/V2/V3 outputs, annotations, team history and V3 handoff.

## Development evaluation

Seven development pairs have 45 annotated differences. A proposed box is assigned to the annotation with the greatest overlap when at least 10% of the predicted box overlaps it. Extra predictions assigned to the same annotation count as duplicate false positives. Unmatched annotations count as false negatives. The identical control has no boxes and is excluded from aggregate recall. Bounding boxes do not support pixel-level precision or IoU. Mask-level evaluation for R166 with separate fragment rules found 44/45 annotated differences and 300 unsupported fragments. Fragment and gameplay-box counts use different definitions.

| Pair | Old Hard TP / FP / FN | Final TP / FP / FN | Old / final latency (ms) |
| --- | ---: | ---: | ---: |
| Bird | 4 / 1 / 1 | 5 / 1 / 0 | 68.8 / 69.4 |
| Park | 4 / 2 / 1 | 5 / 0 / 0 | 92.2 / 101.3 |
| Big Ben | 4 / 1 / 1 | 5 / 1 / 0 | 673.0 / 714.1 |
| Harbor | 2 / 1 / 1 | 3 / 1 / 0 | 166.0 / 280.8 |
| Dollhouse | 7 / 9 / 8 | 13 / 2 / 2 | 194.8 / 257.3 |
| Beach | 2 / 3 / 2 | 3 / 1 / 1 | 321.2 / 406.1 |
| Underwater | 8 / 2 / 0 | 8 / 0 / 0 | 365.4 / 491.8 |
| Identical control | 0 / 0 / 0 | 0 / 0 / 0 | 0.6 / 1.7 |

Latency is the local median of five warmed backend calls per pair, including preprocessing, detection and region extraction. It excludes image decoding and browser rendering. The timings are indicative and include machine load.

| Path | TP | FP | FN | Precision | Recall | Micro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior active Hard | 31 | 19 | 14 | .620 | .689 | .653 |
| Prior active Medium | 21 | 6 | 24 | .778 | .467 | .583 |
| Prior active Easy | 11 | 3 | 34 | .786 | .244 | .373 |
| Historical Sümeyra live Hard patch | 34 | 5 | 11 | .872 | .756 | .810 |
| Final, all difficulties | 42 | 6 | 3 | .875 | .933 | .903 |

Final missed labels are Dollhouse 04 and 11 and Beach 02. Bird retains one duplicate target. The crab annotation in Underwater is partial. Mountain Forest is archived and remains an unscored alignment challenge. The active pipeline returned four proposals for its raw pair. The Bakery archive contains processed artifacts, and no raw gameplay pair for it was available at the recorded game data path. No independent unseen pair with verified annotations was available. Demonstration and development scores do not estimate independent accuracy.

## Demonstration and handoff

Start with a curated pair in the application, then upload a separate pair of corresponding PNGs with similar aspect ratios to demonstrate live processing. Use the analysis tab to inspect the difference mask and region results. Use the identical pair to demonstrate the empty-result guard. Before submitting, confirm course-specific deliverables, network or offline presentation requirements, and the exact tested Git commit with the team.

## Progressive Feature-Based Hint Generation Using Classical Digital Image Processing

`integration/hint_system.py` separates visual evidence, classification, clue text, and immutable per-round progression. `app.py` caches the feature table alongside the detector result. The shared game canvas renders normalized rectangles with pointer events disabled. The first two stages leave the canvas unmarked. The third stage uses per-member rectangles, padded by at least 8% of each image axis or 40% of the box extent and clipped to the image. It leaves scoring, masks, boxes and hitboxes unchanged.

A 3 by 3 grid uses normalized box centers. Grouped sites spanning cells use a row, column, or multi-area description. Size uses the union of valid, changed R166 pixels inside member boxes, divided by total image area. The size bands are <0.1%, 0.1% to <0.5%, 0.5% to 2%, and >2%. This avoids counting the gap in a displacement or double-counting overlapping boxes.

OpenCV float CIELAB conversion uses normalized BGR and LAB units with L in 0?100. Chroma is the median of hypot(delta a, delta b). Lightness is the median absolute delta L, with the signed median and fraction of pixels agreeing in sign also recorded. Canny runs on the full lightness image in 8-bit form at thresholds 40/100. Symmetric unmatched edge fraction uses a one-pixel tolerance, a two-pixel neighborhood of the changed pixels, and excludes a three-pixel band next to invalid warp support. Both edge densities are recorded. Full-image processing avoids creating Canny edges at crop borders.

The rule requires at least 16 changed pixels before producing a specific clue. It first recognizes pairs accepted by the existing reciprocal appearance-and-shape correspondence. For other targets it uses the following rules in order:

1. Color when median chroma is at least 12 LAB units and at least 1.5 times the lightness median, with quiet edges.
2. Shape or structure when at least 12 edges are sampled (combined count) and at least 48% remain unmatched.
3. Brightness when median absolute lightness is at least 12 units and at least 1.5 times chroma, with 80% sign agreement and quiet edges.
4. General visual difference otherwise. Quiet edges mean fewer than 12 sampled edges or no more than 32% unmatched.

The minimum support and dominance margin prevent a few pixels or comparable chromatic and lightness changes from triggering a specific clue. The mismatch gap allows uncertain structure to fall back. The thresholds are interpretable presentation heuristics. They were not optimized against annotations. Canny evidence does not establish object insertion or removal. Brightness direction describes aligned, corrected B relative to A. Hints describe detected candidates, which may include false positives. No semantic object names are inferred.

Verified dynamic Stage 2 examples:

- Bird, grouped sites: "A small detail may have changed its position in the bottom-right area."
- Harbor: "Look for a medium-sized color change in the middle-left area."
- Big Ben: "Look in the center for a very small detail that appears brighter in Image B."
- Park: "Look for a medium-sized change in shape or structure in the center."

The seven real development pairs were reviewed against their actual image regions. Synthetic controls cover color, lightness, structure, tiny and invalid regions, displacement and conservative fallbacks. The identical control had no hint features. Local cached-stage feature extraction cost was measured separately as the median of five warmed calls per pair. It ranged from about 6 to 27 ms for the seven pairs, with no image processing on each request. The pipeline retained identical V3 masks for all eight cases, scientific F1 0.903 and logical-target F1 0.913. These are prior development-set detection metrics, not independent evidence of hint quality or generalization.

## Dimension normalization

A direct stretch was rejected because it changes the input geometry. Cropping to a common size would discard valid content. Instead the game aspect-fits B inside A, adds edge-replicated padding for registration only, and composes the fitted transform with the existing ORB/ECC transform. The fitted transform uses pixel-center resize offsets. The validity mask requires full support in both source images through their complete sampling paths. Low-overlap and unreliable registrations still fail explicitly. Original uploads remain intact.

Initial tests of fitting and registration alone produced spurious mask pixels on a one-pixel unchanged line. The final unequal-size path projects a separate copy of A through B's native grid and applies the same return sampling chain as B. The game displays the original A in the same coordinate frame. In the regression scenes, same-content variants of 710x470 at 707x471, 717x464, 355x235 and 1420x940 produced zero mask pixels. An added chromatic one-pixel line and a larger color edit remained detectable at 707x471. Fine structures that are lost entirely at the lower native resolution cannot be recovered. Extremely different framing or sampling characteristics can still cause residuals or a registration failure.

All eight equal-sized release masks were pixel-identical and both development metrics remained unchanged. The tested Chrome upload used a controlled 710x470 / 707x471 pair, with equal panels and working clicks on both images at desktop and mobile widths.

## Adjustable region processing

The sidebar exposes two processing parameters before a round. Morphological closing uses an odd kernel size from 1 to 21 (default 11, where a value of 1 skips closing). The minimum 8-connected-component area accepts an integer from 1 to 500 pixels (default 30). The selected values are part of the analysis cache key and the round identity. Adjustments regenerate the cleaned mask, region proposals, logical targets and hint features, while keeping preprocessing and the raw R166 distance and binary masks independent. Controls lock during play, and the reset button restores both defaults.

With the other value held at its default, a 5-by-5 closing kernel changed Dollhouse from 15 to 13 region proposals, and a minimum area of 60 changed it from 15 to 11. This demonstrates parameter effects on development data. It does not establish improved accuracy. All published scientific and gameplay metrics use the defaults.
