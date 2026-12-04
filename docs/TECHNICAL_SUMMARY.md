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

Start with a curated pair in the application, then upload a separate same-size PNG pair to demonstrate live processing. Use the analysis tab to inspect the difference mask and region results. Use the identical pair to demonstrate the empty-result guard. Before submitting, confirm course-specific deliverables, network or offline presentation requirements, and the exact tested Git commit with the team.
