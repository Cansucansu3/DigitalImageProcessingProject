# Region Processing (Sümeyra)

Turns Seray's V3 binary difference mask into the final clickable regions for the game.

```
binary_mask (V3) + valid_overlap
   -> remove invalid-overlap pixels
   -> MORPH_CLOSE (11x11 ellipse)         joins fragments of one object
   -> connected components (>= 30 px)     removes noise fragments
   -> contours -> bounding boxes
   -> iterative box grouping (12 px)      merges nearby / chained / overlapping boxes
   -> group filters                        >= 20 changed px, no thin border slivers
   -> boxes (x, y, w, h), sorted, never overlapping
```

Seray's detector and parameters are not changed. Her handoff folder is only read.

## Interface

```python
from region_processing import extract_regions

out = extract_regions(binary_mask, valid_overlap, min_region_area=None)
out["boxes"]         # [(x, y, width, height), ...]  -> what app.py uses
out["regions"]       # [{"id", "x", "y", "width", "height", "center_x", "center_y",
                     #   "pixel_area", "fragments"}, ...]
out["cleaned_mask"]  # uint8 (H, W), 0/255
```

| Input | Format |
|---|---|
| `binary_mask` | (H, W), uint8 0/255 (bool, 0/1 and 3-channel are converted) |
| `valid_overlap` | (H, W), non-zero = valid; `None` = all valid |
| `min_region_area` | optional extra minimum per final region (the game's difficulty `min_area`) |

Coordinates are Image A pixels: `x, y` is the top-left corner and the end is exclusive. This is the same
convention as `app.py`'s hit test `bx <= x < bx + bw`. Boxes are sorted by (y, x).

## Integration into the team repository (for Tuğba)

1. The `region_processing/` folder sits at the repository root, next to `dip_project/` and
   `difference_detection/`. This branch adds files only and changes no existing file.
2. To switch the game to this module, replace `integration/gameplay.py` with `region_processing/integration_patch/gameplay.py`.
   Only the region step changed: Cansu's lines 45-62 (5x5 close + components) are replaced by
   `extract_regions(...)`. `gameplay_original.py` is her unchanged version, for comparison.
   The return value keeps every key, `boxes` keeps the same format, and a `regions` key is added.
   `close_kernel_size` now defaults to `None` (module default 11). `app.py` needs no change.
3. Check with `python region_processing/test_full_pipeline.py`

## How to run (from the repository root)

```
python -m pytest -q region_processing                  # 24 unit + regression tests
python region_processing/evaluate_v3.py                # evaluation on outputs/sumeyra_handoff_v3
python region_processing/test_full_pipeline.py         # raw images -> Naz -> Seray V3 -> regions
```

In the repository, `evaluate_v3.py` uses Seray's `evaluation/region_metrics.py` directly. The generated
results go to `outputs/region_processing_v3/`, which `.gitignore` already excludes.

`evaluate_v3.py` writes to `outputs/region_processing_v3/`. For each pair it saves
`cleaned_mask.png`, `regions.json` and `boxes_overlay.png` (blue = ground truth, red = our boxes).
It also writes `evaluation_per_pair.csv` and `evaluation_summary.json`.

## Results (V3 handoff, 7 annotated development pairs, 45 regions)

Box metric: a box is assigned to the ground-truth box it overlaps most (at least 10% of the box).
A second box on an already-found difference counts as a false positive (duplicate).

| Pair | Found | FP boxes | F1 |
|---|---|---|---|
| Bird | 5/5 | 1 (duplicate) | 0.91 |
| Park | 5/5 | 0 | 1.00 |
| Big Ben | 5/5 | 1 | 0.91 |
| Harbor | 3/3 | 1 | 0.86 |
| Dollhouse | 13/15 | 2 | 0.87 |
| Beach | 3/4 | 1 | 0.75 |
| Underwater | 8/8 | 0 | 1.00 |
| **Total** | **42/45** | **6** | **0.903** (precision 0.875, recall 0.933) |
| Identical control | 0 boxes | | |

Seray's own metric (`matched_regions`, 8 px / 1%) on the cleaned mask: unsupported fragments go from
300 to 12, and hits go from 44 to 43.

Leave-one-pair-out estimate (parameters chosen on 6 pairs, tested on the 7th): **F1 0.795**
(35/45 found, 8 FP). This is the more realistic expectation for new images.

With the game's difficulty filter (`min_region_area` from `app.py`):

| Difficulty | min area | Found | FP boxes | F1 |
|---|---|---|---|---|
| Hard | 60 | 34/45 | 5 | 0.810 |
| Medium | 200 | 25/45 | 1 | 0.704 |
| Easy | 500 | 15/45 | 0 | 0.500 |

For comparison, the previous region step in `gameplay.py` at Hard (60) found 31/45 with 19 FP boxes (F1 0.653).

End-to-end (raw images -> Naz -> Seray V3 -> this module, Hard 60): the masks generated live are
identical to the handoff masks (0 px difference), and the results are the same: 34/45, 5 FP.

## Known limitations

- **Beach difference-02** is missed: the V3 mask has only a 13-pixel blob there. Its size and LAB
  strength look like noise, so no rule keeps it without also keeping noise.
- **Dollhouse 04 and 11** are missed because they touch neighbouring differences (03 and 09) and are
  merged into one box. Boxes must not overlap for clicks to be unambiguous.
- **Bird**: the worm is split into two boxes (1 duplicate).
- The game's `min_area` (60/200/500) removes small real differences (for example Bird-03 and
  Big Ben-03 at 60). That is a game-design choice in `app.py`. For Hard, a lower value such as 20
  keeps all of them.
- Parameters were chosen on the same 7 development pairs they are evaluated on. There is no
  independent test set yet.
