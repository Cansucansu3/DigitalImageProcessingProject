import cv2
import numpy as np


# ---------------------------------------------------------------
# INTERFACE (agreed with Difference Detection / Seray)
#
# Input  : diff_mask
#   - numpy array, shape (H, W)  -> single channel (grayscale)
#   - dtype uint8
#   - values: 0 = no difference, 255 = difference
#   - same H, W as the aligned game images
#
# Output : list of region dictionaries (for UI / Cansu)
#   {"id": 1, "x": .., "y": .., "width": .., "height": ..,
#    "center_x": .., "center_y": .., "area": ..}
#   x, y = top-left corner in pixels of the ORIGINAL image.
#
# V3 integration: use extract_regions(binary_mask, valid_overlap)
# (see below). Its "boxes" output is the (x, y, w, h) list that
# Cansu's app.py already uses.
# ---------------------------------------------------------------

# Default parameters for V3 masks (chosen with evaluate_v3.py on the
# seven development pairs - see region_processing/README.md).
DEFAULT_PARAMS = {
    "close_kernel_size": 11,   # elliptical closing: joins fragments of one object
    "min_fragment_area": 30,   # connected components smaller than this = noise
    "group_distance": 12,      # boxes closer than this (px) become one region
    "min_group_area": 20,      # final region needs at least this many changed px
    "border_sliver_width": 4,
}


def prepare_mask(mask):
    """Check the incoming mask and convert it to the agreed format.

    Accepts small mistakes (color image, 0/1 values, bool, float)
    and turns them into a uint8 mask with only 0 and 255.
    """
    if mask is None:
        raise ValueError("diff_mask is None (image not loaded?)")

    mask = np.asarray(mask)

    # Color (H, W, 3) -> grayscale (H, W)
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask.astype(np.uint8), cv2.COLOR_BGR2GRAY)

    if mask.ndim != 2:
        raise ValueError(f"diff_mask must be 2D, got shape {mask.shape}")

    # Anything non-zero counts as "difference" -> 255
    return np.where(mask > 0, 255, 0).astype(np.uint8)


def clean_difference_mask(mask, kernel_size=3):

    # Create a kernel
    kernel = np.ones((kernel_size, kernel_size), np.uint8)

    # Remove small noise
    opening = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    # Fill small gaps
    closing = cv2.morphologyEx(
        opening,
        cv2.MORPH_CLOSE,
        kernel
    )

    return closing


def detect_contours(mask, min_area=20):

    contours, hierarchy = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    regions = []

    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        area = cv2.contourArea(contour)

        if area > min_area:

            regions.append({
                "x": x,
                "y": y,
                "width": w,
                "height": h,
                "area": area
            })

    return regions


def _boxes_are_close(a, b, distance):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return (ax <= bx + bw + distance and
            ax + aw >= bx - distance and
            ay <= by + bh + distance and
            ay + ah >= by - distance)


def _merge_boxes(a, b):
    x1 = min(a[0], b[0])
    y1 = min(a[1], b[1])
    x2 = max(a[0] + a[2], b[0] + b[2])
    y2 = max(a[1] + a[3], b[1] + b[3])
    return [x1, y1, x2 - x1, y2 - y1]


def group_regions(regions, distance=10):
    """Merge nearby boxes. Repeats until nothing changes,
    so chains (A near B, B near C) become one group."""

    grouped = [[r["x"], r["y"], r["width"], r["height"]] for r in regions]

    changed = True
    while changed:
        changed = False
        result = []

        for box in grouped:
            for i, other in enumerate(result):
                if _boxes_are_close(box, other, distance):
                    result[i] = _merge_boxes(box, other)
                    changed = True
                    break
            else:
                result.append(box)

        grouped = result

    # Sort top-to-bottom, left-to-right so output order is stable
    grouped.sort(key=lambda b: (b[1], b[0]))
    return grouped


def process_difference_mask(diff_mask, kernel_size=3, min_area=20,
                            group_distance=10):
    """MAIN FUNCTION for integration.

    diff_mask (from Seray) -> list of region dicts (for Cansu).
    """
    mask = prepare_mask(diff_mask)
    cleaned = clean_difference_mask(mask, kernel_size)
    regions = detect_contours(cleaned, min_area)
    boxes = group_regions(regions, group_distance)

    output = []
    for i, (x, y, w, h) in enumerate(boxes, start=1):
        # area = sum of contour areas inside this group
        area = sum(r["area"] for r in regions
                   if r["x"] >= x and r["y"] >= y and
                   r["x"] + r["width"] <= x + w and
                   r["y"] + r["height"] <= y + h)
        output.append({
            "id": i,
            "x": int(x),
            "y": int(y),
            "width": int(w),
            "height": int(h),
            "center_x": int(x + w // 2),
            "center_y": int(y + h // 2),
            "area": float(area),
        })

    return output


# ---------------------------------------------------------------
# V3 PIPELINE (Seray's V3 binary mask + valid overlap -> game boxes)
# ---------------------------------------------------------------

def _prepare_valid(valid_overlap, shape):
    """Return a bool (H, W) array. None means every pixel is valid."""
    if valid_overlap is None:
        return np.ones(shape, dtype=bool)
    valid = np.asarray(valid_overlap)
    if valid.ndim == 3:
        valid = valid[:, :, 0]
    if valid.shape != shape:
        raise ValueError(f"valid_overlap shape {valid.shape} does not match mask {shape}")
    return valid > 0


def _border_zone(valid, width):
    """True for pixels within `width` of the image edge or of an invalid pixel."""
    zone = np.zeros(valid.shape, dtype=bool)
    zone[:width, :] = zone[-width:, :] = True
    zone[:, :width] = zone[:, -width:] = True
    if not valid.all():
        kernel = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
        zone |= cv2.dilate((~valid).astype(np.uint8), kernel) > 0
    return zone


def extract_regions(binary_mask, valid_overlap=None, *,
                    min_region_area=None,
                    close_kernel_size=DEFAULT_PARAMS["close_kernel_size"],
                    min_fragment_area=DEFAULT_PARAMS["min_fragment_area"],
                    group_distance=DEFAULT_PARAMS["group_distance"],
                    min_group_area=DEFAULT_PARAMS["min_group_area"],
                    border_sliver_width=DEFAULT_PARAMS["border_sliver_width"]):
    """Turn a raw binary difference mask into final, non-overlapping game regions.

    Steps:
      1. prepare_mask      -> uint8 0/255, invalid-overlap pixels removed
      2. MORPH_CLOSE       -> joins fragments of the same difference
      3. connected components -> drops tiny noise fragments (min_fragment_area)
      4. contours          -> one bounding box per remaining fragment
      5. group_regions     -> merges nearby/overlapping boxes (chains too)
      6. group filters     -> drops groups with too few changed pixels and
                              thin slivers touching the image/overlap border

    Parameters
    ----------
    binary_mask : (H, W) mask, 0 = same, non-zero = different (V3 binary_mask.png)
    valid_overlap : optional (H, W) mask, non-zero = valid pixel (valid_overlap.png)
    min_region_area : optional extra minimum (changed pixels per final region).
        The game passes its difficulty setting here (Easy 500, Mid 200, Hard 60).
        None -> only min_group_area is used.

    Returns
    -------
    dict with
      "boxes"        : list of (x, y, width, height) tuples, Image A pixels,
                       sorted top-to-bottom, left-to-right (format used by app.py)
      "regions"      : list of dicts with id, x, y, width, height,
                       center_x, center_y, pixel_area, fragments
      "cleaned_mask" : uint8 (H, W) 0/255 mask after steps 1-3
    """
    mask = prepare_mask(binary_mask)
    valid = _prepare_valid(valid_overlap, mask.shape)
    mask[~valid] = 0

    # 2. Close small gaps so pieces of one object become one component
    if close_kernel_size and close_kernel_size > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (close_kernel_size, close_kernel_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask[~valid] = 0

    # 3. Connected component analysis: remove tiny isolated fragments
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_fragment_area
    cleaned = np.where(keep[labels], 255, 0).astype(np.uint8)

    # 4. Contour detection: one box per remaining fragment
    fragments = detect_contours(cleaned, min_area=-1)

    # 5. Group nearby boxes (iterative, so chains merge too)
    boxes = group_regions(fragments, distance=group_distance)

    # 6. Measure each group and drop groups that are too small,
    #    and thin slivers along the image / valid-overlap border
    #    (alignment edge artifacts, not real differences)
    minimum = max(min_group_area, min_region_area or 0)
    border = _border_zone(valid, max(border_sliver_width, 1))
    regions = []
    for x, y, w, h in boxes:
        pixel_area = int(np.count_nonzero(cleaned[y:y + h, x:x + w]))
        if pixel_area < minimum:
            continue
        if (border_sliver_width and min(w, h) <= border_sliver_width
                and border[y:y + h, x:x + w].any()):
            continue
        inside = sum(1 for f in fragments
                     if f["x"] >= x and f["y"] >= y and
                     f["x"] + f["width"] <= x + w and f["y"] + f["height"] <= y + h)
        regions.append({"x": int(x), "y": int(y), "width": int(w), "height": int(h),
                        "pixel_area": pixel_area, "fragments": inside})

    regions.sort(key=lambda r: (r["y"], r["x"]))
    for i, r in enumerate(regions, start=1):
        r["id"] = i
        r["center_x"] = r["x"] + r["width"] // 2
        r["center_y"] = r["y"] + r["height"] // 2

    # Remove pixels of dropped groups from the cleaned mask too
    final_mask = np.zeros_like(cleaned)
    for r in regions:
        x, y, w, h = r["x"], r["y"], r["width"], r["height"]
        final_mask[y:y + h, x:x + w] = cleaned[y:y + h, x:x + w]

    return {
        "boxes": [(r["x"], r["y"], r["width"], r["height"]) for r in regions],
        "regions": regions,
        "cleaned_mask": final_mask,
    }


def find_clicked_region(regions, click_x, click_y, tolerance=5):
    """For the UI: returns the region the player clicked on, or None."""
    for r in regions:
        if (r["x"] - tolerance <= click_x <= r["x"] + r["width"] + tolerance and
                r["y"] - tolerance <= click_y <= r["y"] + r["height"] + tolerance):
            return r
    return None


def draw_regions(image, regions, color=(0, 255, 0)):
    """Returns a copy of image with region boxes drawn (for debugging)."""
    if image.ndim == 2:
        output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        output = image.copy()
    for r in regions:
        cv2.rectangle(output, (r["x"], r["y"]),
                      (r["x"] + r["width"] - 1, r["y"] + r["height"] - 1),
                      color, 2)
    return output


if __name__ == "__main__":

    mask = np.zeros((200, 200), dtype=np.uint8)

    # Create nearby difference regions
    cv2.rectangle(mask, (50, 50), (70, 70), 255, -1)
    cv2.rectangle(mask, (80, 50), (100, 70), 255, -1)

    # Create a separate region
    cv2.rectangle(mask, (140, 120), (170, 150), 255, -1)

    regions = process_difference_mask(mask)

    print("Found regions:", len(regions))
    for r in regions:
        print(r)

    picture = draw_regions(mask, regions)
    try:
        cv2.imshow("Regions", picture)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except cv2.error:
        # opencv-python-headless (team requirements) has no GUI: save instead
        cv2.imwrite("region_demo.png", picture)
        print("No GUI available - saved region_demo.png")
