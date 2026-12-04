"""Presentation and click handling for the two Image A-coordinate game panels."""

from dataclasses import dataclass
from math import hypot, isfinite


@dataclass(frozen=True)
class PanelClick:
    x: float
    y: float
    width: float
    height: float

    @classmethod
    def from_event(cls, event):
        """Read browser measurements in CSS pixels. Ignore invalid events."""
        if not isinstance(event, dict) or event.get("side") not in ("a", "b"):
            return None
        fields = [event.get(key) for key in ("x", "y", "width", "height")]
        if any(type(value) not in (int, float) or not isfinite(value) for value in fields):
            return None
        x, y, width, height = fields
        if not (0 <= x < width and 0 <= y < height):
            return None
        return cls(x, y, width, height)

    def canonical(self, shape):
        """Both displayed images were already registered to A; scale each axis once."""
        height, width = shape[:2]
        return self.x * width / self.width, self.y * height / self.height


def hit_region(event, shape, boxes):
    """Find one region in CSS space, with padding independent of scientific boxes.

    Exact or nearest rectangle edges take priority, then nearest center, then
    stable region index. Small boxes get at least a 30–36 CSS px target.
    """
    click = PanelClick.from_event(event)
    if click is None:
        return None
    x, y = click.canonical(shape)
    height, width = shape[:2]
    sx, sy = click.width / width, click.height / height
    minimum = min(36.0, max(30.0, click.width * 0.10))
    candidates = []
    for index, (bx, by, bw, bh) in enumerate(boxes):
        projected_w, projected_h = bw * sx, bh * sy
        padding = min(12.0, max(4.0, min(projected_w, projected_h) * 0.20))
        pad_x = max(padding, (minimum - projected_w) / 2)
        pad_y = max(padding, (minimum - projected_h) / 2)
        dx = max(bx - x, 0, x - bx - bw) * sx
        dy = max(by - y, 0, y - by - bh) * sy
        if (dx / pad_x) ** 2 + (dy / pad_y) ** 2 <= 1:
            center = hypot((x - bx - bw / 2) * sx, (y - by - bh / 2) * sy)
            candidates.append((hypot(dx, dy), center, index))
    return min(candidates)[2] if candidates else None


def score_click(event, shape, boxes, found, score, *, hit_points, miss_penalty, target_ids=None):
    """Resolve gameplay identically for either panel using shared region IDs."""
    if PanelClick.from_event(event) is None:
        return found, score, "ignored"
    index = hit_region(event, shape, boxes)
    if index is None:
        return found, max(0, score - miss_penalty), "miss"
    index = index if target_ids is None else target_ids[index]
    if index in found:
        return found, score, "duplicate"
    return found | {index}, score + hit_points, "found"


def feedback_markers(boxes, found, reveal, shape, *, target_ids=None):
    """Presentation only: normalized circles with a browser-side CSS size clamp."""
    height, width = shape[:2]
    if target_ids is None:
        target_ids = range(len(boxes))
    return [
        {
            "id": index,
            "target_id": target_id,
            "x": 100 * (x + w / 2) / width,
            "y": 100 * (y + h / 2) / height,
            "diameter": 100 * hypot(w, h) / width,
            "kind": "found" if target_id in found else "missed",
        }
        for index, ((x, y, w, h), target_id) in enumerate(zip(boxes, target_ids))
        if target_id in found or reveal
    ]
