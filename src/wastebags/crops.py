"""Crop extraction for the crop-based classifier.

Every bag becomes one classification example: its box plus a margin (10 % of the box size by
default), clipped to the image. Training and the annotation-based test use the annotated boxes;
the two-stage pipeline uses the detector's boxes with the same margin.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

Box = tuple[int, int, int, int]  # x0, y0, x1, y1 in pixels
Crop = dict[str, Any]


def crop_box(x0: float, y0: float, x1: float, y1: float, img_w: int, img_h: int, pad: float) -> Box:
    """Grow the box `(x0, y0, x1, y1)` by `pad` x its width/height on each side and clip it to the image."""
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    return (max(0, int(x0 - px)), max(0, int(y0 - py)), min(img_w, int(x1 + px)), min(img_h, int(y1 + py)))


def make_crops(recs: Sequence[dict[str, Any]], pad: float = 0.10, min_size: int = 16) -> list[Crop]:
    """One crop per annotated bag; bags smaller than `min_size` px (width or height) are skipped.

    Each crop: `img` (index into `recs`), `path`, `box`, `label` (class index), `area` (polygon area).
    """
    crops = []
    for i, r in enumerate(recs):
        for a in r["anns"]:
            x, y, w, h = a["bbox"]
            if w < min_size or h < min_size:
                continue
            crops.append(
                dict(
                    img=i,
                    path=r["path"],
                    box=crop_box(x, y, x + w, y + h, r["w"], r["h"], pad),
                    label=a["cat"],
                    area=a["area"],
                )
            )
    return crops


def detection_crop_box(xyxy: Sequence[float], img_w: int, img_h: int, pad: float = 0.10) -> Box:
    """Crop box for a detected bag; degenerate boxes become a 2 x 2 px crop so the classifier still runs."""
    x0, y0, x1, y1 = (float(v) for v in xyxy)
    box = crop_box(x0, y0, x1, y1, img_w, img_h, pad)
    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
        box = (int(x0), int(y0), int(x0) + 2, int(y0) + 2)
    return box
