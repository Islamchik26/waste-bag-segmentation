"""Two-stage pipeline: a YOLO11-seg model finds the bags, a crop classifier labels each one.

Stage 1 keeps detections with confidence >= `det_conf` and merges duplicates of the same bag with
class-agnostic NMS (YOLO can return one box per class for one bag). Stage 2 cuts every detected
bag out (box + the training margin) and replaces its class with the crop classifier's answer; the
new score is detector confidence x classifier confidence. No annotations are used.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn

from .crops import detection_crop_box
from .models import classifier_proba

Detections = dict[str, Any]
ImageSource = Image.Image | str | Path


def _empty(n_classes: int | None = None) -> Detections:
    d: Detections = dict(boxes=np.zeros((0, 4)), scores=np.zeros(0), labels=np.zeros(0, int), masks=[])
    if n_classes is not None:
        d["proba"] = np.zeros((0, n_classes))
    return d


def filter_detections(det: Detections, conf: float = 0.25, nms_iou: float = 0.6) -> Detections:
    """Keep detections with score >= `conf`, then one box per bag (class-agnostic NMS)."""
    from torchvision.ops import nms

    if len(det["scores"]) == 0:
        return _empty()
    keep = np.asarray(det["scores"]) >= conf
    boxes = torch.tensor(np.asarray(det["boxes"])[keep], dtype=torch.float32)
    scores = torch.tensor(np.asarray(det["scores"])[keep], dtype=torch.float32)
    k = nms(boxes, scores, nms_iou).numpy() if len(boxes) else np.zeros(0, int)
    idx = np.where(keep)[0][k]
    return dict(
        boxes=np.asarray(det["boxes"])[idx],
        scores=np.asarray(det["scores"])[idx],
        labels=np.asarray(det["labels"])[idx],
        masks=[det["masks"][j] for j in idx],
    )


def relabel_with_classifier(
    classifier: nn.Module,
    images: Sequence[ImageSource],
    dets: Sequence[Detections],
    pad: float = 0.10,
    img_size: int = 224,
    device: str = "cpu",
) -> list[Detections]:
    """Replace each detection's class with the crop classifier's prediction.

    Returns new detections with `labels` = classifier class, `scores` = detector x classifier
    confidence and `proba` = the classifier's class probabilities per bag.
    """
    items, owner = [], []
    for i, (src, d) in enumerate(zip(images, dets, strict=True)):
        img = src if isinstance(src, Image.Image) else Image.open(src)
        w, h = img.size
        for xyxy in d["boxes"]:
            item = {"image": img} if isinstance(src, Image.Image) else {"path": str(src)}
            items.append(dict(item, box=detection_crop_box(xyxy, w, h, pad), label=0))
            owner.append(i)
    proba, _ = classifier_proba(classifier, items, img_size, device)
    owner_arr = np.asarray(owner, dtype=int)
    out = []
    for i, d in enumerate(dets):
        p = proba[owner_arr == i]
        if len(p) == 0:
            out.append(_empty(proba.shape[1]))
            continue
        out.append(
            dict(
                boxes=d["boxes"],
                masks=d["masks"],
                labels=p.argmax(1),
                scores=np.asarray(d["scores"]) * p.max(1),
                proba=p,
            )
        )
    return out
