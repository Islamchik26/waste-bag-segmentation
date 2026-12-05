"""One inference interface for every trained model (used by the demo app).

    predictor = load_predictor("yolo11s-seg", "weights/yolo11s-seg.pt")
    result = predictor.predict(Image.open("photo.jpg"))

Every predictor standardizes the photo exactly like the training data (EXIF orientation, RGB,
long side <= 1024 px) and returns a `Prediction`: the bags it found (box, mask, class, score) and,
for whole-photo classifiers, one label with class probabilities.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import CLASS_NAMES
from .data import standardize_image
from .evaluate import image_label_from_bags
from .models import (
    classifier_proba,
    load_classifier,
    load_maskrcnn,
    maskrcnn_predict,
    yolo_predict,
)
from .pipeline import filter_detections, relabel_with_classifier

MAX_SIDE = 1024

# name -> how to load it. Segmentation runs keep the image size they were trained at.
MODEL_SPECS: dict[str, dict[str, Any]] = {
    "yolo11n-seg": dict(kind="yolo", imgsz=640, title="YOLO11n-seg"),
    "yolo11s-seg": dict(kind="yolo", imgsz=640, title="YOLO11s-seg"),
    "maskrcnn_r50fpn": dict(kind="maskrcnn", title="Mask R-CNN R50-FPN"),
    "yolo11s_100ep": dict(kind="yolo", imgsz=640, title="YOLO11s-seg, 100 epochs (tuned)"),
    "yolo11s_1024px": dict(kind="yolo", imgsz=1024, title="YOLO11s-seg, 1024 px (tuned)"),
    "yolo11m_640px": dict(kind="yolo", imgsz=640, title="YOLO11m-seg (tuned)"),
    "maskrcnn_30ep": dict(kind="maskrcnn", title="Mask R-CNN, 30 epochs (tuned)"),
    "resnet50": dict(kind="whole", arch="resnet50", title="ResNet-50 (whole photo)"),
    "efficientnet_b0": dict(kind="whole", arch="efficientnet_b0", title="EfficientNet-B0 (whole photo)"),
    "convnext_tiny": dict(kind="whole", arch="convnext_tiny", title="ConvNeXt-Tiny (whole photo)"),
    "crop_resnet50": dict(kind="crop", arch="resnet50", title="ResNet-50 (per bag)"),
    "crop_efficientnet_b0": dict(kind="crop", arch="efficientnet_b0", title="EfficientNet-B0 (per bag)"),
    "crop_convnext_tiny": dict(kind="crop", arch="convnext_tiny", title="ConvNeXt-Tiny (per bag)"),
}


@dataclass
class Bag:
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in the standardized image
    label: int
    score: float
    mask: np.ndarray | None = None  # H x W bool
    proba: list[float] | None = None  # crop-classifier class probabilities


@dataclass
class Prediction:
    image: Image.Image  # the standardized photo all coordinates refer to
    bags: list[Bag] = field(default_factory=list)
    image_label: int = -1  # class of the largest bag, or the whole-photo classifier's answer
    image_proba: list[float] | None = None  # whole-photo classifiers only
    ms: float = 0.0  # wall time of the model call

    def counts(self, class_names: Sequence[str] = CLASS_NAMES) -> dict[str, int]:
        return {c: sum(b.label == i for b in self.bags) for i, c in enumerate(class_names)}


def _to_prediction(img: Image.Image, det: dict[str, Any], ms: float) -> Prediction:
    bags = [
        Bag(
            box=tuple(float(v) for v in det["boxes"][j]),
            label=int(det["labels"][j]),
            score=float(det["scores"][j]),
            mask=det["masks"][j],
            proba=[float(p) for p in det["proba"][j]] if "proba" in det else None,
        )
        for j in range(len(det["scores"]))
    ]
    label = image_label_from_bags([b.mask.sum() for b in bags], [b.label for b in bags])
    return Prediction(image=img, bags=bags, image_label=label, ms=ms)


class Segmenter:
    """YOLO11-seg or Mask R-CNN: masks, classes and scores for every bag."""

    def __init__(self, name: str, weights: str | Path, device: str = "cpu") -> None:
        self.name, self.spec, self.device = name, MODEL_SPECS[name], device
        if self.spec["kind"] == "yolo":
            from ultralytics import YOLO

            self.model = YOLO(str(weights))
        else:
            self.model = load_maskrcnn(weights, len(CLASS_NAMES), device)

    def detect(self, img: Image.Image, conf: float = 0.25, nms_iou: float = 0.6) -> dict[str, Any]:
        """Filtered detections (score >= conf, one box per bag) on an already standardized image."""
        if (
            self.spec["kind"] == "yolo"
        ):  # low threshold here, `conf` is applied below (as in the pipeline test)
            raw, _ = yolo_predict(
                self.model,
                [img],
                imgsz=self.spec["imgsz"],
                conf=0.001,
                iou=0.6,
                max_det=20,
                device=self.device,
            )
        else:
            raw, _ = maskrcnn_predict(self.model, [img], self.device)
        return filter_detections(raw[0], conf, nms_iou)

    def predict(self, image: Image.Image, conf: float = 0.25) -> Prediction:
        img = standardize_image(image, MAX_SIDE)
        t0 = time.time()
        det = self.detect(img, conf)
        return _to_prediction(img, det, (time.time() - t0) * 1000)


class WholePhotoClassifier:
    """One label per photo (the course baseline)."""

    def __init__(self, name: str, weights: str | Path, device: str = "cpu") -> None:
        self.name, self.spec, self.device = name, MODEL_SPECS[name], device
        self.model = load_classifier(self.spec["arch"], weights, len(CLASS_NAMES), device)

    def predict(self, image: Image.Image) -> Prediction:
        img = standardize_image(image, MAX_SIDE)
        t0 = time.time()
        proba, _ = classifier_proba(self.model, [{"image": img}], device=self.device)
        return Prediction(
            image=img,
            image_label=int(proba[0].argmax()),
            image_proba=[float(p) for p in proba[0]],
            ms=(time.time() - t0) * 1000,
        )


class TwoStagePredictor:
    """A segmenter finds the bags, a crop classifier labels each one."""

    def __init__(
        self, detector: Segmenter, crop_name: str, crop_weights: str | Path, pad: float = 0.10
    ) -> None:
        self.detector, self.pad, self.name = detector, pad, f"{detector.name} + {crop_name}"
        spec = MODEL_SPECS[crop_name]
        if spec["kind"] != "crop":
            raise ValueError(f"{crop_name} is not a crop classifier")
        self.classifier = load_classifier(spec["arch"], crop_weights, len(CLASS_NAMES), detector.device)

    def predict(self, image: Image.Image, conf: float = 0.25) -> Prediction:
        img = standardize_image(image, MAX_SIDE)
        t0 = time.time()
        det = self.detector.detect(img, conf)
        det = relabel_with_classifier(self.classifier, [img], [det], self.pad, device=self.detector.device)[0]
        return _to_prediction(img, det, (time.time() - t0) * 1000)


def load_predictor(name: str, weights: str | Path, device: str = "cpu") -> Segmenter | WholePhotoClassifier:
    """Load a segmentation model or whole-photo classifier by name (see MODEL_SPECS)."""
    kind = MODEL_SPECS[name]["kind"]
    if kind in ("yolo", "maskrcnn"):
        return Segmenter(name, weights, device)
    if kind == "whole":
        return WholePhotoClassifier(name, weights, device)
    raise ValueError(f"{name} is a crop classifier: wrap a detector with TwoStagePredictor")
