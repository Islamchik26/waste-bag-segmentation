"""Model explorer logic, independent of the UI: weight download, cached model loading, drawing.

Weights come from the Hugging Face Hub repo `WEIGHTS_REPO` (`<model>/best.pt`), or from a local folder
`WEIGHTS_DIR` when it is set (same layout, or a training runs folder). Models load on first use and stay
in memory.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wastebags import CLASS_NAMES
from wastebags.config import find_weights
from wastebags.model_info import describe
from wastebags.predict import (
    MODEL_SPECS,
    Prediction,
    Segmenter,
    TwoStagePredictor,
    WholePhotoClassifier,
    load_predictor,
)
from wastebags.visualize import CLASS_RGB, overlay

WEIGHTS_REPO = os.environ.get("WEIGHTS_REPO", "Islamchik26/waste-bag-models")
WEIGHTS_DIR = os.environ.get("WEIGHTS_DIR")
DETECTOR = "yolo11s-seg"  # finds the bags for the per-bag classifiers, as in the pipeline test

SEGMENTERS = [n for n, s in MODEL_SPECS.items() if s["kind"] in ("yolo", "maskrcnn")]
ARCHS = [s["arch"] for s in MODEL_SPECS.values() if s["kind"] == "whole"]
SHORT = [c.split("_")[0] for c in CLASS_NAMES]  # food, general, recyclable

_cache: dict[str, Any] = {}
_lock = threading.Lock()


def weights_path(name: str) -> Path:
    if WEIGHTS_DIR:
        return find_weights(WEIGHTS_DIR, name)
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(WEIGHTS_REPO, f"{name}/best.pt"))


def get_model(name: str) -> Segmenter | WholePhotoClassifier:
    """Segmentation model or whole-photo classifier, loaded once."""
    with _lock:
        if name not in _cache:
            _cache[name] = load_predictor(name, weights_path(name))
        return _cache[name]


def get_two_stage(arch: str) -> TwoStagePredictor:
    """YOLO11s-seg + the crop classifier of `arch`, loaded once."""
    detector = get_model(DETECTOR)
    key = f"two_stage:{arch}"
    with _lock:
        if key not in _cache:
            _cache[key] = TwoStagePredictor(detector, f"crop_{arch}", weights_path(f"crop_{arch}"))
        return _cache[key]


def title(name: str) -> str:
    """Display name of a model key; per-bag keys look like `two_stage:<arch>`."""
    if name.startswith("two_stage:"):
        return f"YOLO11s-seg + {MODEL_SPECS['crop_' + name.split(':', 1)[1]]['title']}"
    return MODEL_SPECS[name]["title"]


def info(name: str) -> str:
    """Scores of a model key on the test split."""
    if name.startswith("two_stage:"):
        return describe("crop_" + name.split(":", 1)[1])
    return describe(name)


def run(name: str, image: Image.Image, conf: float = 0.25) -> Prediction:
    """Prediction of any model key: segmenter, whole-photo classifier or `two_stage:<arch>`."""
    if name.startswith("two_stage:"):
        return get_two_stage(name.split(":", 1)[1]).predict(image, conf)
    model = get_model(name)
    return model.predict(image, conf) if isinstance(model, Segmenter) else model.predict(image)


def draw(pred: Prediction) -> np.ndarray:
    """Masks with class and score for bag predictions; a label banner for whole-photo predictions."""
    img = np.array(pred.image)
    if pred.image_proba is not None:
        return banner(img, pred.image_label, max(pred.image_proba))
    texts = [f"{SHORT[b.label]} {b.score:.2f}" for b in pred.bags]
    return overlay(img, [b.mask for b in pred.bags], [b.label for b in pred.bags], texts)


def banner(img: np.ndarray, label: int, score: float) -> np.ndarray:
    """Write one photo label across the top of the image."""
    im = Image.fromarray(img)
    h = max(28, im.height // 14)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, h], fill=CLASS_RGB[label])
    font = ImageFont.load_default(size=int(h * 0.6))
    text = f"whole photo: {CLASS_NAMES[label]}  {score:.2f}"
    d.text((h // 3, h // 2), text, fill="white", font=font, anchor="lm")
    return np.array(im)


def bag_rows(pred: Prediction) -> list[list[Any]]:
    """One table row per bag: number, class, score, mask area in pixels."""
    return [
        [i + 1, CLASS_NAMES[b.label], round(b.score, 3), int(b.mask.sum()) if b.mask is not None else None]
        for i, b in enumerate(sorted(pred.bags, key=lambda b: -b.score))
    ]


def summary(name: str, pred: Prediction) -> list[Any]:
    """One comparison row: model, photo label, bags per class, time."""
    counts = pred.counts()
    bags = ", ".join(f"{counts[c]} {s}" for c, s in zip(CLASS_NAMES, SHORT, strict=True))
    if pred.image_proba is not None:  # whole-photo classifiers do not find bags
        bags = "-"
    label = CLASS_NAMES[pred.image_label] if pred.image_label >= 0 else "no bag found"
    return [title(name), label, bags, round(pred.ms)]
