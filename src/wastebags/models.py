"""Model builders, weight loading and batch inference (YOLO11-seg, Mask R-CNN, image classifiers).

Inputs are *items*: dicts with either `path` or an in-memory `image` (PIL), an optional crop `box`
(x0, y0, x1, y1) and a `label`. Whole-photo classifiers use items without a box, crop classifiers
items with a box, so one dataset class and one inference function serve both.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .data import rasterize

Detections = dict[str, Any]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


# ----------------------------------------------------------------------------- classifiers
def train_transform(size: int = 224) -> T.Compose:
    return T.Compose(
        [
            T.RandomResizedCrop(size, scale=(0.5, 1.0)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.2, 0.2, 0.2, 0.02),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def eval_transform(size: int = 224) -> T.Compose:
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def load_item_image(item: dict[str, Any]) -> Image.Image:
    """The item's image (from memory or disk), cut to its `box` if it has one."""
    img = item["image"] if "image" in item else Image.open(item["path"])
    img = img.convert("RGB")
    return img.crop(tuple(item["box"])) if item.get("box") is not None else img


class ItemDataset(Dataset):
    """Classification dataset over items (whole photos or bag crops)."""

    def __init__(self, items: Sequence[dict[str, Any]], transform: T.Compose) -> None:
        self.items, self.transform = items, transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        it = self.items[i]
        return self.transform(load_item_image(it)), int(it.get("label", -1))


def build_classifier(arch: str, num_classes: int = 3, pretrained: bool = True) -> nn.Module:
    """ImageNet-pretrained ResNet-50 / EfficientNet-B0 / ConvNeXt-Tiny with a new `num_classes` head."""
    tv = torchvision.models
    if arch == "resnet50":
        m = tv.resnet50(weights=tv.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch == "efficientnet_b0":
        m = tv.efficientnet_b0(weights=tv.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif arch == "convnext_tiny":
        m = tv.convnext_tiny(weights=tv.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
    else:
        raise ValueError(f"unknown classifier architecture: {arch}")
    return m


def load_classifier(arch: str, weights: str | Path, num_classes: int = 3, device: str = "cpu") -> nn.Module:
    m = build_classifier(arch, num_classes, pretrained=False)
    m.load_state_dict(torch.load(weights, map_location="cpu"))
    return m.to(device).eval()


@torch.no_grad()
def classifier_proba(
    model: nn.Module,
    items: Sequence[dict[str, Any]],
    img_size: int = 224,
    device: str = "cpu",
    batch_size: int = 32,
    num_workers: int = 0,
) -> tuple[np.ndarray, float]:
    """Class probabilities (N x C) and model time per item in ms."""
    model.eval()
    out, t_total = [], 0.0
    loader = DataLoader(
        ItemDataset(items, eval_transform(img_size)), batch_size=batch_size, num_workers=num_workers
    )
    for x, _ in loader:
        x = x.to(device)
        _sync(device)
        t0 = time.time()
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            logits = model(x)
        _sync(device)
        t_total += time.time() - t0
        out.append(torch.softmax(logits.float(), 1).cpu().numpy())
    n_cls = model_num_classes(model)
    proba = np.concatenate(out) if out else np.zeros((0, n_cls))
    return proba, t_total / max(1, len(items)) * 1000


def model_num_classes(model: nn.Module) -> int:
    last = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
    return last.out_features


# ----------------------------------------------------------------------------- Mask R-CNN
def build_maskrcnn(num_classes: int = 3, pretrained: bool = True) -> nn.Module:
    """COCO-pretrained Mask R-CNN R50-FPN with new box/mask heads (`num_classes` + background)."""
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

    m = maskrcnn_resnet50_fpn(
        weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None,
        weights_backbone=None,
        min_size=640,
        max_size=1024,
    )
    m.roi_heads.box_predictor = FastRCNNPredictor(
        m.roi_heads.box_predictor.cls_score.in_features, num_classes + 1
    )
    m.roi_heads.mask_predictor = MaskRCNNPredictor(
        m.roi_heads.mask_predictor.conv5_mask.in_channels, 256, num_classes + 1
    )
    m.roi_heads.score_thresh = 0.01
    return m


def load_maskrcnn(weights: str | Path, num_classes: int = 3, device: str = "cpu") -> nn.Module:
    m = build_maskrcnn(num_classes, pretrained=False)
    m.load_state_dict(torch.load(weights, map_location="cpu"))
    return m.to(device).eval()


@torch.no_grad()
def maskrcnn_predict(
    model: nn.Module,
    images: Sequence[Image.Image | str | Path],
    device: str = "cpu",
    batch_size: int = 4,
) -> tuple[list[Detections], float]:
    """Detections per image (labels 0-based, masks thresholded at 0.5) and model time per image in ms."""
    model.eval()
    out: list[Detections] = []
    t_total = 0.0
    for i in range(0, len(images), batch_size):
        batch = [im if isinstance(im, Image.Image) else Image.open(im) for im in images[i : i + batch_size]]
        tensors = [TF.to_tensor(im.convert("RGB")).to(device) for im in batch]
        _sync(device)
        t0 = time.time()
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            outs = model(tensors)
        _sync(device)
        t_total += time.time() - t0
        for o in outs:
            out.append(
                dict(
                    boxes=o["boxes"].float().cpu().numpy(),
                    scores=o["scores"].float().cpu().numpy(),
                    labels=o["labels"].cpu().numpy() - 1,
                    masks=list((o["masks"][:, 0] > 0.5).cpu().numpy()),
                )
            )
    return out, t_total / max(1, len(images)) * 1000


# ----------------------------------------------------------------------------- YOLO
def yolo_predict(
    model: Any,
    images: Sequence[Image.Image | str | Path],
    imgsz: int = 640,
    conf: float = 0.001,
    iou: float = 0.6,
    max_det: int = 20,
    device: str = "cpu",
) -> tuple[list[Detections], float]:
    """Detections per image from an Ultralytics YOLO-seg model (or weights path); masks at image size."""
    from ultralytics import YOLO

    if not isinstance(model, YOLO):
        model = YOLO(str(model))
    sizes = [im.size if isinstance(im, Image.Image) else Image.open(im).size for im in images]
    sources = [im if isinstance(im, Image.Image) else str(im) for im in images]
    preds: list[Detections] = []
    speeds = []
    results = model.predict(
        source=sources,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        max_det=max_det,
        device=0 if device == "cuda" else "cpu",
        verbose=False,
        stream=True,
    )
    for (w, h), res in zip(sizes, results, strict=True):
        speeds.append(sum(res.speed.values()))
        if res.masks is None or len(res.boxes) == 0:
            preds.append(dict(boxes=np.zeros((0, 4)), scores=np.zeros(0), labels=np.zeros(0, int), masks=[]))
            continue
        masks = [rasterize([xy.reshape(-1)], h, w).astype(bool) for xy in res.masks.xy]
        preds.append(
            dict(
                boxes=res.boxes.xyxy.cpu().numpy(),
                scores=res.boxes.conf.cpu().numpy(),
                labels=res.boxes.cls.cpu().numpy().astype(int),
                masks=masks,
            )
        )
    return preds, float(np.mean(speeds)) if speeds else 0.0


def count_params(model: nn.Module) -> float:
    """Parameters in millions."""
    return sum(p.numel() for p in model.parameters()) / 1e6
