"""Training loops with the course-notebook hyper-parameters.

- classifiers (whole photo or bag crops): AdamW, cosine schedule, label smoothing, best epoch by
  validation macro-F1
- Mask R-CNN: SGD, cosine schedule, horizontal flip, best epoch by validation mask AP50
- YOLO11-seg: Ultralytics trainer (its own validation and early stopping)

The test split is never used here.
"""

from __future__ import annotations

import random
import shutil
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .data import poly_area, rasterize
from .evaluate import cls_metrics, coco_eval_seg
from .models import (
    ItemDataset,
    build_classifier,
    build_maskrcnn,
    classifier_proba,
    maskrcnn_predict,
    train_transform,
)

Record = dict[str, Any]
History = list[dict[str, float]]


def _best_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


# ----------------------------------------------------------------------------- classifiers
def train_classifier(
    arch: str,
    train_items: Sequence[dict[str, Any]],
    val_items: Sequence[dict[str, Any]],
    class_names: Sequence[str],
    cfg: dict[str, Any],
    device: str,
    num_workers: int = 2,
    log: Callable[[str], None] = print,
) -> tuple[nn.Module, History]:
    """Fine-tune an ImageNet classifier; returns the model with its best-epoch weights and the history.

    `cfg` is the `classifier` section of the config (img_size, epochs, batch, lr, weight_decay,
    label_smoothing). Call `seed_everything` before this function for a reproducible run.
    """
    model = build_classifier(arch, len(class_names)).to(device)
    loader = DataLoader(
        ItemDataset(train_items, train_transform(cfg["img_size"])),
        batch_size=cfg["batch"],
        shuffle=True,
        num_workers=num_workers,
        drop_last=len(train_items) > cfg["batch"],
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    crit = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    y_val = [it["label"] for it in val_items]
    best, best_state, history = -1.0, None, []
    for ep in range(cfg["epochs"]):
        model.train()
        total, n_batches = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                loss = crit(model(x), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total, n_batches = total + float(loss), n_batches + 1
        sched.step()
        proba, _ = classifier_proba(model, val_items, cfg["img_size"], device, num_workers=num_workers)
        f1 = cls_metrics(y_val, proba.argmax(1), class_names)["macro_f1"]
        history.append(dict(epoch=ep + 1, train_loss=total / max(1, n_batches), val_metric=f1))
        log(f"  epoch {ep + 1}/{cfg['epochs']}  loss {total / max(1, n_batches):.3f}  val macro-F1 {f1:.3f}")
        if f1 > best or best_state is None:
            best, best_state = f1, _best_state(model)
    model.load_state_dict(best_state)
    return model, history


# ----------------------------------------------------------------------------- YOLO
def write_yolo_dataset(root: str | Path, splits: dict[str, list[Record]], class_names: Sequence[str]) -> Path:
    """Write the YOLO-seg folder layout for train/val (largest polygon per bag); returns data.yaml."""
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    for name in ("train", "val"):
        (root / "images" / name).mkdir(parents=True)
        (root / "labels" / name).mkdir(parents=True)
        for r in splits[name]:
            shutil.copy2(r["path"], root / "images" / name / f"{r['base_id']}.jpg")
            lines = []
            for a in r["anns"]:
                pts = np.clip(
                    np.array(max(a["polys"], key=poly_area)).reshape(-1, 2) / [r["w"], r["h"]], 0, 1
                )
                lines.append(f"{a['cat']} " + " ".join(f"{v:.6f}" for v in pts.flatten()))
            (root / "labels" / name / f"{r['base_id']}.txt").write_text("\n".join(lines))
    yaml_path = root / "data.yaml"
    yaml_path.write_text(
        f"path: {root.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(class_names))
    )
    return yaml_path


def yolo_history(run_dir: str | Path) -> History:
    """Per-epoch validation mask mAP50 and summed training loss from Ultralytics' results.csv."""
    import pandas as pd

    f = Path(run_dir) / "train" / "results.csv"
    if not f.exists():
        return []
    d = pd.read_csv(f)
    d.columns = [c.strip() for c in d.columns]
    loss_cols = [
        c for c in ("train/box_loss", "train/seg_loss", "train/cls_loss", "train/dfl_loss") if c in d.columns
    ]
    return [
        dict(
            epoch=int(r["epoch"]),
            val_metric=float(r.get("metrics/mAP50(M)", float("nan"))),
            train_loss=float(sum(r[c] for c in loss_cols)),
        )
        for _, r in d.iterrows()
    ]


def train_yolo(
    base_weights: str,
    splits: dict[str, list[Record]],
    run_dir: str | Path,
    class_names: Sequence[str],
    epochs: int,
    imgsz: int,
    batch: int,
    patience: int,
    seed: int,
    device: str,
    workers: int = 2,
) -> Path:
    """Fine-tune a COCO-pretrained YOLO11-seg model; returns the path of the best weights."""
    from ultralytics import YOLO

    run_dir = Path(run_dir)
    yaml_path = write_yolo_dataset(run_dir / "data", splits, class_names)
    YOLO(base_weights).train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        seed=seed,
        project=str(run_dir.resolve()),
        name="train",
        exist_ok=True,
        patience=patience,
        plots=False,
        verbose=False,
        workers=workers,
        device=0 if device == "cuda" else "cpu",
    )
    shutil.rmtree(run_dir / "data", ignore_errors=True)
    w = run_dir / "train" / "weights" / "best.pt"
    return w if w.exists() else run_dir / "train" / "weights" / "last.pt"


# ----------------------------------------------------------------------------- Mask R-CNN
class MaskRCNNDataset(Dataset):
    """Images with box/label/mask targets; random horizontal flip when training."""

    def __init__(self, recs: Sequence[Record], train: bool) -> None:
        self.recs, self.train = recs, train

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        import torchvision.transforms.functional as TF

        r = self.recs[i]
        img = Image.open(r["path"]).convert("RGB")
        w, h = img.size
        boxes, labels, masks = [], [], []
        for a in r["anns"]:
            x, y, bw, bh = a["bbox"]
            m = rasterize(a["polys"], h, w)
            if bw < 2 or bh < 2 or m.sum() < 4:
                continue
            boxes.append([x, y, x + bw, y + bh])
            labels.append(a["cat"] + 1)
            masks.append(m)
        t = TF.to_tensor(img)
        if self.train and random.random() < 0.5:
            t = t.flip(-1)
            masks = [m[:, ::-1].copy() for m in masks]
            boxes = [[w - b[2], b[1], w - b[0], b[3]] for b in boxes]
        target = dict(
            boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            labels=torch.tensor(labels, dtype=torch.int64),
            masks=torch.from_numpy(np.stack(masks)) if masks else torch.zeros((0, h, w), dtype=torch.uint8),
        )
        return t, target


def _detection_collate(batch: list[Any]) -> tuple[Any, ...]:
    return tuple(zip(*batch, strict=True))


def train_maskrcnn(
    splits: dict[str, list[Record]],
    class_names: Sequence[str],
    cfg: dict[str, Any],
    device: str,
    num_workers: int = 2,
    log: Callable[[str], None] = print,
) -> tuple[nn.Module, History]:
    """Fine-tune Mask R-CNN; returns the model with its best weights (validation mask AP50) and the history.

    `cfg` is the `maskrcnn` section of the config (epochs, batch, lr, momentum, weight_decay).
    """
    model = build_maskrcnn(len(class_names)).to(device)
    loader = DataLoader(
        MaskRCNNDataset(splits["train"], True),
        batch_size=cfg["batch"],
        shuffle=True,
        num_workers=num_workers,
        collate_fn=_detection_collate,
    )
    opt = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["lr"],
        momentum=cfg["momentum"],
        weight_decay=cfg["weight_decay"],
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    val_images = [r["path"] for r in splits["val"]]
    best, best_state, history = -1.0, None, []
    for ep in range(cfg["epochs"]):
        model.train()
        total, n_batches, t0 = 0.0, 0, time.time()
        for imgs, tgts in loader:
            imgs = [i.to(device) for i in imgs]
            tgts = [{k: v.to(device) for k, v in t.items()} for t in tgts]
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                loss = sum(model(imgs, tgts).values())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total, n_batches = total + float(loss), n_batches + 1
        sched.step()
        score = coco_eval_seg(splits["val"], maskrcnn_predict(model, val_images, device)[0], class_names)[
            "segm_AP50"
        ]
        history.append(dict(epoch=ep + 1, train_loss=total / max(1, n_batches), val_metric=score))
        log(
            f"  epoch {ep + 1}/{cfg['epochs']}  loss {total / max(1, n_batches):.3f}  "
            f"val mask AP50 {score:.3f}"
            f"  ({time.time() - t0:.0f}s)"
        )
        if score > best or best_state is None:
            best, best_state = score, _best_state(model)
    model.load_state_dict(best_state)
    return model, history
