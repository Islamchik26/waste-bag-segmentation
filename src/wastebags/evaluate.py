"""Metrics: classification scores, bag matching, COCO mask AP and two-stage pipeline scoring.

All segmentation models are scored with the same pycocotools evaluator on the same test images;
classification metrics come from scikit-learn.
"""

from __future__ import annotations

import contextlib
import io
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

Detections = dict[str, Any]  # boxes (N x 4 xyxy), scores (N), labels (N, 0-based), masks (list of H x W bool)


def _finite(x: float) -> float:
    x = float(x)
    return 0.0 if (math.isnan(x) or math.isinf(x)) else x


def cls_metrics(y_true: Sequence[int], y_pred: Sequence[int], class_names: Sequence[str]) -> dict[str, Any]:
    """Accuracy, balanced accuracy, macro-F1, Cohen's kappa, per-class P/R/F1 and the confusion matrix.

    Macro-F1 averages only over classes present in `y_true`. A prediction of -1 means "no prediction"
    and always counts as wrong.
    """
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        cohen_kappa_score,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
    )

    labels = list(range(len(class_names)))
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    present = sorted(set(yt.tolist())) or labels
    m: dict[str, Any] = dict(
        n=int(len(yt)),
        accuracy=_finite(accuracy_score(yt, yp)),
        balanced_acc=_finite(balanced_accuracy_score(yt, yp)),
        macro_f1=_finite(f1_score(yt, yp, labels=present, average="macro", zero_division=0)),
        kappa=_finite(cohen_kappa_score(yt, yp, labels=labels)),
    )
    p, r, f, _ = precision_recall_fscore_support(yt, yp, labels=labels, zero_division=0)
    for i, c in enumerate(class_names):
        m[f"f1_{c}"], m[f"precision_{c}"], m[f"recall_{c}"] = _finite(f[i]), _finite(p[i]), _finite(r[i])
    m["confusion"] = confusion_matrix(yt, yp, labels=labels).tolist()
    return m


def image_label_from_bags(areas: Sequence[float], labels: Sequence[int]) -> int:
    """Image label = label of the largest bag (same rule as the ground-truth image labels); -1 if none."""
    return int(labels[int(np.argmax(areas))]) if len(labels) else -1


def image_level_from_crops(
    recs: Sequence[dict[str, Any]],
    crops: Sequence[dict[str, Any]],
    preds: Sequence[int],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Image-level metrics of a crop classifier: each image gets the predicted class of its largest bag."""
    best: dict[int, tuple[float, int]] = {}
    for c, p in zip(crops, preds, strict=True):
        if c["img"] not in best or c["area"] > best[c["img"]][0]:
            best[c["img"]] = (c["area"], int(p))
    y_pred = [best[i][1] if i in best else -1 for i in range(len(recs))]
    return cls_metrics([r["label"] for r in recs], y_pred, class_names)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of two sets of xyxy boxes (N x 4, M x 4) -> N x M."""
    a, b = np.asarray(a, np.float32).reshape(-1, 4), np.asarray(b, np.float32).reshape(-1, 4)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def match_bags(
    gt_boxes: np.ndarray,
    gt_labels: Sequence[int],
    det_boxes: np.ndarray,
    det_labels: Sequence[int],
    iou_thr: float = 0.5,
) -> tuple[int, int]:
    """Greedy one-to-one matching of detected to annotated bags at box IoU >= `iou_thr`.

    Returns `(found, correct)`: matched annotated bags, and how many of them got the right class.
    """
    if len(gt_boxes) == 0 or len(det_boxes) == 0:
        return 0, 0
    iou = box_iou(gt_boxes, det_boxes)
    used: set[int] = set()
    found = correct = 0
    for g in np.argsort(-iou.max(1)):
        j = next((j for j in np.argsort(-iou[g]) if iou[g, j] >= iou_thr and j not in used), None)
        if j is None:
            continue
        used.add(int(j))
        found += 1
        correct += int(det_labels[j] == gt_labels[g])
    return found, correct


def _coco_gt(recs: Sequence[dict[str, Any]], class_names: Sequence[str]):
    from pycocotools.coco import COCO

    images, anns, aid = [], [], 1
    for i, r in enumerate(recs):
        images.append(dict(id=i, width=r["w"], height=r["h"], file_name=Path(r["path"]).name))
        for a in r["anns"]:
            anns.append(
                dict(
                    id=aid,
                    image_id=i,
                    category_id=a["cat"] + 1,
                    iscrowd=0,
                    segmentation=a["polys"],
                    area=a["area"],
                    bbox=a["bbox"],
                )
            )
            aid += 1
    gt = COCO()
    gt.dataset = dict(
        images=images,
        annotations=anns,
        categories=[dict(id=i + 1, name=n) for i, n in enumerate(class_names)],
    )
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
    return gt


def coco_eval_seg(
    recs: Sequence[dict[str, Any]], preds: Sequence[Detections], class_names: Sequence[str]
) -> dict[str, Any]:
    """COCO box/mask AP of `preds[i]` on `recs[i]`, plus the image-level accuracy of the top detection."""
    from pycocotools import mask as mask_util
    from pycocotools.cocoeval import COCOeval

    gt = _coco_gt(recs, class_names)
    res_b, res_s = [], []
    for i, p in enumerate(preds):
        for j in range(len(p["scores"])):
            x1, y1, x2, y2 = (float(v) for v in p["boxes"][j])
            cid, sc = int(p["labels"][j]) + 1, float(p["scores"][j])
            res_b.append(dict(image_id=i, category_id=cid, bbox=[x1, y1, x2 - x1, y2 - y1], score=sc))
            rle = mask_util.encode(np.asfortranarray(p["masks"][j].astype(np.uint8)))
            rle["counts"] = rle["counts"].decode("ascii")
            res_s.append(dict(image_id=i, category_id=cid, segmentation=rle, score=sc))
    out: dict[str, Any] = {
        k: 0.0 for k in ["bbox_AP", "bbox_AP50", "segm_AP", "segm_AP50", "segm_AP75", "segm_AR100"]
    }
    for c in class_names:
        out[f"segm_AP50_{c}"] = 0.0
    if res_s:
        for typ, res in (("bbox", res_b), ("segm", res_s)):
            with contextlib.redirect_stdout(io.StringIO()):
                ev = COCOeval(gt, gt.loadRes(res), typ)
                ev.evaluate()
                ev.accumulate()
                ev.summarize()
            s = ev.stats
            if typ == "bbox":
                out["bbox_AP"], out["bbox_AP50"] = _finite(s[0]), _finite(s[1])
            else:
                out["segm_AP"], out["segm_AP50"] = _finite(s[0]), _finite(s[1])
                out["segm_AP75"], out["segm_AR100"] = _finite(s[2]), _finite(s[8])
                for k, c in enumerate(class_names):
                    pr = ev.eval["precision"][0, :, k, 0, 2]
                    out[f"segm_AP50_{c}"] = _finite(pr[pr > -1].mean()) if (pr > -1).any() else 0.0
    y_pred = [int(p["labels"][int(np.argmax(p["scores"]))]) if len(p["scores"]) else -1 for p in preds]
    cm = cls_metrics([r["label"] for r in recs], y_pred, class_names)
    out["cls_accuracy"], out["cls_macro_f1"] = cm["accuracy"], cm["macro_f1"]
    out["confusion"], out["n"] = cm["confusion"], len(recs)
    return out


def pipeline_metrics(
    recs: Sequence[dict[str, Any]],
    dets: Sequence[Detections],
    class_names: Sequence[str],
    match_iou: float = 0.5,
) -> dict[str, float]:
    """Score detections with class labels (annotations are used only here, for scoring).

    - image level: class of the largest found bag (by mask area) vs the image label
    - bag level: share of annotated bags found (box IoU >= `match_iou`) and class accuracy on found bags
    - instance segmentation: COCO mask AP with the given labels and scores
    """
    y_pred = [image_label_from_bags([m.sum() for m in d["masks"]], d["labels"]) for d in dets]
    img = cls_metrics([r["label"] for r in recs], y_pred, class_names)
    found = correct = n_gt = 0
    for r, d in zip(recs, dets, strict=True):
        n_gt += len(r["anns"])
        gb = np.array(
            [
                [a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                for a in r["anns"]
            ]
        ).reshape(-1, 4)
        f, c = match_bags(
            gb, [a["cat"] for a in r["anns"]], np.asarray(d["boxes"]).reshape(-1, 4), d["labels"], match_iou
        )
        found, correct = found + f, correct + c
    seg = coco_eval_seg(recs, dets, class_names)
    return dict(
        img_accuracy=img["accuracy"],
        img_macro_f1=img["macro_f1"],
        img_kappa=img["kappa"],
        bags_found=found / max(1, n_gt),
        class_correct_of_found=correct / max(1, found),
        segm_AP=seg["segm_AP"],
        segm_AP50=seg["segm_AP50"],
        segm_AP75=seg["segm_AP75"],
        segm_AR100=seg["segm_AR100"],
    )
