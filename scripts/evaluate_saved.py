"""Re-score saved weights on the test split without training (e.g. weights downloaded from the Hub).

python scripts/evaluate_saved.py --model yolo11s-seg crop_convnext_tiny resnet50 --weights-dir DIR

Prints the same metrics as the training scripts; whole-photo and crop classifiers report accuracy,
macro-F1 and kappa, segmentation models COCO mask AP.
"""

from __future__ import annotations

from wastebags.cli import base_parser, load_splits, setup
from wastebags.config import find_weights
from wastebags.crops import make_crops
from wastebags.evaluate import cls_metrics, coco_eval_seg, image_level_from_crops
from wastebags.models import (
    classifier_proba,
    default_device,
    load_classifier,
    load_maskrcnn,
    maskrcnn_predict,
    yolo_predict,
)
from wastebags.predict import MODEL_SPECS


def main() -> None:
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--model", nargs="+", required=True, choices=list(MODEL_SPECS))
    p.add_argument("--weights-dir", help="folder with one sub-folder per run (default: <work_dir>/runs)")
    args = p.parse_args()
    cfg, dirs = setup(args)
    weights_dir = args.weights_dir or dirs.runs
    test = load_splits(args, cfg, dirs)["test"]
    classes, device, img_size = cfg["classes"], default_device(), cfg["classifier"]["img_size"]

    for name in args.model:
        spec, weights = MODEL_SPECS[name], find_weights(weights_dir, name)
        if spec["kind"] in ("yolo", "maskrcnn"):
            images = [r["path"] for r in test]
            if spec["kind"] == "yolo":
                y = cfg["yolo"]
                preds, _ = yolo_predict(
                    weights, images, spec["imgsz"], y["eval_conf"], y["eval_iou"], y["max_det"], device
                )
            else:
                preds, _ = maskrcnn_predict(load_maskrcnn(weights, len(classes), device), images, device)
            m = coco_eval_seg(test, preds, classes)
            print(
                f"{name:<22} mask AP {m['segm_AP']:.3f} | AP50 {m['segm_AP50']:.3f} | "
                f"AP75 {m['segm_AP75']:.3f} | "
                f"AR100 {m['segm_AR100']:.3f} | box AP {m['bbox_AP']:.3f} | image acc {m['cls_accuracy']:.3f}"
            )
            continue
        model = load_classifier(spec["arch"], weights, len(classes), device)
        if spec["kind"] == "crop":
            crops = make_crops(test, cfg["crops"]["pad"], cfg["crops"]["min_size"])
            y_pred = classifier_proba(model, crops, img_size, device)[0].argmax(1)
            b = cls_metrics([c["label"] for c in crops], y_pred, classes)
            im = image_level_from_crops(test, crops, y_pred, classes)
            print(
                f"{name:<22} bags {b['n']}: acc {b['accuracy']:.3f} | macro-F1 {b['macro_f1']:.3f} | "
                f"kappa {b['kappa']:.3f} || photos {im['n']}: acc {im['accuracy']:.3f} | "
                f"macro-F1 {im['macro_f1']:.3f}"
            )
        else:
            items = [dict(path=r["path"], label=r["label"]) for r in test]
            y_pred = classifier_proba(model, items, img_size, device)[0].argmax(1)
            m = cls_metrics([r["label"] for r in test], y_pred, classes)
            print(
                f"{name:<22} photos {m['n']}: acc {m['accuracy']:.3f} | macro-F1 {m['macro_f1']:.3f} | "
                f"kappa {m['kappa']:.3f}"
            )


if __name__ == "__main__":
    main()
