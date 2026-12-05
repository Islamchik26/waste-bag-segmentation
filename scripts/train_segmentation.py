"""Train segmentation runs (course defaults or tuning runs from the config) and score them on the test split.

python scripts/train_segmentation.py --run yolo11s-seg
python scripts/train_segmentation.py --run maskrcnn_30ep yolo11s_1024px
python scripts/train_segmentation.py --all-tuning

Default runs: yolo11n-seg, yolo11s-seg, maskrcnn_r50fpn. Tuning runs: the `tuning` list in the config.
All runs use the same split and the same COCO evaluator.
"""

from __future__ import annotations

import time
from typing import Any

import torch

from wastebags.cli import base_parser, load_splits, setup, write_json
from wastebags.config import seed_everything
from wastebags.evaluate import coco_eval_seg
from wastebags.models import count_params, default_device, maskrcnn_predict, yolo_predict
from wastebags.train import train_maskrcnn, train_yolo, yolo_history

DEFAULT_RUNS = {
    "yolo11n-seg": dict(kind="yolo", weights="yolo11n-seg.pt"),
    "yolo11s-seg": dict(kind="yolo", weights="yolo11s-seg.pt"),
    "maskrcnn_r50fpn": dict(kind="maskrcnn"),
}


def run_spec(name: str, cfg: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Full settings of a run (config defaults + run overrides) and whether it is a tuning run."""
    tuning = {t["name"]: t for t in cfg["tuning"]}
    if name not in DEFAULT_RUNS and name not in tuning:
        raise SystemExit(f"unknown run '{name}'; choose from {list(DEFAULT_RUNS) + list(tuning)}")
    spec = dict(DEFAULT_RUNS.get(name) or tuning[name])
    base = cfg["yolo"] if spec["kind"] == "yolo" else cfg["maskrcnn"]
    return {**base, **spec}, name in tuning


def main() -> None:
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--run", nargs="+", default=[], help="run names")
    p.add_argument("--all-tuning", action="store_true", help="train every tuning run from the config")
    p.add_argument("--skip-existing", action="store_true", help="skip runs whose metrics JSON already exists")
    args = p.parse_args()
    cfg, dirs = setup(args)
    names = args.run + ([t["name"] for t in cfg["tuning"]] if args.all_tuning else [])
    if not names:
        raise SystemExit("nothing to train: pass --run NAME ... or --all-tuning")
    splits = load_splits(args, cfg, dirs)
    classes, device, test = cfg["classes"], default_device(), splits["test"]
    test_images = [r["path"] for r in test]

    for name in names:
        spec, is_tuning = run_spec(name, cfg)
        run_dir = dirs.runs / (f"extra_{name}" if is_tuning else name)
        metrics_file = dirs.metrics / (f"extra_seg_{name}.json" if is_tuning else f"{name}.json")
        if args.skip_existing and metrics_file.exists():
            print(f"{name}: metrics exist, skipped ({metrics_file})")
            continue
        print(f"{name} training on {device} ...")
        seed_everything(cfg["seed"])
        t0 = time.time()
        if spec["kind"] == "yolo":
            from ultralytics import YOLO

            weights = train_yolo(
                spec["weights"],
                splits,
                run_dir,
                classes,
                spec["epochs"],
                spec["imgsz"],
                spec["batch"],
                spec["patience"],
                cfg["seed"],
                device,
                cfg["num_workers"],
            )
            preds, ms = yolo_predict(
                weights,
                test_images,
                spec["imgsz"],
                spec["eval_conf"],
                spec["eval_iou"],
                spec["max_det"],
                device,
            )
            history, params = yolo_history(run_dir), count_params(YOLO(str(weights)).model)
        else:
            model, history = train_maskrcnn(splits, classes, spec, device, cfg["num_workers"])
            weights = run_dir / "best.pt"
            weights.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), weights)
            preds, ms = maskrcnn_predict(model, test_images, device)
            params = count_params(model)
            del model
        train_time = round(time.time() - t0, 1)
        test_metrics = coco_eval_seg(test, preds, classes)

        if is_tuning:
            res = dict(
                experiment=spec,
                train_time_s=train_time,
                infer_ms=ms,
                test=test_metrics,
                history=history,
                epochs_run=len(history),
            )
            out = write_json(res, metrics_file)
        else:
            res = dict(
                model=name,
                kind=spec["kind"],
                train_time_s=train_time,
                n_train=len(splits["train"]),
                n_val=len(splits["val"]),
                n_test=len(test),
                splits=dict(test=test_metrics),
                params_M=params,
                infer_ms=ms,
                history=history,
                weights=str(weights),
            )
            out = write_json(res, metrics_file)
        print(f"  mask AP {test_metrics['segm_AP']:.3f} | AP50 {test_metrics['segm_AP50']:.3f} -> {out}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
