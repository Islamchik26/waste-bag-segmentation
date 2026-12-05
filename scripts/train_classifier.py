"""Train the image classifiers per bag crop (default) or per whole photo, and score them on the test split.

python scripts/train_classifier.py --config configs/default.yaml --mode crop
python scripts/train_classifier.py --mode whole --arch resnet50

Crop mode: one example per annotated bag (box + 10 % margin). The test score uses the annotated
boxes, so it is an upper bound for a system that must find the bags itself (see evaluate_pipeline.py).
"""

from __future__ import annotations

import time

import torch

from wastebags.cli import base_parser, load_splits, setup, write_json
from wastebags.config import seed_everything
from wastebags.crops import make_crops
from wastebags.evaluate import cls_metrics, image_level_from_crops
from wastebags.models import classifier_proba, count_params, default_device
from wastebags.train import train_classifier


def main() -> None:
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--mode", choices=["crop", "whole"], default="crop")
    p.add_argument("--arch", nargs="+", help="architectures (default: classifier.archs from the config)")
    p.add_argument("--skip-existing", action="store_true", help="skip runs whose metrics JSON already exists")
    args = p.parse_args()
    cfg, dirs = setup(args)
    splits = load_splits(args, cfg, dirs)
    classes, ccfg, device = cfg["classes"], cfg["classifier"], default_device()
    workers = cfg["num_workers"]

    if args.mode == "crop":
        items = {k: make_crops(v, cfg["crops"]["pad"], cfg["crops"]["min_size"]) for k, v in splits.items()}
    else:
        items = {k: [dict(path=r["path"], label=r["label"]) for r in v] for k, v in splits.items()}
    print(f"device {device} | items: " + ", ".join(f"{k} {len(v)}" for k, v in items.items()))

    for arch in args.arch or ccfg["archs"]:
        name = f"crop_{arch}" if args.mode == "crop" else arch
        metrics_file = dirs.metrics / (f"extra_crop_{arch}.json" if args.mode == "crop" else f"{arch}.json")
        if args.skip_existing and metrics_file.exists():
            print(f"{name}: metrics exist, skipped ({metrics_file})")
            continue
        print(f"{name} training ...")
        seed_everything(cfg["seed"])
        t0 = time.time()
        model, history = train_classifier(arch, items["train"], items["val"], classes, ccfg, device, workers)
        train_time = round(time.time() - t0, 1)
        weights = dirs.runs / name / "best.pt"
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), weights)

        proba, ms = classifier_proba(model, items["test"], ccfg["img_size"], device, num_workers=workers)
        y_pred = proba.argmax(1)
        y_true = [it["label"] for it in items["test"]]
        if args.mode == "crop":
            res = dict(
                arch=arch,
                train_time_s=train_time,
                weights=str(weights),
                n_crops={k: len(v) for k, v in items.items()},
                history=history,
                bag_level=cls_metrics(y_true, y_pred, classes),
                image_level=image_level_from_crops(splits["test"], items["test"], y_pred, classes),
            )
            out = write_json(res, metrics_file)
            print(
                f"  bag accuracy {res['bag_level']['accuracy']:.3f} | image accuracy "
                f"{res['image_level']['accuracy']:.3f} -> {out}"
            )
        else:
            res = dict(
                model=arch,
                kind="cls",
                train_time_s=train_time,
                n_train=len(items["train"]),
                n_val=len(items["val"]),
                n_test=len(items["test"]),
                splits=dict(test=cls_metrics(y_true, y_pred, classes)),
                params_M=count_params(model),
                infer_ms=ms,
                history=history,
                weights=str(weights),
            )
            out = write_json(res, metrics_file)
            print(f"  image accuracy {res['splits']['test']['accuracy']:.3f} -> {out}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
