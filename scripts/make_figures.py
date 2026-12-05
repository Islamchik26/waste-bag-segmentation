"""Make the result charts, the bags-per-photo chart and the crop figures for slides.

python scripts/make_figures.py --config configs/default.yaml [--metrics-dir DIR] [--out DIR] [--skip-images]

Result charts need only the metrics JSON files (results/metrics), the bags-per-photo chart needs the
records, and the crop figures need the standardized photos.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from wastebags.cli import base_parser, load_splits, setup  # noqa: E402
from wastebags.crops import make_crops  # noqa: E402
from wastebags.data import load_records  # noqa: E402
from wastebags.tables import crop_vs_whole_photo, pipeline_vs_whole_photo  # noqa: E402
from wastebags.visualize import (  # noqa: E402
    photo_with_most_bags,
    plot_accuracy_comparison,
    plot_bags_per_photo,
    plot_crops_from_one_photo,
    plot_default_classifier_input,
    plot_example_crops_per_class,
    plot_learning_curves,
    save_figure,
)

ARCH_TITLES = {
    "resnet50": "ResNet-50",
    "efficientnet_b0": "EfficientNet-B0",
    "convnext_tiny": "ConvNeXt-Tiny",
}


def result_charts(cfg: dict, metrics: Path, out: Path) -> None:
    """Accuracy comparison (whole photo / two-stage / crops) and segmentation learning curves."""
    archs, detector = cfg["classifier"]["archs"], cfg["pipeline"]["detector"]
    crop, pipe = crop_vs_whole_photo(metrics, archs), pipeline_vs_whole_photo(metrics, detector, archs)
    if len(crop) == len(archs) and len(pipe):
        fig = plot_accuracy_comparison(
            [ARCH_TITLES.get(a, a) for a in archs],
            whole=[crop.loc[a, "default_img_accuracy"] for a in archs],
            two_stage=[pipe.loc[f"{detector} + crop_{a}", "img_accuracy"] for a in archs],
            crop_upper=[crop.loc[a, "crop_img_accuracy"] for a in archs],
            detector_alone=pipe.loc[f"{detector} alone", "img_accuracy"],
        )
        print(save_figure(fig, out / "image_accuracy_comparison.png", dpi=200))

    histories = {}
    for name in ["yolo11n-seg", "yolo11s-seg", "maskrcnn_r50fpn"]:
        f = metrics / f"{name}.json"
        if f.exists():
            histories[f"{name} (default)"] = json.loads(f.read_text(encoding="utf-8")).get("history", [])
    for t in cfg["tuning"]:
        f = metrics / f"extra_seg_{t['name']}.json"
        if f.exists():
            histories[t["name"]] = json.loads(f.read_text(encoding="utf-8")).get("history", [])
    if histories:
        fig = plot_learning_curves(histories, "validation mask AP50", "Validation score per epoch")
        print(save_figure(fig, out / "segmentation_learning_curves.png", dpi=200))


def main() -> None:
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--metrics-dir", help="default: <work_dir>/metrics")
    p.add_argument("--out", help="default: <work_dir>/figures")
    p.add_argument(
        "--split", default="test", choices=["train", "val", "test"], help="split for the crop figures"
    )
    p.add_argument("--skip-images", action="store_true", help="no figures that show photos")
    args = p.parse_args()
    cfg, dirs = setup(args)
    out = Path(args.out or dirs.figures)
    classes, pad = cfg["classes"], cfg["crops"]["pad"]

    result_charts(cfg, Path(args.metrics_dir or dirs.metrics), out)

    records = Path(args.records or dirs.records)
    if records.exists():
        fig = plot_bags_per_photo(load_records(records), classes)
        print(save_figure(fig, out / "bags_per_photo.png", dpi=200))

    if not args.skip_images and records.exists():
        recs = load_splits(args, cfg, dirs)[args.split]
        crops = make_crops(recs, pad, cfg["crops"]["min_size"])
        i = photo_with_most_bags(crops, len(recs))
        mine = [c for c in crops if c["img"] == i]
        figures = {
            "slide_default_classifier_input": plot_default_classifier_input(recs[i], classes),
            "slide_crops_from_one_photo": plot_crops_from_one_photo(recs[i], mine, classes, pad),
            "slide_example_crops_per_class": plot_example_crops_per_class(crops, classes, args.split),
        }
        for name, fig in figures.items():
            print(save_figure(fig, out / f"{name}.png"))


if __name__ == "__main__":
    main()
