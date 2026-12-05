"""Make the crop figures (slides) and the segmentation learning curves.

python scripts/make_figures.py --config configs/default.yaml [--metrics-dir DIR] [--out DIR]

Crop figures need the standardized images; learning curves need only the metrics JSON files.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from wastebags.cli import base_parser, load_splits, setup  # noqa: E402
from wastebags.crops import make_crops  # noqa: E402
from wastebags.visualize import (  # noqa: E402
    photo_with_most_bags,
    plot_crops_from_one_photo,
    plot_default_classifier_input,
    plot_example_crops_per_class,
    plot_learning_curves,
    save_figure,
)


def main() -> None:
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--metrics-dir", help="default: <work_dir>/metrics")
    p.add_argument("--out", help="default: <work_dir>/figures")
    p.add_argument(
        "--split", default="test", choices=["train", "val", "test"], help="split for the crop figures"
    )
    p.add_argument("--skip-crops", action="store_true", help="only learning curves (no images needed)")
    args = p.parse_args()
    cfg, dirs = setup(args)
    out = Path(args.out or dirs.figures)
    metrics = Path(args.metrics_dir or dirs.metrics)
    classes, pad = cfg["classes"], cfg["crops"]["pad"]

    if not args.skip_crops:
        recs = load_splits(args, cfg, dirs)[args.split]
        crops = make_crops(recs, pad, cfg["crops"]["min_size"])
        i = photo_with_most_bags(crops, len(recs))
        mine = [c for c in crops if c["img"] == i]
        print(
            save_figure(
                plot_default_classifier_input(recs[i], classes), out / "slide_default_classifier_input.png"
            )
        )
        print(
            save_figure(
                plot_crops_from_one_photo(recs[i], mine, classes, pad), out / "slide_crops_from_one_photo.png"
            )
        )
        print(
            save_figure(
                plot_example_crops_per_class(crops, classes, args.split),
                out / "slide_example_crops_per_class.png",
            )
        )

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


if __name__ == "__main__":
    main()
