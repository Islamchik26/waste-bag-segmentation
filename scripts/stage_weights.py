"""Copy the trained weights into a folder ready for the Hugging Face Hub, with a model card.

python scripts/stage_weights.py --runs-dir outputs/runs --repo-id USER/waste-bag-models [--out DIR]

Layout: `<out>/<model>/best.pt` for every model in `wastebags.predict.MODEL_SPECS`, plus `README.md`.
Ultralytics checkpoints keep the training arguments, including absolute paths of the training
machine (e.g. Google Drive folders); those are replaced with neutral relative paths, and every
file is checked for leftover Colab / Drive paths before it is written.
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path, PurePath
from typing import Any

import torch

from wastebags.config import find_weights
from wastebags.model_info import TEST_BAGS, TEST_PHOTOS, describe
from wastebags.predict import MODEL_SPECS

GITHUB = "https://github.com/Islamchik26/waste-bag-segmentation"
PRIVATE_MARKERS = (b"/content/", b"MyDrive", b"/drive/")
TASKS = {"yolo": "instance segmentation", "maskrcnn": "instance segmentation"}
TASKS |= {"whole": "classification, whole photo", "crop": "classification, one bag crop"}


def _is_absolute(v: Any) -> bool:
    return isinstance(v, str) and (v.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", v) is not None)


def sanitize_yolo(ckpt: dict[str, Any], name: str) -> None:
    """Replace every absolute path in the training arguments of an Ultralytics checkpoint (in place)."""
    neutral = {"data": "data.yaml", "project": f"runs/{name}", "save_dir": f"runs/{name}/train"}

    def fix(args: Any) -> None:
        d = args if isinstance(args, dict) else vars(args)
        for k, v in d.items():
            if _is_absolute(v):
                d[k] = neutral.get(k, PurePath(v).name)

    if ckpt.get("train_args") is not None:
        fix(ckpt["train_args"])
    for key in ("model", "ema"):
        if getattr(ckpt.get(key), "args", None) is not None:
            fix(ckpt[key].args)


def stage(name: str, runs_dir: Path, out: Path) -> Path:
    src, dst = find_weights(runs_dir, name), out / name / "best.pt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if MODEL_SPECS[name]["kind"] == "yolo":
        ckpt = torch.load(src, map_location="cpu", weights_only=False)  # own checkpoint, trusted
        sanitize_yolo(ckpt, name)
        torch.save(ckpt, dst)
    else:  # plain state_dicts: no metadata
        shutil.copyfile(src, dst)
    data = dst.read_bytes()
    leaks = [m.decode() for m in PRIVATE_MARKERS if m in data]
    if leaks:
        dst.unlink()
        raise SystemExit(f"{name}: private paths left in the checkpoint ({leaks}); not staged")
    return dst


def model_card(repo_id: str) -> str:
    rows = "\n".join(
        f"| `{n}/best.pt` | {s['title']} | {TASKS[s['kind']]} | {describe(n).split(': ', 1)[1]} |"
        for n, s in MODEL_SPECS.items()
    )
    return f"""---
license: agpl-3.0
library_name: pytorch
pipeline_tag: image-segmentation
tags: [ultralytics, yolo11, mask-rcnn, torchvision, instance-segmentation, image-classification]
---

# Waste-bag segmentation and classification models

Weights of the models from [waste-bag-segmentation]({GITHUB}): they find waste bags in street photos and
label each one as `food_waste`, `general_waste` or `recyclable_waste`. Class order: food, general, recyclable.

Scores are on the test split: {TEST_PHOTOS} photos with {TEST_BAGS} annotated bags. The test set is small,
so differences below about 0.03 can be noise. How each score is measured:
[docs/method.md]({GITHUB}/blob/main/docs/method.md).

| File | Model | Task | Test scores |
|---|---|---|---|
{rows}

The per-bag classifiers expect a crop of one bag (its box plus a 10% margin). Their bag accuracy is measured
on crops cut with the annotated boxes, an upper bound; the photo accuracy with YOLO11s-seg finding the bags
is the realistic score.

## Usage

```python
from huggingface_hub import hf_hub_download
from PIL import Image
from wastebags.predict import TwoStagePredictor, load_predictor  # pip install git+{GITHUB}.git

repo = "{repo_id}"
yolo = load_predictor("yolo11s-seg", hf_hub_download(repo, "yolo11s-seg/best.pt"))
pred = yolo.predict(Image.open("photo.jpg"))
print(pred.counts())

two_stage = TwoStagePredictor(yolo, "crop_convnext_tiny", hf_hub_download(repo, "crop_convnext_tiny/best.pt"))
print(two_stage.predict(Image.open("photo.jpg")).counts())
```

YOLO files are Ultralytics checkpoints; the other files are PyTorch `state_dict`s for the torchvision
architectures, loaded by `wastebags.predict`.

## Training data and limits

400 street photos (4 people x 100) with 1,554 annotated bag polygons, collected for a university course
project; the photos are not public. The dataset is small and was collected by four people, so expect lower
scores on scenes that look very different from it.

## License

AGPL-3.0: the YOLO weights are fine-tuned from Ultralytics YOLO11 (AGPL-3.0). The Mask R-CNN and classifier
weights are fine-tuned from torchvision's COCO / ImageNet weights.
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs-dir", required=True, help="folder with one sub-folder per run (training output)")
    p.add_argument("--out", default="outputs/hub_weights")
    p.add_argument("--repo-id", required=True, help="Hub model repo, e.g. USER/waste-bag-models")
    p.add_argument("--models", nargs="+", default=list(MODEL_SPECS), choices=list(MODEL_SPECS))
    args = p.parse_args()
    out = Path(args.out)
    for name in args.models:
        dst = stage(name, Path(args.runs_dir), out)
        print(f"{name:22s} {dst.stat().st_size / 1e6:6.1f} MB -> {dst}")
    (out / "README.md").write_text(model_card(args.repo_id), encoding="utf-8", newline="\n")
    print(f"model card -> {out / 'README.md'}")


if __name__ == "__main__":
    main()
