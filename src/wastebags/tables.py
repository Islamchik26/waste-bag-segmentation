"""Result tables (CSV) built from the per-run metrics JSON files.

File names of the metrics JSONs follow the course notebook, so tables can be rebuilt from the
original Colab run as well as from new runs:
`<model>.json` (default runs), `extra_crop_<arch>.json`, `extra_seg_<name>.json`, `pipeline_<detector>.json`.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

CLS_COLS = ["accuracy", "balanced_acc", "macro_f1", "kappa", "params_M", "infer_ms", "train_time_s"]
SEG_COLS = [
    "segm_AP",
    "segm_AP50",
    "segm_AP75",
    "segm_AR100",
    "bbox_AP",
    "bbox_AP50",
    "cls_accuracy",
    "cls_macro_f1",
    "params_M",
    "infer_ms",
    "train_time_s",
]
TUNING_COLS = [
    "segm_AP",
    "segm_AP50",
    "segm_AP75",
    "segm_AR100",
    "cls_accuracy",
    "epochs_run",
    "train_time_s",
]


def _load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _frame(rows: dict[str, dict[str, Any]], cols: Sequence[str]) -> pd.DataFrame:
    df = pd.DataFrame.from_dict(rows, orient="index")
    df = df[[c for c in cols if c in df.columns]] if len(df) else df
    df.index.name = "model"
    return df


def default_runs(metrics_dir: Path, names: Sequence[str], cols: Sequence[str]) -> pd.DataFrame:
    """Test metrics of the course-notebook runs (whole-photo classifiers or segmentation models)."""
    rows = {}
    for n in names:
        r = _load(metrics_dir / f"{n}.json")
        if r:
            rows[n] = dict(
                r["splits"]["test"],
                params_M=r.get("params_M"),
                infer_ms=r.get("infer_ms"),
                train_time_s=r["train_time_s"],
            )
    return _frame(rows, cols)


def crop_classifier(metrics_dir: Path, archs: Sequence[str], class_names: Sequence[str]) -> pd.DataFrame:
    """Crop classifiers: bag-level metrics on every annotated test bag, plus image-level metrics."""
    rows = {}
    for arch in archs:
        r = _load(metrics_dir / f"extra_crop_{arch}.json")
        if not r:
            continue
        b, im = r["bag_level"], r["image_level"]
        rows[f"crop_{arch}"] = dict(
            train_crops=r["n_crops"]["train"],
            test_bags=b["n"],
            bag_accuracy=b["accuracy"],
            bag_macro_f1=b["macro_f1"],
            bag_kappa=b["kappa"],
            img_accuracy=im["accuracy"],
            img_macro_f1=im["macro_f1"],
            img_kappa=im["kappa"],
            **{f"bag_f1_{c}": b[f"f1_{c}"] for c in class_names},
        )
    return _frame(rows, list(next(iter(rows.values())).keys()) if rows else [])


def crop_vs_whole_photo(metrics_dir: Path, archs: Sequence[str]) -> pd.DataFrame:
    """Image-level accuracy / macro-F1 of whole-photo vs crop classifiers on the same test photos."""
    rows = {}
    for arch in archs:
        whole, crop = _load(metrics_dir / f"{arch}.json"), _load(metrics_dir / f"extra_crop_{arch}.json")
        if whole and crop:
            t, im = whole["splits"]["test"], crop["image_level"]
            rows[arch] = dict(
                default_img_accuracy=t["accuracy"],
                crop_img_accuracy=im["accuracy"],
                default_img_macro_f1=t["macro_f1"],
                crop_img_macro_f1=im["macro_f1"],
            )
    return _frame(
        rows, ["default_img_accuracy", "crop_img_accuracy", "default_img_macro_f1", "crop_img_macro_f1"]
    )


def segmentation_tuning(metrics_dir: Path, defaults: Sequence[str], tuning: Sequence[str]) -> pd.DataFrame:
    """Default segmentation runs next to the tuning runs (same split, same evaluator)."""
    rows = {}
    for n in defaults:
        r = _load(metrics_dir / f"{n}.json")
        if r:
            rows[f"{n} (default)"] = dict(
                r["splits"]["test"], train_time_s=r["train_time_s"], epochs_run=len(r.get("history", []))
            )
    for n in tuning:
        r = _load(metrics_dir / f"extra_seg_{n}.json")
        if r:
            rows[n] = dict(r["test"], train_time_s=r["train_time_s"], epochs_run=r["epochs_run"])
    return _frame(rows, TUNING_COLS).astype(float)


def two_stage_pipeline(metrics_dir: Path, detector: str) -> pd.DataFrame:
    """Detector alone vs detector + each crop classifier, on whole test photos without annotations."""
    r = _load(metrics_dir / f"pipeline_{detector}.json")
    return _frame(r["rows"], list(next(iter(r["rows"].values())).keys())) if r else pd.DataFrame()


def pipeline_vs_whole_photo(metrics_dir: Path, detector: str, archs: Sequence[str]) -> pd.DataFrame:
    """Image-level comparison: whole-photo classifiers vs the two-stage pipeline."""
    p = _load(metrics_dir / f"pipeline_{detector}.json")
    if p is None:
        return pd.DataFrame()
    rows = {}
    for arch in archs:
        r = _load(metrics_dir / f"{arch}.json")
        if r:
            t = r["splits"]["test"]
            rows[f"default {arch} (whole photo)"] = dict(
                img_accuracy=t["accuracy"], img_macro_f1=t["macro_f1"], img_kappa=t["kappa"]
            )
    for name, m in p["rows"].items():
        rows[name] = {k: m[k] for k in ("img_accuracy", "img_macro_f1", "img_kappa")}
    return _frame(rows, ["img_accuracy", "img_macro_f1", "img_kappa"])


def write_all(metrics_dir: str | Path, out_dir: str | Path, cfg: dict[str, Any]) -> list[Path]:
    """Build every table that has its input files and write it to `out_dir` (rounded to 3 decimals)."""
    metrics_dir, out_dir = Path(metrics_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    archs, classes = cfg["classifier"]["archs"], cfg["classes"]
    seg_defaults = ["yolo11n-seg", "yolo11s-seg", "maskrcnn_r50fpn"]
    detector = cfg["pipeline"]["detector"]
    tables = {
        "classifiers_whole_photo": default_runs(metrics_dir, archs, CLS_COLS),
        "segmentation_default": default_runs(metrics_dir, seg_defaults, SEG_COLS),
        "crop_classifier": crop_classifier(metrics_dir, archs, classes),
        "crop_vs_whole_photo": crop_vs_whole_photo(metrics_dir, archs),
        "segmentation_tuning": segmentation_tuning(
            metrics_dir, seg_defaults, [t["name"] for t in cfg["tuning"]]
        ),
        "two_stage_pipeline": two_stage_pipeline(metrics_dir, detector),
        "pipeline_vs_whole_photo": pipeline_vs_whole_photo(metrics_dir, detector, archs),
    }
    written = []
    for name, df in tables.items():
        if len(df):
            path = out_dir / f"{name}.csv"
            df.round(3).to_csv(path, lineterminator="\n")
            written.append(path)
    return written
