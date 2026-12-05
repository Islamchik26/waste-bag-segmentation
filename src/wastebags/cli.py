"""Shared command-line plumbing for the scripts in scripts/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .config import WorkDirs, load_config
from .data import Record, apply_split, load_records, make_splits, save_split


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default="configs/default.yaml", help="YAML config file")
    p.add_argument("--work-dir", help="override paths.work_dir (outputs: runs, metrics, tables, figures)")
    p.add_argument("--records", help="records JSON (default: <work_dir>/records.json)")
    p.add_argument(
        "--image-dir", help="folder with the standardized images, if they moved since the records were built"
    )
    return p


def setup(args: argparse.Namespace) -> tuple[dict[str, Any], WorkDirs]:
    cfg = load_config(args.config)
    if args.work_dir:
        cfg["paths"]["work_dir"] = args.work_dir
    return cfg, WorkDirs.from_config(cfg)


def load_splits(args: argparse.Namespace, cfg: dict[str, Any], dirs: WorkDirs) -> dict[str, list[Record]]:
    """Records -> train/val/test split. The first call saves the split to <work_dir>/split.json,
    later calls reuse it, so every script (and every scikit-learn version) sees the same images."""
    recs = load_records(args.records or dirs.records, args.image_dir)
    if dirs.split.exists():
        return apply_split(recs, dirs.split)
    splits = make_splits(recs, cfg["seed"], cfg["split"]["test_folds"], cfg["split"]["val_folds"])
    save_split(splits, dirs.split)
    print(f"split saved: {dirs.split} (" + ", ".join(f"{k} {len(v)}" for k, v in splits.items()) + ")")
    return splits


def write_json(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=float)
    return path
