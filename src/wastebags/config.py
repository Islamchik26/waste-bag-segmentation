"""Configuration loading, seeding and the layout of the output folder."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML config file (see configs/default.yaml)."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and (if installed) PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass(frozen=True)
class WorkDirs:
    """Where scripts read and write generated files (everything below `work_dir` is git-ignored)."""

    root: Path

    @property
    def std(self) -> Path:
        """Standardized images (auto-oriented, downscaled)."""
        return self.root / "std"

    @property
    def records(self) -> Path:
        """Cached image/annotation records (JSON)."""
        return self.root / "records.json"

    @property
    def split(self) -> Path:
        """Image ids of the train/val/test split (written on first use, then reused)."""
        return self.root / "split.json"

    @property
    def runs(self) -> Path:
        """Model weights, one folder per run."""
        return self.root / "runs"

    @property
    def metrics(self) -> Path:
        """One metrics JSON per run (same file names as the course notebook)."""
        return self.root / "metrics"

    @property
    def tables(self) -> Path:
        return self.root / "tables"

    @property
    def figures(self) -> Path:
        return self.root / "figures"

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> WorkDirs:
        return cls(Path(cfg["paths"]["work_dir"]))


def find_weights(runs_dir: str | Path, name: str) -> Path:
    """Locate `best.pt` of a run, in either the plain or the Ultralytics folder layout."""
    runs_dir = Path(runs_dir)
    for folder in (name, f"extra_{name}"):
        for rel in ("best.pt", "train/weights/best.pt"):
            p = runs_dir / folder / rel
            if p.exists():
                return p
    raise FileNotFoundError(f"no best.pt for run '{name}' in {runs_dir}")
