from pathlib import Path

import pandas as pd
import pytest

from wastebags.model_info import PER_BAG, SEGMENTATION, WHOLE_PHOTO, describe
from wastebags.predict import MODEL_SPECS

TABLES = Path(__file__).resolve().parents[1] / "results" / "tables"


def _table(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / f"{name}.csv", index_col=0)


def test_segmentation_scores_match_table():
    t = _table("segmentation_tuning")
    for name, (ap, ap50) in SEGMENTATION.items():
        row = t.loc[f"{name} (default)" if f"{name} (default)" in t.index else name]
        assert (ap, ap50) == pytest.approx((row["segm_AP"], row["segm_AP50"]))


def test_classifier_scores_match_tables():
    whole, pipe = _table("classifiers_whole_photo"), _table("two_stage_pipeline")
    crop = _table("crop_classifier")
    for arch, (acc, f1) in WHOLE_PHOTO.items():
        assert (acc, f1) == pytest.approx((whole.loc[arch, "accuracy"], whole.loc[arch, "macro_f1"]))
    for arch, (img_acc, bag_acc) in PER_BAG.items():
        assert img_acc == pytest.approx(pipe.loc[f"yolo11s-seg + crop_{arch}", "img_accuracy"])
        assert bag_acc == pytest.approx(crop.loc[f"crop_{arch}", "bag_accuracy"])


def test_every_model_has_a_description():
    for name in MODEL_SPECS:
        assert describe(name).startswith("Test split")
