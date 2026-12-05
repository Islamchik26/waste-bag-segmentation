import json

import pandas as pd
import pytest

from wastebags.tables import crop_vs_whole_photo, segmentation_tuning, write_all

CFG = dict(
    classes=["food_waste", "general_waste", "recyclable_waste"],
    classifier=dict(archs=["resnet50"]),
    pipeline=dict(detector="yolo11s-seg"),
    tuning=[dict(name="maskrcnn_30ep")],
)


def _write(path, obj) -> None:
    path.write_text(json.dumps(obj))


@pytest.fixture
def metrics_dir(tmp_path):
    _write(
        tmp_path / "resnet50.json",
        dict(
            splits=dict(test=dict(accuracy=0.7719, macro_f1=0.658, kappa=0.577, balanced_acc=0.64)),
            params_M=23.5,
            infer_ms=1.5,
            train_time_s=109.7,
        ),
    )
    _write(
        tmp_path / "extra_crop_resnet50.json",
        dict(
            n_crops=dict(train=1057),
            image_level=dict(accuracy=0.8947, macro_f1=0.925, kappa=0.806),
            bag_level=dict(
                n=233,
                accuracy=0.914,
                macro_f1=0.923,
                kappa=0.865,
                f1_food_waste=1.0,
                f1_general_waste=0.861,
                f1_recyclable_waste=0.908,
            ),
        ),
    )
    _write(
        tmp_path / "maskrcnn_r50fpn.json",
        dict(splits=dict(test=dict(segm_AP=0.65)), train_time_s=788.6, history=[{}] * 15),
    )
    _write(
        tmp_path / "extra_seg_maskrcnn_30ep.json",
        dict(test=dict(segm_AP=0.703), train_time_s=1549.4, epochs_run=30),
    )
    return tmp_path


def test_crop_vs_whole_photo(metrics_dir) -> None:
    df = crop_vs_whole_photo(metrics_dir, ["resnet50", "convnext_tiny"])
    assert list(df.index) == ["resnet50"]
    assert df.loc["resnet50", "crop_img_accuracy"] == pytest.approx(0.8947)


def test_segmentation_tuning_puts_defaults_first(metrics_dir) -> None:
    df = segmentation_tuning(metrics_dir, ["yolo11n-seg", "maskrcnn_r50fpn"], ["maskrcnn_30ep"])
    assert list(df.index) == ["maskrcnn_r50fpn (default)", "maskrcnn_30ep"]
    assert df["epochs_run"].tolist() == [15.0, 30.0]


def test_write_all_skips_tables_without_inputs(metrics_dir, tmp_path) -> None:
    written = {p.stem for p in write_all(metrics_dir, tmp_path / "out", CFG)}
    assert written == {
        "classifiers_whole_photo",
        "segmentation_default",
        "crop_classifier",
        "crop_vs_whole_photo",
        "segmentation_tuning",
    }
    df = pd.read_csv(tmp_path / "out" / "classifiers_whole_photo.csv", index_col="model")
    assert df.loc["resnet50", "accuracy"] == 0.772  # rounded to 3 decimals
