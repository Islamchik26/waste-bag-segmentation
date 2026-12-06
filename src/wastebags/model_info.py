"""Test-split scores of the released models, shown in the demo app and the Hugging Face model card.

Test split: 57 photos with 233 annotated bags. Values are copied from results/tables/;
tests/test_model_info.py fails if they drift apart.
"""

from __future__ import annotations

TEST_PHOTOS, TEST_BAGS = 57, 233

# name -> (mask AP, mask AP50), COCO evaluator  [segmentation_tuning.csv]
SEGMENTATION = {
    "yolo11n-seg": (0.627, 0.767),
    "yolo11s-seg": (0.635, 0.780),
    "maskrcnn_r50fpn": (0.650, 0.797),
    "yolo11s_100ep": (0.617, 0.783),
    "yolo11s_1024px": (0.653, 0.795),
    "yolo11m_640px": (0.660, 0.793),
    "maskrcnn_30ep": (0.703, 0.859),
}

# arch -> (accuracy, macro-F1), one label per photo  [classifiers_whole_photo.csv]
WHOLE_PHOTO = {
    "resnet50": (0.772, 0.658),
    "efficientnet_b0": (0.719, 0.652),
    "convnext_tiny": (0.772, 0.839),
}

# arch -> (image accuracy of YOLO11s-seg + crop classifier  [two_stage_pipeline.csv],
#          bag accuracy on the annotated boxes, an upper bound  [crop_classifier.csv])
PER_BAG = {
    "resnet50": (0.877, 0.914),
    "efficientnet_b0": (0.877, 0.914),
    "convnext_tiny": (0.912, 0.923),
}


def describe(name: str) -> str:
    """One line with the test scores of a model name from `wastebags.predict.MODEL_SPECS`."""
    test = f"Test split ({TEST_PHOTOS} photos, {TEST_BAGS} bags)"
    if name in SEGMENTATION:
        ap, ap50 = SEGMENTATION[name]
        return f"{test}: mask AP {ap:.3f}, mask AP50 {ap50:.3f}."
    if name in WHOLE_PHOTO:
        acc, f1 = WHOLE_PHOTO[name]
        return f"{test}: photo accuracy {acc:.3f}, macro-F1 {f1:.3f} (one label per photo)."
    arch = name.removeprefix("crop_")
    if name.startswith("crop_") and arch in PER_BAG:
        img_acc, bag_acc = PER_BAG[arch]
        return (
            f"{test}: photo accuracy {img_acc:.3f} with YOLO11s-seg finding the bags; "
            f"bag accuracy {bag_acc:.3f} on annotated boxes (upper bound)."
        )
    raise KeyError(name)
