import numpy as np
import pytest

from wastebags.data import rasterize
from wastebags.evaluate import (
    box_iou,
    cls_metrics,
    coco_eval_seg,
    image_label_from_bags,
    image_level_from_crops,
    match_bags,
    pipeline_metrics,
)

CLASSES = ["food_waste", "general_waste", "recyclable_waste"]


def test_cls_metrics_perfect_and_no_prediction() -> None:
    m = cls_metrics([0, 1, 2, 2], [0, 1, 2, 2], CLASSES)
    assert m["accuracy"] == m["macro_f1"] == m["kappa"] == 1.0
    assert m["confusion"] == [[1, 0, 0], [0, 1, 0], [0, 0, 2]]
    m = cls_metrics([0, 1, 2, 2], [0, 1, 2, -1], CLASSES)  # -1 = no prediction, counts as wrong
    assert m["accuracy"] == 0.75 and m["recall_recyclable_waste"] == 0.5


def test_macro_f1_averages_over_present_classes_only() -> None:
    assert cls_metrics([0, 0, 1], [0, 0, 1], CLASSES)["macro_f1"] == 1.0


def test_box_iou() -> None:
    iou = box_iou(np.array([[0, 0, 10, 10]]), np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]]))
    assert iou[0] == pytest.approx([1.0, 1 / 3, 0.0])


def test_match_bags_is_one_to_one() -> None:
    gt = np.array([[0, 0, 10, 10], [20, 0, 30, 10]])
    det = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]])
    found, correct = match_bags(gt, [0, 1], det, [0, 2, 1], iou_thr=0.5)
    assert (found, correct) == (1, 1)  # two detections overlap bag 0; bag 1 is missed
    assert match_bags(gt, [0, 1], np.zeros((0, 4)), [], 0.5) == (0, 0)


def test_image_label_is_the_largest_bag() -> None:
    assert image_label_from_bags([10.0, 50.0, 20.0], [0, 2, 1]) == 2
    assert image_label_from_bags([], []) == -1


def test_image_level_from_crops() -> None:
    recs = [dict(label=0), dict(label=1), dict(label=2)]
    crops = [dict(img=0, area=5.0), dict(img=0, area=9.0), dict(img=1, area=3.0)]  # image 2 has no crop
    m = image_level_from_crops(recs, crops, [1, 0, 1], CLASSES)
    assert m["accuracy"] == pytest.approx(2 / 3)


def _scene() -> tuple[list[dict], list[dict]]:
    h, w = 100, 120
    polys = [[[10, 10, 50, 10, 50, 60, 10, 60]], [[70, 20, 110, 20, 110, 90, 70, 90]]]
    rec = dict(
        path="x.jpg",
        w=w,
        h=h,
        label=1,
        anns=[
            dict(cat=0, polys=polys[0], bbox=[10, 10, 40, 50], area=2000.0),
            dict(cat=1, polys=polys[1], bbox=[70, 20, 40, 70], area=2800.0),
        ],
    )
    det = dict(
        boxes=np.array([[10, 10, 50, 60], [70, 20, 110, 90]], float),
        scores=np.array([0.9, 0.8]),
        labels=np.array([0, 1]),
        masks=[rasterize(p, h, w).astype(bool) for p in polys],
    )
    return [rec], [det]


def test_coco_eval_seg_perfect_prediction() -> None:
    recs, dets = _scene()
    m = coco_eval_seg(recs, dets, CLASSES)
    assert m["segm_AP50"] == pytest.approx(1.0) and m["segm_AP"] >= 0.85  # 1-px rasterization differences
    assert m["bbox_AP"] == pytest.approx(1.0)
    assert m["cls_accuracy"] == 0.0  # top-scoring bag is food, image label is general (largest bag)


def test_pipeline_metrics_uses_largest_found_bag() -> None:
    recs, dets = _scene()
    m = pipeline_metrics(recs, dets, CLASSES)
    assert m["img_accuracy"] == 1.0 and m["bags_found"] == 1.0 and m["class_correct_of_found"] == 1.0
