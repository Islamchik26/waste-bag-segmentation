import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import explorer as ex  # noqa: E402
from wastebags.predict import Bag, Prediction  # noqa: E402


def _bag(label: int, score: float, x0: int) -> Bag:
    mask = np.zeros((60, 80), bool)
    mask[10:40, x0 : x0 + 20] = True
    return Bag(box=(x0, 10, x0 + 20, 40), label=label, score=score, mask=mask)


def test_bag_prediction_is_drawn_and_tabulated():
    bags = [_bag(0, 0.5, 5), _bag(2, 0.9, 40)]
    pred = Prediction(image=Image.new("RGB", (80, 60)), bags=bags, image_label=2, ms=12)
    img = ex.draw(pred)
    assert img.shape == (60, 80, 3) and img.any()
    assert ex.bag_rows(pred) == [[1, "recyclable_waste", 0.9, 600], [2, "food_waste", 0.5, 600]]
    row = ex.summary("yolo11s-seg", pred)
    assert row == ["YOLO11s-seg", "recyclable_waste", "1 food, 0 general, 1 recyclable", 12]
    assert ex.summary("yolo11s-seg", Prediction(image=pred.image))[1:3] == [
        "no bag found",
        "0 food, 0 general, 0 recyclable",
    ]


def test_whole_photo_prediction_gets_a_banner():
    pred = Prediction(image=Image.new("RGB", (200, 150)), image_label=1, image_proba=[0.1, 0.7, 0.2], ms=3)
    img = ex.draw(pred)
    assert (img[2, 2] == ex.CLASS_RGB[1]).all()  # banner in the class colour
    assert ex.summary("resnet50", pred)[1:3] == ["general_waste", "-"]


def test_titles_and_scores_for_every_choice():
    for name in ex.SEGMENTERS + ex.ARCHS + [f"two_stage:{a}" for a in ex.ARCHS]:
        assert ex.title(name) and ex.info(name).startswith("Test split")
