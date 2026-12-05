from wastebags.crops import crop_box, detection_crop_box, make_crops


def test_crop_box_adds_ten_percent_margin() -> None:
    assert crop_box(100, 200, 200, 400, img_w=1000, img_h=1000, pad=0.10) == (90, 180, 210, 420)


def test_crop_box_is_clipped_to_the_image() -> None:
    assert crop_box(5, 5, 95, 95, img_w=100, img_h=100, pad=0.10) == (0, 0, 100, 100)


def test_make_crops_skips_small_bags_and_keeps_labels() -> None:
    recs = [
        dict(
            path="a.jpg",
            w=500,
            h=500,
            anns=[
                dict(bbox=[10, 10, 100, 50], cat=2, area=4000.0),
                dict(bbox=[300, 300, 10, 80], cat=1, area=600.0),  # 10 px wide -> skipped
            ],
        )
    ]
    crops = make_crops(recs, pad=0.10, min_size=16)
    assert crops == [dict(img=0, path="a.jpg", box=(0, 5, 120, 65), label=2, area=4000.0)]


def test_detection_crop_box_degenerate_box_becomes_two_pixels() -> None:
    assert detection_crop_box([50.0, 50.0, 50.4, 50.4], 100, 100) == (50, 50, 52, 52)
    assert detection_crop_box([10.0, 10.0, 60.0, 30.0], 100, 100) == (5, 8, 65, 32)
