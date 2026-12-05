import json
import zipfile

import numpy as np
import pytest
from PIL import Image

from wastebags.data import (
    apply_split,
    base_id_of,
    build_records,
    fix_base_id,
    fix_coco_export,
    load_records,
    make_splits,
    poly_area,
    save_split,
    standardize_image,
)

CLASSES = ["food_waste", "general_waste", "recyclable_waste"]


@pytest.mark.parametrize(
    ("raw", "fixed"),
    [
        ("20240001_017_HEIC", "20240001_017"),
        ("20240001_017_heic", "20240001_017"),
        ("20240001_017_HEIF", "20240001_017"),
        ("name_1", "name_001"),
        ("name_42", "name_042"),
        ("name_7_HEIC", "name_007"),
        ("20240001_017", "20240001_017"),
        ("20240001_100", "20240001_100"),
    ],
)
def test_fix_base_id(raw: str, fixed: str) -> None:
    assert fix_base_id(raw) == fixed


def test_base_id_of_strips_roboflow_suffixes() -> None:
    assert base_id_of("20240001_017_HEIC_jpg.rf.a1b2c3d4.jpg") == "20240001_017_HEIC"
    assert base_id_of("20240001_017.jpg") == "20240001_017"


def test_poly_area() -> None:
    assert poly_area([0, 0, 2, 0, 2, 3, 0, 3]) == pytest.approx(6.0)
    assert poly_area([0, 0, 4, 0, 0, 4]) == pytest.approx(8.0)


def test_standardize_image_downscales_long_side_only() -> None:
    assert standardize_image(Image.new("RGB", (2000, 1000)), 1024).size == (1024, 512)
    assert standardize_image(Image.new("RGB", (800, 600)), 1024).size == (800, 600)
    assert standardize_image(Image.new("L", (10, 10)), 1024).mode == "RGB"


def _write_export(folder, file_name: str, size=(2000, 1000)) -> None:
    """A one-image COCO export: one food bag polygon, one box-only general bag, one unknown class."""
    folder.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (120, 120, 120)).save(folder / file_name)
    coco = dict(
        images=[dict(id=1, file_name=file_name, width=size[0], height=size[1])],
        annotations=[
            dict(
                id=1,
                image_id=1,
                category_id=1,
                segmentation=[[100, 100, 900, 100, 900, 700, 100, 700]],
                bbox=[100, 100, 800, 600],
            ),
            dict(id=2, image_id=1, category_id=2, segmentation=[], bbox=[1000, 200, 200, 200]),
            dict(id=3, image_id=1, category_id=9, segmentation=[[0, 0, 10, 0, 10, 10]], bbox=[0, 0, 10, 10]),
        ],
        categories=[
            dict(id=1, name="food_waste"),
            dict(id=2, name="General Waste"),
            dict(id=9, name="other"),
        ],
    )
    (folder / "_annotations.coco.json").write_text(json.dumps(coco))


def test_build_records_scales_annotations(tmp_path) -> None:
    _write_export(tmp_path / "export" / "train", "s1_001_jpg.rf.abc123.jpg")
    recs = build_records(tmp_path / "export", tmp_path / "std", CLASSES, max_side=1000)
    assert len(recs) == 1
    r = recs[0]
    assert (r["base_id"], r["w"], r["h"], r["raw_w"], r["raw_h"]) == ("s1_001", 1000, 500, 2000, 1000)
    assert [a["cat"] for a in r["anns"]] == [0, 1]  # unknown class dropped, "General Waste" normalized
    assert r["anns"][0]["bbox"] == pytest.approx([50, 50, 400, 300])
    assert r["anns"][1]["polys"][0] == pytest.approx(
        [500, 100, 600, 100, 600, 200, 500, 200]
    )  # box -> polygon
    assert r["label"] == 0  # the largest bag
    assert r["geom_ok"] and (tmp_path / "std" / "s1_001.jpg").exists()


def test_fix_coco_export_renames_files_and_json(tmp_path) -> None:
    export = tmp_path / "export"
    _write_export(export / "train", "s1_7_HEIC_jpg.rf.abc123.jpg")
    src = tmp_path / "src.zip"
    with zipfile.ZipFile(src, "w") as z:
        for p in export.rglob("*"):
            z.write(p, p.relative_to(export))
    assert fix_coco_export(src, tmp_path / "fixed.zip") == 1
    with zipfile.ZipFile(tmp_path / "fixed.zip") as z:
        names = z.namelist()
        coco = json.loads(z.read(next(n for n in names if n.endswith(".json"))))
    assert "train/s1_007_jpg.rf.abc123.jpg" in [n.replace("\\", "/") for n in names]
    assert coco["images"][0]["file_name"] == "s1_007_jpg.rf.abc123.jpg"
    with zipfile.ZipFile(src) as z:  # source left untouched
        assert any("s1_7_HEIC" in n for n in z.namelist())


def test_load_records_rebases_paths(tmp_path) -> None:
    (tmp_path / "r.json").write_text(json.dumps([dict(path="/content/drive/std/team/a_001.jpg")]))
    recs = load_records(tmp_path / "r.json", image_dir=tmp_path / "imgs")
    assert recs[0]["path"] == str(tmp_path / "imgs" / "a_001.jpg")


def test_make_splits_is_disjoint_stratified_and_keeps_clusters_together() -> None:
    rng = np.random.default_rng(0)
    recs = [dict(base_id=f"s_{i:03d}", label=i % 3, geom_ok=True, cluster=i, anns=[]) for i in range(140)]
    for r in recs[:4]:
        r["cluster"] = 999  # four near-duplicates
    recs.append(dict(base_id="bad", label=-1, geom_ok=True, cluster=500, anns=[]))  # unusable
    rng.shuffle(recs)
    s = make_splits(recs, seed=42)
    ids = {k: {r["base_id"] for r in v} for k, v in s.items()}
    assert sum(map(len, ids.values())) == 140 and "bad" not in set().union(*ids.values())
    assert not (ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"])
    assert 15 <= len(ids["test"]) <= 25
    homes = [k for k, v in s.items() for r in v if r["cluster"] == 999]
    assert len(set(homes)) == 1
    assert {r["label"] for r in s["test"]} == {0, 1, 2}


def test_saved_split_is_reapplied_in_order(tmp_path) -> None:
    recs = [dict(base_id=f"s_{i:03d}", label=i % 3, geom_ok=True, cluster=i, anns=[]) for i in range(70)]
    s = make_splits(recs, seed=42)
    save_split(s, tmp_path / "split.json")
    again = apply_split(list(reversed(recs)), tmp_path / "split.json")
    assert {k: [r["base_id"] for r in v] for k, v in again.items()} == {
        k: [r["base_id"] for r in v] for k, v in s.items()
    }
    with pytest.raises(ValueError):
        apply_split(recs[:10], tmp_path / "split.json")
