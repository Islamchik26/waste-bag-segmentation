"""Dataset loading: file-name repair, COCO export parsing, image standardization and splits.

The Roboflow export (format "COCO Segmentation") is turned into a list of *records*, one per
image, each holding the standardized image path and its bag annotations (class, polygons, box).
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

Record = dict[str, Any]

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ----------------------------------------------------------------------------- file names
def base_id_of(fname: str) -> str:
    """Image id without Roboflow additions: `20240001_017_jpg.rf.ab12cd.jpg` -> `20240001_017`."""
    stem = Path(fname).stem
    stem = re.sub(r"^[0-9a-f]{8}-", "", stem)  # Label Studio upload prefix
    stem = re.sub(r"\.rf\.[0-9a-zA-Z]+$", "", stem)  # Roboflow hash
    stem = re.sub(r"_(jpg|jpeg|png)$", "", stem, flags=re.I)  # Roboflow extension echo
    return stem


def fix_base_id(bid: str) -> str:
    """Repair an image id to the `<studentID>_<NNN>` scheme.

    - drops the `_HEIC` / `_HEIF` suffix kept from iPhone photos: `20240001_017_HEIC` -> `20240001_017`
    - zero-pads the image number to three digits: `name_1` -> `name_001`
    """
    bid = re.sub(r"_(heic|heif)$", "", bid, flags=re.I)
    m = re.match(r"^(.+)_(\d{1,2})$", bid)
    return f"{m.group(1)}_{int(m.group(2)):03d}" if m else bid


def fix_coco_export(src_zip: str | Path, dst_zip: str | Path) -> int:
    """Copy a Roboflow COCO export with repaired file names (images and JSON entries).

    Returns the number of renamed images. The source zip is not modified.
    """
    src_zip, dst_zip = Path(src_zip), Path(dst_zip)
    renamed = 0
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        with zipfile.ZipFile(src_zip) as z:
            z.extractall(tmp)
        for jp in tmp.rglob("*.json"):
            with open(jp, encoding="utf-8") as f:
                d = json.load(f)
            if not isinstance(d, dict) or "images" not in d:
                continue
            for im in d["images"]:
                fn = im["file_name"]
                bid = base_id_of(fn)
                new_bid = fix_base_id(bid)
                if new_bid == bid or not fn.startswith(bid):
                    continue
                new_fn = new_bid + fn[len(bid) :]
                if (jp.parent / fn).exists():
                    (jp.parent / fn).rename(jp.parent / new_fn)
                im["file_name"] = new_fn
                renamed += 1
            with open(jp, "w", encoding="utf-8") as f:
                json.dump(d, f)
        dst_zip.parent.mkdir(parents=True, exist_ok=True)
        dst_zip.unlink(missing_ok=True)
        shutil.make_archive(str(dst_zip.with_suffix("")), "zip", tmp)
    return renamed


# ----------------------------------------------------------------------------- geometry
def poly_area(flat: Sequence[float]) -> float:
    """Area of a polygon given as a flat `[x0, y0, x1, y1, ...]` list (shoelace formula)."""
    a = np.asarray(flat, dtype=np.float64)
    xs, ys = a[0::2], a[1::2]
    return 0.5 * abs(float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))


def rasterize(polys: Sequence[Sequence[float]], h: int, w: int) -> np.ndarray:
    """Fill polygons into an `h x w` uint8 mask."""
    m = np.zeros((h, w), np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round(np.array(p).reshape(-1, 2)).astype(np.int32)], 1)
    return m


def _rle_to_polys(seg: dict[str, Any], h: int, w: int) -> list[list[float]]:
    from pycocotools import mask as mask_util

    rle = mask_util.frPyObjects(seg, h, w) if isinstance(seg.get("counts"), list) else seg
    m = mask_util.decode(rle)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1).astype(float).tolist() for c in cnts if len(c) >= 3]


def parse_segmentation(seg: Any, w: int, h: int) -> list[list[float]]:
    """COCO segmentation (polygon list or RLE) -> list of flat polygons."""
    if isinstance(seg, list):
        return [[float(v) for v in p] for p in seg if isinstance(p, (list, tuple)) and len(p) >= 6]
    if isinstance(seg, dict):
        try:
            return _rle_to_polys(seg, h, w)
        except Exception:
            return []
    return []


# ----------------------------------------------------------------------------- images
def standardize_image(im: Image.Image, max_side: int) -> Image.Image:
    """Apply EXIF orientation, convert to RGB and downscale so the long side is <= `max_side`."""
    im = ImageOps.exif_transpose(im).convert("RGB")
    w0, h0 = im.size
    scale = min(1.0, max_side / max(w0, h0))
    if scale < 1:
        im = im.resize((max(1, round(w0 * scale)), max(1, round(h0 * scale))), Image.LANCZOS)
    return im


def dhash_hex(gray: np.ndarray) -> str:
    """64-bit difference hash of a grayscale image, as hex."""
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return format(int("".join("1" if b else "0" for b in bits), 2), "016x")


def assign_clusters(recs: list[Record], max_hamming: int) -> None:
    """Group near-duplicate images (dHash distance <= `max_hamming`) into `rec["cluster"]` (union-find)."""
    parent = list(range(len(recs)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    hs = [int(r["dhash"], 16) for r in recs]
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            if bin(hs[i] ^ hs[j]).count("1") <= max_hamming:
                parent[find(i)] = find(j)
    for i, r in enumerate(recs):
        r["cluster"] = find(i)


# ----------------------------------------------------------------------------- records
def _norm_name(s: Any) -> str:
    return re.sub(r"[\s\-]+", "_", str(s).strip().lower())


def _is_coco_json(p: Path) -> bool:
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        return isinstance(d, dict) and "images" in d and "annotations" in d
    except Exception:
        return False


def _collect_candidates(data_dir: Path) -> dict[str, dict[str, Any]]:
    """One entry per unique image id: image path, COCO image entry, its annotations, category names."""
    name_index: dict[str, Path] = {}
    for p in data_dir.rglob("*"):
        if p.suffix.lower() in IMG_EXT:
            name_index.setdefault(p.name, p)
    cands: dict[str, dict[str, Any]] = {}
    for jp in (p for p in sorted(data_dir.rglob("*.json")) if _is_coco_json(p)):
        with open(jp, encoding="utf-8") as f:
            d = json.load(f)
        cats = {c["id"]: c["name"] for c in d.get("categories", [])}
        by_img: dict[int, list[dict[str, Any]]] = {}
        for a in d["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        for im in d["images"]:
            fn = im["file_name"]
            p: Path | None = jp.parent / fn
            if not p.exists():
                p = jp.parent / Path(fn).name
            if not p.exists():
                p = name_index.get(Path(fn).name)
            if p is None or not p.exists():
                continue
            bid = base_id_of(fn)
            if bid not in cands:  # skip duplicates, e.g. augmented copies
                cands[bid] = dict(path=p, im=im, anns=by_img.get(im["id"], []), cats=cats)
    return cands


def _convert_annotations(
    anns: list[dict[str, Any]],
    cats: dict[int, str],
    class_names: Sequence[str],
    jw: int,
    jh: int,
    w: int,
    h: int,
) -> list[dict[str, Any]]:
    """COCO annotations -> bag dicts in standardized-image coordinates (class index, polygons, box, area)."""
    sx, sy = w / jw, h / jh
    out = []
    for a in anns:
        nm = cats.get(a.get("category_id"))
        if nm in class_names:
            ci = class_names.index(nm)
        elif _norm_name(nm) in class_names:
            ci = class_names.index(_norm_name(nm))
        else:
            continue
        polys = parse_segmentation(a.get("segmentation"), jw, jh)
        if not polys and a.get("bbox"):
            x, y, bw, bh = a["bbox"]
            polys = [[x, y, x + bw, y, x + bw, y + bh, x, y + bh]]
        polys = [[(v * sx if i % 2 == 0 else v * sy) for i, v in enumerate(p)] for p in polys]
        polys = [[float(np.clip(v, 0, w if i % 2 == 0 else h)) for i, v in enumerate(p)] for p in polys]
        polys = [p for p in polys if len(p) >= 6 and poly_area(p) >= 4]
        if not polys:
            continue
        pts = np.concatenate([np.array(p).reshape(-1, 2) for p in polys])
        (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
        out.append(
            dict(
                cat=ci,
                polys=polys,
                bbox=[float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                area=float(sum(poly_area(p) for p in polys)),
            )
        )
    return out


def build_records(
    data_dir: str | Path,
    std_dir: str | Path,
    class_names: Sequence[str],
    max_side: int = 1024,
    near_dup_hamming: int = 4,
) -> list[Record]:
    """Parse an extracted COCO export into records and write standardized images to `std_dir`.

    Each record: `base_id, path, w, h, raw_w, raw_h, anns, label, geom_ok, dhash, cluster`.
    `label` is the class of the largest bag (the one-label-per-photo rule of the course notebook);
    `geom_ok` is False when the annotation size does not match the image (EXIF problems).
    """
    data_dir, std_dir = Path(data_dir), Path(std_dir)
    std_dir.mkdir(parents=True, exist_ok=True)
    class_names = list(class_names)
    recs: list[Record] = []
    for bid, c in _collect_candidates(data_dir).items():
        try:
            im0 = Image.open(c["path"])
            raw_size = im0.size
            im_rgb = ImageOps.exif_transpose(im0).convert("RGB")
        except Exception:
            continue
        w0, h0 = im_rgb.size
        im = standardize_image(im_rgb, max_side)
        w, h = im.size
        out = std_dir / f"{bid}.jpg"
        im.save(out, quality=95)
        jw = c["im"].get("width") or raw_size[0]
        jh = c["im"].get("height") or raw_size[1]
        sx, sy = w / jw, h / jh
        anns = _convert_annotations(c["anns"], c["cats"], class_names, jw, jh, w, h)
        recs.append(
            dict(
                base_id=bid,
                path=str(out),
                w=w,
                h=h,
                raw_w=w0,
                raw_h=h0,
                anns=anns,
                label=max(anns, key=lambda a: a["area"])["cat"] if anns else -1,
                geom_ok=bool(abs(sx - sy) / max(sx, sy) < 0.03),
                dhash=dhash_hex(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2GRAY)),
            )
        )
    assign_clusters(recs, near_dup_hamming)
    return recs


def save_records(recs: list[Record], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(recs, f)


def load_records(path: str | Path, image_dir: str | Path | None = None) -> list[Record]:
    """Load cached records. With `image_dir`, image paths are re-pointed to that folder (same file names)."""
    with open(path, encoding="utf-8") as f:
        recs: list[Record] = json.load(f)
    if image_dir is not None:
        for r in recs:
            r["path"] = str(Path(image_dir) / Path(r["path"].replace("\\", "/")).name)
    return recs


# ----------------------------------------------------------------------------- splits
def usable(recs: list[Record]) -> list[Record]:
    """Images with at least one valid bag and consistent geometry."""
    return [r for r in recs if r["label"] >= 0 and r["geom_ok"]]


def make_splits(
    recs: list[Record], seed: int, test_folds: int = 7, val_folds: int = 6
) -> dict[str, list[Record]]:
    """Train / val / test split, stratified by image label, near-duplicate clusters kept together.

    Test = one fold of a `test_folds`-fold StratifiedGroupKFold; val = one fold of a `val_folds`-fold split
    of the rest (~72 / 14 / 14 %).

    The shuffling of StratifiedGroupKFold changed in scikit-learn 1.8: the reported results use 1.7.2.
    Save the split once (`save_split`) and reuse it (`apply_split`) to stay independent of the version.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    pool = usable(recs)
    y = np.array([r["label"] for r in pool])
    groups = np.array([r["cluster"] for r in pool])
    idx = np.arange(len(pool))
    rest, te = next(StratifiedGroupKFold(test_folds, shuffle=True, random_state=seed).split(idx, y, groups))
    tr, va = next(
        StratifiedGroupKFold(val_folds, shuffle=True, random_state=seed).split(rest, y[rest], groups[rest])
    )
    return dict(
        train=[pool[i] for i in rest[tr]], val=[pool[i] for i in rest[va]], test=[pool[i] for i in te]
    )


def save_split(splits: dict[str, list[Record]], path: str | Path) -> None:
    """Store the image ids of each split, in order."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({k: [r["base_id"] for r in v] for k, v in splits.items()}, f, indent=1)


def apply_split(recs: list[Record], path: str | Path) -> dict[str, list[Record]]:
    """Rebuild a saved split from records (same images, same order)."""
    with open(path, encoding="utf-8") as f:
        ids: dict[str, list[str]] = json.load(f)
    by_id = {r["base_id"]: r for r in recs}
    missing = [i for v in ids.values() for i in v if i not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} split images are not in the records, e.g. {missing[:3]}")
    return {k: [by_id[i] for i in v] for k, v in ids.items()}
