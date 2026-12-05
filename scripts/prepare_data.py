"""Extract the COCO export, standardize the images and cache the records; print the split.

python scripts/prepare_data.py --config configs/default.yaml
"""

from __future__ import annotations

import zipfile
from collections import Counter
from pathlib import Path

from wastebags.cli import base_parser, load_splits, setup
from wastebags.data import build_records, save_records


def main() -> None:
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--force", action="store_true", help="rebuild the records even if they are cached")
    args = p.parse_args()
    cfg, dirs = setup(args)
    records_path = Path(args.records or dirs.records)

    if records_path.exists() and not args.force:
        print(f"records cached: {records_path}")
    else:
        data_dir = Path(cfg["paths"]["data_dir"])
        if not data_dir.exists():
            with zipfile.ZipFile(cfg["paths"]["coco_zip"]) as z:
                z.extractall(data_dir)
        recs = build_records(
            data_dir, dirs.std, cfg["classes"], cfg["data"]["max_side"], cfg["audit"]["near_dup_hamming"]
        )
        save_records(recs, records_path)
        print(f"{len(recs)} images -> {records_path}")

    splits = load_splits(args, cfg, dirs)
    for name, recs in splits.items():
        n_bags = sum(len(r["anns"]) for r in recs)
        labels = Counter(cfg["classes"][r["label"]] for r in recs)
        single = sum(len(r["anns"]) == 1 for r in recs) / max(1, len(recs))
        print(
            f"{name:<5} {len(recs):3d} photos, {n_bags:4d} bags, "
            f"single-bag photos {single:.1%}, labels {dict(labels)}"
        )


if __name__ == "__main__":
    main()
