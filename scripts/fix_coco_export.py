"""Repair image file names in a Roboflow COCO export (drop `_HEIC`, zero-pad numbers).

python scripts/fix_coco_export.py --src data/roboflow_export.zip --dst data/coco_export.zip
"""

from __future__ import annotations

import argparse

from wastebags.data import fix_coco_export


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", required=True, help="original Roboflow zip (not modified)")
    p.add_argument("--dst", required=True, help="repaired zip to write")
    args = p.parse_args()
    n = fix_coco_export(args.src, args.dst)
    print(f"renamed {n} images -> {args.dst}")


if __name__ == "__main__":
    main()
