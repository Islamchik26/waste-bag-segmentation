"""Build the result tables (CSV) from the metrics JSON files.

python scripts/make_tables.py --config configs/default.yaml [--metrics-dir DIR] [--out DIR]
"""

from __future__ import annotations

from wastebags.cli import base_parser, setup
from wastebags.tables import write_all


def main() -> None:
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--metrics-dir", help="default: <work_dir>/metrics")
    p.add_argument("--out", help="default: <work_dir>/tables")
    args = p.parse_args()
    cfg, dirs = setup(args)
    for path in write_all(args.metrics_dir or dirs.metrics, args.out or dirs.tables, cfg):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
