"""Score the two-stage pipeline on the whole test photos (annotations used only for scoring).

python scripts/evaluate_pipeline.py --config configs/default.yaml [--weights-dir outputs/runs]

Rows: the detector alone (its own class per bag) and detector + each crop classifier.
Writes <work_dir>/metrics/pipeline_<detector>.json.
"""

from __future__ import annotations

from wastebags.cli import base_parser, load_splits, setup, write_json
from wastebags.config import find_weights
from wastebags.evaluate import pipeline_metrics
from wastebags.models import default_device, load_classifier, yolo_predict
from wastebags.pipeline import filter_detections, relabel_with_classifier


def main() -> None:
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--weights-dir", help="folder with one sub-folder per run (default: <work_dir>/runs)")
    args = p.parse_args()
    cfg, dirs = setup(args)
    weights_dir = args.weights_dir or dirs.runs
    test = load_splits(args, cfg, dirs)["test"]
    classes, pcfg, device = cfg["classes"], cfg["pipeline"], default_device()
    detector, images = pcfg["detector"], [r["path"] for r in test]

    raw, _ = yolo_predict(
        find_weights(weights_dir, detector),
        images,
        cfg["yolo"]["imgsz"],
        cfg["yolo"]["eval_conf"],
        cfg["yolo"]["eval_iou"],
        cfg["yolo"]["max_det"],
        device,
    )
    dets = [filter_detections(d, pcfg["det_conf"], pcfg["det_nms_iou"]) for d in raw]
    print(
        f"{detector} found {sum(len(d['scores']) for d in dets)} bags in {len(test)} test photos "
        f"(annotated: {sum(len(r['anns']) for r in test)})"
    )

    rows = {f"{detector} alone": pipeline_metrics(test, dets, classes, pcfg["match_iou"])}
    for arch in cfg["classifier"]["archs"]:
        clf = load_classifier(arch, find_weights(weights_dir, f"crop_{arch}"), len(classes), device)
        relabeled = relabel_with_classifier(
            clf, images, dets, cfg["crops"]["pad"], cfg["classifier"]["img_size"], device
        )
        rows[f"{detector} + crop_{arch}"] = pipeline_metrics(test, relabeled, classes, pcfg["match_iou"])

    for name, m in rows.items():
        print(
            f"  {name:<34} image acc {m['img_accuracy']:.3f} | bags found {m['bags_found']:.3f} | "
            f"class correct (found) {m['class_correct_of_found']:.3f} | mask AP {m['segm_AP']:.3f}"
        )
    out = write_json(
        dict(detector=detector, settings=pcfg, rows=rows), dirs.metrics / f"pipeline_{detector}.json"
    )
    print(f"-> {out}")


if __name__ == "__main__":
    main()
