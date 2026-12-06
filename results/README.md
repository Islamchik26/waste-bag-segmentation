# Results

All numbers are on the **test split: 57 photos with 233 annotated bags** (3 food / 25 general / 29 recyclable
by photo label). The test set is small, so differences below about 0.03 can be noise.
How each metric is measured: [docs/method.md](../docs/method.md).

## `metrics/`: one JSON per run

Raw output of each training or evaluation run. Every table below is built from these files with
`python scripts/make_tables.py --metrics-dir results/metrics --out results/tables`.

| File | Run |
|---|---|
| `resnet50.json`, `efficientnet_b0.json`, `convnext_tiny.json` | whole-photo classifiers (course baseline) |
| `yolo11n-seg.json`, `yolo11s-seg.json`, `maskrcnn_r50fpn.json` | segmentation models (course baseline) |
| `extra_crop_<arch>.json` | crop classifiers |
| `extra_seg_<run>.json` | segmentation tuning runs |
| `pipeline_yolo11s-seg.json` | two-stage pipeline (CPU re-evaluation of the trained weights, see the `note` field) |

## `tables/`

| File | Content |
|---|---|
| `classifiers_whole_photo.csv` | baseline classifiers: one label per photo |
| `segmentation_default.csv` | baseline segmentation: COCO mask / box AP, top-detection accuracy, size, speed |
| `per_class_default.csv` | baseline per-class F1 (classifiers) and mask AP50 (segmentation) |
| `crop_classifier.csv` | crop classifiers: bag-level and image-level metrics, per-class F1 |
| `crop_vs_whole_photo.csv` | same 57 photos, image level: whole-photo vs crop classifier (**upper bound**) |
| `two_stage_pipeline.csv` | YOLO11s-seg alone vs YOLO11s-seg + crop classifier, no annotations used |
| `pipeline_vs_whole_photo.csv` | image level: whole-photo classifiers vs the two-stage pipeline |
| `segmentation_tuning.csv` | default segmentation runs next to the tuning runs |
| `health_check.csv` | dataset audit: 13 checks, value, rule, PASS / CHECK |

`health_check.csv` and `per_class_default.csv` were saved by the original Colab run; the other tables are
generated from `metrics/`.

## `figures/`

| File | Content |
|---|---|
| `bags_per_photo.png` | the core problem: bags per photo, bag labels vs photo labels |
| `image_accuracy_comparison.png` | image-level accuracy: whole photo vs two-stage vs crops (upper bound) |
| `segmentation_learning_curves.png` | validation mask AP50 per epoch, default and tuning runs |
| `dataset_overview.png` | photos per class, original image sizes, bag box share of the image |
| `default_models_test_metrics.png` | baseline test metrics (classification and segmentation) |
| `default_models_per_class.png` | baseline per-class F1 and mask AP50 |
| `default_models_confusion_matrices.png` | baseline image-level confusion matrices |
| `default_models_learning_curves.png` | baseline validation curves |
| `default_models_params_and_speed.png` | parameters and GPU inference time of the baseline models |
| `app_demo.gif` | animated screenshots of the model explorer ([app/](../app/)) on an example test photo |

The first three are made by `python scripts/make_figures.py --metrics-dir results/metrics --records <records.json>
--out results/figures --skip-images`; the `default_models_*` and `dataset_overview` figures come from the
original Colab run.
