# Waste-Bag Segmentation

[![CI](https://github.com/Islamchik26/waste-bag-segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/Islamchik26/waste-bag-segmentation/actions/workflows/ci.yml)

This project finds waste bags in street photos and sorts each one into `food_waste`, `general_waste` or
`recyclable_waste`. It uses PyTorch instance segmentation (YOLO11, Mask R-CNN), plus a per-bag classifier
that beats the one-label-per-photo baseline by 10–16 accuracy points on the same test photos.

**Demo:** a Gradio model explorer that runs on a CPU ([how to run it](docs/demo.md)). The weights are on the
Hugging Face Hub: [Islamchik26/waste-bag-models](https://huggingface.co/Islamchik26/waste-bag-models).

![Model explorer: segmentation, whole-photo and per-bag classification, compare](results/figures/app_demo.gif)

## Contents

1. [The problem](#1-the-problem)
2. [Approach and my contribution](#2-approach-and-my-contribution)
3. [Results](#3-results)
4. [Technical problems I solved](#4-technical-problems-i-solved)
5. [How to run](#5-how-to-run)
6. [Limitations and next steps](#6-limitations-and-next-steps)
7. [Credits and licence](#7-credits-and-licence)

## 1. The problem

Our team of four took 400 street photos and annotated 1,554 bag polygons in Roboflow (707 recyclable,
534 general, 313 food). The course baseline trains two kinds of models on them:

- **Instance segmentation** (YOLO11n-seg, YOLO11s-seg, Mask R-CNN R50-FPN): one mask and one class per bag.
- **Image classification** (ResNet-50, EfficientNet-B0, ConvNeXt-Tiny): **one label per photo**, the class
  of its largest bag.

The photos don't fit the second setup:
- Only **19.8%** of the photos show exactly one bag.
- A photo shows 3.9 bags on average.
- 58.2% of the photos show bags of more than one class.

So a single photo label describes one bag and ignores the rest. Food waste shows this most clearly: there
are 313 food bags, but food is the photo label of only 29 photos.

![Bags per photo, and bag labels vs photo labels](results/figures/bags_per_photo.png)

## 2. Approach and my contribution

**Baseline (course notebook).** The course provided a Colab notebook. It audits the dataset with 13 health
checks and trains the six models above on a fixed train / val / test split (285 / 58 / 57 photos).

**Team.** The four of us collected and annotated the photos together.

**My additions:**

1. **Data fixes.**
   - I repaired the image file names of the Roboflow export: the `_HEIC` suffix of iPhone photos, and
     numbers that weren't zero-padded. The name check went from 0.802 to 0.993.
   - I cleaned the annotations in Roboflow:
     - I removed wrong labels, including tiny dot-sized labels that nobody had noticed.
     - I redrew box-only annotations as polygons.
     - The polygon count went from 1,613 to 1,554, and the share of valid polygons from 0.972 to 0.992.
   - Both "before" values come from the health check of the first notebook run, and both "after" values
     from the final run ([table](results/tables/health_check.csv)).
2. **Crop classifier.** Every annotated bag becomes one training example: its box plus a 10% margin. I
   trained the same three architectures per bag instead of per photo. That gives 1,057 training crops
   instead of 285 photos, and each label describes exactly the object in its crop.
3. **Two-stage pipeline.** YOLO11s-seg finds the bags in the whole photo, then the crop classifier labels
   each bag it found. No annotations are used at prediction time; they are used only for scoring.
4. **Segmentation tuning.** Four runs on the same split with the same evaluator: more epochs, 1024 px input,
   a larger YOLO, and a longer Mask R-CNN schedule.
5. **Analysis and reporting.** Result tables, figures and the [presentation](docs/Waste_Bag_Evaluation_Results.pptx).
6. **This repository.**
   - I moved the notebook code into a tested Python package (`src/wastebags`) with command-line scripts.
   - All 13 models share one inference interface, used by the demo.
   - The repo also has the demo app, CI (ruff + pytest), and the published weights.

Details of every step: [docs/method.md](docs/method.md).

## 3. Results

All scores are on the **test split: 57 photos with 233 annotated bags**. By photo label there are only
3 food photos, 25 general and 29 recyclable.
- One photo is worth 1.75 accuracy points, so treat differences below about 0.03 as noise.
- Every model ran once, on one split, with one seed.

The full tables are in [results/tables/](results/tables/), and the raw metrics of each run are in
[results/metrics/](results/metrics/).

### Image level: one label per photo

The image label is the class of the largest bag. For the whole-photo classifiers it is the predicted photo
label. For the pipeline it is the class of the largest detected mask. For the crop classifier it is the
class of the largest annotated bag.

| Approach | Model | Accuracy | Macro-F1 | Cohen's κ |
|---|---|---:|---:|---:|
| Whole-photo classifier (course baseline) | ResNet-50 | 0.772 | 0.658 | 0.577 |
| | EfficientNet-B0 | 0.719 | 0.652 | 0.473 |
| | ConvNeXt-Tiny | 0.772 | 0.839 | 0.587 |
| YOLO11s-seg alone (its own class per bag) | | 0.860 | 0.896 | 0.738 |
| **Two-stage: YOLO11s-seg + crop classifier** | ResNet-50 | 0.877 | 0.871 | 0.777 |
| | EfficientNet-B0 | 0.877 | 0.871 | 0.776 |
| | ConvNeXt-Tiny | **0.912** | **0.937** | **0.838** |
| Crop classifier on annotated boxes (**upper bound**) | ResNet-50 | 0.895 | 0.925 | 0.806 |
| | EfficientNet-B0 | 0.930 | 0.950 | 0.870 |
| | ConvNeXt-Tiny | 0.930 | 0.950 | 0.871 |

![Image-level accuracy on the same 57 test photos](results/figures/image_accuracy_comparison.png)

- **The realistic number is the two-stage pipeline.** It beats the whole-photo classifiers by 10.5 to
  15.8 points (ConvNeXt-Tiny: 0.912 vs 0.772).
- **The crop-classifier rows are an upper bound.** Their test crops are cut with the *annotated* boxes, as
  if every bag had been found perfectly. They are 12 to 21 points above the whole-photo classifiers.

### Bag level: crop classifier

On the 233 annotated test bags:

| Model | Accuracy | Macro-F1 | κ | F1 food | F1 general | F1 recyclable |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-50 | 0.914 | 0.923 | 0.865 | 1.000 | 0.861 | 0.908 |
| EfficientNet-B0 | 0.914 | 0.921 | 0.865 | 0.990 | 0.861 | 0.912 |
| ConvNeXt-Tiny | 0.923 | 0.929 | 0.879 | 0.990 | 0.877 | 0.921 |

These crops are also cut with the annotated boxes, so this is an upper bound too.

In the pipeline:
- YOLO11s-seg finds 85.9% of the annotated bags. A bag counts as found at box IoU ≥ 0.5.
- The crop classifiers label 90.0–92.0% of the found bags correctly, against 88.6% for YOLO11s-seg's own
  classes.

### Segmentation: default vs tuned

These are COCO mask metrics from pycocotools. For this evaluation the models predict with confidence ≥ 0.001
and up to 20 detections per photo.

| Run | Mask AP | AP50 | AP75 | AR100 | Epochs | Train time (Colab GPU) |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11n-seg (default) | 0.627 | 0.767 | 0.702 | 0.717 | 50 | 9.7 min |
| YOLO11s-seg (default) | 0.635 | 0.780 | 0.715 | 0.729 | 50 | 10.0 min |
| Mask R-CNN R50-FPN (default) | 0.650 | 0.797 | 0.726 | 0.811 | 15 | 13.1 min |
| YOLO11s-seg, 100 epochs | 0.617 | 0.783 | 0.675 | 0.708 | 75 (early stop) | 16.1 min |
| YOLO11s-seg, 1024 px | 0.653 | 0.795 | 0.712 | 0.754 | 50 | 17.9 min |
| YOLO11m-seg, 640 px | 0.660 | 0.793 | 0.724 | 0.755 | 50 | 17.6 min |
| **Mask R-CNN, 30 epochs** | **0.703** | **0.859** | **0.795** | **0.816** | 30 | 25.8 min |

- **Mask R-CNN:** doubling the schedule raised mask AP by 0.053.
- **YOLO tuning runs:** they changed mask AP by −0.018 to +0.025 against YOLO11s-seg, which is within
  noise for this test set.

### Dataset health check

9 of 13 checks pass ([table](results/tables/health_check.csv)). The 4 that fail all come from multi-bag
photos, not from annotation errors:

| Failed check | Value |
|---|---:|
| One annotation per image | 0.198 |
| Class balance | 0.819 |
| Bag fills 25–90% of the frame | 0.135 |
| Suspect labels | 0.180 |

## 4. Technical problems I solved

- **Broken file names from Roboflow.**
  - The split and the checks rely on names like `studentID_NNN`, but Roboflow kept the `_HEIC` suffix of
    iPhone photos and wrote `_1` instead of `_001`.
  - [scripts/fix_coco_export.py](scripts/fix_coco_export.py) writes a repaired copy of the export, which
    raised the name check from 0.802 to 0.993.
- **Labels too small to see.**
  - A first cleanup pass in Roboflow changed little.
  - Then I compared the number of labels with the number of bags actually in the photos, and they didn't
    match. The extra labels were dot-sized polygons that are almost invisible in the annotation tool.
  - Some images were labelled with Roboflow's AI-assisted labelling, which may explain them, but we
    didn't confirm that.
  - Removing them, together with the wrong labels, took the dataset from 1,613 to 1,554 polygons.
- **Stale cache.**
  - The notebook caches the prepared data (standardized photos, records, audit) and skips preparation
    when a cache exists.
  - After the file-name fix, the photo folder held 476 files for 400 photos: 76 were stale `_HEIC` copies
    from the old export.
  - Fix: the cache has to be rebuilt after any change to the export. In the package, `records.json` is the
    single list of photos to use, so leftover files are never read, and `prepare_data.py --force`
    rebuilds it.
- **reportlab's `Image` replaced PIL's `Image`.**
  - The report cell ran `from reportlab.platypus import ..., Image`. Colab cells share one namespace, so
    every later `Image.open(...)` called reportlab's class and failed.
  - My cells imported PIL as `PILImage`. In the package, each module has its own imports.
- **One label per photo.** The whole-photo classifiers have to guess which bag the label means. Training
  per bag (the crop classifier) and finding the bags with YOLO (the pipeline) removes that ambiguity. This
  is the main result above.
- **GPU and CPU limits.**
  - Training ran on a free Colab GPU, which disconnects. Each run saves its metrics to Drive, and finished
    runs are skipped on re-run (`--skip-existing`).
  - Development, tests, CI and the demo run on a CPU-only machine.
  - Re-scoring the GPU-trained weights on CPU gives exactly the same scores for the YOLO models. The other
    models differ by at most one photo or one bag, and one pipeline value by 0.001 mask AP, from GPU vs CPU
    numerics.
- **The split changed with scikit-learn 1.8.** That version shuffles `StratifiedGroupKFold` differently, so
  the same seed gave a different split. I pinned scikit-learn 1.7.2 and saved the split to `split.json`;
  every script reuses that file.
- **Missing crop-classifier weights.** The notebook's crop experiment saved only metrics. I added
  `torch.save` and retrained the three crop classifiers, so the pipeline and the demo can use them.
- **Private paths inside the weights.** Ultralytics checkpoints store the training arguments, including
  absolute Google Drive paths. [scripts/stage_weights.py](scripts/stage_weights.py) replaces them with
  relative paths, and refuses to publish any file that still contains a Colab or Drive path.

## 5. How to run

### Install

Python 3.10 or newer. For training on a GPU, install the matching PyTorch build from
[pytorch.org](https://pytorch.org) first.

```bash
pip install -r requirements.txt -e .
pytest                      # 37 tests, no GPU, dataset or weights needed
```

### Demo

```bash
pip install -r app/requirements.txt
python app/app.py           # http://127.0.0.1:7860, weights download from the Hub on first use
```

### Data

The photos aren't included in this repository. The code expects a Roboflow export in the
**COCO Segmentation** format. Paths, seed, epochs and image sizes are in
[configs/default.yaml](configs/default.yaml).

```bash
python scripts/fix_coco_export.py --src data/roboflow_export.zip --dst data/coco_export.zip
python scripts/prepare_data.py          # standardize photos, build records and the split (285 / 58 / 57)
```

### Reproduce each table

Every script writes one metrics JSON per run to `outputs/metrics/`. `make_tables.py` builds the CSVs from
those files.

| Table | Command |
|---|---|
| `classifiers_whole_photo.csv` | `python scripts/train_classifier.py --mode whole` |
| `segmentation_default.csv` | `python scripts/train_segmentation.py --run yolo11n-seg yolo11s-seg maskrcnn_r50fpn` |
| `crop_classifier.csv`, `crop_vs_whole_photo.csv` | `python scripts/train_classifier.py --mode crop` |
| `segmentation_tuning.csv` | `python scripts/train_segmentation.py --all-tuning` |
| `two_stage_pipeline.csv`, `pipeline_vs_whole_photo.csv` | `python scripts/evaluate_pipeline.py` |
| all of the above | `python scripts/make_tables.py --out results/tables` |

`health_check.csv` and `per_class_default.csv` come from the original Colab run.

To score the published weights without training, download them to `outputs/hub_weights` with
`hf download Islamchik26/waste-bag-models --local-dir outputs/hub_weights`, then run
`python scripts/evaluate_saved.py --model yolo11s-seg crop_convnext_tiny --weights-dir outputs/hub_weights`.

[notebooks/waste_bag_pipeline.ipynb](notebooks/waste_bag_pipeline.ipynb) runs the same steps on a Colab GPU.

### Repository layout

```
configs/        default settings (paths, seed, epochs, image sizes)
src/wastebags/  package: data, crops, training, two-stage pipeline, evaluation, inference, figures
scripts/        command-line entry points (training, evaluation, tables, figures, weight staging)
tests/          pytest tests (no GPU or data needed)
notebooks/      Colab notebook that runs the package (outputs stripped)
results/        metrics JSON, result tables (CSV) and figures (index: results/README.md)
app/            Gradio model explorer
docs/           method notes, demo guide, presentation
```

## 6. Limitations and next steps

**Limitations:**
- **Small test set, single run.** The test set has 57 photos, only 3 of them with a food label. There is
  no cross-validation or repeated seeds, so the variance between runs is unknown.
- **Upper bound.** The bag-level crop scores assume perfectly found bags. The detector misses 14% of the
  bags, and the pipeline score includes those misses.
- **Train/test mismatch for the crop classifier.** It is trained on annotated boxes but used on detected
  boxes in the pipeline.
- **Small dataset.** 400 photos taken by four people. How well the models work on other streets, seasons
  or cameras hasn't been tested.

**Next steps:**
- Train the crop classifier on detected boxes as well.
- Repeat the runs over several seeds or folds.
- Collect more food-waste photos.
- Export the models to ONNX for a demo that runs in the browser.

## 7. Credits and licence

**Credits:**
- The course provided the baseline notebook (dataset audit and six baseline models). This repository
  re-implements it as a package with the same settings.
- Four students collected and annotated the photos.
- Tools: [Roboflow](https://roboflow.com) (annotation), [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics),
  [torchvision](https://github.com/pytorch/vision), [pycocotools](https://github.com/ppwwyyxx/cocoapi),
  scikit-learn, [Gradio](https://gradio.app) and the [Hugging Face Hub](https://huggingface.co).

**Licence:**
- Code: [MIT](LICENSE).
- The demo app and the published weights: AGPL-3.0, because they use Ultralytics YOLO11 (AGPL-3.0).
