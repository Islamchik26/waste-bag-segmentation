# Method

## 1. The problem

The task is to find waste bags in street photos and sort each one into `food_waste`, `general_waste` or
`recyclable_waste`. Our team of four took 400 photos and annotated 1,554 bag polygons in Roboflow
(707 recyclable, 534 general, 313 food).

The course baseline trains two kinds of models:

- **instance segmentation** (YOLO11n-seg, YOLO11s-seg, Mask R-CNN R50-FPN): one mask and one class per bag;
- **image classification** (ResNet-50, EfficientNet-B0, ConvNeXt-Tiny): **one label per photo**, the
  class of its largest bag.

The photos do not fit the second setup. A photo shows 3.9 bags on average, only 19.8% show exactly one
bag, and 58.2% show bags of more than one class. A single photo label hides most of the bags, and the
classifier has to learn which bag the label refers to from 285 training photos.
Food waste is the clearest case: 313 food bags, but food is the photo label of only 29 photos.

![Bags per photo](../results/figures/bags_per_photo.png)

## 2. Data preparation

- **File names.** The split and the dataset checks rely on names of the form `studentID_NNN`. Roboflow kept
  the `_HEIC` suffix of iPhone photos and some numbers were not zero-padded (`_1` instead of `_001`).
  `scripts/fix_coco_export.py` repairs both in a copy of the export. The share of valid names went from
  0.802 to 0.993.
- **Annotations.** In Roboflow we removed wrong labels and redrew box-only annotations as polygons.
  Comparing the number of labels with the number of bags in the photos showed tiny dot-sized polygons
  that were almost invisible in the annotation tool; removing them and the wrong labels took the dataset
  from 1,613 to 1,554 polygons.
  The share of valid polygons went from 0.972 to 0.992.
  (The "before" values are from the health check of the first notebook run, the "after" values from the final run.)
- **Standardization.** Images are auto-rotated (EXIF), converted to RGB and downscaled to a long side of
  1024 px. The polygons are scaled with them.
- **Split.** Train / val / test = 285 / 58 / 57 photos. The split is stratified by photo label and keeps
  near-duplicate photos (perceptual-hash distance ≤ 4 of 64 bits) in the same split
  (`StratifiedGroupKFold`, seed 42). It is saved to `split.json` and every model uses it.
  The validation split only picks the best epoch. The test split is used once, for the final scores.
- **Health check.** 9 of 13 dataset checks pass. The 4 that fail (one annotation per image 0.198,
  class balance 0.819, bag fills 25–90% of the frame 0.135, suspect labels 0.180) all come from multi-bag
  photos, not from annotation errors ([table](../results/tables/health_check.csv)).

## 3. Crop classifier

Instead of one example per photo, every annotated bag becomes one example. The crop is the bag's box plus
a 10% margin on each side, clipped to the image. Bags narrower or shorter than 16 px are skipped. This gives 1,057
training crops instead of 285 photos, and each label describes exactly the object in the crop.

Training uses the same three architectures and settings as the whole-photo classifiers: ImageNet weights,
224 px input, 15 epochs, AdamW (lr 1e-4, weight decay 0.02), a cosine schedule, label smoothing 0.1,
random resized crop, flip and color jitter. The best epoch is picked by validation macro-F1.

## 4. Two-stage pipeline

The crop classifier needs bags to classify. In the two-stage pipeline, YOLO11s-seg finds them in the
whole photo:

1. YOLO11s-seg predicts masks and boxes. It keeps detections with confidence ≥ 0.25 and merges
   duplicates of the same bag with class-agnostic NMS (IoU 0.6).
2. Each detected box (plus the 10% margin) is cut out and labelled by a crop classifier.
   The score of a bag is detector confidence × classifier confidence.

No annotations are used at prediction time. They are used only for scoring.

## 5. Evaluation

All scores are on the 57 test photos. These contain 233 annotated bags; by photo label, 3 photos are food,
25 general and 29 recyclable.

| Level | What is compared | Metrics |
|---|---|---|
| Image | predicted vs annotated photo label (class of the largest bag) | accuracy, macro-F1, Cohen's κ |
| Bag | crop classifier on every annotated test bag | accuracy, macro-F1, κ, per-class F1 |
| Instance | predicted masks vs annotated polygons | COCO mask AP, AP50, AP75, AR100 (pycocotools) |
| Pipeline | detected bags vs annotated bags | share of bags found (box IoU ≥ 0.5), class accuracy on found bags |

The image label of a model that predicts several bags follows the same rule as the annotation: the class
of its largest bag. For crop classifiers this is the largest annotated bag, for the pipeline the largest
detected mask. One exception is the `cls_accuracy` column of the segmentation tables, which follows
the course notebook and takes the class of the most confident detection. That is why YOLO11s-seg scores
0.737 there and 0.860 as "YOLO11s-seg alone" in the pipeline table.

For COCO AP, the segmentation models predict with a low confidence threshold (0.001, up to 20 detections),
as the COCO evaluator expects.

## 6. Results in short

Image-level accuracy on the same 57 test photos (ResNet-50 / EfficientNet-B0 / ConvNeXt-Tiny):

| Approach | Accuracy |
|---|---|
| whole-photo classifier (course baseline) | 0.772 / 0.719 / 0.772 |
| YOLO11s-seg alone (no classifier) | 0.860 |
| two-stage: YOLO11s-seg + crop classifier | 0.877 / 0.877 / 0.912 |
| crop classifier on annotated boxes (**upper bound**) | 0.895 / 0.930 / 0.930 |

On single bags, the crop classifiers reach accuracy 0.914 / 0.914 / 0.923 and κ 0.865–0.879.
YOLO11s-seg finds 85.9% of the annotated bags, and the crop classifiers label 90–92% of the found bags
correctly (YOLO11s-seg alone: 88.6%).

![Image-level accuracy](../results/figures/image_accuracy_comparison.png)

Segmentation (mask AP / AP50): YOLO11n-seg 0.627 / 0.767, YOLO11s-seg 0.635 / 0.780,
Mask R-CNN 0.650 / 0.797. Training Mask R-CNN for 30 instead of 15 epochs raised mask AP to 0.703
(AP50 0.859). The YOLO tuning runs changed mask AP by −0.018 to +0.025, which is within noise for this test set.
All numbers: [results/](../results/README.md).

## 7. Caveats

- **Upper bound.** The crop-classifier test crops are cut with the *annotated* boxes. This shows how well
  the classifier labels a bag when the bag is found perfectly, not what a deployed system would score.
  The two-stage pipeline is the realistic number: the bags are found by YOLO11s-seg, and it misses 14% of them.
- **Small test set.** 57 photos and 233 bags. One photo is 1.75 accuracy points, and there are only
  3 food photos, so per-class food scores at image level rest on 3 examples. Differences below about 0.03
  should not be read as real.
- **Single split, single seed.** No cross-validation or repeated runs; the variance between runs is not measured.

## 8. Reproducibility

- `requirements.txt` pins scikit-learn to 1.7.2. Version 1.8 changed how `StratifiedGroupKFold` shuffles, so
  the same seed gives a different split. The saved `split.json` keeps the split fixed in any case.
- The metrics JSONs in `results/metrics/` come from the original Colab GPU run. The trained weights were
  later re-scored on CPU with this package (`scripts/evaluate_saved.py`). YOLO models match exactly, and the
  pipeline matches except one mask AP (0.607 vs 0.608). The other models differ by at most one photo or one bag
  (for example EfficientNet-B0 whole-photo accuracy 0.702 vs 0.719), from GPU vs CPU numerics and image decoding.

## Credits

The course notebook provided the dataset audit and the six baseline models; this repository re-implements
them as a package with the same settings. The team collected and annotated the photos together. The file-name
repair, the crop classifier, the two-stage pipeline and the tuning runs are additions on top of the baseline.
