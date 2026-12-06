---
title: Waste-Bag Model Explorer
emoji: 🗑️
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
license: agpl-3.0
short_description: Compare waste-bag segmentation and classification models
---

# Waste-bag model explorer

Upload a street photo and see how each trained model finds the waste bags and sorts them into
**food**, **general** and **recyclable** waste.

- **Segmentation**: YOLO11n-seg, YOLO11s-seg or Mask R-CNN (course baseline settings), or one of the tuning
  runs. Shows every bag's mask with its class and confidence, the count per class and the inference time.
- **Classification**: ResNet-50, EfficientNet-B0 or ConvNeXt-Tiny, either on the *whole photo* (one label,
  the course baseline) or *per bag* (YOLO11s-seg finds the bags, a classifier trained on bag crops labels each).
- **Compare**: one photo through several models side by side.

Each result shows the model's score on the test split (57 photos, 233 bags). The test set is small, so treat
differences below about 0.03 as noise. The per-bag classifiers' bag accuracy is measured on annotated boxes
and is an upper bound; the photo accuracy with YOLO11s-seg finding the bags is the realistic score.

Code, method and all results: [github.com/Islamchik26/waste-bag-segmentation](https://github.com/Islamchik26/waste-bag-segmentation).
Weights: [Islamchik26/waste-bag-models](https://huggingface.co/Islamchik26/waste-bag-models) (set the
`WEIGHTS_REPO` variable to load them from another repo).

Licence: AGPL-3.0, because the app runs Ultralytics YOLO11 (AGPL-3.0).
