# Waste-bag model explorer

A Gradio app to upload a street photo and see how each trained model finds the waste bags and sorts them
into **food**, **general** and **recyclable** waste. It runs on a laptop CPU, with no GPU needed.
Setup is in [docs/demo.md](../docs/demo.md).

![Model explorer: segmentation, whole-photo and per-bag classification, compare](../results/figures/app_demo.gif)

```bash
pip install -r requirements.txt -r app/requirements.txt -e .
python app/app.py        # http://127.0.0.1:7860, weights download from the Hub on first use
```

- **Segmentation**: YOLO11n-seg, YOLO11s-seg or Mask R-CNN (course baseline settings), or one of the tuning
  runs. Shows every bag's mask with its class and confidence, the count per class and the inference time.
- **Classification**: ResNet-50, EfficientNet-B0 or ConvNeXt-Tiny, either on the *whole photo* (one label,
  the course baseline) or *per bag* (YOLO11s-seg finds the bags, a classifier trained on bag crops labels each).
- **Compare**: one photo through several models side by side.

Each result shows the model's score on the test split (57 photos, 233 bags). The test set is small, so treat
differences below about 0.03 as noise. The per-bag classifiers' bag accuracy is measured on annotated boxes
and is an upper bound; the photo accuracy with YOLO11s-seg finding the bags is the realistic score.

The four example photos in `examples/` come from the test split (no faces or licence plates, metadata removed).

Licence: the app and the weights are AGPL-3.0, because they use Ultralytics YOLO11 (AGPL-3.0). The rest of
the repository is MIT.
