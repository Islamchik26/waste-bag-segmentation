# Running the demo

The demo is a Gradio app ([app/](../app/)) that runs on a CPU. It is not hosted online: hosting a Gradio
Space on Hugging Face now needs a paid account, so the app is meant to be run locally. The weights are public
in the Hub model repo [Islamchik26/waste-bag-models](https://huggingface.co/Islamchik26/waste-bag-models),
so you don't need to train anything first.

![Model explorer: segmentation, whole-photo and per-bag classification, compare](../results/figures/app_demo.gif)

## 1. Run it

```bash
pip install -r requirements.txt -r app/requirements.txt -e .
python app/app.py        # open http://127.0.0.1:7860
```

Each model downloads the first time you pick it, and then stays cached in `~/.cache/huggingface`.

| Model | Download |
|---|---|
| YOLO11n-seg / YOLO11s-seg (and the 3 YOLO tuning runs) | 6–44 MB each |
| EfficientNet-B0 (whole photo / per bag) | 16 MB each |
| ResNet-50 / ConvNeXt-Tiny (whole photo / per bag) | 90–107 MB each |
| Mask R-CNN (default / 30 epochs) | 169 MB each |

Typical CPU times per photo: YOLO 0.2–0.5 s, whole-photo classifier about 0.1 s, per-bag classification
(YOLO11s-seg + crop classifier) 0.8–1.5 s, Mask R-CNN 2.4–3.6 s.

## 2. Use your own weights

After training (see the main README), run the app on your own runs folder instead of the Hub:

```bash
WEIGHTS_DIR=outputs/runs python app/app.py
```

`WEIGHTS_REPO=<user>/<repo>` loads the weights from another Hub repo with the same layout.

## 3. How the weights repo was made

```bash
python scripts/stage_weights.py --runs-dir outputs/runs --repo-id Islamchik26/waste-bag-models
hf auth login            # token with write access from https://huggingface.co/settings/tokens
hf upload Islamchik26/waste-bag-models outputs/hub_weights . --repo-type model --commit-message "Add weights"
```

`stage_weights.py` copies each run's `best.pt` to `outputs/hub_weights/<model>/best.pt` and writes the model
card. YOLO checkpoints store absolute training paths (for example Google Drive folders). The script replaces
them with relative paths and refuses to stage a file that still contains a Colab or Drive path.
`hf upload` can be re-run to resume an interrupted upload.
