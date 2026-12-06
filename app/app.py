"""Waste-bag model explorer: upload a street photo and see how each trained model reads it.

python app/app.py            (weights from the Hugging Face Hub, see explorer.py)
WEIGHTS_DIR=outputs/hub_weights python app/app.py
"""

from __future__ import annotations

from pathlib import Path

import gradio as gr
from PIL import Image

import explorer as ex

EXAMPLES = sorted(str(p) for p in (Path(__file__).parent / "examples").glob("*.jpg"))
WHOLE, PER_BAG = "Whole photo (one label)", "Per bag (YOLO11s-seg finds bags)"
CLASSIFIERS = [(ex.title(a).removesuffix(" (whole photo)"), a) for a in ex.ARCHS]
COMPARE = [(ex.title(n), n) for n in ex.SEGMENTERS + ex.ARCHS + [f"two_stage:{a}" for a in ex.ARCHS]]
COMPARE_DEFAULT = ["yolo11s-seg", "maskrcnn_r50fpn", "convnext_tiny", "two_stage:convnext_tiny"]
BAG_HEADERS = ["#", "class", "score", "mask area (px)"]

INTRO = """
# Waste-bag model explorer

Find waste bags in a street photo and sort them into **food**, **general** and **recyclable** waste.
Pick a model, upload a photo and compare what each one sees. Details and code:
[GitHub](https://github.com/Islamchik26/waste-bag-segmentation).

Models run on a CPU. The first use of a model downloads and loads it, which takes a few seconds more.
Scores below each result are from the test split: 57 photos, 233 bags.
"""


def _need(image: Image.Image | None) -> Image.Image:
    if image is None:
        raise gr.Error("Upload a photo first (or pick an example).")
    return image


def _details(name: str, pred) -> str:
    found = sum(pred.counts().values())
    counts = ", ".join(f"{n} {c}" for c, n in pred.counts().items())
    return f"**{ex.title(name)}**: {found} bags ({counts}) in {pred.ms:.0f} ms.\n\n{ex.info(name)}"


def segment(image, name: str, conf: float):
    pred = ex.run(name, _need(image), conf)
    return ex.draw(pred), _details(name, pred), ex.bag_rows(pred)


def classify(image, arch: str, mode: str, conf: float):
    image = _need(image)
    if mode == WHOLE:
        pred = ex.run(arch, image)
        proba = dict(zip(ex.CLASS_NAMES, pred.image_proba, strict=True))
        text = (
            f"**{ex.title(arch)}**: one label for the whole photo in {pred.ms:.0f} ms.\n\n{ex.info(arch)}\n\n"
            "The course baseline: the label stands for the largest bag, the other bags are ignored."
        )
        return ex.draw(pred), gr.Label(proba, label="Class probabilities (whole photo)"), text, []
    name = f"two_stage:{arch}"
    pred = ex.run(name, image, conf)
    n = max(1, len(pred.bags))
    shares = {c: k / n for c, k in pred.counts().items()}
    largest = ex.CLASS_NAMES[pred.image_label] if pred.image_label >= 0 else "no bag found"
    text = _details(name, pred) + f"\n\nLargest bag (the photo label rule): **{largest}**."
    return ex.draw(pred), gr.Label(shares, label="Share of found bags per class"), text, ex.bag_rows(pred)


def compare(image, names: list[str], conf: float, progress=gr.Progress()):  # noqa: B008 (Gradio's API)
    image = _need(image)
    if not names:
        raise gr.Error("Select at least one model.")
    gallery, rows = [], []
    for name in progress.tqdm(names, desc="running models"):
        pred = ex.run(name, image, conf)
        row = ex.summary(name, pred)
        gallery.append((ex.draw(pred), f"{row[0]}: {row[2] if row[2] != '-' else row[1]} ({row[3]} ms)"))
        rows.append(row)
    return gallery, rows


def conf_slider() -> gr.Slider:
    return gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Detection confidence threshold")


with gr.Blocks(title="Waste-bag model explorer") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        photo = gr.Image(type="pil", label="Photo", sources=["upload", "clipboard"], height=360)
    if EXAMPLES:
        gr.Examples(EXAMPLES, inputs=photo, label="Example photos")

    with gr.Tab("Segmentation"):
        with gr.Row():
            seg_model = gr.Dropdown(
                [(ex.title(n), n) for n in ex.SEGMENTERS], value="maskrcnn_r50fpn", label="Model"
            )
            seg_conf = conf_slider()
        seg_btn = gr.Button("Find bags", variant="primary")
        with gr.Row():
            seg_img = gr.Image(label="Masks, class and confidence", height=520)
            with gr.Column():
                seg_text = gr.Markdown()
                seg_table = gr.Dataframe(headers=BAG_HEADERS, label="Bags", interactive=False)
        seg_btn.click(segment, [photo, seg_model, seg_conf], [seg_img, seg_text, seg_table])

    with gr.Tab("Classification"):
        with gr.Row():
            cls_model = gr.Dropdown(CLASSIFIERS, value="convnext_tiny", label="Classifier")
            cls_mode = gr.Radio([WHOLE, PER_BAG], value=WHOLE, label="Mode")
            cls_conf = conf_slider()
        cls_btn = gr.Button("Classify", variant="primary")
        with gr.Row():
            cls_img = gr.Image(label="Prediction", height=520)
            with gr.Column():
                cls_label = gr.Label(num_top_classes=3, label="Classes")
                cls_text = gr.Markdown()
                cls_table = gr.Dataframe(headers=BAG_HEADERS, label="Bags (per-bag mode)", interactive=False)
        cls_btn.click(
            classify, [photo, cls_model, cls_mode, cls_conf], [cls_img, cls_label, cls_text, cls_table]
        )

    with gr.Tab("Compare"):
        with gr.Row():
            cmp_models = gr.CheckboxGroup(COMPARE, value=COMPARE_DEFAULT, label="Models")
            cmp_conf = conf_slider()
        cmp_btn = gr.Button("Compare", variant="primary")
        cmp_gallery = gr.Gallery(label="Predictions", columns=4, object_fit="contain", height="auto")
        cmp_table = gr.Dataframe(
            headers=["model", "photo label", "bags found", "time (ms)"], label="Summary", interactive=False
        )
        cmp_btn.click(compare, [photo, cmp_models, cmp_conf], [cmp_gallery, cmp_table])


if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
