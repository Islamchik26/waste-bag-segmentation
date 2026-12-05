"""Figures: mask overlays, crop figures for slides, learning curves.

Functions return matplotlib figures; `save_figure` writes them as PNG.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from PIL import Image

CLASS_RGB = [(214, 120, 30), (90, 90, 90), (40, 150, 70)]  # food, general, recyclable
CLASS_HEX = ["#{:02x}{:02x}{:02x}".format(*c) for c in CLASS_RGB]


def save_figure(fig: Figure, path: str | Path, dpi: int = 300) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def overlay(
    img: np.ndarray, masks: Sequence[np.ndarray], labels: Sequence[int], texts: Sequence[str]
) -> np.ndarray:
    """Blend class-coloured masks with contours and a text label into an RGB image."""
    out = img.copy()
    for m, c, t in zip(masks, labels, texts, strict=True):
        col = CLASS_RGB[int(c)]
        out[m] = (0.55 * out[m] + 0.45 * np.array(col)).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, col, 2)
        ys, xs = np.where(m)
        if len(xs):
            cv2.putText(
                out, t, (int(xs.min()), max(18, int(ys.min()) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2
            )
    return out


def square(im: Image.Image, size: int = 400) -> Image.Image:
    """Fit an image into a white `size` x `size` square without stretching it."""
    s = size / max(im.size)
    im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), "white")
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return canvas


def _framed(ax: plt.Axes, color: str, lw: float = 4) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_edgecolor(color)
        s.set_linewidth(lw)


def photo_with_most_bags(crops: Sequence[dict[str, Any]], n_images: int) -> int:
    """Index of the image with the most crops."""
    return max(range(n_images), key=lambda i: sum(c["img"] == i for c in crops))


def plot_default_classifier_input(rec: dict[str, Any], class_names: Sequence[str], size: int = 224) -> Figure:
    """The photo next to what a whole-photo classifier sees: the photo squeezed to size x size, one label."""
    img = Image.open(rec["path"]).convert("RGB")
    fig, ax = plt.subplots(
        1, 2, figsize=(13, 5.5), gridspec_kw=dict(width_ratios=[img.width / img.height, 1])
    )
    ax[0].imshow(img)
    ax[0].axis("off")
    ax[0].set_title("Original photo", fontsize=13)
    ax[1].imshow(img.resize((size, size), Image.LANCZOS))
    _framed(ax[1], "#333333", 2)
    ax[1].set_title(
        f"Default classifier input\n{size}x{size}, ONE label: {class_names[rec['label']]}", fontsize=12
    )
    fig.tight_layout()
    return fig


def plot_crops_from_one_photo(
    rec: dict[str, Any],
    crops: Sequence[dict[str, Any]],
    class_names: Sequence[str],
    pad: float,
    grid_cols: int = 4,
    max_crops: int = 12,
    crop_px: int = 400,
) -> Figure:
    """One photo with numbered bag boxes next to a grid of its crops (largest first)."""
    img = Image.open(rec["path"]).convert("RGB")
    mine = sorted(crops, key=lambda c: -c["area"])[:max_crops]
    n = len(mine)
    cols = min(grid_cols, n)
    rows = math.ceil(n / cols)
    photo_w = 7.5 * img.width / img.height if img.height > img.width else 8.5
    fig = plt.figure(figsize=(photo_w + 2.4 * cols, max(6, 2.6 * rows + 0.8)))
    gs = GridSpec(
        rows, cols + 1, figure=fig, width_ratios=[photo_w / 2.4] + [1] * cols, wspace=0.08, hspace=0.35
    )
    axp = fig.add_subplot(gs[:, 0])
    axp.imshow(img)
    axp.axis("off")
    for k, c in enumerate(mine):
        x0, y0, x1, y1 = c["box"]
        col = CLASS_HEX[c["label"]]
        axp.add_patch(
            patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=3.5 if k == 0 else 2.5, ec=col)
        )
        axp.text(
            x0 + 4,
            y0 + 4,
            f"{k + 1}",
            color="white",
            fontsize=12,
            fontweight="bold",
            va="top",
            bbox=dict(fc=col, ec="white", lw=1, boxstyle="round,pad=0.25"),
        )
    axp.set_title(f"One photo, {n} annotated bags", fontsize=14)
    for k, c in enumerate(mine):
        a = fig.add_subplot(gs[k // cols, 1 + k % cols])
        a.imshow(square(img.crop(c["box"]), crop_px))
        _framed(a, CLASS_HEX[c["label"]])
        a.set_title(
            f"{k + 1}. {class_names[c['label']]}" + ("  (largest)" if k == 0 else ""),
            fontsize=10,
            color=CLASS_HEX[c["label"]],
        )
    handles = [patches.Patch(color=CLASS_HEX[i], label=c) for i, c in enumerate(class_names)]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(class_names),
        frameon=False,
        fontsize=11,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        f"Crop-based classifier: {n} training examples from one photo (box + {int(pad * 100)} % margin)",
        fontsize=15,
        fontweight="bold",
        y=1.0,
    )
    return fig


def plot_example_crops_per_class(
    crops: Sequence[dict[str, Any]],
    class_names: Sequence[str],
    split_name: str = "test",
    per_class: int = 6,
    seed: int = 0,
    crop_px: int = 400,
) -> Figure:
    """A row of random crops for each class."""
    rng = random.Random(seed)
    fig, axes = plt.subplots(
        len(class_names), per_class, figsize=(2.4 * per_class + 1.6, 2.6 * len(class_names)), squeeze=False
    )
    for ci, cname in enumerate(class_names):
        pool = [c for c in crops if c["label"] == ci]
        pick = rng.sample(pool, min(per_class, len(pool)))
        for j in range(per_class):
            a = axes[ci][j]
            if j < len(pick):
                a.imshow(square(Image.open(pick[j]["path"]).convert("RGB").crop(pick[j]["box"]), crop_px))
                _framed(a, CLASS_HEX[ci], 3)
            else:
                a.axis("off")
        axes[ci][0].set_ylabel(
            f"{cname}\n({len(pool)} crops)",
            fontsize=12,
            color=CLASS_HEX[ci],
            fontweight="bold",
            rotation=0,
            ha="right",
            va="center",
            labelpad=12,
        )
    fig.suptitle(f"Example crops per class ({split_name} split)", fontsize=15, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_learning_curves(histories: dict[str, Sequence[dict[str, float]]], ylabel: str, title: str) -> Figure:
    """Validation metric per epoch for several runs."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, h in histories.items():
        if h:
            ax.plot([x["epoch"] for x in h], [x["val_metric"] for x in h], label=name)
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.set_title(title)
    fig.tight_layout()
    return fig
