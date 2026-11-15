"""Notebook display helpers."""
from __future__ import annotations

import inspect

import cv2
import numpy as np


def show_images(images, titles=None, cols: int = 3, width: float = 16.0, cmap: str = "gray"):
    """Show BGR / grayscale images in a grid with matplotlib."""
    import matplotlib.pyplot as plt

    images = list(images)
    titles = list(titles) if titles is not None else [""] * len(images)
    cols = min(cols, len(images))
    rows = int(np.ceil(len(images) / cols))
    h, w = images[0].shape[:2]
    fig, axes = plt.subplots(rows, cols, figsize=(width, width / cols * h / w * rows + 0.4 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, img, t in zip(axes.ravel(), images, titles):
        if img.ndim == 3:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(img, cmap=cmap)
        ax.set_title(t, fontsize=10)
    plt.tight_layout()
    plt.show()


def show_source(obj):
    """Display the source code of a function / class in the notebook."""
    from IPython.display import Code, display

    display(Code(inspect.getsource(obj), language="python"))
