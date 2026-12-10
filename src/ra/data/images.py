"""Load image files into the tensor layout the model expects."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

EXTENSIONS = {".png", ".jpg", ".jpeg"}


def list_images(folder) -> list:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTENSIONS)


def load_images(files, width: int = 518, patch: int = 14) -> torch.Tensor:
    """Returns (S, 3, H, W) in [0, 1].

    Every image is resized to `width` pixels wide with its height rounded to a multiple of `patch`,
    then centre-cropped to at most `width` tall. Images of differing height are padded with white.
    """
    images = []
    for f in files:
        img = Image.open(f)
        if img.mode == "RGBA":  # composite transparency onto white
            img = Image.alpha_composite(Image.new("RGBA", img.size, (255, 255, 255, 255)), img)
        img = img.convert("RGB")
        w, h = img.size
        new_h = round(h * (width / w) / patch) * patch
        img = img.resize((width, new_h), Image.Resampling.BICUBIC)
        x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0
        if new_h > width:
            top = (new_h - width) // 2
            x = x[:, top : top + width]
        images.append(x)

    H = max(x.shape[1] for x in images)
    for i, x in enumerate(images):
        extra = H - x.shape[1]
        if extra:
            images[i] = F.pad(x, (0, 0, extra // 2, extra - extra // 2), value=1.0)
    return torch.stack(images)
