"""First and last keyframes for image-to-video (FL2VA), from Forge Neo's own image inputs.

As Forge Neo does for Wan 2.2: in img2img the input image is the first frame; the gallery of Forge Neo's built-in
ImageStitch Integrated holds the last frame, in txt2img (last frame only) and in img2img (first and last frame). The H3
panel has a Last frame field of its own, which wins over the gallery when both hold a picture.
Forge resizes the input image itself (Resize mode). Uploaded panel Start/End frames support explicit per-frame
scale modes ("Crop and resize" or "Just resize"); when omitted (including ImageStitch gallery fallback), img2img
follows Resize mode and txt2img cover-crops to the output size, as ComfyUI's MiniMaxH3ImageToVideo does.
"""

import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .contracts import H3Error

IMAGE_STITCH = "ImageStitch Integrated"
# Forge's Resize mode values
RESIZE_AND_FILL = 2
PRESERVE_ASPECT = 4
# per-frame scale modes exposed in the H3 prompt bar (Crop and resize matches ComfyUI / ImageOps.fit)
FRAME_SCALE_CROP = "Crop and resize"
FRAME_SCALE_RESIZE = "Just resize"
FRAME_SCALE_CHOICES = (FRAME_SCALE_CROP, FRAME_SCALE_RESIZE)
# the sides H3 takes
GRID = 32
MIN_SIDE = 64

_warned_extra = False


def parse_frame_scale(value) -> str | None:
    """Normalize a Start/End frame scale mode to 'Crop and resize' or 'Just resize', or None when omitted."""
    if value in (None, ""):
        return None
    norm = str(value).strip().lower()
    if norm in ("crop and resize", "crop", "fit"):
        return FRAME_SCALE_CROP
    if norm in ("just resize", "resize", "stretch"):
        return FRAME_SCALE_RESIZE
    raise H3Error(f"Unknown H3 frame scale mode: {value!r}. Expected 'Crop and resize' or 'Just resize'.")


def load(value):
    # a gallery item is (image, caption) in the UI; through the API it arrives as base64, with or without a data: prefix
    if isinstance(value, (tuple, list)):
        value = value[0] if value else None
    if value is None or isinstance(value, Image.Image):
        return value
    if isinstance(value, str) and value:
        return Image.open(io.BytesIO(base64.b64decode(value.split(",", 1)[-1])))
    return None


def stitch_gallery(p) -> list:
    """The images in ImageStitch's gallery, when its accordion is on."""
    runner = getattr(p, "scripts", None)
    for script in getattr(runner, "alwayson_scripts", []):
        if script.title() == IMAGE_STITCH:
            enable, gallery = (list(p.script_args[script.args_from:script.args_to]) + [False, None])[:2]
            if not enable or not gallery:
                return []
            images = [load(item) for item in gallery]
            return [image for image in images if image is not None]
    return []


def settle_preserved_aspect(p) -> None:
    """Preserve Aspect Ratio: Forge changes the output size only when it resizes the input image, after the H3 request
    is made, and rounds it to its own step. Settle the size now, on H3's grid of 32; Resize and fill then lands on it
    exactly, and keeps the whole of the last frame too."""
    if getattr(p, "resize_mode", None) != PRESERVE_ASPECT:
        return
    image = p.init_images[0]
    ratio = min(p.width / image.width, p.height / image.height)
    p.width, p.height = (max(MIN_SIDE, round(side * ratio / GRID) * GRID) for side in image.size)
    p.resize_mode = RESIZE_AND_FILL


def panel_picture(value, label: str = "Last frame"):
    """A panel keyframe picture: a picture from the UI; through the API base64, or the path of a file on this machine."""
    try:
        if isinstance(value, str) and len(value) < 1024 and Path(value).is_file():
            return Image.open(value)
        return load(value)
    except (OSError, ValueError) as error:
        raise H3Error(f"The H3 {label} is not a picture that can be read: {error}") from error


def _resize_keyframe(p, image, width: int, height: int, scale: str | None = None):
    rgb = image.convert("RGB")
    mode = parse_frame_scale(scale)
    if mode == FRAME_SCALE_RESIZE:
        return rgb.resize((width, height), Image.Resampling.LANCZOS)
    if mode == FRAME_SCALE_CROP:
        return ImageOps.fit(rgb, (width, height), Image.Resampling.LANCZOS)
    resize_mode = getattr(p, "resize_mode", None)
    if resize_mode is None:
        return ImageOps.fit(rgb, (width, height), Image.Resampling.LANCZOS)
    from modules import images as forge_images
    return forge_images.resize_image(resize_mode, rgb, width, height)


def first_frame(p, width: int, height: int, chosen=None, scale: str | None = None):
    """The panel's Start frame (txt2img) resized to the output size; None without one."""
    if chosen is None:
        return None
    return _resize_keyframe(p, chosen, width, height, scale=scale)


def last_frame(p, width: int, height: int, chosen=None, scale: str | None = None):
    """The last keyframe at the output size: the panel's Last frame (chosen), else the
    first picture in ImageStitch's gallery; None without either."""
    global _warned_extra
    images = stitch_gallery(p)
    if chosen is not None:
        if images:
            print(f"[MiniMax H3] the panel's Last frame is used; {IMAGE_STITCH} is left out.")
        images = [chosen]
    if not images:
        return None
    if len(images) > 1 and not _warned_extra:
        _warned_extra = True
        print(f"[MiniMax H3] {len(images)} images in {IMAGE_STITCH}: H3 uses the first one as the last frame.")
    return _resize_keyframe(p, images[0], width, height, scale=scale)


def to_tensor(image):
    """(1, H, W, 3) float in [0, 1], the form the vision encoder and the keyframe encoder take."""
    import torch
    return torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0).unsqueeze(0)
