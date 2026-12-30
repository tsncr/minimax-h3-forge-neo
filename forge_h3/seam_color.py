"""Progressive local brightness and color seam correction for MiniMax H3 continuation joins."""

from __future__ import annotations

import numpy as np


def _rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    """Convert float32 RGB `[..., 3]` in [0, 255] to full-range BT.601 YCbCr."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return np.stack([y, cb, cr], axis=-1)


def _ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:
    """Convert float32 full-range BT.601 YCbCr `[..., 3]` back to RGB clipped to [0, 255]."""
    y = ycbcr[..., 0]
    cb = ycbcr[..., 1] - 128.0
    cr = ycbcr[..., 2] - 128.0
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 255.0)


def _cell_means(plane_2d: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Compute mean of `plane_2d [H, W]` on a `(rows, cols)` grid."""
    h, w = plane_2d.shape
    ry = np.linspace(0, h, rows + 1, dtype=np.int64)
    cx = np.linspace(0, w, cols + 1, dtype=np.int64)
    out = np.zeros((rows, cols), dtype=np.float32)
    for r in range(rows):
        y0, y1 = int(ry[r]), max(int(ry[r]) + 1, int(ry[r + 1]))
        for c in range(cols):
            x0, x1 = int(cx[c]), max(int(cx[c]) + 1, int(cx[c + 1]))
            out[r, c] = float(np.mean(plane_2d[y0:y1, x0:x1]))
    return out


def _upsample_bilinear(small: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Pure-NumPy separable bilinear upsampling of a `(rows, cols)` grid to `(target_h, target_w)`."""
    rows, cols = small.shape
    if rows == target_h and cols == target_w:
        return small.astype(np.float32, copy=False)

    def _interp_1d(arr: np.ndarray, out_len: int, axis: int) -> np.ndarray:
        in_len = arr.shape[axis]
        if in_len <= 1:
            reps = [1] * arr.ndim
            reps[axis] = out_len
            return np.tile(arr, reps)
        # Align cell centers to the image so corners extrapolate cleanly without sharp edges.
        coords = np.clip((np.arange(out_len, dtype=np.float32) + 0.5) * (in_len / float(out_len)) - 0.5, 0.0, in_len - 1.0)
        lo = np.floor(coords).astype(np.int64)
        hi = np.minimum(lo + 1, in_len - 1)
        frac = (coords - lo.astype(np.float32))
        if axis == 0:
            return arr[lo, :] * (1.0 - frac[:, None]) + arr[hi, :] * frac[:, None]
        return arr[:, lo] * (1.0 - frac[None, :]) + arr[:, hi] * frac[None, :]

    tmp = _interp_1d(small.astype(np.float32, copy=False), target_h, axis=0)
    return _interp_1d(tmp, target_w, axis=1)


def correct_seam_color(
    prev_ref: np.ndarray | None,
    next_frames: np.ndarray | None,
    *,
    decay_frames: int = 12,
    reverse: bool = False,
    grid: tuple[int, int] = (4, 4),
    luma_threshold: float = 1.5,
    chroma_threshold: float = 1.0,
    luma_gain_clamp: tuple[float, float] = (0.85, 1.18),
    luma_shift_clamp: float = 20.0,
    chroma_shift_clamp: float = 12.0,
    local_shift_clamp: float = 14.0,
) -> np.ndarray | None:
    """Apply progressive global YCbCr + local 4x4 flash correction decaying smoothly over `decay_frames`."""
    if prev_ref is None or next_frames is None or len(prev_ref) == 0 or len(next_frames) == 0:
        return next_frames
    if prev_ref.ndim != 4 or next_frames.ndim != 4 or prev_ref.shape[1:] != next_frames.shape[1:]:
        return next_frames
    n_decay = min(max(0, int(decay_frames)), len(next_frames))
    if n_decay <= 0:
        return next_frames

    k = min(4, len(prev_ref), len(next_frames))
    ref_slice = prev_ref[:k] if reverse else prev_ref[-k:]
    tgt_slice = next_frames[-k:] if reverse else next_frames[:k]

    ref_ycc = _rgb_to_ycbcr(ref_slice.astype(np.float32))
    tgt_ycc = _rgb_to_ycbcr(tgt_slice.astype(np.float32))

    mean_ref = np.mean(ref_ycc, axis=(0, 1, 2))
    mean_tgt = np.mean(tgt_ycc, axis=(0, 1, 2))
    std_ref = np.std(ref_ycc, axis=(0, 1, 2))
    std_tgt = np.std(tgt_ycc, axis=(0, 1, 2))

    dy = float(mean_ref[0] - mean_tgt[0])
    dcb = float(mean_ref[1] - mean_tgt[1])
    dcr = float(mean_ref[2] - mean_tgt[2])

    rows, cols = max(1, int(grid[0])), max(1, int(grid[1]))
    h, w = int(next_frames.shape[1]), int(next_frames.shape[2])
    ref_y_plane = np.mean(ref_ycc[..., 0], axis=0)
    tgt_y_plane = np.mean(tgt_ycc[..., 0], axis=0)
    ref_cells = _cell_means(ref_y_plane, rows, cols)
    tgt_cells = _cell_means(tgt_y_plane, rows, cols)
    max_local_dy = float(np.max(np.abs(ref_cells - tgt_cells)))

    if (
        abs(dy) < luma_threshold
        and max(abs(dcb), abs(dcr)) < chroma_threshold
        and max_local_dy < luma_threshold * 2.0
    ):
        return next_frames

    y_gain = float(np.clip(std_ref[0] / max(float(std_tgt[0]), 1e-3), luma_gain_clamp[0], luma_gain_clamp[1])) if std_tgt[0] > 4.0 else 1.0
    y_shift = float(np.clip(float(mean_ref[0]) - float(mean_tgt[0]) * y_gain, -luma_shift_clamp, luma_shift_clamp))

    cb_gain = float(np.clip(std_ref[1] / max(float(std_tgt[1]), 1e-3), 0.88, 1.14)) if std_tgt[1] > 2.0 else 1.0
    cb_shift = float(np.clip(float(mean_ref[1]) - (float(mean_tgt[1]) - 128.0) * cb_gain - 128.0, -chroma_shift_clamp, chroma_shift_clamp))

    cr_gain = float(np.clip(std_ref[2] / max(float(std_tgt[2]), 1e-3), 0.88, 1.14)) if std_tgt[2] > 2.0 else 1.0
    cr_shift = float(np.clip(float(mean_ref[2]) - (float(mean_tgt[2]) - 128.0) * cr_gain - 128.0, -chroma_shift_clamp, chroma_shift_clamp))

    adj_tgt_cells = tgt_cells * y_gain + y_shift
    local_delta_cells = np.clip(ref_cells - adj_tgt_cells, -local_shift_clamp, local_shift_clamp)
    local_delta_map = _upsample_bilinear(local_delta_cells, h, w) if local_shift_clamp > 0 else np.zeros((h, w), dtype=np.float32)

    out = next_frames.copy()
    indices = np.arange(len(next_frames) - n_decay, len(next_frames)) if reverse else np.arange(n_decay)
    for step_i, frame_idx in enumerate(indices):
        pos = (n_decay - 1 - step_i) if reverse else step_i
        weight = float(0.5 * (1.0 + np.cos(np.pi * float(pos) / float(n_decay))))
        ycc = _rgb_to_ycbcr(out[frame_idx].astype(np.float32))
        y_corr = ycc[..., 0] * y_gain + y_shift + local_delta_map
        cb_corr = (ycc[..., 1] - 128.0) * cb_gain + 128.0 + cb_shift
        cr_corr = (ycc[..., 2] - 128.0) * cr_gain + 128.0 + cr_shift
        ycc[..., 0] = ycc[..., 0] + weight * (y_corr - ycc[..., 0])
        ycc[..., 1] = ycc[..., 1] + weight * (cb_corr - ycc[..., 1])
        ycc[..., 2] = ycc[..., 2] + weight * (cr_corr - ycc[..., 2])
        out[frame_idx] = np.rint(_ycbcr_to_rgb(ycc)).astype(np.uint8)
    return out
