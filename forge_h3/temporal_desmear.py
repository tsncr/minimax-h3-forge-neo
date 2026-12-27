"""MiniMax H3 Temporal Latent Upscaler (De-Smear / De-Rope) pipeline.

Targets fast-motion smearing, ghosting, and roping caused by H3's 4x temporal VAE compression:
1. Scores motion per 17-frame H3 block directly in latent space (hard-cut filtered).
2. Temporally expands only active bursts (1x/2x/3x/4x) via `native/temporal_upscaler.py`.
3. Crops just the active burst (+1 untouched 17-frame anchor block per side) and runs a short
   masked Pass-2 Euler repair pass with frozen blocks and audio pinned bit-exact.
4. After spatial polish (optional) and VAE decode, collapses the dilated video back to the exact
   original 24 fps frame count via `hold_map_frame_indices` and muxes untouched Pass-1 audio.
"""

from __future__ import annotations

import bisect
import copy
import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import torch

from . import detail, extend
from .contracts import H3, H3_IMAGE, H3Error

PRIMARY_NAME = "minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors"
EXTRA_FOLDER = "h3_temporal_models"
CHANNELS = 512
LATENT_CHANNELS = 24

MODE_OFF = "Off"
MODE_AUTO = "Auto (1x–4x)"
MODE_AUTO_2X = "Gentle (1x–2x)"
MODE_FULL_2X = "Full 2x"
MODE_FULL_4X = "Full 4x"
MODE_CHOICES = (MODE_OFF, MODE_AUTO, MODE_AUTO_2X, MODE_FULL_2X, MODE_FULL_4X)

DEFAULT_STEPS = 2
MIN_STEPS = 1
MAX_STEPS = 4
OUTPUT_FPS_24 = 24
OUTPUT_FPS_48 = 48
LEGAL_STEP = 17  # Legal H3 pixel lengths satisfy 17k + 5 (5k + 2 video latent tokens).
INFOTEXT = "H3 De-Smear"

_PATCHER_CACHE: OrderedDict[tuple[str, int], tuple[object, object, torch.dtype]] = OrderedDict()
_MAX_CACHED = 1


def _is_temporal_header(header: dict) -> bool:
    """Header check mirroring `native.temporal_upscaler.is_temporal_upscaler` without importing `comfy_kitchen`."""
    conv_in = header.get("conv_in.weight")
    shape = tuple(conv_in.get("shape", ())) if isinstance(conv_in, dict) else ()
    return (
        shape == (CHANNELS, LATENT_CHANNELS, 3, 3, 3)
        and "t_embed.0.weight" in header
        and "embed.0.weight" in header
        and "spatial_residual.depthwise.weight" not in header
    )


def _rank_temporal_header(header: dict, name: str = "") -> int:
    """Rank temporal checkpoints, preferring deterministic V3-A > V2 > V1 > stock > V3-B RF."""
    has_rf = "rf_conv_in.weight" in header
    has_mw = "motion_warp.flow_head.weight" in header
    has_c16 = "c16_head.out_proj.weight" in header
    has_deghost = "deghost_bridge.out_proj.weight" in header
    has_phase = "in_phase_mlp.0.weight" in header
    if has_mw and has_c16 and not has_rf:
        return 500
    if has_deghost and not has_rf:
        return 400
    if has_phase and not has_rf:
        return 300
    if not has_rf:
        return 200
    return 100 if "v3b" in (name or "").lower() else 150


@dataclass(frozen=True)
class DesmearSettings:
    """Validated user settings for Temporal Latent Upscaler De-Smear."""

    mode: str = MODE_OFF
    steps: int = DEFAULT_STEPS
    output_48fps: bool = False

    @property
    def active(self) -> bool:
        return self.mode != MODE_OFF and self.mode in MODE_CHOICES

    @property
    def output_fps(self) -> int:
        return OUTPUT_FPS_48 if (self.active and self.output_48fps) else OUTPUT_FPS_24

    @property
    def frame_multiplier(self) -> int:
        return 2 if (self.active and self.output_48fps) else 1

    def label(self) -> str:
        suffix = ", 48 fps" if self.output_48fps else ""
        return f"{self.mode}, {self.steps} steps{suffix}"


def parse_settings(values) -> DesmearSettings:
    """Parse `(mode, steps[, output_48fps])` from `PANEL_DESMEAR` with safe defaults."""
    padded = (list(values) + [None, None, None])[:3]
    mode = str(padded[0] or MODE_OFF)
    if mode not in MODE_CHOICES:
        mode = MODE_OFF
    try:
        steps = max(MIN_STEPS, min(MAX_STEPS, int(padded[1] if padded[1] not in (None, "") else DEFAULT_STEPS)))
    except (TypeError, ValueError):
        steps = DEFAULT_STEPS
    output_48fps = bool(padded[2])
    return DesmearSettings(mode=mode, steps=steps, output_48fps=output_48fps)


def search_folders() -> list[str]:
    """Folders scanned for temporal upscaler safetensors (never downloads)."""
    try:
        base = detail.upscaler_folder()
    except (ImportError, AttributeError):
        return []
    extra = str(Path(base).parent / EXTRA_FOLDER)
    return [base] if os.path.normcase(base) == os.path.normcase(extra) else [base, extra]


def find_model(folders: list[str] | tuple[str, ...] | None = None) -> str | None:
    """Locate the highest-ranked temporal upscaler checkpoint (prefers deterministic V3-A)."""
    scan = list(folders) if folders is not None else search_folders()
    candidates: list[tuple[int, str, str]] = []
    seen: set[str] = set()
    for folder in scan:
        if not folder or not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if not name.lower().endswith(".safetensors"):
                continue
            path = os.path.join(folder, name)
            norm = os.path.normcase(os.path.abspath(path))
            if norm in seen or not os.path.isfile(path):
                continue
            seen.add(norm)
            header = detail.read_header(path)
            if _is_temporal_header(header):
                candidates.append((_rank_temporal_header(header, name), name, path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def model_status(folders: list[str] | tuple[str, ...] | None = None) -> tuple[bool, str]:
    """Return `(found, markdown_note)` for the UI accordion without downloading."""
    found = find_model(folders)
    if found:
        return True, f"Found temporal upscaler `{Path(found).name}`."
    return (
        False,
        f"Optional `{PRIMARY_NAME}` (~661 MB, CC BY-NC 4.0) not found in "
        f"`models/latent_upscale_models` or `models/{EXTRA_FOLDER}`.",
    )


def _load_model_patcher(path: str):
    """Build and cache a Forge ModelPatcher wrapping TemporalLatentUpscaler outside inference_mode."""
    from backend import memory_management
    from backend.patcher.base import ModelPatcher
    from safetensors import safe_open
    from safetensors.torch import load_file

    from .native import filebacked, temporal_upscaler

    resolved = str(Path(path).resolve())
    mtime_ns = os.stat(resolved).st_mtime_ns
    cache_key = (resolved, mtime_ns)
    cached = _PATCHER_CACHE.get(cache_key)
    if cached is not None:
        _PATCHER_CACHE.move_to_end(cache_key)
        return cached

    # Exit inference_mode so ModelPatcher parameters retain valid version counters during postprocess().
    with torch.inference_mode(False):
        metadata = {}
        with safe_open(resolved, framework="pt", device="cpu") as sf:
            metadata = sf.metadata() or {}
        state_dict = load_file(resolved, device="cpu")
        storages = filebacked.file_storages(state_dict)
        dtype = state_dict.get("conv_in.weight", torch.empty((), dtype=torch.bfloat16)).dtype
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            dtype = torch.bfloat16
        model = temporal_upscaler.build(state_dict, metadata=metadata, dtype=dtype)
        del state_dict
        try:
            filebacked.keep_file_backed(model, storages)
        except Exception:
            pass
        patcher = ModelPatcher(
            model,
            load_device=memory_management.get_torch_device(),
            offload_device=memory_management.unet_offload_device(),
        )
    entry = (patcher, model, dtype)
    _PATCHER_CACHE[cache_key] = entry
    while len(_PATCHER_CACHE) > _MAX_CACHED:
        _PATCHER_CACHE.popitem(last=False)
    return entry


# ---------------------------------------------------------------------------
# Timeline & hold-map math (matches HyRo34/Minimax-H3-Temporal-Latent-Upscaler)
# ---------------------------------------------------------------------------


def tok_start_frame(token_idx: int) -> int:
    group, offset = divmod(int(token_idx), 5)
    return group * LEGAL_STEP + (0 if offset == 0 else 4 * (offset - 1) + 1)


def token_frame_spans(t_lat: int) -> list[tuple[int, int]]:
    """Inclusive `(first, last)` pixel-frame span of every H3 latent time token."""
    return [(tok_start_frame(t), tok_start_frame(t + 1) - 1) for t in range(int(t_lat))]


def token_centers(t_lat: int) -> list[float]:
    """Mean pixel-frame coordinate of every latent token on H3's `(1, 4, 4, 4, 4)` grid."""
    return [(first + last) / 2.0 for first, last in token_frame_spans(t_lat)]


def legal_ceil(frames: int) -> int:
    k = max(2, -(-(int(frames) - 5) // LEGAL_STEP))
    return LEGAL_STEP * k + 5


def snap_holds(holds: list[int]) -> list[int]:
    """Snap a per-frame hold list onto H3's legal `17k + 5` grid by padding the final hold."""
    snapped = [max(1, int(h)) for h in holds]
    snapped[-1] += legal_ceil(sum(snapped)) - sum(snapped)
    return snapped


def hold_map_frame_indices(holds: list[int], *, multiplier: int = 1) -> list[int]:
    """Start pixel index (or evenly spaced 2x pair for 48 fps) of each original 24 fps frame in dilated video."""
    mult = max(1, int(multiplier or 1))
    starts: list[int] = []
    cur = 0
    last_idx = len(holds) - 1
    for idx, h in enumerate(holds):
        h_int = max(1, int(h))
        if mult == 1:
            starts.append(cur)
        else:
            # Guard final frame against stepping into snap_holds() tail padding.
            eff_h = min(h_int, max(1, int(holds[-2]))) if (idx == last_idx and len(holds) > 1) else h_int
            step = eff_h // 2
            starts.append(cur)
            starts.append(cur + step)
        cur += h_int
    return starts


def temporal_insert_map(holds: list[int]):
    """Compute per-token source-time coordinates and lerp brackets for a dilated hold map."""
    snapped = snap_holds(holds)
    n_base = len(snapped)
    if (n_base - 5) % LEGAL_STEP != 0 or n_base < 5:
        raise H3Error(f"Base clip has {n_base} frames, which is not on MiniMax H3's legal 17k+5 frame grid.")
    dilated = sum(snapped)
    frame_map = [frame_idx for frame_idx, hold in enumerate(snapped) for _ in range(hold)]
    t_base = (n_base - 5) // LEGAL_STEP * 5 + 2
    t_dil = (dilated - 5) // LEGAL_STEP * 5 + 2
    base_centers = token_centers(t_base)

    plan = []
    for first, last in token_frame_spans(t_dil):
        covered = frame_map[first:last + 1]
        target_t = sum(covered) / float(len(covered))
        pos = bisect.bisect_left(base_centers, target_t)
        if pos < len(base_centers) and base_centers[pos] == target_t:
            plan.append((target_t, pos, pos, 0.0, pos))
        elif pos <= 0:
            plan.append((target_t, 0, 0, 0.0, 0))
        elif pos >= len(base_centers):
            last_tok = len(base_centers) - 1
            plan.append((target_t, last_tok, last_tok, 0.0, last_tok))
        else:
            weight = (target_t - base_centers[pos - 1]) / (base_centers[pos] - base_centers[pos - 1])
            plan.append((target_t, pos - 1, pos, weight, -1))
    return snapped, dilated, t_base, t_dil, plan


def build_block_holds(world_len: int, block_dilations: list[int]) -> list[int]:
    """Expand per-17f-block dilation factors into a `17k + 5`-snapped per-frame hold map."""
    holds = [1] * int(world_len)
    for blk_idx, dil in enumerate(block_dilations):
        start = blk_idx * LEGAL_STEP
        end = min(int(world_len), (blk_idx + 1) * LEGAL_STEP)
        for frame in range(start, end):
            holds[frame] = max(1, int(dil))
    return snap_holds(holds)


def stretch_audio_latent(src_audio: torch.Tensor | None, holds: list[int], target_len: int) -> torch.Tensor | None:
    """Map Pass-1 audio latent tokens onto the dilated video clock via the hold map."""
    if src_audio is None or int(target_len) <= 0:
        return src_audio
    world_len = len(holds)
    dilated_len = sum(holds)
    src_len = int(src_audio.shape[-1])
    if src_len == int(target_len) and all(h == 1 for h in holds):
        return src_audio.clone()
    holds_t = torch.tensor(holds, dtype=torch.float64)
    cum = torch.zeros(world_len + 1, dtype=torch.float64)
    cum[1:] = torch.cumsum(holds_t, dim=0)
    dil_frames = (torch.arange(int(target_len), dtype=torch.float64) + 0.5) * (dilated_len / float(target_len))
    idx = torch.searchsorted(cum[1:].contiguous(), dil_frames, right=True).clamp(0, world_len - 1)
    frac = (dil_frames - cum[idx]) / holds_t[idx].clamp_min(1.0)
    src_frames = idx.to(torch.float64) + frac
    src_pos = (src_frames * (src_len / float(world_len)) - 0.5).clamp(0.0, float(src_len - 1))
    lo = torch.floor(src_pos).to(torch.long)
    hi = (lo + 1).clamp(max=src_len - 1)
    weight = (src_pos - lo.to(torch.float64)).to(device=src_audio.device, dtype=src_audio.dtype)
    lo_dev = lo.to(src_audio.device)
    hi_dev = hi.to(src_audio.device)
    return src_audio.index_select(-1, lo_dev).lerp(src_audio.index_select(-1, hi_dev), weight)


# ---------------------------------------------------------------------------
# Latent-space motion scoring
# ---------------------------------------------------------------------------


def step_motion_scores(diff_map: torch.Tensor) -> tuple[float, float, bool]:
    """Return `(sustained, burst, is_cut)` motion scores from a spatial L2 latent-delta map."""
    flat = diff_map.flatten()
    q25 = float(torch.quantile(flat, 0.25))
    q50 = float(torch.quantile(flat, 0.50))
    q98 = float(torch.quantile(flat, 0.98))
    q995 = float(torch.quantile(flat, 0.995))
    is_cut = q25 >= 0.72 and q50 >= 0.85 and q50 >= 0.68 * max(q98, 1e-6)
    floor = min(q50, 0.38)
    sustained = max(0.0, q98 - floor)
    burst = max(sustained, 0.80 * sustained + 0.20 * max(0.0, q995 - floor))
    return sustained, burst, is_cut


def auto_block_metrics(video: torch.Tensor) -> tuple[int, list[float], list[float], list[float]]:
    """Measure per-17f-block sustained motion, peak burst, and global mean velocity from a latent."""
    vid = video.detach().float()
    token_count = int(vid.shape[2])
    world_len = (token_count - 2) // 5 * LEGAL_STEP + 5
    block_count = max(1, (token_count - 2) // 5 + 1)
    sustained_lists: list[list[float]] = [[] for _ in range(block_count)]
    burst_lists: list[list[float]] = [[] for _ in range(block_count)]
    internal_gmeans = [0.0] * block_count
    seam_gmeans: list[list[float]] = [[] for _ in range(block_count)]

    for blk in range(block_count - 1):
        base = 5 * blk
        diff_4f = (vid[:, :, base + 2:base + 5] - vid[:, :, base + 1:base + 4]).pow(2).mean(dim=1).sqrt()
        step_means: list[float] = []
        for step in range(3):
            sust, burst, is_cut = step_motion_scores(diff_4f[:, step])
            if is_cut:
                continue
            sustained_lists[blk].append(sust)
            burst_lists[blk].append(burst)
            step_means.append(float(diff_4f[:, step].mean()))
        internal_gmeans[blk] = (sum(step_means) / len(step_means)) if step_means else 0.0

    for blk in range(1, block_count):
        base = 5 * blk
        diff_seam = (vid[:, :, base + 1:base + 2] - vid[:, :, base - 1:base]).pow(2).mean(dim=1).sqrt() * (4.0 / 5.0)
        seam_sust, seam_burst, seam_is_cut = step_motion_scores(diff_seam)
        if seam_is_cut:
            continue
        seam_mean = float(diff_seam.mean())
        if blk < block_count - 1:
            prev_tail = sustained_lists[blk - 1][-1] if sustained_lists[blk - 1] else 0.0
            next_head = sustained_lists[blk][0] if sustained_lists[blk] else 0.0
            denom = max(prev_tail, next_head) + 0.08
            w_prev = min(1.0, (prev_tail + 0.08) / denom)
            w_next = min(1.0, (next_head + 0.08) / denom)
            sustained_lists[blk - 1].append(seam_sust * w_prev)
            burst_lists[blk - 1].append(seam_burst * w_prev)
            seam_gmeans[blk - 1].append(seam_mean * w_prev)
            sustained_lists[blk].append(seam_sust * w_next)
            burst_lists[blk].append(seam_burst * w_next)
            seam_gmeans[blk].append(seam_mean * w_next)
        else:
            sustained_lists[blk - 1].append(seam_sust)
            burst_lists[blk - 1].append(seam_burst)
            seam_gmeans[blk - 1].append(seam_mean)
            sustained_lists[blk].append(seam_sust)
            burst_lists[blk].append(seam_burst)
            internal_gmeans[blk] = seam_mean

    if block_count == 1:
        if token_count >= 2:
            diff_tail = (vid[:, :, 1:2] - vid[:, :, 0:1]).pow(2).mean(dim=1).sqrt() * (4.0 / 2.5)
            tail_sust, tail_burst, tail_is_cut = step_motion_scores(diff_tail)
            if not tail_is_cut:
                sustained_lists[0].append(tail_sust)
                burst_lists[0].append(tail_burst)
                internal_gmeans[0] = float(diff_tail.mean())
        else:
            return world_len, [0.0], [0.0], [0.0]

    scores, peak_steps, global_means = [], [], []
    for blk in range(block_count):
        s_sorted = sorted(sustained_lists[blk], reverse=True)
        b_sorted = sorted(burst_lists[blk], reverse=True)
        if len(s_sorted) >= 2:
            scores.append(0.60 * s_sorted[0] + 0.40 * s_sorted[1])
        elif s_sorted:
            scores.append(s_sorted[0])
        else:
            scores.append(0.0)
        peak_steps.append(b_sorted[0] if b_sorted else 0.0)
        if seam_gmeans[blk]:
            seam_avg = sum(seam_gmeans[blk]) / len(seam_gmeans[blk])
            global_means.append(0.75 * internal_gmeans[blk] + 0.25 * seam_avg)
        else:
            global_means.append(internal_gmeans[blk])
    return world_len, scores, peak_steps, global_means


def auto_adaptive_block_dilations(
    video: torch.Tensor,
    *,
    low_thresh: float = 0.72,
    mid_thresh: float = 0.82,
    high_thresh: float = 0.87,
    rel_ratio: float = 0.65,
    max_dilation: int = 4,
    max_avg_dilation: float = 2.40,
) -> tuple[list[int], int, list[float]]:
    """Assign 1x (calm), 2x (moderate), 3x (fast), and 4x (extreme) per 17-frame block."""
    world_len, scores, peak_steps, global_means = auto_block_metrics(video)
    clip_peak = max(scores) if scores else 0.0
    low_gate = max(low_thresh, clip_peak * rel_ratio)
    mid_gate = max(mid_thresh, low_gate + 0.08) if max_dilation >= 4 else None
    high_gate = max(high_thresh, (mid_gate + 0.05) if mid_gate is not None else (low_gate + 0.10))

    dilations: list[int] = []
    last_blk = len(scores) - 1
    for blk, (score, peak_step, gmean) in enumerate(zip(scores, peak_steps, global_means)):
        short_tail = blk == last_blk and (world_len - blk * LEGAL_STEP) <= 5
        score_low = max(low_gate, 0.55) if short_tail else low_gate
        gmean_low = 1.05 if short_tail else 0.90
        if max_dilation >= 4 and mid_gate is not None:
            peak_mid = max(mid_gate, 0.75) if short_tail else mid_gate
            peak_high = max(high_gate, 0.92) if short_tail else high_gate
            gmean_mid = 1.18 if short_tail else 1.05
            gmean_high = 1.32 if short_tail else 1.20
            if peak_step >= peak_high or gmean >= gmean_high:
                dil = 4
            elif peak_step >= peak_mid or gmean >= gmean_mid:
                dil = 3
            elif score >= score_low or gmean >= gmean_low:
                dil = 2
            else:
                dil = 1
        elif max_dilation >= 3:
            peak_high = max(high_gate, 0.85) if short_tail else high_gate
            gmean_high = 1.25 if short_tail else 1.10
            if peak_step >= peak_high or gmean >= gmean_high:
                dil = 3
            elif score >= score_low or gmean >= gmean_low:
                dil = 2
            else:
                dil = 1
        else:
            dil = 2 if (score >= score_low or gmean >= gmean_low) else 1
        dilations.append(dil)

    if max_avg_dilation is not None and len(dilations) >= 4:
        weights = [min(world_len, (idx + 1) * LEGAL_STEP) - idx * LEGAL_STEP for idx in range(len(dilations))]
        budget = max(world_len, int(round(world_len * float(max_avg_dilation))))
        ranked_4x = sorted(
            [idx for idx, d in enumerate(dilations) if d >= 4],
            key=lambda idx: (peak_steps[idx], scores[idx]),
            reverse=True,
        )
        protected = set(ranked_4x[:2])
        while sum(d * w for d, w in zip(dilations, weights)) > budget:
            weak_2x = [
                idx for idx, d in enumerate(dilations)
                if d == 2 and idx not in protected and (mid_gate is None or peak_steps[idx] < mid_gate)
            ]
            high_cands = [idx for idx, d in enumerate(dilations) if d >= 3 and idx not in protected]
            rem_2x = [idx for idx, d in enumerate(dilations) if d == 2 and idx not in protected]
            any_dil = [idx for idx, d in enumerate(dilations) if d > 1]
            pool = weak_2x or high_cands or rem_2x or any_dil
            if not pool:
                break
            chosen = min(pool, key=lambda idx: (peak_steps[idx], scores[idx]))
            dilations[chosen] -= 1

    return dilations, world_len, [round(s, 3) for s in scores]


def plan_block_dilations(video: torch.Tensor, mode: str) -> tuple[list[int], int, list[float]]:
    """Compute per-17f-block dilations for the selected UI mode."""
    token_count = int(video.shape[2])
    world_len = (token_count - 2) // 5 * LEGAL_STEP + 5
    block_count = max(1, (token_count - 2) // 5 + 1)
    if mode == MODE_FULL_2X:
        return [2] * block_count, world_len, []
    if mode == MODE_FULL_4X:
        return [4] * block_count, world_len, []
    if mode == MODE_AUTO_2X:
        return auto_adaptive_block_dilations(video, max_dilation=2)
    return auto_adaptive_block_dilations(video, max_dilation=4)


# ---------------------------------------------------------------------------
# Block expansion, masking, cropping & merging
# ---------------------------------------------------------------------------


def _group_dilation_runs(block_dilations: list[int], dil: int) -> list[tuple[int, int, list[int]]]:
    """Group blocks with dilation `dil` into +/-1-block halo runs `(s_blk, e_blk, matched_blocks)`.

    Runs whose +/-1 halos overlap are merged so no block is expanded twice, while disjoint bursts
    never expand calm blocks between them.
    """
    block_count = len(block_dilations)
    matching = [idx for idx, d in enumerate(block_dilations) if int(d) == dil]
    if not matching:
        return []
    runs: list[list] = []
    for idx in matching:
        s_blk = max(0, idx - 1)
        e_blk = min(block_count - 1, idx + 1)
        if runs and s_blk <= runs[-1][1]:
            runs[-1][1] = max(runs[-1][1], e_blk)
            runs[-1][2].append(idx)
        else:
            runs.append([s_blk, e_blk, [idx]])
    return [(r[0], r[1], r[2]) for r in runs]


def expand_blocks(
    video: torch.Tensor,
    block_dilations: list[int],
    world_len: int,
    model_path: str,
) -> torch.Tensor:
    """Temporally expand only blocks with `dilation > 1` using the cached temporal upscaler."""
    from backend import memory_management

    from .native import oom_recovery, temporal_upscaler

    count = int(video.shape[2])
    needed = sorted({int(d) for d in block_dilations if int(d) > 1})
    if not needed:
        return video.detach().cpu().float()

    patcher, model, model_dtype = _load_model_patcher(model_path)
    block_count = len(block_dilations)
    batch, channels, _, height, width = video.shape

    run_specs: list[dict] = []
    mem_req = 0
    for dil in needed:
        for s_blk, e_blk, matched in _group_dilation_runs(block_dilations, dil):
            if s_blk == 0 and e_blk == block_count - 1:
                t0, t1 = 0, count
                sub_world_len = world_len
            else:
                t0 = 5 * s_blk
                t1 = count if e_blk == block_count - 1 else 5 * (e_blk + 1) + 2
                sub_world_len = (t1 - t0 - 2) // 5 * LEGAL_STEP + 5

            sub_in_t = t1 - t0
            _, _, _, uniform_count, _ = temporal_insert_map([dil] * sub_world_len)
            half_count = None
            if dil == 4 and not model.native_4x:
                _, _, _, half_count, _ = temporal_insert_map([2] * sub_world_len)
                run_mem = max(
                    model.memory_required((batch, channels, sub_in_t, height, width), half_count, dtype=model_dtype),
                    model.memory_required((batch, channels, half_count, height, width), uniform_count, dtype=model_dtype),
                )
            else:
                run_mem = model.memory_required(
                    (batch, channels, sub_in_t, height, width), uniform_count, dtype=model_dtype
                )
            mem_req = max(mem_req, int(run_mem))
            run_specs.append(
                {
                    "dil": dil,
                    "t0": t0,
                    "t1": t1,
                    "matched": matched,
                    "uniform_count": uniform_count,
                    "half_count": half_count,
                }
            )

    def _run_all_runs():
        conv_in = getattr(model, "conv_in", None)
        device = conv_in.weight.device if conv_in is not None and hasattr(conv_in, "weight") else patcher.load_device
        expanded_by_block: dict[int, tuple[torch.Tensor, int]] = {}
        with torch.inference_mode(False):
            for spec in run_specs:
                dil = spec["dil"]
                t0, t1 = spec["t0"], spec["t1"]
                sub_src = video if (t0 == 0 and t1 == count) else video[:, :, t0:t1]
                sub_src_dev = sub_src.to(device=device, dtype=torch.float32)
                src_times = token_centers(int(sub_src.shape[2]))
                uniform_count = spec["uniform_count"]
                dst_times = [center / float(dil) for center in token_centers(uniform_count)]
                if dil == 4 and not model.native_4x:
                    half_count = spec["half_count"]
                    half_times = [center / 2.0 for center in token_centers(half_count)]
                    half = temporal_upscaler.expand_temporal(
                        model, sub_src_dev, ratio=2.0, source_times=src_times, target_times=half_times
                    )
                    del sub_src_dev
                    expanded = temporal_upscaler.expand_temporal(
                        model,
                        half,
                        ratio=2.0,
                        source_times=token_centers(half_count),
                        target_times=[center / 2.0 for center in token_centers(uniform_count)],
                    )
                    del half
                else:
                    t_cap = 3.0 if (dil == 4 and model.native_4x) else None
                    expanded = temporal_upscaler.expand_temporal(
                        model,
                        sub_src_dev,
                        ratio=float(dil),
                        source_times=src_times,
                        target_times=dst_times,
                        t_embed_max=t_cap,
                    )
                    del sub_src_dev
                expanded_cpu = expanded.detach().cpu().float()
                del expanded
                for blk_idx in spec["matched"]:
                    expanded_by_block[blk_idx] = (expanded_cpu, t0)
        return expanded_by_block

    expanded_by_block = oom_recovery.run_vae_decode(
        "desmear_upscale",
        patcher,
        mem_req,
        _run_all_runs,
        allow_tile_cap=False,
        inference_mode_false_load=True,
        mm=memory_management,
    )

    pieces = []
    for blk_idx, token in enumerate(range(0, count, 5)):
        dil = int(block_dilations[blk_idx])
        if dil > 1:
            uniform_vid, tok_offset = expanded_by_block[blk_idx]
            local_tok = token - tok_offset
            first = local_tok * dil
            end = first + 5 * dil if token + 5 < count else int(uniform_vid.shape[2])
            pieces.append(uniform_vid[:, :, first:end])
        else:
            pieces.append(video[:, :, token:token + 5].detach().cpu().float())
    return torch.cat(pieces, dim=2).contiguous()


def build_video_mask(
    base_video: torch.Tensor,
    dilated_video: torch.Tensor,
    holds: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build per-token video denoise mask (`1.0` = repair dilated burst, `0.0` = freeze 1x & anchors)."""
    video = dilated_video.clone()
    video_mask = torch.zeros_like(video[:, :1])
    frame_map = [frame for frame, hold in enumerate(holds) for _ in range(hold)]
    for token, (first, last) in enumerate(token_frame_spans(int(video.shape[2]))):
        support = frame_map[first:last + 1]
        if any(holds[frame] > 1 for frame in support):
            video_mask[:, :, token] = 1.0
        if first == last and support[0] % LEGAL_STEP == 0:
            native = support[0] // LEGAL_STEP * 5
            if native < int(base_video.shape[2]):
                video[:, :, token] = base_video[:, :, native].to(video.dtype)
            if (
                support[0] == 0
                or (support[0] > 0 and holds[support[0] - 1] == 1)
                or holds[support[0]] == 1
            ):
                video_mask[:, :, token] = 0.0
    return video, video_mask


def crop_motion_window(
    video: torch.Tensor,
    audio: torch.Tensor | None,
    video_mask: torch.Tensor,
    *,
    handle_blocks: int = 1,
) -> dict:
    """Slice only the active burst (+`handle_blocks` untouched 17f anchors per side) for Pass-2 repair."""
    t_full = int(video.shape[2])
    if t_full < 7 or (t_full - 2) % 5 != 0:
        return {"cropped": False, "video": video, "audio": audio, "mask": video_mask, "t0": 0, "t1": t_full, "t_full": t_full}

    active_tokens = (video_mask.amax(dim=(0, 1, 3, 4)) > 0).nonzero(as_tuple=False).flatten().tolist()
    if not active_tokens:
        return {"cropped": False, "video": video, "audio": audio, "mask": video_mask, "t0": 0, "t1": t_full, "t_full": t_full}

    num_complete_blocks = (t_full - 2) // 5
    active_blocks = sorted({tok // 5 for tok in active_tokens})
    merged_runs: list[list[int]] = []
    for blk in active_blocks:
        if merged_runs and merged_runs[-1][1] == blk:
            merged_runs[-1][1] = blk + 1
        else:
            merged_runs.append([blk, blk + 1])

    t0 = 5 * max(0, merged_runs[0][0] - int(handle_blocks))
    m_end = min(num_complete_blocks, merged_runs[-1][1] + int(handle_blocks))
    t1 = 5 * m_end + 2
    if t0 == 0 and t1 == t_full:
        return {"cropped": False, "video": video, "audio": audio, "mask": video_mask, "t0": 0, "t1": t_full, "t_full": t_full}

    f0 = tok_start_frame(t0)
    f1 = tok_start_frame(t1)
    f_full = tok_start_frame(t_full)
    crop_audio = audio
    if audio is not None and int(audio.shape[-1]) > 0:
        a_full = int(audio.shape[-1])
        a0 = int(round(f0 * a_full / max(1, f_full)))
        crop_aud_len = round((f1 - f0) / 24.0 * extend.AUDIO_LATENTS_PER_SECOND)
        a1 = min(a_full, a0 + crop_aud_len)
        a0 = max(0, a1 - crop_aud_len)
        if a1 > a0:
            crop_audio = audio[..., a0:a1].clone()
    return {
        "cropped": True,
        "t0": t0,
        "t1": t1,
        "t_full": t_full,
        "write_runs": merged_runs,
        "video": video[:, :, t0:t1].clone(),
        "audio": crop_audio,
        "mask": video_mask[:, :, t0:t1].clone(),
    }


def merge_motion_window(
    full_video: torch.Tensor,
    full_mask: torch.Tensor,
    crop_video: torch.Tensor,
    plan: dict,
) -> torch.Tensor:
    """Stitch repaired burst tokens back into the full dilated latent, keeping frozen tokens exact."""
    if not plan.get("cropped", False):
        return torch.where(full_mask > 0, crop_video.to(full_video.dtype), full_video)
    t0 = int(plan["t0"])
    t_full = int(plan["t_full"])
    stitched = full_video.clone()
    for u, v in plan["write_runs"]:
        w0 = 5 * int(u)
        w1 = min(t_full, 5 * int(v))
        dst = stitched[:, :, w0:w1]
        src = crop_video[:, :, w0 - t0:w1 - t0].to(device=dst.device, dtype=dst.dtype)
        mask = full_mask[:, :, w0:w1].to(device=dst.device)
        stitched[:, :, w0:w1] = torch.where(mask > 0, src, dst)
    return stitched


# ---------------------------------------------------------------------------
# Masked Pass-2 repair & standalone hook
# ---------------------------------------------------------------------------


def build_desmear_sigmas(steps: int, video_shift: float, *, pdd_heads: int = 1) -> tuple[float, ...]:
    """Return Euler sigma schedule for Temporal De-Smear Pass-2 repair."""
    from . import video_hires

    count = max(MIN_STEPS, min(MAX_STEPS, int(steps)))
    if int(pdd_heads) > 1:
        return video_hires.build_stage2_sigmas(
            video_hires.REFINER_CURRENT, count, 0.80, video_shift, pdd_heads=int(pdd_heads)
        )
    if count == 1:
        return (0.75,)
    if count == 2:
        return (0.80, 0.42)
    return detail.interpolate_sigma_curve((0.835, 0.58, 0.28), 0.835, count)


def _run_masked_repair_segment(
    seg_v: torch.Tensor,
    seg_m: torch.Tensor,
    seg_a: torch.Tensor | None,
    *,
    p,
    engine,
    settings: DesmearSettings,
    width: int,
    height: int,
    seed: int,
    cur_c,
    cur_uc,
    image_cond,
    setup_attention_fn,
    reserve_video_fn,
    reserve_low_rank_fn,
    init_dev,
    init_dtype,
) -> torch.Tensor:
    """Run one masked Pass-2 Euler repair pass with frozen video tokens and audio pinned bit-exact."""
    from modules import sd_samplers

    from . import continuation_runner, video_hires
    from .native import patches
    from .native.veda import bridge as veda_bridge

    seg_frames = extend.pixel_frames(int(seg_v.shape[2]))
    shape = engine.prepare(seg_frames, width, height, seed)
    generation = engine.generation
    p_s2 = copy.copy(p)

    # Pin sliced audio (scaled to match sampler carry when audio is present).
    audio_scaled = video_hires._prepare_refine_audio(engine, seg_a, seg_v.dtype, keep_audio=True)
    # Pin frozen video tokens so transformer.forward clamps their timestep and zeroes their velocity.
    generation.pinned_video = seg_v.to(device=init_dev, dtype=init_dtype)
    generation.video_denoise_mask = seg_m.to(device=init_dev, dtype=torch.float32)

    try:
        setup_attention_fn(p)
        if reserve_low_rank_fn is not None:
            reserve_low_rank_fn(p_s2)
        reserve_video_fn(p_s2)

        packed_init = generation.shapes.pack(seg_v, audio_scaled)
        pdd_heads = engine.pdd_heads() if hasattr(engine, "pdd_heads") else 1
        sigmas = build_desmear_sigmas(settings.steps, engine.video_shift, pdd_heads=pdd_heads)
        s2_steps = len(sigmas)

        p_s2.width = width
        p_s2.height = height
        p_s2.steps = s2_steps
        p_s2.denoising_strength = 0.99
        p_s2.sampler_name = "Euler"
        p_s2.sampler_noise_scheduler_override = video_hires.stage2_schedule_override(sigmas)
        p_s2.seeds = [seed]
        p_s2.rng = continuation_runner.build_window_rng(p, shape, seed)
        raw_noise = p_s2.rng.next().to(device=init_dev, dtype=init_dtype)
        # Keep frozen positions bit-exact under Flow Matching CONST.noise_scaling.
        noise_v, noise_a = generation.shapes.unpack(raw_noise[:1])
        mask_dev = seg_m.to(device=init_dev, dtype=init_dtype)
        pin_dev = seg_v.to(device=init_dev, dtype=init_dtype)
        masked_noise_v = torch.where(mask_dev > 0, noise_v, pin_dev)
        stage2_noise = generation.shapes.pack(masked_noise_v, noise_a).to(device=init_dev, dtype=init_dtype)
        packed_dev = packed_init.to(device=init_dev, dtype=init_dtype)
        p_s2.init_latent = packed_dev

        sampler = sd_samplers.create_sampler("Euler", engine)
        print(
            f"[MiniMax H3] De-Smear repair: {seg_frames}f at {width}x{height}, {s2_steps} Euler steps, "
            f"sigmas {', '.join(f'{s:.4g}' for s in sigmas)}"
        )
        from .native import oom_diag

        patches.begin_sampling()
        try:
            with oom_diag.phase("desmear_repair"):
                refined = sampler.sample_img2img(
                    p_s2, packed_dev, stage2_noise, cur_c, cur_uc,
                    steps=s2_steps, image_conditioning=image_cond,
                )
        finally:
            patches.end_sampling()
            veda_bridge.finish_if_active(generation)
        if refined is None or continuation_runner.is_interrupted():
            return seg_v
        refined_v, _ = generation.shapes.unpack(refined[:1].float())
        return torch.where(seg_m > 0, refined_v.detach().cpu().float(), seg_v.detach().cpu().float())
    finally:
        generation.pinned_video = None
        generation.video_denoise_mask = None


def desmear_latent(
    video_latent: torch.Tensor,
    audio_latent: torch.Tensor | None,
    *,
    p,
    engine,
    settings: DesmearSettings,
    model_path: str,
    width: int,
    height: int,
    seed: int,
    cur_c,
    cur_uc,
    image_cond,
    setup_attention_fn,
    reserve_video_fn,
    reserve_low_rank_fn=None,
    init_dev,
    init_dtype,
) -> tuple[torch.Tensor, list[int] | None]:
    """Detect fast motion, expand active bursts, run masked Pass-2 repair, and return `(video, holds)`."""
    if not settings.active:
        return video_latent, None
    block_dilations, world_len, scores = plan_block_dilations(video_latent, settings.mode)
    if all(d <= 1 for d in block_dilations):
        print(f"[MiniMax H3] De-Smear ({settings.mode}): calm clip (scores {scores}), skipping Pass 2 in 0 steps")
        return video_latent, None

    holds = build_block_holds(world_len, block_dilations)
    dilated_frames = sum(holds)
    t_dil = extend.latent_frames(dilated_frames)
    dil_str = "/".join(f"{d}x" for d in block_dilations)
    print(f"[MiniMax H3] De-Smear ({settings.mode}): blocks [{dil_str}] ({world_len}f → {dilated_frames}f, {t_dil} tok)")

    from .native import oom_diag

    with oom_diag.phase("desmear_upscale"):
        expanded = expand_blocks(video_latent, block_dilations, world_len, model_path)
    dilated_v, video_mask = build_video_mask(video_latent, expanded, holds)
    dilated_aud_t = round(dilated_frames / 24.0 * extend.AUDIO_LATENTS_PER_SECOND)
    stretched_a = stretch_audio_latent(audio_latent, holds, dilated_aud_t)

    plan = crop_motion_window(dilated_v, stretched_a, video_mask, handle_blocks=1)
    crop_v, crop_m, crop_a = plan["video"], plan["mask"], plan["audio"]
    if not bool((crop_m > 0).any()):
        return dilated_v, holds

    from . import continuation_runner, video_hires

    saved_gen = getattr(engine, "generation", None)
    saved_first = engine.first_frame
    saved_last = engine.last_frame
    saved_guide = engine.guide_latents
    has_pixel_guide = hasattr(engine, "guide")
    saved_pixel_guide = getattr(engine, "guide", None) if has_pixel_guide else None
    has_controls = hasattr(engine, "controls")
    saved_controls = getattr(engine, "controls", None) if has_controls else None
    try:
        # Clear guide latents, pixel guide, and FunControl hints, and drop end keyframes outside the cropped timeline.
        engine.guide_latents = None
        if has_pixel_guide:
            engine.guide = None
        if has_controls:
            engine.controls = []
        if plan["t0"] > 0:
            engine.first_frame = None
        if plan["t1"] < plan["t_full"]:
            engine.last_frame = None

        max_lat = video_hires.max_refine_latent_frames(width, height)
        crop_t = int(crop_v.shape[2])
        if crop_t <= max_lat:
            repaired_crop = _run_masked_repair_segment(
                crop_v, crop_m, crop_a,
                p=p, engine=engine, settings=settings,
                width=width, height=height, seed=seed,
                cur_c=cur_c, cur_uc=cur_uc, image_cond=image_cond,
                setup_attention_fn=setup_attention_fn,
                reserve_video_fn=reserve_video_fn,
                reserve_low_rank_fn=reserve_low_rank_fn,
                init_dev=init_dev, init_dtype=init_dtype,
            )
            if continuation_runner.is_interrupted():
                return video_latent, None
        else:
            # Sub-chunk long dilated bursts within MAX_REFINE_VIDEO_TOKENS so Full 4x never OOMs.
            chunks = video_hires._chunk_latent_span(0, crop_t, max_lat, extend.DEFAULT_OVERLAP_FRAMES, seed=seed)
            acc = None
            for idx, ch in enumerate(chunks):
                if continuation_runner.is_interrupted():
                    return video_latent, None
                sv = crop_v[:, :, ch.start_lat:ch.end_lat]
                sm = crop_m[:, :, ch.start_lat:ch.end_lat]
                sa = video_hires.slice_source_audio_latent(crop_a, ch.start_lat, ch.frames) if crop_a is not None else None
                if bool((sm > 0).any()):
                    rep = _run_masked_repair_segment(
                        sv, sm, sa,
                        p=p, engine=engine, settings=settings,
                        width=width, height=height, seed=seed + idx,
                        cur_c=cur_c, cur_uc=cur_uc, image_cond=image_cond,
                        setup_attention_fn=setup_attention_fn,
                        reserve_video_fn=reserve_video_fn,
                        reserve_low_rank_fn=reserve_low_rank_fn,
                        init_dev=init_dev, init_dtype=init_dtype,
                    )
                    if continuation_runner.is_interrupted():
                        return video_latent, None
                else:
                    rep = sv
                if acc is None:
                    acc = rep
                else:
                    acc, _ = extend.append_latent_window(acc, None, rep, None, overlap_frames=ch.overlap_frames)
            repaired_crop = acc if acc is not None else crop_v
    finally:
        restore_engine_generation(engine, saved_gen)
        engine.first_frame = saved_first
        engine.last_frame = saved_last
        engine.guide_latents = saved_guide
        if has_pixel_guide:
            engine.guide = saved_pixel_guide
        if has_controls:
            engine.controls = saved_controls

    merged = merge_motion_window(dilated_v, video_mask, repaired_crop, plan)
    return merged, holds


def restore_engine_generation(engine, generation) -> None:
    """Restore `engine.generation` and its UNet `diffusion_model.generation` reference."""
    engine.generation = generation
    dm = getattr(getattr(getattr(getattr(engine, "forge_objects", None), "unet", None), "model", None), "diffusion_model", None)
    if dm is not None:
        dm.generation = generation


def prepare_hold_decode(
    engine,
    holds: list[int],
    width: int,
    height: int,
    seed: int,
    *,
    orig_video_latent: torch.Tensor | None = None,
    orig_audio_latent: torch.Tensor | None = None,
    include_audio: bool = True,
    output_fps_multiplier: int = 1,
):
    """Build a fresh `Generation` sized to `sum(holds)` for decode without re-encoding keyframes or refs."""
    from .native.streams import Generation, stream_shapes

    shapes = stream_shapes(sum(holds), width, height, audio=getattr(engine, "variant", H3) != H3_IMAGE)
    generation = Generation(
        shapes=shapes,
        seed=seed,
        audio_scale=engine.video_shift / engine.audio_shift,
        hold_map=holds,
        output_fps_multiplier=max(1, int(output_fps_multiplier or 1)),
        pinned_audio=(orig_audio_latent if include_audio else None),
        captured_video_latent=orig_video_latent,
    )
    restore_engine_generation(engine, generation)
    return generation


def install_desmear_hook(
    p,
    request,
    settings: DesmearSettings,
    engine,
    model_path: str,
    *,
    setup_attention_fn,
    reserve_video_fn,
    reserve_low_rank_fn=None,
) -> None:
    """Install a standalone `engine.stage2_hook` running Temporal De-Smear when 2-Stage is Off."""
    from . import continuation_runner

    def _hook(eng, x):
        call = getattr(p, "h3_continuation_sample_call", None)
        if not call:
            print("[MiniMax H3] De-Smear skipped: could not capture sampler conditioning.")
            return x
        _, _, _, _, cur_c, cur_uc, image_cond = continuation_runner.extract_captured_call(call)
        orig_gen = eng.generation
        orig_v, orig_a = orig_gen.shapes.unpack(x[:1].float())
        orig_v_cpu = orig_v.detach().cpu().float()
        orig_a_cpu = (
            orig_gen.pinned_audio.detach().cpu().float()
            if getattr(orig_gen, "pinned_audio", None) is not None
            else (orig_a / orig_gen.audio_scale).detach().cpu().float()
        )
        repaired_v, holds = desmear_latent(
            orig_v_cpu,
            orig_a_cpu if request.include_audio else None,
            p=p,
            engine=eng,
            settings=settings,
            model_path=model_path,
            width=request.width,
            height=request.height,
            seed=int(orig_gen.seed),
            cur_c=cur_c,
            cur_uc=cur_uc,
            image_cond=image_cond,
            setup_attention_fn=setup_attention_fn,
            reserve_video_fn=reserve_video_fn,
            reserve_low_rank_fn=reserve_low_rank_fn,
            init_dev=x.device,
            init_dtype=x.dtype,
        )
        if holds is None:
            if settings.frame_multiplier > 1:
                eng.generation.output_fps_multiplier = settings.frame_multiplier
            return x
        prepare_hold_decode(
            eng, holds, request.width, request.height, int(orig_gen.seed),
            orig_video_latent=orig_v_cpu,
            orig_audio_latent=orig_a_cpu,
            include_audio=request.include_audio,
            output_fps_multiplier=settings.frame_multiplier,
        )
        zeros_a = torch.zeros(eng.generation.shapes.audio, dtype=torch.float32)
        return eng.generation.shapes.pack(repaired_v, zeros_a).to(device=x.device, dtype=x.dtype)

    engine.stage2_hook = _hook
