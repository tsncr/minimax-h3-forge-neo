"""Privacy-safe OOM diagnostics for MiniMax H3.

Hooks `backend.memory_management.is_oom` so Forge Neo prints a concise, paste-ready report *before* unloading models on
out-of-memory errors. Strictly excludes prompts, negative prompts, file paths, usernames, and checkpoint/LoRA names.
"""

from __future__ import annotations

import collections
import os
import re
import threading
import traceback
from contextlib import contextmanager

_PACKAGE_ANCHORS = (
    "/forge_h3/",
    "/backend/",
    "/modules_forge/",
    "/modules/",
    "/torch/",
    "/scripts/",
)
_UNC_PATH_RE = re.compile(r"\\\\[^\s'\",)\]]+")
_WIN_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s'\",)\]]+")
_POSIX_PATH_RE = re.compile(r"/(?:home|Users|mnt|opt|var|tmp|root|etc|srv)/[^\s'\",)\]]+")
_MAX_MSG_LEN = 300

_local = threading.local()
_seen_ids: collections.deque[int] = collections.deque(maxlen=16)


def _phases() -> list[str]:
    stack = getattr(_local, "phases", None)
    if stack is None:
        stack = []
        _local.phases = stack
    return stack


@contextmanager
def phase(name: str):
    """Push an H3 execution phase label onto the thread-local stack for OOM diagnostics."""
    stack = _phases()
    if not stack:
        _local.last_phase = ""
    stack.append(name)
    failed = False
    try:
        yield
    except BaseException:
        failed = True
        if stack and not getattr(_local, "last_phase", ""):
            _local.last_phase = " > ".join(stack)
        raise
    finally:
        if stack:
            stack.pop()
        if not stack and not failed:
            _local.last_phase = ""


def current_phase() -> str:
    """Return the active phase path (e.g. 'stage2_refine > dit_blocks'), or '' outside H3 phases."""
    return " > ".join(_phases())


def last_failed_phase() -> str:
    """Return the phase path active when the most recent exception unwound out of `phase()`, or ''."""
    return str(getattr(_local, "last_phase", "") or "")


def sanitize_frame_path(filename: str) -> str:
    """Strip host directories, usernames, and drive letters from a traceback filename."""
    norm = str(filename or "").replace("\\", "/")
    lower = norm.lower()
    for anchor in _PACKAGE_ANCHORS:
        idx = lower.rfind(anchor)
        if idx >= 0:
            return norm[idx + 1:]
    return os.path.basename(norm) or "<unknown>"


def sanitize_message(text: str) -> str:
    """Scrub embedded absolute filesystem paths from an exception message and clamp length."""
    cleaned = _UNC_PATH_RE.sub("<path>", str(text or ""))
    cleaned = _WIN_PATH_RE.sub("<path>", cleaned)
    cleaned = _POSIX_PATH_RE.sub("<path>", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > _MAX_MSG_LEN:
        return cleaned[:_MAX_MSG_LEN - 3] + "..."
    return cleaned


def compact_traceback(exc: BaseException, limit: int = 8) -> list[str]:
    """Return the innermost `limit` traceback frames with sanitized module-relative paths."""
    tb = getattr(exc, "__traceback__", None)
    if tb is None:
        return []
    frames = traceback.extract_tb(tb)
    return [f"{sanitize_frame_path(f.filename)}:{f.lineno} in {f.name}" for f in frames[-limit:]]


def _mb(nbytes: int | float | None) -> str:
    if nbytes is None:
        return "?"
    return f"{float(nbytes) / (1024 * 1024):.0f} MB"


def _rows(latent) -> int:
    shape = tuple(latent.shape) if hasattr(latent, "shape") else tuple(latent)
    if len(shape) == 5:
        return shape[2] * ((shape[3] + 1) // 2) * ((shape[4] + 1) // 2)
    if len(shape) >= 2:
        return shape[-2] * shape[-1]
    return 0


def _cuda_snapshot() -> dict | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        idx = torch.cuda.current_device()
        free_b, total_b = torch.cuda.mem_get_info(idx)
        stats = torch.cuda.memory_stats(idx)
        alloc_b = torch.cuda.memory_allocated(idx)
        reserved_b = torch.cuda.memory_reserved(idx)
        peak_b = torch.cuda.max_memory_allocated(idx)
        return {
            "name": torch.cuda.get_device_name(idx),
            "torch": torch.__version__,
            "cuda": torch.version.cuda or "?",
            "free": free_b,
            "total": total_b,
            "allocated": alloc_b,
            "reserved": reserved_b,
            "frag": max(0, reserved_b - alloc_b),
            "peak": peak_b,
            "retries": int(stats.get("num_alloc_retries", 0)),
            "ooms": int(stats.get("num_ooms", 0)),
        }
    except Exception:
        return None


def _sys_ram_snapshot() -> tuple[int, int] | None:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return int(vm.available), int(vm.total)
    except Exception:
        pass
    try:
        meminfo = {}
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    meminfo[parts[0].rstrip(":")] = int(parts[1]) * 1024
        if "MemAvailable" in meminfo and "MemTotal" in meminfo:
            return meminfo["MemAvailable"], meminfo["MemTotal"]
    except Exception:
        return None
    return None


def _loaded_models_snapshot() -> list[tuple[str, int, int]]:
    out: list[tuple[str, int, int]] = []
    try:
        from backend import memory_management

        for lm in getattr(memory_management, "current_loaded_models", ()) or ():
            try:
                patcher = getattr(lm, "model", None)
                inner = getattr(patcher, "model", None) if patcher is not None else None
                name = type(inner).__name__ if inner is not None else type(lm).__name__
                loaded = int(lm.model_loaded_memory())
                offloaded = int(lm.model_offloaded_memory())
                out.append((name, loaded, offloaded))
            except Exception:
                continue
    except Exception:
        return []
    return out


def _live_preview_snapshot() -> str | None:
    try:
        from modules import shared

        from . import taeh3

        opts = shared.opts
        enabled = bool(getattr(opts, "live_previews_enable", False))
        if not enabled:
            return "off"
        method = str(getattr(opts, "show_progress_type", "?"))
        every = getattr(opts, "show_progress_every_n_steps", "?")
        layout = str(getattr(opts, taeh3.LIVE_PREVIEW_GRID_SETTING, taeh3.DEFAULT_PREVIEW_GRID))
        return f"{method}, every {every} steps, {layout}"
    except Exception:
        return None


def _lora_snapshot() -> dict | None:
    try:
        from . import lora

        stats = lora.last_stats()
        return stats if stats else None
    except Exception:
        return None


def _h3_job_snapshot(engine) -> dict | None:
    if engine is None:
        return None
    gen = getattr(engine, "generation", None)
    if gen is None:
        return None
    shapes = getattr(gen, "shapes", None)
    if shapes is None or not hasattr(shapes, "video"):
        return None
    video_shape = tuple(int(x) for x in shapes.video)
    audio_shape = tuple(int(x) for x in getattr(shapes, "audio", ()))
    lat_t = video_shape[2] if len(video_shape) == 5 else 1
    lat_h = video_shape[3] if len(video_shape) == 5 else 0
    lat_w = video_shape[4] if len(video_shape) == 5 else 0
    est_frames = 1 if lat_t <= 1 else max(1, (lat_t - 2) // 5 * 17 + 5)
    if lat_t > 2 and (lat_t - 2) % 5 != 0:
        est_frames = lat_t * 4  # approximate when off the 5k+2 grid

    vid_tok = _rows(video_shape)
    aud_tok = _rows(audio_shape) if audio_shape else 0
    kf_tok = sum(
        _rows(kf[k])
        for kf in (getattr(gen, "keyframes", ()) or ())
        for k in ("latent", "audio_latent")
        if kf.get(k) is not None
    )
    ref_tok = sum(
        _rows(r[k])
        for r in (getattr(gen, "refs", ()) or ())
        for k in ("latent", "audio_latent")
        if r.get(k) is not None
    )
    vis_tok = sum(int(stop) - int(start) for start, stop in (getattr(gen, "vision_spans", ()) or ()))
    controls = len(getattr(gen, "controls", ()) or ())

    if getattr(gen, "veda", None) is not None:
        attn = "veda"
    elif getattr(gen, "sparse", None) is not None:
        attn = "sparse"
    else:
        attn = "dense"

    pdd_heads = None
    try:
        fn = getattr(engine, "pdd_heads", None)
        if callable(fn):
            pdd_heads = int(fn())
    except Exception:
        pass

    vae_dtype = None
    try:
        vae = getattr(getattr(engine, "forge_objects", None), "vae", None)
        if vae is not None and getattr(vae, "vae_dtype", None) is not None:
            vae_dtype = str(vae.vae_dtype).removeprefix("torch.")
    except Exception:
        pass

    return {
        "variant": str(getattr(engine, "variant", "h3")),
        "width": lat_w * 16,
        "height": lat_h * 16,
        "frames": est_frames,
        "video_shape": video_shape,
        "vid_tok": vid_tok,
        "aud_tok": aud_tok,
        "kf_tok": kf_tok,
        "ref_tok": ref_tok,
        "vis_tok": vis_tok,
        "controls": controls,
        "attn": attn,
        "pdd_heads": pdd_heads,
        "pinned_video": getattr(gen, "pinned_video", None) is not None,
        "pinned_audio": getattr(gen, "pinned_audio", None) is not None,
        "vae_dtype": vae_dtype,
    }


def collect_report(
    exc: BaseException,
    *,
    engine=None,
    phase_name: str | None = None,
    progress_text: str | None = None,
    loaded_models: list[tuple[str, int, int]] | None = None,
    cuda_stats: dict | None = None,
    sys_ram: tuple[int, int] | None = None,
    live_preview: str | None = None,
    lora_stats: dict | None = None,
) -> str:
    """Build a concise, privacy-safe OOM diagnostic block with no prompts or file paths."""
    if phase_name is None:
        phase_name = current_phase() or last_failed_phase()
    if progress_text is None:
        try:
            from . import progress

            tracker = progress.current()
            progress_text = tracker.text() if tracker is not None else ""
        except Exception:
            progress_text = ""
    if cuda_stats is None:
        cuda_stats = _cuda_snapshot()
    if sys_ram is None:
        sys_ram = _sys_ram_snapshot()
    if loaded_models is None:
        loaded_models = _loaded_models_snapshot()
    if live_preview is None:
        live_preview = _live_preview_snapshot()
    if lora_stats is None:
        lora_stats = _lora_snapshot()
    if engine is None:
        try:
            from modules import shared

            engine = getattr(shared, "sd_model", None)
        except Exception:
            engine = None

    job = _h3_job_snapshot(engine)
    lines = ["[MiniMax H3] === OOM Diagnostics (privacy-safe: no prompts or file paths) ==="]
    lines.append(f"[MiniMax H3] Error: {type(exc).__name__}: {sanitize_message(str(exc))}")

    phase_parts = [p for p in (phase_name, progress_text) if p]
    if phase_parts:
        lines.append(f"[MiniMax H3] Phase: {' | '.join(phase_parts)}")

    sys_parts = []
    if cuda_stats:
        sys_parts.append(f"{cuda_stats['name']} ({_mb(cuda_stats['total'])})")
        sys_parts.append(f"torch {cuda_stats['torch']} / CUDA {cuda_stats['cuda']}")
    if sys_ram:
        sys_parts.append(f"RAM free {_mb(sys_ram[0])} / {_mb(sys_ram[1])}")
    if sys_parts:
        lines.append(f"[MiniMax H3] System: {', '.join(sys_parts)}")

    if cuda_stats:
        vram_line = (
            f"alloc {_mb(cuda_stats['allocated'])}, reserved {_mb(cuda_stats['reserved'])}, "
            f"frag {_mb(cuda_stats['frag'])}, peak {_mb(cuda_stats['peak'])}, "
            f"free {_mb(cuda_stats['free'])} / {_mb(cuda_stats['total'])}, "
            f"retries {cuda_stats['retries']}"
        )
        if cuda_stats.get("ooms", 0) > 0:
            vram_line += f", ooms {cuda_stats['ooms']}"
        lines.append(f"[MiniMax H3] CUDA VRAM: {vram_line}")

    if loaded_models:
        models_str = ", ".join(f"{name} ({_mb(ld)} GPU / {_mb(off)} CPU)" for name, ld, off in loaded_models)
        lines.append(f"[MiniMax H3] Loaded models: {models_str}")

    if job:
        tok_str = (
            f"vid={job['vid_tok']} aud={job['aud_tok']} kf={job['kf_tok']} "
            f"ref={job['ref_tok']} vis={job['vis_tok']}"
        )
        if job["controls"]:
            tok_str += f" ctrl={job['controls']}"
        job_parts = [
            job["variant"],
            f"{job['width']}x{job['height']} ~{job['frames']}f",
            f"lat={job['video_shape']}",
            tok_str,
            f"attn={job['attn']}",
        ]
        if job["pdd_heads"] and job["pdd_heads"] > 1:
            job_parts.append(f"pdd={job['pdd_heads']}h")
        pinned = [k for k, v in (("video", job["pinned_video"]), ("audio", job["pinned_audio"])) if v]
        if pinned:
            job_parts.append(f"pinned={'+'.join(pinned)}")
        if job["vae_dtype"]:
            job_parts.append(f"vae={job['vae_dtype']}")
        if live_preview:
            job_parts.append(f"preview=({live_preview})")
        lines.append(f"[MiniMax H3] H3 job: {', '.join(job_parts)}")

    if lora_stats and lora_stats.get("layers", 0) > 0:
        layers = int(lora_stats["layers"])
        cached_layers = int(lora_stats.get("cached_layers") or 0)
        if lora_stats.get("cached"):
            mode = "cached"
        elif 0 < cached_layers < layers:
            mode = f"partial {cached_layers}/{layers} ({_mb(lora_stats.get('cached_bytes'))})"
        else:
            mode = "streaming"
        budget = lora_stats.get("budget_bytes")
        budget_part = f", budget {_mb(budget)}" if budget is not None else ""
        lines.append(
            f"[MiniMax H3] LoRA: {layers} layers, {_mb(lora_stats.get('weight_bytes'))} "
            f"({mode}{budget_part})"
        )

    trace = compact_traceback(exc)
    if trace:
        lines.append(f"[MiniMax H3] Trace: {' -> '.join(trace)}")

    lines.append("[MiniMax H3] ================================================================")
    return "\n".join(lines)


def report_if_oom(exc: BaseException, *, force: bool = False) -> bool:
    """Print diagnostics once per exception instance when running MiniMax H3; never raises."""
    try:
        exc_id = id(exc)
        if exc_id in _seen_ids:
            return False
        if not force and not current_phase():
            try:
                from modules import shared

                if not getattr(getattr(shared, "sd_model", None), "is_h3", False):
                    return False
            except Exception:
                return False
        _seen_ids.append(exc_id)
        print(collect_report(exc), flush=True)
        return True
    except Exception:
        return False


def install() -> None:
    """Wrap `backend.memory_management.is_oom` so OOM details print before Forge unloads models."""
    from backend import memory_management

    original = memory_management.is_oom
    if getattr(original, "_h3_oom_wrapped", False):
        return

    def is_oom(e: Exception) -> bool:
        hit = original(e)
        if hit:
            report_if_oom(e)
        return hit

    is_oom._h3_oom_wrapped = True
    memory_management.is_oom = is_oom
