"""Automatic multi-level OOM escalation and recovery for MiniMax H3.

Retries genuine out-of-memory errors at the narrowest safe boundary—sub-block DiT ops, single DiT steps,
VAE/upscaler stages, and single multi-window iterations—with progressively more conservative allocations so late OOMs
never replay already-completed windows, steps, or blocks.

Zero Forge imports at module import time; zero overhead on normal (non-OOM) execution.
"""

from __future__ import annotations

import contextlib
import gc
import traceback
from dataclasses import dataclass

DEFAULT_PROJ_CHUNK = 4096
DEFAULT_MLP_CHUNK = 4096
DEFAULT_VAE_MAX_TILE_BATCH = 4

DIT_STEP_BUMPS_BYTES = (1536 * 2**20, 3 * 2**30, 6 * 2**30)
VAE_BUMPS_BYTES = (2 * 2**30, 4 * 2**30, 8 * 2**30)

_GIB = float(2**30)


@dataclass
class RecoveryState:
    """Process-local ratcheted memory limits for the active H3 generation."""

    proj_chunk: int = DEFAULT_PROJ_CHUNK
    mlp_chunk: int = DEFAULT_MLP_CHUNK
    vae_max_tile_batch: int = DEFAULT_VAE_MAX_TILE_BATCH
    extra_video_reserve_bytes: int = 0
    extra_vae_reserve_bytes: int = 0
    disable_lora_cache: bool = False
    recoveries: int = 0


_state = RecoveryState()


def reset() -> None:
    """Reset all ratcheted recovery limits back to defaults."""
    _state.proj_chunk = DEFAULT_PROJ_CHUNK
    _state.mlp_chunk = DEFAULT_MLP_CHUNK
    _state.vae_max_tile_batch = DEFAULT_VAE_MAX_TILE_BATCH
    _state.extra_video_reserve_bytes = 0
    _state.extra_vae_reserve_bytes = 0
    _state.disable_lora_cache = False
    _state.recoveries = 0


def snapshot() -> dict[str, int | bool]:
    """Return a pure-numeric/bool snapshot of current recovery state."""
    return {
        "proj_chunk": _state.proj_chunk,
        "mlp_chunk": _state.mlp_chunk,
        "vae_max_tile_batch": _state.vae_max_tile_batch,
        "extra_video_reserve_bytes": _state.extra_video_reserve_bytes,
        "extra_vae_reserve_bytes": _state.extra_vae_reserve_bytes,
        "disable_lora_cache": _state.disable_lora_cache,
        "recoveries": _state.recoveries,
    }


def proj_chunk_size(default: int = DEFAULT_PROJ_CHUNK) -> int:
    return min(int(default), _state.proj_chunk)


def mlp_chunk_size(default: int = DEFAULT_MLP_CHUNK) -> int:
    return min(int(default), _state.mlp_chunk)


def vae_max_tile_batch(default: int = DEFAULT_VAE_MAX_TILE_BATCH) -> int:
    return min(int(default), _state.vae_max_tile_batch)


def extra_video_reserve_bytes() -> int:
    return int(_state.extra_video_reserve_bytes)


def extra_vae_reserve_bytes() -> int:
    return int(_state.extra_vae_reserve_bytes)


def lora_cache_disabled() -> bool:
    return bool(_state.disable_lora_cache)


def is_oom_error(exc: BaseException) -> bool:
    """Return True only for genuine out-of-memory errors without calling Forge's oom_diag hook."""
    try:
        import torch

        oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    except Exception:
        pass
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def clear_gpu_cache() -> None:
    """Run Python GC and release unused PyTorch CUDA caching allocator blocks."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _drop_exc_traceback(exc: BaseException | None) -> None:
    """Clear traceback frames on a caught OOM exception so dead GPU activations free before retry."""
    seen: set[int] = set()
    cur = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        tb = getattr(cur, "__traceback__", None)
        if tb is not None:
            try:
                traceback.clear_frames(tb)
            except Exception:
                pass
            cur.__traceback__ = None
        nxt = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
        cur = nxt if isinstance(nxt, BaseException) else None


def _total_vram_bytes(device=None) -> int:
    try:
        import torch

        if not torch.cuda.is_available():
            return 0
        if isinstance(device, torch.device) and device.type == "cuda":
            dev = device
        else:
            dev = torch.cuda.current_device()
        return int(torch.cuda.get_device_properties(dev).total_memory)
    except Exception:
        return 0


def evict_lora_caches(*, disable_future: bool = True) -> int:
    """Evict all cached GPU LoRA tensors and async prefetch buffers."""
    if disable_future:
        _state.disable_lora_cache = True
    try:
        from . import block_prefetch

        block_prefetch.clear_pinned_cache()
    except Exception:
        pass
    try:
        from . import lora

        return int(lora.evict_all_caches(clear_cuda=True) or 0)
    except Exception:
        return 0


def _matches_model(lm, keep_model) -> bool:
    if keep_model is None:
        return False
    patcher = getattr(lm, "model", None)
    if patcher is keep_model:
        return True
    inner = getattr(patcher, "model", None)
    if inner is keep_model:
        return True
    return getattr(inner, "diffusion_model", None) is keep_model


def unload_all_models(*, mm=None) -> None:
    """Evict LoRA caches, offload cached TAEH3 preview models, ask Forge to unload all models, and clear CUDA cache."""
    evict_lora_caches(disable_future=False)
    try:
        from . import block_prefetch

        block_prefetch.clear_pinned_cache()
    except Exception:
        pass
    try:
        from . import taeh3

        taeh3.offload_cached_to_cpu()
    except Exception:
        pass
    try:
        if mm is None:
            from backend import memory_management as mm

        fn = getattr(mm, "unload_all_models", None)
        if callable(fn):
            fn()
    except Exception:
        pass
    clear_gpu_cache()


def _find_loaded_patcher(dit_model):
    """Return `(patcher, loaded_bytes)` for `dit_model` from Forge's loaded model list, or `(None, 0)`."""
    if dit_model is None:
        return None, 0
    try:
        from backend import memory_management

        for lm in getattr(memory_management, "current_loaded_models", ()) or ():
            if callable(getattr(lm, "is_dead", None)) and lm.is_dead():
                continue
            if not _matches_model(lm, dit_model):
                continue
            patcher = getattr(lm, "model", None)
            loaded_bytes = 0
            try:
                loaded_bytes = int(lm.model_loaded_memory())
            except Exception:
                loaded_bytes = 0
            return patcher, loaded_bytes
    except Exception:
        pass
    return None, 0


def _estimate_forge_base_memory(dit_model, unet_patcher) -> int:
    """Estimate Forge Neo's baseline memory_required([1, 1, 1, packed]) for the active generation, or 0."""
    try:
        generation = getattr(dit_model, "generation", None)
        shapes = getattr(generation, "shapes", None)
        mem_fn = getattr(getattr(unet_patcher, "model", None), "memory_required", None)
        if shapes is None or not callable(mem_fn):
            return 0
        packed = int(shapes.video_size)
        audio = getattr(shapes, "audio", ())
        if len(audio) >= 4:
            packed += int(audio[1]) * int(audio[2]) * int(audio[3])
        return max(0, int(mem_fn([1, 1, 1, packed])))
    except Exception:
        return 0


def run_dit_step(dit_model, fn, *, device=None, max_retries: int = 4):
    """Layer 2 recovery: retry a single DiT denoising step while progressively shedding KModel VRAM."""
    try:
        return fn()
    except BaseException as exc:
        if not is_oom_error(exc):
            raise
        last_exc = exc

    start_extra = _state.extra_video_reserve_bytes
    prev_req = 0
    attempt = 0
    while attempt < max_retries:
        _drop_exc_traceback(last_exc)
        last_exc = None
        attempt += 1
        is_final = attempt >= max_retries
        unet_patcher, prev_loaded = _find_loaded_patcher(dit_model)
        _state.disable_lora_cache = True
        bump = DIT_STEP_BUMPS_BYTES[min(attempt - 1, len(DIT_STEP_BUMPS_BYTES) - 1)]
        ratchet_bump = DIT_STEP_BUMPS_BYTES[-1] if is_final else bump

        if unet_patcher is not None:
            # Capture extra reserve and FunControl/extra patchers BEFORE unloading models (C2 & C3).
            extra_preserved = int(getattr(unet_patcher, "extra_preserved_memory_during_sampling", 0) or 0)
            extras = list(getattr(unet_patcher, "extra_model_patchers_during_sampling", ()) or ())
            forge_base = _estimate_forge_base_memory(dit_model, unet_patcher)
            initial_req = forge_base + extra_preserved + start_extra
            if prev_req == 0:
                prev_req = initial_req
            unload_all_models()
            if is_final:
                total_vram = _total_vram_bytes(device)
                target_req = max(prev_req + bump, initial_req + DIT_STEP_BUMPS_BYTES[-1], total_vram)
            elif forge_base > 0:
                target_req = max(prev_req + bump, initial_req + bump)
            else:
                free_now = 0
                try:
                    from backend import memory_management

                    get_free = getattr(memory_management, "get_free_memory", None)
                    if callable(get_free):
                        free_now = int(get_free(device) or 0)
                except Exception:
                    free_now = 0
                if free_now > 0 and prev_loaded > 0:
                    target_req = max(
                        prev_req + bump,
                        bump,
                        free_now - max(0, prev_loaded - bump) - extra_preserved,
                    )
                else:
                    target_req = max(prev_req + bump, initial_req + bump)
            prev_req = target_req
            _state.extra_video_reserve_bytes = max(_state.extra_video_reserve_bytes, start_extra + ratchet_bump)
            try:
                from backend import memory_management

                memory_management.load_models_gpu([unet_patcher, *extras], memory_required=int(target_req))
            except BaseException as load_exc:
                if not is_oom_error(load_exc) or attempt >= max_retries:
                    raise
                last_exc = load_exc
                clear_gpu_cache()
                continue
            if is_final:
                print(
                    f"[MiniMax H3] OOM in DiT step: switching KModel to minimal VRAM offload; "
                    f"retrying this step only ({attempt}/{max_retries})",
                    flush=True,
                )
            else:
                print(
                    f"[MiniMax H3] OOM in DiT step: shedding ~{bump / _GIB:.1f} GiB from KModel "
                    f"(memory_required ~{target_req / _GIB:.1f} GiB); "
                    f"retrying this step only ({attempt}/{max_retries})",
                    flush=True,
                )
        else:
            _state.extra_video_reserve_bytes = max(_state.extra_video_reserve_bytes, start_extra + ratchet_bump)
            evict_lora_caches(disable_future=True)
            clear_gpu_cache()
            print(
                f"[MiniMax H3] OOM in DiT step: cleared caches; retrying this step only ({attempt}/{max_retries})",
                flush=True,
            )

        try:
            result = fn()
            _state.recoveries += 1
            return result
        except BaseException as retry_exc:
            if not is_oom_error(retry_exc) or attempt >= max_retries or (unet_patcher is None and attempt >= 1):
                raise
            last_exc = retry_exc

    if last_exc is not None:
        raise last_exc


def _unwrap_module(target):
    seen: set[int] = set()
    cur = target
    while cur is not None and id(cur) not in seen and not callable(getattr(cur, "parameters", None)):
        seen.add(id(cur))
        next_obj = None
        for attr in ("first_stage_model", "cond_stage_model", "model", "patcher"):
            cand = getattr(cur, attr, None)
            if cand is not None:
                next_obj = cand
                break
        cur = next_obj
    return cur if (cur is not None and callable(getattr(cur, "parameters", None))) else None


@contextlib.contextmanager
def match_inference_mode(target):
    """Run model load/decode/unload in `torch.inference_mode` matching `target`'s parameter mode (H1)."""
    import torch

    mod = _unwrap_module(target)
    has_inf = False
    has_ord = False
    if mod is not None:
        for param in mod.parameters():
            if param.is_inference():
                has_inf = True
            else:
                has_ord = True
            if has_inf and has_ord:
                break

    # Mixed modules must exit inference_mode so mutations to ordinary parameters never crash.
    if has_ord:
        if torch.is_inference_mode_enabled():
            with torch.inference_mode(False), torch.no_grad():
                yield
        else:
            with torch.no_grad():
                yield
    elif has_inf:
        if torch.is_inference_mode_enabled():
            yield
        else:
            with torch.inference_mode(True):
                yield
    else:
        if torch.is_inference_mode_enabled():
            yield
        else:
            with torch.no_grad():
                yield


def move_for_current_mode(tensor, device, dtype):
    """Move `tensor` to `(device, dtype)`, cloning only if outside inference_mode with an inference tensor."""
    import torch

    out = tensor.to(device, dtype)
    if not torch.is_inference_mode_enabled() and getattr(out, "is_inference", None) is not None and out.is_inference():
        return out.clone()
    return out


def _load_patcher_for_stage(
    patcher,
    mem_required: int,
    *,
    prefer_single: bool,
    mm=None,
) -> None:
    if mm is None:
        from backend import memory_management as mm

    if prefer_single and mem_required <= 0 and hasattr(mm, "load_model_gpu"):
        mm.load_model_gpu(patcher)
    else:
        mm.load_models_gpu([patcher], memory_required=int(mem_required))


def run_vae_decode(
    stage_name: str,
    patcher,
    base_memory_required: int,
    decode_fn,
    *,
    allow_tile_cap: bool = True,
    max_retries: int = 3,
    mm=None,
):
    """Layer 3 recovery: retry VAE decode / LatentUpscaler3D stage by unloading competing models & capping tiles."""
    initial_mem = int(base_memory_required) + (_state.extra_vae_reserve_bytes if allow_tile_cap else 0)
    prev_mem = initial_mem
    try:
        with match_inference_mode(patcher):
            _load_patcher_for_stage(patcher, initial_mem, prefer_single=(initial_mem <= 0), mm=mm)
            return decode_fn()
    except BaseException as exc:
        if not is_oom_error(exc):
            raise
        last_exc = exc

    for attempt in range(1, max_retries + 1):
        _drop_exc_traceback(last_exc)
        last_exc = None
        unload_all_models(mm=mm)
        if allow_tile_cap:
            _state.vae_max_tile_batch = 1
        bump = VAE_BUMPS_BYTES[min(attempt - 1, len(VAE_BUMPS_BYTES) - 1)]
        target_mem = max(prev_mem + bump, int(base_memory_required) + bump)
        if attempt >= max_retries:
            target_mem = max(target_mem, _total_vram_bytes())
        prev_mem = target_mem
        if allow_tile_cap:
            _state.extra_vae_reserve_bytes = max(_state.extra_vae_reserve_bytes, target_mem - int(base_memory_required))
        print(
            f"[MiniMax H3] OOM in {stage_name}: unloaded competing models, "
            f"retrying stage ({attempt}/{max_retries})",
            flush=True,
        )
        try:
            with match_inference_mode(patcher):
                _load_patcher_for_stage(patcher, target_mem, prefer_single=False, mm=mm)
                result = decode_fn()
            _state.recoveries += 1
            return result
        except BaseException as retry_exc:
            if not is_oom_error(retry_exc) or attempt >= max_retries:
                raise
            last_exc = retry_exc

    if last_exc is not None:
        raise last_exc


def run_window_stage(stage_name: str, fn, *, on_retry=None, max_retries: int = 2):
    """Layer 4 recovery: retry only the current window stage with escalated reserve."""
    try:
        return fn()
    except BaseException as exc:
        if not is_oom_error(exc):
            raise
        last_exc = exc

    for attempt in range(1, max_retries + 1):
        _drop_exc_traceback(last_exc)
        last_exc = None
        unload_all_models()
        _state.disable_lora_cache = True
        bump = DIT_STEP_BUMPS_BYTES[min(attempt - 1, len(DIT_STEP_BUMPS_BYTES) - 1)]
        _state.extra_video_reserve_bytes = max(_state.extra_video_reserve_bytes, bump)
        if on_retry is not None:
            on_retry(attempt)
        print(
            f"[MiniMax H3] OOM in {stage_name}: escalated reserve (+{bump / _GIB:.1f} GiB) "
            f"and retrying current window only ({attempt}/{max_retries})",
            flush=True,
        )
        try:
            result = fn()
            _state.recoveries += 1
            return result
        except BaseException as retry_exc:
            if not is_oom_error(retry_exc) or attempt >= max_retries:
                raise
            last_exc = retry_exc

    if last_exc is not None:
        raise last_exc
