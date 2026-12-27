"""On-the-fly LoRAs on H3's quantized layers (INT8, W4A8...) as a separate low-rank term.

Forge Neo leaves a LoRA unmerged in two cases, both as an entry in the layer's weight_function:
- Diffusion in Low Bits on "Automatic (fp16 LoRA)": an OnlineLoRAPatch on every patched layer;
- a layer that stays offloaded in system RAM (Never OOM's "always offload", or a partial load): a LowVramPatch, which
  merges that layer's patches from the model's patch table.
A quantized Linear with any weight_function dequantizes its weight and merges the LoRA at every call: the quantized
kernel is skipped and the step runs in full precision. For the H3 DiT the extension takes plain LoRA patches out of
weight_function, so the layer keeps its quantized matmul, and adds strength * alpha * up(down(x)) to its output
instead. A patch on a row range of the weight (Forge's offset, as the fused q/k/v projection takes a diffusers LoRA's
to_q / to_k / to_v, lora_keys.py) adds to those output rows only, and a SwapHalves transform (a diffusers SwiGLU
projection on mlp.fc1) becomes two such row ranges. Anything else (DoRA, LoCon mid weights, reshapes such as the PDD
head banks, other offsets or transforms, model strength, a weight backup) stays on Forge's own path.

An offloaded layer's LoRA is moved to the GPU at each call, as Forge's own LowVramPatch does, rather than kept there.

The swap lasts one DiT forward and weight_function is put back afterwards, so Forge's own state is never changed and
a new LoRA set (or none) is simply what the next forward finds.
"""

import contextlib
import weakref

import torch
import torch.nn.functional as F

_applied_log = set()
# Token rows per piece of a low-rank update fallback path (aligned with PROJ_CHUNK / MLP_CHUNK).
ROWS = 4096
# Fused addmm_ writes directly into the layer output without materializing a full-width (ROWS, out_features) buffer,
# so workspace reservation only needs room for the low-rank intermediate (ROWS x rank) rather than ~940 MiB.
_MAX_PIECE_BYTES = 16 * 1024 * 1024
_PINNED_ALIGN = 64
# 24 GiB baseline unique LoRA weight budget (at compute precision) allowed to stay cached in GPU VRAM.
# Scales dynamically with GPU VRAM via `cache_budget_bytes()` (e.g. 5 GiB @ 32 GiB, 13 GiB @ 48 GiB).
CACHE_BUDGET_BYTES = 1024 * 1024 * 1024
_DEFAULT_CACHE_BUDGET_BYTES = CACHE_BUDGET_BYTES
_MIN_CACHE_BUDGET_BYTES = 256 * 1024 * 1024
_MAX_CACHE_BUDGET_BYTES = 16 * 1024 * 1024 * 1024
# Keep at least 1.0 GiB of live free CUDA VRAM when greedily caching LoRA layers during sampling.
FREE_VRAM_FLOOR_BYTES = 1024 * 1024 * 1024
ACTIVATION_SAFETY_PAD_BYTES = 512 * 1024 * 1024
PREFETCH_MIN_FREE_BYTES = 256 * 1024 * 1024
_VRAM_REQUERY_MARGIN_BYTES = 256 * 1024 * 1024

_ACTIVE_HOOKS: weakref.WeakSet = weakref.WeakSet()
_ACTIVE_PREFETCHERS: weakref.WeakSet = weakref.WeakSet()
_STREAM_RESOURCES: dict = {}
_EVICTION_COUNT = 0
_LAST_STATS: dict[str, int | bool] = {}


def _forge_extra_reserved_bytes() -> int:
    """Forge Neo's `extra_reserved_memory()` (e.g. 700 MiB on Windows >15 GiB) so persistent LoRA caches never undercut `load_models_gpu`."""
    try:
        from backend import memory_management as mm
        fn = getattr(mm, "extra_reserved_memory", None)
        if callable(fn):
            return max(0, int(fn()))
    except Exception:
        pass
    return 0


def _sampling_activation_reserve(diffusion_model) -> int:
    """Estimated DiT activation workspace (bytes) for the active generation so LoRA caching never steals it."""
    generation = getattr(diffusion_model, "generation", None)
    shapes = getattr(generation, "shapes", None)
    if generation is None or shapes is None or not hasattr(shapes, "video"):
        return 0
    try:
        from .engine import still_sampling_memory, video_sampling_memory

        if shapes.video[2] == 1:
            return int(still_sampling_memory(generation))
        if getattr(generation, "veda", None) is not None:
            attn_mode = "veda"
        elif getattr(generation, "sparse", None) is not None:
            attn_mode = "sparse"
        else:
            attn_mode = "dense"
        base = int(video_sampling_memory(generation, attention_mode=attn_mode))
        try:
            from . import oom_recovery

            extra = max(0, int(oom_recovery.extra_video_reserve_bytes()))
        except Exception:
            extra = 0
        return base + extra
    except Exception:
        return 0


def _detect_total_vram_bytes(device=None) -> int | None:
    """Return total CUDA VRAM in bytes for `device` (or current device), or None off CUDA."""
    try:
        if not torch.cuda.is_available():
            return None
        dev = device if (isinstance(device, torch.device) and device.type == "cuda") else torch.cuda.current_device()
        return int(torch.cuda.get_device_properties(dev).total_memory)
    except Exception:
        return None


def _free_vram_bytes(device) -> int | None:
    """Return usable free CUDA VRAM (driver free + cached allocator slack) on `device`, or None off CUDA."""
    if not (isinstance(device, torch.device) and device.type == "cuda"):
        return None
    try:
        if not torch.cuda.is_available():
            return None
        free_mem, _total_mem = torch.cuda.mem_get_info(device)
        slack = max(0, int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)))
        return int(free_mem) + slack
    except Exception:
        return None


class _VramEstimate:
    """Per-step free-VRAM estimator anchored to one driver query and adjusted by `memory_allocated()` deltas.

    Avoids per-layer `torch.cuda.mem_get_info` driver ioctls while still re-querying the driver whenever the
    estimated headroom approaches the requested floor.
    """

    def __init__(self, device: torch.device, initial_free: int):
        self.device = device
        self.base_free = int(initial_free)
        self.base_alloc = self._allocated(device)

    @staticmethod
    def _allocated(device: torch.device) -> int:
        try:
            return int(torch.cuda.memory_allocated(device))
        except Exception:
            return 0

    def free_bytes(self, floor_bytes: int) -> int | None:
        cur_alloc = self._allocated(self.device)
        est = self.base_free - (cur_alloc - self.base_alloc)
        if est >= floor_bytes + _VRAM_REQUERY_MARGIN_BYTES:
            return est
        fresh = _free_vram_bytes(self.device)
        if fresh is None:
            return est
        self.base_free = fresh
        self.base_alloc = self._allocated(self.device)
        return fresh


def _is_oom_error(exc: BaseException) -> bool:
    oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _dtype_itemsize(dtype) -> int:
    try:
        return max(1, int(dtype.itemsize))
    except Exception:
        return 2


def cache_budget_bytes(vram_bytes: int | None = None, *, device=None) -> int:
    """Dynamic GPU LoRA weight cache budget: 256 MiB (<=12 GiB), 512 MiB (16), 1 GiB (24), 5 GiB (32), 13 GiB (48)."""
    if vram_bytes is None and CACHE_BUDGET_BYTES != _DEFAULT_CACHE_BUDGET_BYTES:
        return int(CACHE_BUDGET_BYTES)
    if vram_bytes is None:
        vram_bytes = _detect_total_vram_bytes(device)
    if vram_bytes is None or vram_bytes <= 0:
        return int(CACHE_BUDGET_BYTES)
    vram_gib = float(vram_bytes) / float(1024 ** 3)
    if vram_gib <= 24.0:
        gib = max(0.25, (vram_gib - 8.0) / 16.0)
    else:
        gib = 1.0 + 0.5 * (vram_gib - 24.0)
    scaled = int(round(gib * 1024 * 1024 * 1024))
    return max(_MIN_CACHE_BUDGET_BYTES, min(_MAX_CACHE_BUDGET_BYTES, scaled))


def _release_stream_resources() -> None:
    """Synchronize and free persistent CUDA prefetch streams/events and pinned staging buffers."""
    for _stream, slot_events, event_recorded in list(_STREAM_RESOURCES.values()):
        for idx, event in enumerate(slot_events):
            if event_recorded[idx]:
                try:
                    event.synchronize()
                except Exception:
                    pass
                event_recorded[idx] = False
    _STREAM_RESOURCES.clear()
    _PINNED_POOL.clear()


def evict_all_caches(*, clear_cuda: bool = False) -> int:
    """Evict all cached GPU LoRA weights, persistent prefetch streams/events, and pinned staging buffers."""
    evicted = 0
    for prefetcher in list(_ACTIVE_PREFETCHERS):
        try:
            prefetcher.clear()
        except Exception:
            pass
    _release_stream_resources()
    for hook in list(_ACTIVE_HOOKS):
        evicted += hook.evict()
        if hook.active:
            hook.cache_on_device = False
    if clear_cuda and evicted > 0:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    return evicted


def piece_bytes(out_features: int, element_size: int = 2) -> int:
    """Working memory of one piece of a low-rank update, capped because fused `addmm_` needs no full-width buffer."""
    return min(ROWS * int(out_features) * int(element_size), _MAX_PIECE_BYTES)


def _add_update(out, low, up, scale, row):
    """out (the layer's output, a fresh tensor) += scale * up(low), on rows row..row + len(up) of its last axis or all of
    them, using zero-allocation fused `addmm_` when compatible and falling back to row pieces otherwise."""
    target = out if row is None else out[..., row:row + up.shape[0]]
    if target.numel() == 0:
        return out
    if (
        low.dtype == out.dtype
        and up.dtype == out.dtype
        and target.dim() == 2
        and low.dim() == 2
        and target.stride(-1) == 1
        and target.stride(0) >= target.shape[1]
    ):
        target.addmm_(low, up.t(), beta=1.0, alpha=float(scale))
        return out
    if target.dim() != 2 or target.shape[0] <= ROWS:
        target += F.linear(low, up).mul_(scale).to(out.dtype)
        return out
    for start in range(0, target.shape[0], ROWS):
        target[start:start + ROWS] += F.linear(low[start:start + ROWS], up).mul_(scale).to(out.dtype)
    return out


def _move_terms(raw_terms, device, dtype):
    """Move `(down, up, scale, row)` terms to `(device, dtype)`, sharing moved `down` tensors by source identity."""
    moved_downs = {}
    moved = []
    for down, up, scale, row in raw_terms:
        down_id = id(down)
        moved_down = moved_downs.get(down_id)
        if moved_down is None:
            moved_down = moved_downs[down_id] = down.to(device, dtype)
        moved.append((moved_down, up.to(device, dtype), scale, row))
    return moved


def _terms_weight_bytes(terms, seen: set[int] | None = None, element_size: int = 2) -> int:
    """Unique tensor bytes required by `(down, up, scale, row)` terms at `element_size` bytes per element."""
    if seen is None:
        seen = set()
    total = 0
    for term in terms:
        down, up = term[0], term[1]
        for tensor in (down, up):
            tid = id(tensor)
            if tid in seen:
                continue
            seen.add(tid)
            total += int(tensor.numel()) * int(element_size)
    return total


def _patch_weight_bytes(entries, seen: set[int], element_size: int = 2) -> int:
    """Unique LoRA tensor bytes inside a Forge patch list (handles `OnlineLoRAPatch` wrappers and raw patch tuples)."""
    if not isinstance(entries, (list, tuple)):
        return 0
    total = 0
    for item in entries:
        sub_entries = _patch_entries(item)
        if sub_entries is not None:
            total += _patch_weight_bytes(sub_entries, seen, element_size)
            continue
        plain = _plain_lora(item) if isinstance(item, (list, tuple)) else None
        if plain is not None:
            total += _terms_weight_bytes(plain, seen, element_size)
    return total


class SwapHalves:
    """A patch transform that swaps the two row halves of a LoRA's update. A diffusers SwiGLU projection (ff.net.0.proj)
    keeps its rows as (up, gate), H3's mlp.fc1 as (gate, up); Forge applies the transform to the update it merges
    (weight += transform(update)), the low-rank path below to the rows the two halves of up add to."""

    def __call__(self, update):
        return torch.cat(update.chunk(2, dim=0)[::-1], dim=0)


SWAP_HALVES = SwapHalves()


def _patch_entries(function):
    """The (strength, adapter, strength_model, offset, transform) entries a weight_function item merges, or None."""
    kind = type(function).__name__
    if kind == "OnlineLoRAPatch":
        return list(getattr(function, "patch", ()))
    if kind == "LowVramPatch":
        return list(getattr(function, "patches", {}).get(getattr(function, "key", None), ()))
    return None


def _plain_lora(entry):
    """[(down, up, scale, row)] of a plain LoRA patch entry, or None for anything else. row is the first output row the
    term adds to, None for all of them: Forge's offset (0, start, size) narrows the patched weight to rows
    start..start + size, and a SwapHalves transform sends each half of up to the other half of the rows."""
    if len(entry) != 5:
        return None
    strength, adapter, strength_model, offset, transform = entry
    if strength_model != 1.0 or (transform is not None and not isinstance(transform, SwapHalves)):
        return None
    if getattr(adapter, "name", None) != "lora":
        return None
    up, down, alpha, mid, dora_scale, reshape = (list(adapter.weights) + [None] * 6)[:6]
    if mid is not None or dora_scale is not None or reshape is not None or up.ndim != 2 or down.ndim != 2:
        return None
    row = None
    if offset is not None:
        if len(offset) != 3 or int(offset[0]) != 0 or int(offset[2]) != up.shape[0]:
            return None
        row = int(offset[1])
    scale = float(strength) * (float(alpha) / down.shape[0] if alpha is not None else 1.0)
    if transform is None:
        return [(down, up, scale, row)]
    if up.shape[0] % 2:
        return None
    half, first = up.shape[0] // 2, row or 0
    return [(down, up[half:], scale, first), (down, up[:half], scale, first + half)]


def _fits(term, module):
    """Whether a LoRA term fits the layer: one made for another shape (an adaLN LoRA of the other H3 build) stays on
    Forge's path, which reports it, instead of failing in the matmul. A term with a first row (a fused q/k/v part, a
    swapped half) has to fit inside the layer's rows."""
    down, up, _, row = term
    n_in, n_out = getattr(module, "in_features", None), getattr(module, "out_features", None)
    fits_in = n_in is None or down.shape[1] == n_in
    if n_out is None:
        fits_out = True
    elif row is None:
        fits_out = up.shape[0] == n_out
    else:
        fits_out = row + up.shape[0] <= n_out
    return fits_in and fits_out and up.shape[1] == down.shape[0]


def _plain_loras(functions, module=None):
    """(key, terms) for a weight_function made only of plain LoRAs, or None. Keyed on underlying tensor identities."""
    key, terms = [], []
    for function in functions:
        entries = _patch_entries(function)
        if not entries:
            return None
        for entry in entries:
            term = _plain_lora(entry)
            if term is None or not all(_fits(t, module) for t in term):
                return None
            orig_up, orig_down = entry[1].weights[0], entry[1].weights[1]
            is_swap = isinstance(entry[4], SwapHalves)
            for down, up, scale, row in term:
                key.append(
                    (id(orig_up), id(orig_down), scale, row, "swap")
                    if is_swap
                    else (id(up), id(down), scale, row)
                )
            terms += term
    return tuple(key), terms


def _align_up(nbytes: int, align: int = _PINNED_ALIGN) -> int:
    return (nbytes + align - 1) & ~(align - 1)


class _PinnedStagingPool:
    """Two-slot flat pinned byte-buffer pool (strictly bounded to 2x max single-layer LoRA bytes)."""

    def __init__(self):
        self._buffers: list[torch.Tensor | None] = [None, None]
        self._offsets: list[int] = [0, 0]

    def _ensure_capacity(self, slot_idx: int, min_bytes: int) -> torch.Tensor:
        need = max(_PINNED_ALIGN, int(min_bytes))
        buf = self._buffers[slot_idx]
        if buf is None or buf.numel() < need:
            buf = torch.empty(need, dtype=torch.uint8, device="cpu", pin_memory=True)
            self._buffers[slot_idx] = buf
        return buf

    def begin_slot(self, slot_idx: int, total_bytes: int) -> None:
        self._offsets[slot_idx] = 0
        if total_bytes > 0:
            self._ensure_capacity(slot_idx, total_bytes)

    def stage(self, slot_idx: int, tensor: torch.Tensor, dtype) -> torch.Tensor:
        elem_size = _dtype_itemsize(dtype)
        nbytes = int(tensor.numel()) * elem_size
        offset = self._offsets[slot_idx]
        end = offset + nbytes
        buf = self._buffers[slot_idx]
        if buf is None or buf.numel() < end:
            # Standalone callers (without begin_slot) or unexpected growth: allocate a fresh larger buffer
            # so any already-sliced views from an earlier buffer keep their own storage alive.
            new_buf = torch.empty(max(_PINNED_ALIGN, end), dtype=torch.uint8, device="cpu", pin_memory=True)
            self._buffers[slot_idx] = new_buf
            offset = 0
            end = nbytes
            buf = new_buf
        view = buf[offset:end].view(dtype).view(tensor.shape)
        view.copy_(tensor, non_blocking=False)
        self._offsets[slot_idx] = _align_up(end)
        return view

    def total_pinned_bytes(self) -> int:
        return sum(int(buf.numel()) for buf in self._buffers if buf is not None)

    def clear(self) -> None:
        self._buffers = [None, None]
        self._offsets = [0, 0]


_PINNED_POOL = _PinnedStagingPool()


def _get_stream_resources(device: torch.device):
    """Return persistent `(stream, slot_events, event_recorded)` for `device` (reused across steps)."""
    res_key = (device, id(torch.cuda.Stream), id(torch.cuda.Event))
    entry = _STREAM_RESOURCES.get(res_key)
    if entry is None:
        stream = torch.cuda.Stream(device=device)
        slot_events = [torch.cuda.Event(), torch.cuda.Event()]
        event_recorded = [False, False]
        entry = (stream, slot_events, event_recorded)
        _STREAM_RESOURCES[res_key] = entry
    return entry


class _StreamPrefetcher:
    """Double-buffered async H2D prefetcher for streamed LoRA layers on a persistent CUDA stream."""

    def __init__(self, hooks: list, device: torch.device, vram_est: _VramEstimate | None = None):
        self._hooks = list(hooks)
        self._index_by_hook = {hook: idx for idx, hook in enumerate(self._hooks)}
        self._device = device
        self._vram_est = vram_est
        self._stream, self._slot_events, self._event_recorded = _get_stream_resources(device)
        self._pool = _PINNED_POOL
        self._slot_cursor = 0
        self._pending: dict = {}
        _ACTIVE_PREFETCHERS.add(self)

    def _free_vram(self, device: torch.device, floor_bytes: int) -> int | None:
        if self._vram_est is not None and self._vram_est.device == device:
            return self._vram_est.free_bytes(floor_bytes)
        return _free_vram_bytes(device)

    @staticmethod
    def _staged_bytes_for_terms(terms, dtype) -> int:
        elem_size = _dtype_itemsize(dtype)
        seen_downs: set[int] = set()
        total = 0
        for down, up, _scale, _row in terms:
            down_id = id(down)
            if down_id not in seen_downs:
                seen_downs.add(down_id)
                if down.device.type == "cpu":
                    total += _align_up(int(down.numel()) * elem_size)
            if up.device.type == "cpu":
                total += _align_up(int(up.numel()) * elem_size)
        return total

    def prefetch_hook(self, target_hook, device: torch.device, dtype) -> None:
        if target_hook in self._pending or target_hook.cache_on_device or not target_hook.terms:
            return
        if device != self._device:
            return
        next_bytes = _terms_weight_bytes(target_hook.terms, element_size=_dtype_itemsize(dtype))
        min_free = max(PREFETCH_MIN_FREE_BYTES, next_bytes * 2)
        avail = self._free_vram(device, min_free)
        if avail is not None and avail < min_free:
            return
        slot_idx = self._slot_cursor % 2
        self._slot_cursor += 1
        event = self._slot_events[slot_idx]
        try:
            if self._event_recorded[slot_idx]:
                event.synchronize()
                self._event_recorded[slot_idx] = False
            staged_bytes = self._staged_bytes_for_terms(target_hook.terms, dtype)
            self._pool.begin_slot(slot_idx, staged_bytes)
            moved_downs: dict[int, torch.Tensor] = {}
            moved_terms = []
            unique_gpu: list[torch.Tensor] = []
            seen_gpu: set[int] = set()
            with torch.cuda.stream(self._stream):
                for down, up, scale, row in target_hook.terms:
                    down_id = id(down)
                    g_down = moved_downs.get(down_id)
                    if g_down is None:
                        d_buf = self._pool.stage(slot_idx, down, dtype) if down.device.type == "cpu" else down
                        g_down = d_buf.to(device, dtype=dtype, non_blocking=True)
                        moved_downs[down_id] = g_down
                        if id(g_down) not in seen_gpu:
                            seen_gpu.add(id(g_down))
                            unique_gpu.append(g_down)
                    u_buf = self._pool.stage(slot_idx, up, dtype) if up.device.type == "cpu" else up
                    g_up = u_buf.to(device, dtype=dtype, non_blocking=True)
                    if id(g_up) not in seen_gpu:
                        seen_gpu.add(id(g_up))
                        unique_gpu.append(g_up)
                    moved_terms.append((g_down, g_up, scale, row))
                event.record(self._stream)
                self._event_recorded[slot_idx] = True
            self._pending[target_hook] = (device, dtype, moved_terms, event, unique_gpu)
        except RuntimeError:
            self._pending.pop(target_hook, None)

    def prefetch_next(self, current_hook, device: torch.device, dtype) -> None:
        idx = self._index_by_hook.get(current_hook)
        if idx is None or idx + 1 >= len(self._hooks):
            return
        self.prefetch_hook(self._hooks[idx + 1], device, dtype)

    def take(self, hook, device: torch.device, dtype):
        entry = self._pending.pop(hook, None)
        if entry is None:
            return _move_terms(hook.terms, device, dtype)
        entry_dev, entry_dtype, moved_terms, event, unique_gpu = entry
        if entry_dev != device or entry_dtype != dtype:
            return _move_terms(hook.terms, device, dtype)
        cur_stream = torch.cuda.current_stream(device)
        cur_stream.wait_event(event)
        for tensor in unique_gpu:
            if tensor.device.type == "cuda" and hasattr(tensor, "record_stream"):
                tensor.record_stream(cur_stream)
        return moved_terms

    def clear(self) -> None:
        for idx, event in enumerate(self._slot_events):
            if self._event_recorded[idx]:
                try:
                    event.synchronize()
                except Exception:
                    pass
                self._event_recorded[idx] = False
        self._pending.clear()
        self._hooks.clear()
        self._index_by_hook.clear()


class LowRankForward:
    """The layer's own forward (quantized while its weight_function is set aside) plus its LoRAs as low-rank terms."""

    def __init__(self, module):
        self.original = module.forward
        self.module = module
        self.key = None     # identities of the underlying LoRA tensors the terms come from
        self.terms = []     # (down, up, scale, row) as Forge stores them; row None for every output row
        self.active = False
        self.cache_on_device = True
        self.cached_bytes = 0
        self.min_free_bytes = FREE_VRAM_FLOOR_BYTES
        self.prefetcher = None
        self._vram_est = None
        self._cache = {}    # (device, dtype) -> [(down, up, scale, row)] ready for the input
        self._staged_key = None
        self._staged_terms = None
        _ACTIVE_HOOKS.add(self)

    def set_terms(self, key, terms):
        # (down, up, scale) covers the whole output
        self.evict()
        self.key, self.terms = key, [tuple(term) + (None,) * (4 - len(term)) for term in terms]

    def evict(self) -> int:
        freed = self.cached_bytes if self._cache else 0
        self._cache = {}
        self.cached_bytes = 0
        self._staged_key = None
        self._staged_terms = None
        return freed

    def _free_vram(self, device: torch.device, floor_bytes: int) -> int | None:
        if self._vram_est is not None and self._vram_est.device == device:
            return self._vram_est.free_bytes(floor_bytes)
        return _free_vram_bytes(device)

    def _apply_terms(self, out, x, terms):
        projected = {}  # the fused q/k/v terms and the two halves of a SwapHalves share their down projection
        for down, up, scale, row in terms:
            low = projected.get(id(down))
            if low is None:
                low = projected[id(down)] = F.linear(x, down)
            # the layer's output is a fresh tensor: it takes the update in place
            out = _add_update(out, low, up, scale, row)
        return out

    def __call__(self, x, *args, **kwargs):
        out = self.original(x, *args, **kwargs)
        if not self.active:
            return out
        key = (x.device, x.dtype)
        try:
            if self._staged_terms is not None and self._staged_key == key:
                return self._apply_terms(out, x, self._staged_terms)
            terms = self._cache.get(key)
            if terms is None:
                if not self.cache_on_device and self.prefetcher is not None:
                    terms = self.prefetcher.take(self, x.device, x.dtype)
                else:
                    terms = _move_terms(self.terms, x.device, x.dtype)
                # Offloaded layers and oversized LoRAs stream weights per call instead of pinning them in VRAM.
                weight = getattr(self.module, "weight", None)
                if self.cache_on_device and (weight is None or weight.device == x.device):
                    avail = self._free_vram(x.device, self.min_free_bytes)
                    if avail is None or avail >= self.min_free_bytes:
                        self._cache = {key: terms}
                        self.cached_bytes = _terms_weight_bytes(self.terms, element_size=_dtype_itemsize(x.dtype))
                    else:
                        self.cache_on_device = False
            if not self.cache_on_device and self.prefetcher is not None:
                self.prefetcher.prefetch_next(self, x.device, x.dtype)
            return self._apply_terms(out, x, terms)
        except RuntimeError as exc:
            if not _is_oom_error(exc):
                raise
            global _EVICTION_COUNT
            _EVICTION_COUNT += 1
            evict_all_caches(clear_cuda=True)
            self.cache_on_device = False
            terms = _move_terms(self.terms, x.device, x.dtype)
            return self._apply_terms(out, x, terms)


@contextlib.contextmanager
def stage_chunked(modules, device, dtype):
    """Stage streamed `LowRankForward` weights onto `(device, dtype)` once across a chunked linear loop.

    On entry, calls `take()` / `_move_terms()` once per uncached active hook so chunk loops don't
    re-transfer LoRA weights `ceil(S / chunk)` times; on exit, releases the staged tensors and kicks
    off `prefetch_next()` for the next layer.
    """
    if isinstance(modules, torch.nn.Module):
        modules = (modules,)
    key = (device, dtype)
    staged: list[LowRankForward] = []
    ok = False
    try:
        for mod in modules:
            if mod is None:
                continue
            hook = mod.__dict__.get("forward")
            if not isinstance(hook, LowRankForward) or not hook.active or not hook.terms:
                continue
            if hook._staged_terms is not None or key in hook._cache:
                continue
            weight = getattr(mod, "weight", None)
            if hook.cache_on_device and (weight is None or weight.device == device):
                # Resident cached hook will populate hook._cache on the first chunk and reuse it.
                continue
            try:
                if not hook.cache_on_device and hook.prefetcher is not None:
                    terms = hook.prefetcher.take(hook, device, dtype)
                else:
                    terms = _move_terms(hook.terms, device, dtype)
            except RuntimeError as exc:
                if not _is_oom_error(exc):
                    raise
                for prev in staged:
                    prev._staged_terms = None
                    prev._staged_key = None
                staged.clear()
                global _EVICTION_COUNT
                _EVICTION_COUNT += 1
                evict_all_caches(clear_cuda=True)
                break
            hook._staged_key = key
            hook._staged_terms = terms
            staged.append(hook)
        yield
        ok = True
    finally:
        last_prefetch_hook = None
        for hook in staged:
            hook._staged_terms = None
            hook._staged_key = None
            if ok and hook.active and not hook.cache_on_device and hook.prefetcher is not None:
                last_prefetch_hook = hook
        if last_prefetch_hook is not None:
            last_prefetch_hook.prefetcher.prefetch_next(last_prefetch_hook, device, dtype)


def _quantized_layers(diffusion_model):
    return [m for m in diffusion_model.modules() if hasattr(m, "weight_function") and getattr(m, "layout_type", None) is not None]


def reserve_bytes(unet) -> int:
    """Working memory to reserve for on-the-fly low-rank LoRA updates on quantized layers: two capped low-rank
    working pieces, plus either the full unique LoRA weights (when within `CACHE_BUDGET_BYTES`) or the single
    largest layer's weights (when streaming)."""
    diffusion_model = getattr(getattr(unet, "model", None), "diffusion_model", None)
    wrapper_patches = getattr(unet, "weight_wrapper_patches", None) or {}
    model_patches = getattr(unet, "patches", None) or {}
    keys = set(wrapper_patches) | set(model_patches)
    widest = 0
    seen: set[int] = set()
    total_lora_bytes = 0
    max_layer_bytes = 0
    for key in keys:
        if not (isinstance(key, str) and key.startswith("diffusion_model.") and key.endswith(".weight")):
            continue
        module = diffusion_model
        for part in key[len("diffusion_model."):-len(".weight")].split("."):
            module = getattr(module, part, None)
            if module is None:
                break
        if module is not None and getattr(module, "layout_type", None) is not None:
            widest = max(widest, int(getattr(module, "out_features", 0) or 0))
            layer_seen: set[int] = set()
            layer_bytes = (
                _patch_weight_bytes(wrapper_patches.get(key), layer_seen)
                + _patch_weight_bytes(model_patches.get(key), layer_seen)
            )
            max_layer_bytes = max(max_layer_bytes, layer_bytes)
            total_lora_bytes += (
                _patch_weight_bytes(wrapper_patches.get(key), seen)
                + _patch_weight_bytes(model_patches.get(key), seen)
            )
    if not widest:
        return 0
    budget = cache_budget_bytes(device=getattr(unet, "load_device", None))
    weight_reserve = total_lora_bytes if total_lora_bytes <= budget else max_layer_bytes
    return 2 * piece_bytes(widest) + weight_reserve


def _infer_prime_dtype(diffusion_model, swapped):
    for attr in ("computation_dtype", "dtype"):
        dt = getattr(diffusion_model, attr, None)
        if isinstance(dt, torch.dtype) and dt in (torch.bfloat16, torch.float16, torch.float32):
            return dt
    for mod, _, _ in swapped:
        w = getattr(mod, "weight", None)
        if isinstance(w, torch.Tensor) and w.dtype in (torch.bfloat16, torch.float16, torch.float32):
            return w.dtype
    return torch.bfloat16


@contextlib.contextmanager
def low_rank(diffusion_model):
    """For one DiT forward: quantized layers with plain LoRAs keep their quantized matmul plus low-rank terms.

    Greedily caches as many resident layers as fit above `FREE_VRAM_FLOOR_BYTES`, streams remaining layers with
    two-slot pinned-memory async prefetching on CUDA, and restores Forge's `weight_function` afterwards.
    """
    swapped = []
    for module in _quantized_layers(diffusion_model):
        functions = module.weight_function
        hook = module.__dict__.get("forward")
        if not functions or getattr(module, "bias_function", None):
            if isinstance(hook, LowRankForward):
                hook.evict()
            continue
        plain = _plain_loras(functions, module)
        if plain is None:
            continue
        key, terms = plain
        if not isinstance(hook, LowRankForward) or hook.key != key:
            if not isinstance(hook, LowRankForward):
                hook = LowRankForward(module)
                module.forward = hook
            hook.set_terms(key, terms)
        module.weight_function = []
        hook.active = True
        swapped.append((module, functions, hook))

    prefetcher = None
    if swapped:
        seen: set[int] = set()
        total_weight_bytes = sum(_terms_weight_bytes(hook.terms, seen) for _, _, hook in swapped)
        dev = next(
            (
                w.device
                for mod, _, _ in swapped
                if (w := getattr(mod, "weight", None)) is not None and w.device.type == "cuda"
            ),
            None,
        )
        static_budget = cache_budget_bytes(device=dev)
        effective_budget = static_budget
        activation_reserve = _sampling_activation_reserve(diffusion_model)
        if activation_reserve > 0:
            forge_extra = _forge_extra_reserved_bytes()
            required_pad = (
                max(ACTIVATION_SAFETY_PAD_BYTES, forge_extra + 128 * 1024 * 1024)
                if forge_extra > 0
                else ACTIVATION_SAFETY_PAD_BYTES
            )
            required_floor = max(FREE_VRAM_FLOOR_BYTES, activation_reserve + required_pad)
            mid_pass_floor = max(FREE_VRAM_FLOOR_BYTES, activation_reserve - ACTIVATION_SAFETY_PAD_BYTES)
        else:
            required_floor = FREE_VRAM_FLOOR_BYTES
            mid_pass_floor = FREE_VRAM_FLOOR_BYTES
        vram_est = None
        if dev is not None:
            avail = _free_vram_bytes(dev)
            if avail is not None:
                vram_est = _VramEstimate(dev, avail)
                if CACHE_BUDGET_BYTES == _DEFAULT_CACHE_BUDGET_BYTES:
                    currently_cached = sum(hook.cached_bytes for _, _, hook in swapped if hook._cache)
                    effective_budget = min(
                        _MAX_CACHE_BUDGET_BYTES,
                        max(0, avail + currently_cached - required_floor),
                    )
        try:
            from . import oom_recovery

            if oom_recovery.lora_cache_disabled():
                effective_budget = 0
        except Exception:
            pass

        cached_seen: set[int] = set()
        cached_bytes = 0
        cached_layers = 0
        streamed_hooks = []
        for module, _functions, hook in swapped:
            hook.min_free_bytes = mid_pass_floor
            hook._vram_est = vram_est
            weight = getattr(module, "weight", None)
            offloaded = weight is not None and dev is not None and weight.device != dev
            if offloaded:
                hook.cache_on_device = False
                hook.evict()
                streamed_hooks.append(hook)
                continue
            layer_bytes = _terms_weight_bytes(hook.terms, set(cached_seen))
            if cached_bytes + layer_bytes <= effective_budget:
                hook.cache_on_device = True
                _terms_weight_bytes(hook.terms, cached_seen)
                cached_bytes += layer_bytes
                cached_layers += 1
            else:
                hook.cache_on_device = False
                hook.evict()
                streamed_hooks.append(hook)

        streamed_layers = len(streamed_hooks)
        all_cached = cached_layers == len(swapped)
        if streamed_hooks and dev is not None and dev.type == "cuda":
            try:
                if torch.cuda.is_available():
                    prefetcher = _StreamPrefetcher(streamed_hooks, dev, vram_est=vram_est)
                    for hook in streamed_hooks:
                        hook.prefetcher = prefetcher
                    prime_dtype = _infer_prime_dtype(diffusion_model, swapped)
                    prefetcher.prefetch_hook(streamed_hooks[0], dev, prime_dtype)
            except Exception:
                prefetcher = None

        _LAST_STATS.clear()
        _LAST_STATS.update({
            "layers": len(swapped),
            "weight_bytes": total_weight_bytes,
            "cached": all_cached,
            "budget_bytes": effective_budget,
            "activation_reserve_bytes": activation_reserve,
            "cached_layers": cached_layers,
            "streamed_layers": streamed_layers,
            "cached_bytes": cached_bytes,
            "evictions": _EVICTION_COUNT,
        })
        log_key = (len(swapped), cached_layers, streamed_layers)
        if log_key not in _applied_log:
            _applied_log.add(log_key)
            if all_cached:
                mode = ""
            elif cached_layers > 0:
                mode = f" ({cached_layers} cached in VRAM, {streamed_layers} async-streamed)"
            else:
                mode = ", streaming weights"
            print(f"[MiniMax H3] on-the-fly LoRA: {len(swapped)} quantized layers keep their quantized matmul, with the LoRA as a low-rank term{mode}")
    try:
        yield len(swapped)
    finally:
        if prefetcher is not None:
            prefetcher.clear()
        for module, functions, hook in swapped:
            module.weight_function = functions
            hook.prefetcher = None
            hook._vram_est = None
            hook._staged_terms = None
            hook._staged_key = None
            hook.min_free_bytes = FREE_VRAM_FLOOR_BYTES
            hook.active = False


def last_stats() -> dict[str, int | bool]:
    """Return pure-numeric LoRA cache/streaming stats from the most recent `low_rank` call."""
    return dict(_LAST_STATS)
