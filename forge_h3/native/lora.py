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
# Token rows per piece of a low-rank update: the update of a whole clip is tokens x output rows (32 000 x 28 672 for
# mlp.fc1 at 1344x768, 124 frames: 1.8 GB in bf16), next to the layer's own output of the same size; in pieces of this many
# rows it stays under half a gigabyte, which the script reserves (integration._reserve_low_rank).
ROWS = 8192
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

_ACTIVE_HOOKS: weakref.WeakSet = weakref.WeakSet()
_ACTIVE_PREFETCHERS: weakref.WeakSet = weakref.WeakSet()
_EVICTION_COUNT = 0
_LAST_STATS: dict[str, int | bool] = {}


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
        return int(video_sampling_memory(generation, attention_mode=attn_mode))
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


def evict_all_caches(*, clear_cuda: bool = False) -> int:
    """Evict all cached GPU LoRA weights and async prefetch buffers; returns bytes evicted."""
    evicted = 0
    for prefetcher in list(_ACTIVE_PREFETCHERS):
        try:
            prefetcher.clear()
        except Exception:
            pass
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
    """The working memory of one piece of a low-rank update for a layer with this many output rows."""
    return ROWS * int(out_features) * int(element_size)


def _add_update(out, low, up, scale, row):
    """out (the layer's output, a fresh tensor) += scale * up(low), on rows row..row + len(up) of its last axis or all of
    them, in pieces of ROWS tokens and scaled in place, so the update never holds a whole clip at once."""
    target = out if row is None else out[..., row:row + up.shape[0]]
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
    """(key, terms) for a weight_function made only of plain LoRAs, or None. The key changes with the LoRA set."""
    key, terms = [], []
    for function in functions:
        entries = _patch_entries(function)
        if not entries:
            return None
        for entry in entries:
            term = _plain_lora(entry)
            if term is None or not all(_fits(t, module) for t in term):
                return None
            terms += term
        key.append((id(function),) + tuple((id(entry[1]), entry[0], entry[2]) for entry in entries))
    return tuple(key), terms


class _PinnedStagingPool:
    """Two-slot reusable pinned host buffer pool (keeps pinned RAM bounded to ~2 LoRA layers)."""

    def __init__(self):
        self._slots: list[dict[int, torch.Tensor]] = [{}, {}]

    def stage(self, slot_idx: int, tensor: torch.Tensor, dtype) -> torch.Tensor:
        slot = self._slots[slot_idx]
        tid = id(tensor)
        buf = slot.get(tid)
        if buf is None or buf.shape != tensor.shape or buf.dtype != dtype:
            buf = torch.empty(tensor.shape, dtype=dtype, device="cpu", pin_memory=True)
            slot[tid] = buf
        buf.copy_(tensor, non_blocking=False)
        return buf

    def clear(self) -> None:
        self._slots = [{}, {}]


class _StreamPrefetcher:
    """Double-buffered async H2D prefetcher for streamed LoRA layers on a dedicated CUDA stream."""

    def __init__(self, hooks: list, device: torch.device):
        self._hooks = list(hooks)
        self._index_by_hook = {hook: idx for idx, hook in enumerate(self._hooks)}
        self._device = device
        self._stream = torch.cuda.Stream(device=device)
        self._slot_events = [torch.cuda.Event(), torch.cuda.Event()]
        self._event_recorded = [False, False]
        self._pool = _PinnedStagingPool()
        self._slot_cursor = 0
        self._pending: dict = {}
        _ACTIVE_PREFETCHERS.add(self)

    def prefetch_next(self, current_hook, device: torch.device, dtype) -> None:
        idx = self._index_by_hook.get(current_hook)
        if idx is None or idx + 1 >= len(self._hooks):
            return
        next_hook = self._hooks[idx + 1]
        if next_hook in self._pending or next_hook.cache_on_device or not next_hook.terms:
            return
        if device != self._device:
            return
        avail = _free_vram_bytes(device)
        next_bytes = _terms_weight_bytes(next_hook.terms, element_size=_dtype_itemsize(dtype))
        if avail is not None and avail < max(PREFETCH_MIN_FREE_BYTES, next_bytes * 2):
            return
        slot_idx = self._slot_cursor % 2
        self._slot_cursor += 1
        event = self._slot_events[slot_idx]
        try:
            if self._event_recorded[slot_idx]:
                event.synchronize()
            moved_downs: dict[int, torch.Tensor] = {}
            moved_terms = []
            unique_gpu: list[torch.Tensor] = []
            seen_gpu: set[int] = set()
            with torch.cuda.stream(self._stream):
                for down, up, scale, row in next_hook.terms:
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
            self._pending[next_hook] = (device, dtype, moved_terms, event, unique_gpu)
        except RuntimeError:
            self._pending.pop(next_hook, None)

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
        self._pool.clear()
        self._hooks.clear()
        self._index_by_hook.clear()


class LowRankForward:
    """The layer's own forward (quantized while its weight_function is set aside) plus its LoRAs as low-rank terms."""

    def __init__(self, module):
        self.original = module.forward
        self.module = module
        self.key = None     # identities of the patches (and LoRA entries) the terms come from
        self.terms = []     # (down, up, scale, row) as Forge stores them; row None for every output row
        self.active = False
        self.cache_on_device = True
        self.cached_bytes = 0
        self.min_free_bytes = FREE_VRAM_FLOOR_BYTES
        self.prefetcher = None
        self._cache = {}    # (device, dtype) -> [(down, up, scale, row)] ready for the input
        _ACTIVE_HOOKS.add(self)

    def set_terms(self, key, terms):
        # (down, up, scale) covers the whole output
        self.evict()
        self.key, self.terms = key, [tuple(term) + (None,) * (4 - len(term)) for term in terms]

    def evict(self) -> int:
        freed = self.cached_bytes if self._cache else 0
        self._cache = {}
        self.cached_bytes = 0
        return freed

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
        if self.active and not self.cache_on_device and self.prefetcher is not None:
            self.prefetcher.prefetch_next(self, x.device, x.dtype)
        out = self.original(x, *args, **kwargs)
        if not self.active:
            return out
        key = (x.device, x.dtype)
        try:
            terms = self._cache.get(key)
            if terms is None:
                if not self.cache_on_device and self.prefetcher is not None:
                    terms = self.prefetcher.take(self, x.device, x.dtype)
                else:
                    terms = _move_terms(self.terms, x.device, x.dtype)
                # Offloaded layers and oversized LoRAs stream weights per call instead of pinning them in VRAM.
                weight = getattr(self.module, "weight", None)
                if self.cache_on_device and (weight is None or weight.device == x.device):
                    avail = _free_vram_bytes(x.device)
                    if avail is None or avail >= self.min_free_bytes:
                        self._cache = {key: terms}
                        self.cached_bytes = _terms_weight_bytes(self.terms, element_size=_dtype_itemsize(x.dtype))
                    else:
                        self.cache_on_device = False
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


def _quantized_layers(diffusion_model):
    return [m for m in diffusion_model.modules() if hasattr(m, "weight_function") and getattr(m, "layout_type", None) is not None]


def reserve_bytes(unet) -> int:
    """Working memory to reserve for on-the-fly low-rank LoRA updates on quantized layers: two activation pieces of
    the widest patched quantized layer, plus either the full unique LoRA weights (when within `CACHE_BUDGET_BYTES`) or
    the single largest layer's weights (when streaming)."""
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
            required_floor = max(FREE_VRAM_FLOOR_BYTES, activation_reserve + ACTIVATION_SAFETY_PAD_BYTES)
            mid_pass_floor = max(FREE_VRAM_FLOOR_BYTES, activation_reserve - ACTIVATION_SAFETY_PAD_BYTES)
        else:
            required_floor = FREE_VRAM_FLOOR_BYTES
            mid_pass_floor = FREE_VRAM_FLOOR_BYTES
        if dev is not None and CACHE_BUDGET_BYTES == _DEFAULT_CACHE_BUDGET_BYTES:
            avail = _free_vram_bytes(dev)
            if avail is not None:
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
                    prefetcher = _StreamPrefetcher(streamed_hooks, dev)
                    for hook in streamed_hooks:
                        hook.prefetcher = prefetcher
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
            hook.min_free_bytes = FREE_VRAM_FLOOR_BYTES
            hook.active = False


def last_stats() -> dict[str, int | bool]:
    """Return pure-numeric LoRA cache/streaming stats from the most recent `low_rank` call."""
    return dict(_LAST_STATS)
