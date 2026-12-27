"""Forge Neo adapter for Veda learned sparse attention (no ComfyUI dependencies)."""

from __future__ import annotations

import importlib.util
import os
import sys
import threading
from dataclasses import dataclass

import torch

from ...contracts import H3Error
from . import hardware, predictors
from . import settings as veda_settings
from .backends import base as backend_base
from .backends import triton_int8
from .core import bundle as veda_bundle
from .core import engine as veda_engine

ATTN_DEFAULT = "Default"
ATTN_VEDA = "Veda 90%"
ATTN_H3_SPARSE = "H3 Sparse"
ATTN_CHOICES = (ATTN_DEFAULT, ATTN_VEDA, ATTN_H3_SPARSE)

T2VA_PREDICTOR = "minimax_h3_t2va_veda_8nfe_600step_preview_fp8.safetensors"
R2VA_PREDICTOR = "minimax_h3_r2va_veda_preview_fp8.safetensors"

MIN_VIDEO_TOKENS = 16_384
SPARSITY_CHOICES = ("trained", "90%", "85%", "80%", "75%", "32", "24")
REF_SPARSITY_CHOICES = ("trained", "0%", "50%", "75%")

_HEAD_DIM = 128
_FOLDER = "veda"
_LOCK = threading.Lock()
_BUNDLE_CACHE: dict[str, veda_bundle.PredictorBundle] = {}
_SELF_TESTED_DEVICES: set[str] = set()
_BACKEND_CACHE: dict[str, backend_base.Backend] = {}


@dataclass(frozen=True)
class VedaOptions:
    """User-configurable Veda parameters parsed from the UI panel."""

    video_sparsity: str = "trained"
    ref_sparsity: str = "trained"
    full_steps: str = ""
    full_layers: str = ""
    verbose: bool = False


def veda_folder() -> str:
    """Directory where Veda predictor bundles live (`models/veda`)."""
    from modules import paths_internal

    return os.path.join(paths_internal.models_path, _FOLDER)


def generation_video_tokens(generation) -> int:
    """Return 2x2-patched target video token count for `generation`, or 0 if unavailable."""
    shapes = getattr(generation, "shapes", None)
    video = getattr(shapes, "video", None)
    if not video or len(video) < 5:
        return 0
    _, _, vt, vh, vw = video
    return int(vt) * ((int(vh) + 1) // 2) * ((int(vw) + 1) // 2)


def default_predictor_name(mode: str = "fl2va") -> str:
    """Select the released Veda predictor matching FL2VA/T2VA vs Ref2VA."""
    return R2VA_PREDICTOR if (mode or "").lower() == "ref2va" else T2VA_PREDICTOR


def _known_predictor(mode: str) -> predictors.KnownPredictor:
    name = default_predictor_name(mode)
    return predictors.KNOWN_PREDICTORS[name]


def find_predictor_path(mode: str = "fl2va", folder: str | None = None) -> str | None:
    """Return existing predictor path in `models/veda`, or None without downloading."""
    target_dir = folder or veda_folder()
    if not os.path.isdir(target_dir):
        return None
    preferred = os.path.join(target_dir, default_predictor_name(mode))
    if os.path.isfile(preferred):
        return preferred
    return None


def resolve_predictor_path(mode: str = "fl2va", *, auto_download: bool = True, folder: str | None = None) -> str:
    """Locate the task-matched Veda predictor bundle, auto-downloading once if missing."""
    target_dir = folder or veda_folder()
    existing = find_predictor_path(mode, folder=target_dir)
    if existing is not None:
        return existing
    known = _known_predictor(mode)
    if not auto_download:
        raise H3Error(
            f"Veda predictor {known.filename} ({known.megabytes} MB) was not found in {target_dir}. "
            f"Download it from {known.url}"
        )
    from modules.util import load_file_from_url

    os.makedirs(target_dir, exist_ok=True)
    print(f"[MiniMax H3] Veda: downloading {known.filename} ({known.megabytes} MB) into {target_dir}")
    try:
        path = load_file_from_url(known.url, model_dir=target_dir, file_name=known.filename)
    except Exception as exc:
        raise H3Error(
            f"Could not download Veda predictor ({exc}). Put {known.filename} from {known.url} in {target_dir}."
        ) from exc
    if not path or not os.path.isfile(path):
        raise H3Error(f"Veda predictor download did not produce {os.path.join(target_dir, known.filename)}.")
    return path


def triton_package_name() -> str:
    return "triton-windows" if sys.platform == "win32" else "triton"


def probe_veda_status(mode: str = "fl2va", *, folder: str | None = None) -> tuple[bool, str]:
    """Fast, non-blocking UI readiness check (never imports Triton or allocates GPU memory)."""
    pkg = triton_package_name()
    if importlib.util.find_spec("triton") is None:
        return False, f"Veda needs `{pkg}` (`pip install {pkg}`)"
    if torch.cuda.is_available():
        try:
            dev_idx = torch.cuda.current_device()
            major, minor = torch.cuda.get_device_capability(dev_idx)
            if (major, minor) < (8, 0):
                return False, f"Veda needs NVIDIA SM80+ (RTX 30/40/50); detected SM{major}{minor}"
        except Exception:
            pass
    try:
        target = folder or veda_folder()
    except Exception:
        target = None
    if target is not None and find_predictor_path(mode, folder=target) is not None:
        return True, "Veda ready"
    known = _known_predictor(mode)
    return True, f"Veda: will auto-download {known.megabytes} MB predictor on first run"


def finish_if_active(generation) -> None:
    """Release Veda predictor state for a generation if attached."""
    veda = getattr(generation, "veda", None) if generation is not None else None
    if veda is not None and hasattr(veda, "finish"):
        veda.finish()


def load_bundle(path: str) -> veda_bundle.PredictorBundle:
    """Load and cache a Veda predictor bundle on host memory (BF16)."""
    with _LOCK:
        cached = _BUNDLE_CACHE.get(path)
        if cached is not None:
            return cached
        try:
            loaded = veda_bundle.load_bundle(path)
        except Exception as exc:
            raise H3Error(f"Failed to load Veda predictor {os.path.basename(path)}: {exc}") from exc
        _BUNDLE_CACHE[path] = loaded
        return loaded


def _ensure_backend(device: torch.device) -> backend_base.Backend:
    key = str(device)
    with _LOCK:
        backend = _BACKEND_CACHE.get(key)
        if backend is None:
            info = hardware.describe(device)
            try:
                backend = triton_int8.create(info)
            except (backend_base.MissingDependency, backend_base.BackendUnavailable) as exc:
                raise H3Error(str(exc)) from exc
            _BACKEND_CACHE[key] = backend
        if key not in _SELF_TESTED_DEVICES:
            try:
                backend_base.self_test(backend, device)
            except Exception as exc:
                hint = backend.explain_failure(exc)
                detail = hint or f"{type(exc).__name__}: {exc}"
                raise H3Error(f"Veda kernel self-test failed on {info_label(device)}: {detail}") from exc
            _SELF_TESTED_DEVICES.add(key)
        return backend


def info_label(device: torch.device) -> str:
    try:
        return hardware.describe(device).label
    except Exception:
        return str(device)


def _current_sigma(transformer_options: dict) -> float | None:
    """Return host-side sigma float without triggering a GPU sync when cached."""
    sigma = transformer_options.get("minimax_h3_sigma")
    if sigma is not None:
        return float(sigma)
    sigmas = transformer_options.get("sigmas")
    if sigmas is None:
        return None
    return float(sigmas.flatten()[0]) if torch.is_tensor(sigmas) else float(sigmas[0])


class VedaRunner:
    """Per-generation Veda sparse attention dispatcher called by dit.Attention.forward."""

    def __init__(
        self,
        bundle: veda_bundle.PredictorBundle,
        settings: veda_settings.VedaSettings,
        *,
        backend: backend_base.Backend | None = None,
    ):
        self.bundle = bundle
        self.settings = settings
        self._backend = backend
        self._engines: dict[str, veda_engine.VedaEngine] = {}
        self._step_counter = -1
        self._last_sigma: float | None = None
        self._cached_sigmas_key = None
        self._cached_sigmas_list = None
        self._sparse_calls = 0
        self._dense_calls = 0
        self._announced: set[str] = set()
        self.verbose = bool(settings.verbose)

    def _resolve_step(self, transformer_options: dict) -> int:
        sample_sigmas = transformer_options.get("sample_sigmas")
        sigma = None
        if sample_sigmas is not None:
            sigma = _current_sigma(transformer_options)
            if sigma is not None:
                if torch.is_tensor(sample_sigmas):
                    # Cache host-side sigma list so we don't trigger a D2H sync on every block call.
                    flat_s = sample_sigmas.detach().flatten()
                    n_s = int(flat_s.numel())
                    cache_key = (
                        id(sample_sigmas),
                        tuple(sample_sigmas.shape),
                        n_s,
                        float(flat_s[0]) if n_s else 0.0,
                        float(flat_s[-1]) if n_s else 0.0,
                    )
                    if cache_key != self._cached_sigmas_key:
                        self._cached_sigmas_key = cache_key
                        self._cached_sigmas_list = flat_s.cpu().tolist()
                    sigma_list = self._cached_sigmas_list
                else:
                    sigma_list = list(sample_sigmas)
                idx = veda_settings.step_index(sigma, sigma_list)
                if idx is not None:
                    return idx
        block_index = transformer_options.get("block_index")
        if block_index == 0 and transformer_options.get("minimax_h3_item", 0) == 0:
            if sigma is None:
                sigma = _current_sigma(transformer_options)
            if sigma is None or sigma != self._last_sigma:
                self._step_counter += 1
                self._last_sigma = sigma
        return max(0, self._step_counter)

    def eligible(self, attn, x: torch.Tensor, rope_freqs, transformer_options: dict) -> bool:
        """Decide before QKV projection whether Veda handles this attention call."""
        if rope_freqs is None or attn.head_dim != _HEAD_DIM:
            return False
        if x.dtype not in (torch.bfloat16, torch.float16):
            return False
        if self._backend is None and x.device.type != "cuda":
            return False
        layout = transformer_options.get("minimax_h3_layout")
        if layout is None or getattr(layout, "seq_len", None) != x.shape[0]:
            return False
        # Advance/resolve step before dense_layers early return so dense block 0 does not freeze step tracking.
        step = self._resolve_step(transformer_options) if self.settings.dense_steps else None
        block_index = transformer_options.get("block_index")
        if block_index is not None and block_index in self.settings.dense_layers:
            self._dense_calls += 1
            return False
        if step is not None and step in self.settings.dense_steps:
            self._dense_calls += 1
            return False
        if block_index is not None and block_index >= self.bundle.num_layers:
            self._dense_calls += 1
            return False
        return True

    def _engine_for(self, device: torch.device) -> veda_engine.VedaEngine:
        key = str(device)
        engine = self._engines.get(key)
        if engine is not None:
            return engine
        backend = self._backend if self._backend is not None else _ensure_backend(device)
        engine = veda_engine.VedaEngine(
            self.bundle,
            self.settings.generated,
            self.settings.reference,
            backend,
            device,
            verbose=self.verbose,
        )
        if self.verbose:
            engine.enable_timing()
        self._engines[key] = engine
        return engine

    def attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, transformer_options: dict) -> torch.Tensor:
        """Run Veda sparse attention on post-QK-norm, post-RoPE `[S, H, D]` tensors."""
        layout = transformer_options["minimax_h3_layout"]
        layer = int(transformer_options.get("block_index", 0) or 0)
        engine = self._engine_for(q.device)
        spec = engine.layout_spec(layout)
        plan_choice = engine.plan_for(spec)
        if self.verbose and "plan" not in self._announced:
            self._announced.add("plan")
            t, h, w = spec.target.grid
            match = "exact" if plan_choice.exact else plan_choice.how
            print(f"[MiniMax H3] Veda plan: grid {t}x{h}x{w} ({match}), {self.settings.describe()}")
        self._sparse_calls += 1
        return engine.attention(q, k, v, layer=layer, spec=spec, plan=plan_choice.plan)

    def summary(self) -> str:
        """One-line summary of sparsity actually computed during the run."""
        if not self._sparse_calls and not self._dense_calls:
            return ""
        kept_vals = [e.stats.kept_fraction() for e in self._engines.values() if e.stats.kept_fraction() is not None]
        parts = [f"{self._sparse_calls} sparse"]
        if self._dense_calls:
            parts.append(f"{self._dense_calls} full")
        if kept_vals:
            avg_kept = sum(kept_vals) / len(kept_vals)
            parts.append(f"{100.0 * avg_kept:.1f}% computed ({100.0 * (1.0 - avg_kept):.1f}% skipped)")
        return f"[MiniMax H3] Veda done: {', '.join(parts)}"

    def finish(self) -> None:
        msg = self.summary()
        if msg:
            print(msg)
        self.reset()

    def reset(self) -> None:
        for engine in self._engines.values():
            engine.reset()
        self._step_counter = -1
        self._last_sigma = None
        self._cached_sigmas_key = None
        self._cached_sigmas_list = None
        self._sparse_calls = 0
        self._dense_calls = 0
        self._announced.clear()


def parse_veda_options(opts: VedaOptions, bundle: veda_bundle.PredictorBundle) -> veda_settings.VedaSettings:
    """Validate and convert UI strings into a `VedaSettings` instance."""
    try:
        gen = veda_settings.parse_sparsity(opts.video_sparsity or "trained", "Veda video sparsity", bundle.generated)
        ref = veda_settings.parse_sparsity(opts.ref_sparsity or "trained", "Veda reference sparsity", bundle.reference)
        dense_steps = veda_settings.parse_index_list(opts.full_steps or "", "Veda full-attention steps")
        dense_layers = veda_settings.parse_index_list(opts.full_layers or "", "Veda full-attention blocks")
    except ValueError as exc:
        raise H3Error(str(exc)) from exc
    return veda_settings.VedaSettings(
        generated=gen,
        reference=ref,
        dense_layers=dense_layers,
        dense_steps=dense_steps,
        verbose=bool(opts.verbose),
    )


def create_runner(mode: str, opts: VedaOptions | None = None, *, auto_download: bool = True) -> VedaRunner:
    """Load/download the predictor bundle and construct a validated `VedaRunner`."""
    options = opts or VedaOptions()
    path = resolve_predictor_path(mode, auto_download=auto_download)
    loaded = load_bundle(path)
    parsed = parse_veda_options(options, loaded)
    return VedaRunner(loaded, parsed)
