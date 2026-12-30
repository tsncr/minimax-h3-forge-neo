"""Typed per-run state container replacing scattered `p.h3_*` sideband attributes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class MediaRunState:
    first_frame: Any = None
    last_frame: Any = None
    frame_instruction: bool = False
    references: list = field(default_factory=list)
    reference_images: list = field(default_factory=list)
    reference_audios: list = field(default_factory=list)
    reference_videos: list = field(default_factory=list)
    guide: Any = None
    controls: list = field(default_factory=list)
    soundtrack: Any = None
    soundtrack_choice: Any = None
    upscale: Any = None
    last_frame_strength: float = 1.0
    ref_strength: float = 1.0


@dataclass
class ContinuationRunState:
    settings: Any = None
    source: Any = None
    end_source: Any = None
    tail: Any = None
    end_head: Any = None
    deferred_first: Any = None
    deferred_last: Any = None
    full_result: Any = None
    end_overlap_pinned: bool = False
    source_trimmed_tail_frames: int = 0


@dataclass
class DecoupledHiresCache:
    upscaled_source: Any = None
    regen_unet: Any = None
    cond_cache: dict | None = None
    uc_cache: dict | None = None
    desmear_holds: list[int] | None = None
    desmear_only_latent: Any = None
    desmear_orig_audio: Any = None
    desmear_stretched_audio: Any = None
    multidiffusion_pending: bool = False
    shared_noise: tuple[int, Any] | None = None

    def clear(self) -> None:
        self.upscaled_source = None
        self.regen_unet = None
        self.cond_cache = None
        self.uc_cache = None
        self.desmear_holds = None
        self.desmear_only_latent = None
        self.desmear_orig_audio = None
        self.desmear_stretched_audio = None
        self.multidiffusion_pending = False
        self.shared_noise = None


@dataclass
class VideoHiresRunState:
    settings: Any = None
    draft_size: tuple[int, int] | None = None
    files: tuple[str, str | None] | None = None
    saved_full_res: dict | None = None
    source: Any = None
    windows: list | None = None
    prompts: list | None = None
    decoupled: bool = False
    cache: DecoupledHiresCache = field(default_factory=DecoupledHiresCache)


@dataclass
class DesmearRunState:
    settings: Any = None
    model_path: str | None = None


@dataclass
class SpotRepairRunState:
    job: Any = None
    saved_checkpoint: Any = None
    bridge_bg_pinned: bool = False
    sampler_restore: Callable[[], None] | None = None
    remux_source_mp4: str | None = None


@dataclass
class DetailRunState:
    plan: Any = None
    files: Any = None
    draft_latent: Any = None


@dataclass
class H3RunState:
    """Single typed per-run state object stored on `p.h3_state`."""

    checkpoint: Any = None
    is_img2img: bool = False
    request: Any = None
    fast: bool = False
    experimental: str = ""
    better_sound_requested: bool = False
    async_prefetch: bool = False
    attention_mode: Any = None
    veda_options: Any = None
    captured_sample_call: dict | None = None
    sampler_restore_fns: list[Callable[[], None]] = field(default_factory=list)
    progress_jobs_per_window: int = 1
    reserve_low_rank_fn: Callable[[Any], None] | None = None
    media: MediaRunState = field(default_factory=MediaRunState)
    continuation: ContinuationRunState = field(default_factory=ContinuationRunState)
    video_hires: VideoHiresRunState = field(default_factory=VideoHiresRunState)
    desmear: DesmearRunState = field(default_factory=DesmearRunState)
    spot_repair: SpotRepairRunState = field(default_factory=SpotRepairRunState)
    detail: DetailRunState = field(default_factory=DetailRunState)

    def register_sampler_restore(self, fn: Callable[[], None] | None) -> None:
        if callable(fn) and fn not in self.sampler_restore_fns:
            self.sampler_restore_fns.append(fn)

    def restore_samplers(self) -> None:
        fns = list(self.sampler_restore_fns)
        self.sampler_restore_fns.clear()
        if self.spot_repair.sampler_restore is not None:
            restore = self.spot_repair.sampler_restore
            self.spot_repair.sampler_restore = None
            if restore not in fns:
                fns.append(restore)
        for fn in reversed(fns):
            try:
                fn()
            except Exception:
                pass
        if isinstance(self.captured_sample_call, dict):
            sampler = self.captured_sample_call.get("sampler")
            restore_map = self.captured_sample_call.pop("restore_map", None)
            restore_sample = self.captured_sample_call.pop("restore", None)
            if sampler is not None:
                try:
                    if restore_map:
                        for name, orig in restore_map.items():
                            setattr(sampler, name, orig)
                    elif restore_sample is not None:
                        sampler.sample = restore_sample
                except Exception:
                    pass

    def release_heavy_payloads(self, *, keep_still_snapback: bool = False) -> None:
        """Drop all large tensors, arrays, models, caches, and callbacks retained on this run state."""
        if not keep_still_snapback:
            self.media.references = []
        self.media.first_frame = None
        self.media.last_frame = None
        self.media.reference_images = []
        self.media.reference_audios = []
        self.media.reference_videos = []
        self.media.guide = None
        self.media.controls = []
        self.media.soundtrack = None

        self.continuation.source = None
        self.continuation.end_source = None
        self.continuation.tail = None
        self.continuation.end_head = None
        self.continuation.deferred_first = None
        self.continuation.deferred_last = None
        self.continuation.full_result = None
        self.continuation.end_overlap_pinned = False

        self.video_hires.source = None
        self.video_hires.saved_full_res = None
        self.video_hires.windows = None
        self.video_hires.prompts = None
        self.video_hires.decoupled = False
        self.video_hires.cache.clear()

        self.desmear.settings = None
        self.desmear.model_path = None

        self.spot_repair.job = None
        self.spot_repair.saved_checkpoint = None
        self.spot_repair.bridge_bg_pinned = False

        self.detail.draft_latent = None
        self.captured_sample_call = None
        self.reserve_low_rank_fn = None


def get_run_state(p: Any) -> H3RunState | None:
    state = getattr(p, "h3_state", None)
    return state if isinstance(state, H3RunState) else None


def ensure_run_state(p: Any) -> H3RunState:
    state = get_run_state(p)
    if state is None:
        state = H3RunState()
        p.h3_state = state
    return state
