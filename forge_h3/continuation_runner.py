"""Runtime orchestration for MiniMax H3 clean-latent continuation, bridge mode, and FFmpeg stitching."""

import copy
import dataclasses
import secrets
from pathlib import Path

from . import extend
from .contracts import (
    FPS,
    GENERATED_SOUNDTRACK,
    SAMPLE_RATE,
    GenerationCancelled,
    H3Error,
)
from .run_state import ensure_run_state, get_run_state
from .video_save import unlink_quiet


def _check_checkpoint_size(source, request, prefix: str, *, verb: str = "continue") -> None:
    if (source.width, source.height) != (request.width, request.height):
        raise H3Error(
            f"{prefix} size is {source.width}x{source.height}, but this generation is "
            f"{request.width}x{request.height}. Match Width and Height to {verb} cleanly."
        )


def _check_loop_checkpoint_anchor(source, *, role: str) -> None:
    """Reject Loop-saved checkpoints whose latent boundaries do not match -loop.mp4."""
    if not extend.is_loop_checkpoint(source):
        return
    if role == "start":
        raise H3Error(
            f"Cannot continue forward from Loop checkpoint {source.path.name}: its trailing overlap wraps back "
            "to frame 0 and was trimmed out of -loop.mp4, which causes a hard cut at the seam. Load a non-loop "
            "checkpoint instead, or Trim before the loop wrap first."
        )
    if role == "end" and not source.is_full:
        raise H3Error(
            f"Cannot anchor Backward/Bridge End to Loop .h3cont checkpoint {source.path.name}: its first frame "
            "is mid-clip rather than frame 0 of -loop.mp4. Load a non-loop checkpoint or a full .h3full instead."
        )


def _maybe_trim_frozen_source(video_latent, audio_latent, overlap_frames: int, label: str):
    keep_f = extend.detect_frozen_tail_latent(
        video_latent,
        min_keep_lat=max(4, extend.overlap_latent_t(overlap_frames)),
    )
    if keep_f is None:
        return video_latent, audio_latent, 0
    keep_lat = extend.latent_frames(keep_f)
    ov_lat = extend.overlap_latent_t(overlap_frames)
    if not (ov_lat <= keep_lat < int(video_latent.shape[2])):
        return video_latent, audio_latent, 0
    orig_f = extend.pixel_frames(int(video_latent.shape[2]))
    trimmed_v = video_latent[:, :, :keep_lat].contiguous()
    trimmed_a = audio_latent
    if audio_latent is not None:
        keep_at = min(
            int(audio_latent.shape[-1]),
            max(
                extend.overlap_audio_t(overlap_frames),
                round(keep_f / FPS * extend.AUDIO_LATENTS_PER_SECOND),
            ),
        )
        trimmed_a = audio_latent[..., :keep_at].contiguous()
    print(f"[MiniMax H3] Auto-trim frozen tail ({label}): {orig_f}f -> {keep_f}f")
    return trimmed_v, trimmed_a, orig_f - keep_f


def _trim_source_state_tail(source, trimmed_v, trimmed_a, drop_frames: int):
    if drop_frames <= 0:
        return source
    new_lat_t = int(trimmed_v.shape[2])
    new_frames = extend.pixel_frames(new_lat_t)
    new_total = max(new_frames, int(source.total_frames or source.frames) - int(drop_frames))
    return dataclasses.replace(
        source,
        video_latent=trimmed_v,
        audio_latent=trimmed_a,
        frames=new_frames,
        total_frames=new_total,
        window_specs=tuple(extend._trim_window_specs(source.window_specs, new_lat_t)),
    )


def prepare_continuation_request(p, request, continuation, *, is_img2img: bool, soundtrack,
                                 allow_inline_split: bool = True,
                                 planned_windows: int | None = None,
                                 last_window_frames: int | None = None):
    """Resolve inline '---' prompts, validate continuation settings, and load Start/End latents onto `p`."""
    inline_split = False
    first_prompt = None
    if request.output == "Video" and allow_inline_split:
        base_cont = continuation if continuation is not None else extend.ContinuationSettings()
        resolved_cont, first_prompt, inline_split = extend.resolve_inline_prompts(base_cont, getattr(p, "prompt", ""))
        if inline_split:
            raw_blocks = extend.split_inline_prompts(getattr(p, "prompt", ""))
            if base_cont.windows <= 1 and len(raw_blocks) > extend.MAX_WINDOWS:
                print(
                    f"[MiniMax H3] Continuation: found {len(raw_blocks)} inline windows; "
                    f"clamping to {extend.MAX_WINDOWS}."
                )
            continuation = resolved_cont
    if continuation is None or not continuation.active:
        return continuation
    if (
        request.output != "Video"
        and not continuation.continue_from
        and not continuation.continue_to
        and continuation.windows <= 1
    ):
        return None

    if continuation.is_backward and planned_windows is not None and planned_windows > 1:
        raise H3Error(
            "2-Stage From latent with a multi-window source cannot pin a Backward End-only latent; "
            "clear End latent or upscale a single-window clip."
        )
    effective_windows = int(planned_windows) if planned_windows is not None else int(continuation.windows)
    end_frames = int(last_window_frames) if last_window_frames is not None else int(request.frames)

    has_soundtrack = bool(
        request.output == "Video"
        and request.include_audio
        and soundtrack not in (None, "", GENERATED_SOUNDTRACK)
    )
    from .run_state import ensure_run_state

    state = ensure_run_state(p)
    extend.validate_request(
        continuation, request, is_img2img=is_img2img,
        has_guide=state.media.guide is not None, has_soundtrack=has_soundtrack,
    )
    if inline_split:
        p.prompt = first_prompt
        if getattr(p, "all_prompts", None):
            p.all_prompts = [
                (extend.split_inline_prompts(entry) or [entry])[0] if entry else entry
                for entry in p.all_prompts
            ]
    state.continuation.settings = continuation
    state.continuation.source_trimmed_tail_frames = 0
    if continuation.is_bridge:
        start_source = extend.load_checkpoint(continuation.continue_from)
        end_source = extend.load_checkpoint(continuation.continue_to)
        _check_checkpoint_size(start_source, request, "Start continuation latent", verb="bridge")
        _check_checkpoint_size(end_source, request, "End continuation latent", verb="bridge")
        _check_loop_checkpoint_anchor(start_source, role="start")
        _check_loop_checkpoint_anchor(end_source, role="end")
        if continuation.stitch_previous:
            start_audio = start_source.audio_latent is not None
            end_audio = end_source.audio_latent is not None
            if start_audio != end_audio:
                raise H3Error(
                    "Cannot stitch Bridge clips with mismatched audio (one latent has audio and the other is silent). "
                    "Uncheck 'Stitch with previous MP4' to export the standalone bridge clip."
                )
            if start_audio != bool(request.include_audio):
                expected = "on" if start_audio else "off"
                raise H3Error(
                    f"Cannot stitch Bridge clips: checkpoints are {'with audio' if start_audio else 'silent'}, "
                    f"so turn 'Include generated audio' {expected} (or uncheck 'Stitch with previous MP4')."
                )
        sv, sa = start_source.video_latent, start_source.audio_latent
        if continuation.auto_trim_frozen_tail:
            sv, sa, drop_f = _maybe_trim_frozen_source(sv, sa, continuation.overlap_frames, "start source")
            if drop_f > 0:
                start_source = _trim_source_state_tail(start_source, sv, sa, drop_f)
                state.continuation.source_trimmed_tail_frames = drop_f
        start_tail = extend.slice_tail(sv, sa, continuation.overlap_frames)
        end_head = extend.slice_head(
            end_source.video_latent, end_source.audio_latent, continuation.overlap_frames, end_frames
        )
        state.continuation.source = start_source
        state.continuation.end_source = end_source
        if effective_windows == 1:
            state.continuation.tail = [start_tail, end_head]
            state.continuation.end_head = None
        else:
            state.continuation.tail = [start_tail]
            state.continuation.end_head = end_head
    elif continuation.is_loop and continuation.continue_from:
        source = extend.load_checkpoint(continuation.continue_from)
        _check_checkpoint_size(source, request, "Loop source latent", verb="loop")
        _check_loop_checkpoint_anchor(source, role="start")
        if continuation.stitch_previous and extend.is_partial_multiclip_checkpoint(source):
            raise H3Error(
                f"Cannot stitch Loop from partial checkpoint {source.path.name} ({source.frames}f of "
                f"{source.total_frames}f): its first frame is mid-clip rather than frame 0 of the stitched MP4. "
                "Load the matching .h3full.safetensors instead (or uncheck 'Stitch with previous MP4')."
            )
        if continuation.stitch_previous and source.frames > continuation.overlap_frames:
            src_audio = source.audio_latent is not None
            if src_audio != bool(request.include_audio):
                expected = "on" if src_audio else "off"
                raise H3Error(
                    f"Cannot stitch Loop clip: source latent is {'with audio' if src_audio else 'silent'}, "
                    f"so turn 'Include generated audio' {expected} (or uncheck 'Stitch with previous MP4')."
                )
        sv, sa = source.video_latent, source.audio_latent
        if continuation.auto_trim_frozen_tail and source.frames > continuation.overlap_frames:
            sv, sa, drop_f = _maybe_trim_frozen_source(sv, sa, continuation.overlap_frames, "loop source")
            if drop_f > 0:
                source = _trim_source_state_tail(source, sv, sa, drop_f)
                state.continuation.source_trimmed_tail_frames = drop_f
        start_tail = extend.slice_tail(sv, sa, continuation.overlap_frames)
        end_head = extend.slice_head(sv, sa, continuation.overlap_frames, end_frames)
        state.continuation.source = source
        state.continuation.end_source = None
        if effective_windows == 1:
            state.continuation.tail = [start_tail, end_head]
            state.continuation.end_head = None
        else:
            state.continuation.tail = [start_tail]
            state.continuation.end_head = end_head
    elif continuation.continue_from:
        source = extend.load_checkpoint(continuation.continue_from)
        _check_checkpoint_size(source, request, "Continuation latent")
        if continuation.is_backward:
            _check_loop_checkpoint_anchor(source, role="end")
            state.continuation.tail = extend.slice_head(
                source.video_latent, source.audio_latent, continuation.overlap_frames, request.frames
            )
        else:
            _check_loop_checkpoint_anchor(source, role="start")
            sv, sa = source.video_latent, source.audio_latent
            if continuation.auto_trim_frozen_tail:
                sv, sa, drop_f = _maybe_trim_frozen_source(sv, sa, continuation.overlap_frames, "source")
                if drop_f > 0:
                    source = _trim_source_state_tail(source, sv, sa, drop_f)
                    state.continuation.source_trimmed_tail_frames = drop_f
            state.continuation.tail = extend.slice_tail(sv, sa, continuation.overlap_frames)
        state.continuation.source = source
    return continuation


def capture_continuation_sample(p) -> None:
    """Capture Forge's exact sampler.sample or sampler.sample_img2img call on Window 1 so later windows reuse it."""
    from . import sampler_hooks
    from .run_state import ensure_run_state

    sampler = getattr(p, "sampler", None)
    if sampler is None:
        return
    state = ensure_run_state(p)

    def _handler(name, orig, restore_all, *args, **kwargs):
        restore_all()
        state.captured_sample_call = {
            "kind": name, "fn": orig, "args": args, "kwargs": kwargs,
            "sampler": sampler, "restore": None, "restore_map": None,
        }
        return orig(*args, **kwargs)

    _restore_all, originals = sampler_hooks.wrap_samplers(p, _handler, attrs=("sample", "sample_img2img"))
    if not originals:
        return
    state.captured_sample_call = {
        "kind": None, "fn": None, "args": (), "kwargs": {},
        "sampler": sampler, "restore": originals.get("sample"), "restore_map": originals,
    }


def restore_continuation_sampler(p) -> None:
    """Ensure sampler methods are restored even if sampling raised before entering either wrapper."""
    from .run_state import get_run_state

    state = get_run_state(p)
    call = state.captured_sample_call if state is not None else None
    if not call or call.get("sampler") is None:
        return
    sampler = call["sampler"]
    restore_map = call.get("restore_map")
    if restore_map:
        for name, orig in restore_map.items():
            setattr(sampler, name, orig)
    elif call.get("restore") is not None:
        sampler.sample = call["restore"]


def frames_to_uint8(frames, *, chunk_size: int = 16):
    import numpy as np
    import torch

    n = int(frames.shape[0])
    c = int(frames.shape[1])
    h = int(frames.shape[2])
    w = int(frames.shape[3])
    out = np.empty((n, h, w, c), dtype=np.uint8)
    step = max(1, int(chunk_size))
    for start in range(0, n, step):
        end = min(n, start + step)
        buf = frames[start:end].detach().float().clamp(0.0, 1.0)
        buf.mul_(255.0).round_()
        out[start:end] = buf.to(dtype=torch.uint8, device="cpu").permute(0, 2, 3, 1).contiguous().numpy()
    return out


def waveform_to_numpy(waveform):
    if waveform is None:
        return None
    import numpy as np
    return waveform.detach().float().cpu().numpy().astype(np.float32, copy=False)


def encode_window_conditioning(p, engine, prompt: str, *, negative: bool = False):
    """Encode a continuation window prompt with Forge's SdConditioning negative flag preserved."""
    clean_prompt = extend.strip_lora_tags(prompt)
    try:
        from modules import prompt_parser
    except ImportError:
        return engine.get_learned_conditioning([clean_prompt])
    prompts = (
        prompt_parser.SdConditioning([clean_prompt], is_negative_prompt=negative)
        if hasattr(prompt_parser, "SdConditioning")
        else [clean_prompt]
    )
    if negative:
        return prompt_parser.get_learned_conditioning(engine, prompts, p.steps)
    return prompt_parser.get_multicond_learned_conditioning(engine, prompts, p.steps)


def resolve_checkpoint_videos(cont_source, end_source, video_roots, processed) -> tuple[str, int, str, int]:
    """Resolve and validate Start/End previous MP4 paths stored in continuation checkpoint metadata."""
    results: list[tuple[str, int]] = []
    for source, label in ((cont_source, "previous video"), (end_source, "end video")):
        path_str = ""
        total_frames = 0
        if source is not None:
            resolved, note = extend.resolve_previous_video(source, allowed_roots=video_roots, label=label)
            if resolved is not None:
                path_str = str(resolved)
                total_frames = source.total_frames or source.frames
            elif note:
                processed.comments += note + "\n"
                print(f"[MiniMax H3] {note}")
        results.append((path_str, total_frames))
    return results[0][0], results[0][1], results[1][0], results[1][1]


def _build_window_sampler_call(is_img2img: bool, orig_args, orig_kwargs, p_win, win_noise, cur_c, cur_uc):
    call_args = list(orig_args)
    call_kwargs = dict(orig_kwargs)
    if is_img2img:
        import torch
        win_init = torch.zeros_like(win_noise)
        p_win.init_latent = win_init
        replacements = [
            ("p", p_win),
            ("x", win_init),
            ("noise", win_noise),
            ("conditioning", cur_c),
            ("unconditional_conditioning", cur_uc),
        ]
    else:
        replacements = [
            ("p", p_win),
            ("x", win_noise),
            ("conditioning", cur_c),
            ("unconditional_conditioning", cur_uc),
        ]
    for pos, (kw, val) in enumerate(replacements):
        if pos < len(call_args):
            call_args[pos] = val
        else:
            call_kwargs[kw] = val
    return call_args, call_kwargs


def is_interrupted() -> bool:
    """Return True when Forge's global interrupt or skip flag is raised."""
    from modules import shared

    return bool(getattr(shared.state, "interrupted", False) or getattr(shared.state, "skipped", False))


def set_engine_guide(engine, guide) -> None:
    if hasattr(engine, "set_guide"):
        engine.set_guide(guide)
    else:
        engine.guide = guide


_set_engine_guide = set_engine_guide


def build_window_rng(p, shape, seed: int):
    """Build a Forge ImageRNG seeded for one continuation or refine window."""
    from modules import rng

    return rng.ImageRNG(
        shape,
        [seed],
        subseeds=getattr(p, "subseeds", None),
        subseed_strength=getattr(p, "subseed_strength", 0.0),
        seed_resize_from_h=getattr(p, "seed_resize_from_h", -1),
        seed_resize_from_w=getattr(p, "seed_resize_from_w", -1),
    )


def extract_captured_call(call: dict):
    """Unpack a captured Forge sampler call dict into `(is_img2img, args, kwargs, x, c, uc, image_cond)`."""
    orig_args = list(call.get("args") or ())
    orig_kwargs = dict(call.get("kwargs") or {})
    is_img2img = call.get("kind") == "sample_img2img"
    if is_img2img:
        orig_x = orig_args[2] if len(orig_args) > 2 else orig_kwargs.get("noise")
        if orig_x is None:
            orig_x = orig_args[1] if len(orig_args) > 1 else orig_kwargs.get("x")
        orig_c = orig_args[3] if len(orig_args) > 3 else orig_kwargs.get("conditioning")
        orig_uc = orig_args[4] if len(orig_args) > 4 else orig_kwargs.get("unconditional_conditioning")
    else:
        orig_x = orig_args[1] if len(orig_args) > 1 else orig_kwargs.get("x")
        orig_c = orig_args[2] if len(orig_args) > 2 else orig_kwargs.get("conditioning")
        orig_uc = orig_args[3] if len(orig_args) > 3 else orig_kwargs.get("unconditional_conditioning")
    image_cond = orig_kwargs.get("image_conditioning")
    return is_img2img, orig_args, orig_kwargs, orig_x, orig_c, orig_uc, image_cond


FULL_CHECKPOINT_INTERVAL = 4


def _is_valid_uint8_frames(frames) -> bool:
    import numpy as np

    return (
        isinstance(frames, np.ndarray)
        and frames.ndim == 4
        and frames.shape[0] > 0
        and frames.shape[1] > 0
        and frames.shape[2] > 0
        and frames.shape[1] % 2 == 0
        and frames.shape[2] % 2 == 0
        and frames.shape[3] == 3
        and frames.dtype == np.uint8
    )


def _use_relative_paths() -> bool:
    try:
        from modules import shared

        return bool(getattr(shared.opts, "h3_relative_paths", True))
    except Exception:
        return True


def _append_window_audio(acc_audio, win_audio, overlap_frames: int, crossfade_frames: int):
    if acc_audio is None or win_audio is None:
        return None
    overlap_samples, blend_samples = extend._audio_blend_counts(overlap_frames, crossfade_frames)
    if crossfade_frames > 0 and blend_samples > 0:
        from . import audio_seam

        if audio_seam.smart_audio_seam_enabled():
            return audio_seam.smart_weld_append(acc_audio, win_audio, overlap_samples, blend_samples)
    return extend.blend_audio_append(acc_audio, win_audio, overlap_samples, blend_samples)


class _ForwardFrameBlender:
    """Incrementally blend forward continuation windows with O(seam_keep) RAM, bit-exact with extend.blend_video_append."""

    def __init__(self, emit_fn, *, overlap_frames: int, crossfade_frames: int):
        self._emit_fn = emit_fn
        self._overlap_frames = int(overlap_frames)
        self._crossfade_frames = max(0, int(crossfade_frames))
        self._seam_keep = max(0, min(self._crossfade_frames, self._overlap_frames))
        self._pending_tail = None
        self.frame_shape: tuple[int, ...] | None = None
        self.preview_frame = None
        self.total_frames: int = 0
        self.emitted_frames: int = 0

    def _emit(self, chunk) -> None:
        if len(chunk) > 0:
            self._emit_fn(chunk)
            self.emitted_frames += len(chunk)

    def push_first(self, first_frames) -> None:
        if first_frames.ndim != 4:
            raise H3Error("Cannot stitch H3 continuation windows with mismatched frame shapes.")
        self.frame_shape = tuple(first_frames.shape[1:])
        self.preview_frame = first_frames[:1].copy()
        self.total_frames = len(first_frames)
        if self._seam_keep == 0:
            self._emit(first_frames)
            self._pending_tail = None
        else:
            emit_n = max(0, len(first_frames) - self._seam_keep)
            if emit_n > 0:
                self._emit(first_frames[:emit_n])
            self._pending_tail = first_frames[emit_n:].copy()

    def push_next(self, next_frames) -> None:
        if next_frames.ndim != 4 or tuple(next_frames.shape[1:]) != self.frame_shape:
            raise H3Error("Cannot stitch H3 continuation windows with mismatched frame shapes.")
        ov = self._overlap_frames
        if ov < 0 or ov >= len(next_frames):
            raise H3Error(f"Invalid overlap ({ov}) for window with {len(next_frames)} frames.")
        tail_new = next_frames[ov:]
        seam_keep = self._seam_keep
        blend = len(self._pending_tail) if self._pending_tail is not None else 0

        blended_seam = (
            extend._mix_video_seam(self._pending_tail, next_frames[ov - blend : ov])
            if blend > 0
            else None
        )
        if seam_keep == 0:
            self._emit(tail_new)
            self._pending_tail = None
        elif len(tail_new) >= seam_keep:
            if blended_seam is not None:
                self._emit(blended_seam)
            body_end = len(tail_new) - seam_keep
            if body_end > 0:
                self._emit(tail_new[:body_end])
            self._pending_tail = tail_new[body_end:].copy()
        else:
            import numpy as np

            combined = (
                np.concatenate([blended_seam, tail_new], axis=0)
                if blended_seam is not None
                else tail_new
            )
            emit_n = max(0, len(combined) - seam_keep)
            if emit_n > 0:
                self._emit(combined[:emit_n])
            self._pending_tail = combined[emit_n:].copy()
        self.total_frames += len(tail_new)

    def flush(self) -> None:
        if self._pending_tail is not None and len(self._pending_tail) > 0:
            self._emit(self._pending_tail)
        self._pending_tail = None


def run_continuation_windows(
    p,
    request,
    continuation,
    engine,
    first_frames,
    first_audio,
    first_video_latent,
    first_audio_latent,
    checkpoint_path,
    prev_video_path: str = "",
    prev_total_frames: int = 0,
    *,
    set_sparse_attention,
    reserve_video=None,
    stream_output_path: Path | str | None = None,
    stream_ffmpeg: str = "",
    stream_infotext: str = "",
    stream_fps: int = FPS,
    stream_result: dict | None = None,
):
    """Chain Windows 2..N in-memory using clean-latent tails, saving a checkpoint after every window."""
    from . import media, video_hires
    from .native import patches

    call = (_st.captured_sample_call if (_st := get_run_state(p)) is not None else None)
    if not call or call.get("fn") is None:
        raise H3Error("Continuation could not capture Forge's sampler call on Window 1.")
    prompts = extend.parse_window_prompts(p.prompt, continuation.window_prompts, continuation.windows)
    base_seed = int(engine.generation.seed)
    acc_frames, acc_audio = first_frames, first_audio
    acc_frame_count = len(first_frames) if first_frames is not None else 0
    last_video_latent, last_audio_latent = first_video_latent, first_audio_latent
    full_video_latent = (
        first_video_latent.detach().cpu().float().contiguous() if first_video_latent is not None else None
    )
    full_audio_latent = (
        first_audio_latent.detach().cpu().float().contiguous() if first_audio_latent is not None else None
    )
    first_lat_t = (
        int(first_video_latent.shape[2]) if first_video_latent is not None else extend.latent_frames(request.frames)
    )
    window_specs = [extend.window_spec_entry(0, first_lat_t, overlap_frames=0, prompt=prompts[0], seed=base_seed)]
    full_checkpoint_path = extend.full_latent_path_for(checkpoint_path)
    completed = 1
    was_interrupted = False
    deferred_last = (_st.continuation.deferred_last if (_st := get_run_state(p)) is not None else None)
    deferred_first = (_st.continuation.deferred_first if (_st := get_run_state(p)) is not None else None)
    deferred_end_head = (_st.continuation.end_head if (_st := get_run_state(p)) is not None else None)

    is_img2img, orig_args, orig_kwargs, orig_x, cur_c, cur_uc, _image_cond = extract_captured_call(call)
    if orig_x is None:
        raise H3Error("Continuation could not capture the initial latent tensor from Forge's sampler.")
    sample_fn = call["fn"]
    orig_prompt = p.prompt
    orig_seeds = list(p.seeds)
    orig_rng = p.rng
    prev_prompt_text = extend.strip_lora_tags(prompts[0])
    prev_has_first = engine.first_frame is not None
    prev_has_last = engine.last_frame is not None
    neg_prompt_text = getattr(p, "negative_prompt", "")
    cont_source = (_st.continuation.source if (_st := get_run_state(p)) is not None else None)
    is_backward = bool(continuation.is_backward and cont_source is not None)
    base_window_index = cont_source.window_index if cont_source is not None else 0
    orig_guide = getattr(engine, "guide", None)

    cond_cache: dict[tuple[str, bool, bool], object] = {(prev_prompt_text, prev_has_first, prev_has_last): cur_c}
    uc_cache: dict[tuple[str, bool, bool], object] = {(neg_prompt_text, prev_has_first, prev_has_last): cur_uc}

    def _preencode_remaining_prompts(start_idx: int) -> None:
        from . import sampler_hooks

        sampler_hooks.preencode_window_prompts(
            p,
            engine,
            continuation.windows,
            prompts,
            cond_cache,
            uc_cache,
            start_idx=start_idx,
            deferred_first=deferred_first,
            deferred_last=deferred_last,
            is_backward=is_backward,
            neg_prompt_text=neg_prompt_text,
            use_cfg=(getattr(p, "cfg_scale", 1.0) != 1.0),
            encode_fn=encode_window_conditioning,
        )

    base_unet = (
        engine.forge_objects.unet
        if getattr(engine, "forge_objects", None) is not None and getattr(engine.forge_objects, "unet", None) is not None
        else None
    )
    desmear_cfg = (_st.desmear.settings if (_st := get_run_state(p)) is not None else None)
    desmear_model_path = (_st.desmear.model_path if (_st := get_run_state(p)) is not None else None)
    fps_mult = (
        desmear_cfg.frame_multiplier
        if (desmear_cfg is not None and desmear_cfg.active and desmear_model_path)
        else 1
    )

    can_stream = bool(
        stream_output_path is not None
        and str(stream_output_path).strip()
        and cont_source is None
        and not continuation.is_backward
        and not continuation.is_bridge
        and not continuation.auto_trim_frozen_tail
        and not (_st.media.upscale if (_st := get_run_state(p)) is not None else None)
        and _is_valid_uint8_frames(first_frames)
    )
    out_fps = max(1, int(stream_fps or FPS))
    save_full_enabled = bool(getattr(continuation, "save_full_latent", True))
    match_luma_enabled = bool(getattr(continuation, "match_luma", False))
    prev_tail_frames = (
        first_frames[-12:].copy()
        if (match_luma_enabled and not is_backward and first_frames is not None and len(first_frames) > 0)
        else None
    )
    stream_target: Path | None = Path(stream_output_path) if can_stream else None
    writer: media.StreamingVideoWriter | None = None
    stream_blender: _ForwardFrameBlender | None = None
    non_stream_blender: _ForwardFrameBlender | None = None
    non_stream_chunks: list = []
    stream_wrote_video = False
    stream_written_frames = 0
    wrote_final_full = False
    last_full_saved_completed = 0
    last_full_saved_prev_video: str | None = None
    last_running_total = prev_total_frames + max(
        0, acc_frame_count // fps_mult - (continuation.overlap_frames if cont_source else 0)
    )
    stream_full_prev_video = (
        extend.portable_video_path(
            stream_target,
            base_dir=Path(full_checkpoint_path).parent,
            relative=_use_relative_paths(),
        )
        if stream_target is not None
        else prev_video_path
    )

    try:
        if can_stream and stream_target is not None:
            writer = media.StreamingVideoWriter(
                fps=out_fps,
                ffmpeg=stream_ffmpeg,
                scratch_parent=stream_target.resolve().parent,
            )
            stream_blender = _ForwardFrameBlender(
                writer.write_frames,
                overlap_frames=continuation.overlap_frames * fps_mult,
                crossfade_frames=continuation.crossfade_frames * fps_mult,
            )
            stream_blender.push_first(first_frames)
            acc_frames = stream_blender.preview_frame
            acc_frame_count = stream_blender.total_frames
            first_frames = None

        # Save Window 1 immediately so progress survives any interruption or OOM in later windows.
        if last_video_latent is not None:
            extend.save_single_window_checkpoint(
                checkpoint_path, last_video_latent, last_audio_latent,
                width=request.width, height=request.height,
                prompt=prompts[0], seed=base_seed, reference_prompt=prompts[0],
                frames=request.frames, previous_video=prev_video_path, window_index=base_window_index + 1,
                total_frames=last_running_total,
                direction=continuation.direction,
            )

        from . import sampler_hooks, sampling_setup
        from .native import progress as h3_progress

        jobs_per_win = max(1, int((_st.progress_jobs_per_window if (_st := get_run_state(p)) is not None else 1) or 1))
        for idx in range(1, continuation.windows):
            if is_interrupted():
                was_interrupted = True
                print(f"[MiniMax H3] Continuation stopped after {completed}/{continuation.windows} windows.")
                break
            h3_progress.advance_job(idx * jobs_per_win)
            if base_unet is not None:
                engine.forge_objects.unet = base_unet
            is_last = idx == continuation.windows - 1
            win_seed = base_seed + idx
            win_prompt = prompts[idx]
            win_prompt_text = extend.strip_lora_tags(win_prompt)
            win_pin_end_guide = None
            if is_backward:
                guide_latents = extend.slice_head(
                    last_video_latent, last_audio_latent, continuation.overlap_frames, request.frames
                )
                engine.first_frame = deferred_first if is_last else None
                engine.last_frame = None
            else:
                src_v, src_a = last_video_latent, last_audio_latent
                if continuation.auto_trim_frozen_tail and src_v is not None and stream_blender is None:
                    src_v, src_a, drop_f = _maybe_trim_frozen_source(
                        src_v, src_a, continuation.overlap_frames, f"window {idx}"
                    )
                    if drop_f > 0:
                        drop_lat = int(last_video_latent.shape[2]) - int(src_v.shape[2])
                        drop_v = drop_f * fps_mult
                        if acc_frames is not None and len(acc_frames) > drop_v:
                            acc_frames = acc_frames[:-drop_v]
                            acc_frame_count = len(acc_frames)
                        if match_luma_enabled and acc_frames is not None and len(acc_frames) > 0:
                            prev_tail_frames = acc_frames[-12:].copy()
                        if acc_audio is not None:
                            drop_samples = round(drop_f / FPS * SAMPLE_RATE)
                            if acc_audio.shape[1] > drop_samples:
                                acc_audio = acc_audio[:, :-drop_samples]
                        if (
                            full_video_latent is not None
                            and drop_lat > 0
                            and int(full_video_latent.shape[2]) > drop_lat
                        ):
                            full_video_latent = full_video_latent[:, :, :-drop_lat].contiguous()
                            if full_audio_latent is not None:
                                drop_at = round(drop_f / FPS * extend.AUDIO_LATENTS_PER_SECOND)
                                if full_audio_latent.shape[-1] > drop_at:
                                    full_audio_latent = full_audio_latent[..., :-drop_at].contiguous()
                            window_specs = extend._trim_window_specs(
                                window_specs, int(full_video_latent.shape[2])
                            )
                tail_guide = extend.slice_tail(src_v, src_a, continuation.overlap_frames)
                guide_latents = (
                    [tail_guide, deferred_end_head]
                    if ((continuation.is_bridge or continuation.is_loop) and is_last and deferred_end_head is not None)
                    else tail_guide
                )
                engine.first_frame = None
                engine.last_frame = deferred_last if is_last else None
            vh = (_st.video_hires.settings if (_st := get_run_state(p)) is not None else None)
            vh_draft = (_st.video_hires.draft_size if (_st := get_run_state(p)) is not None else None)
            if continuation.pin_end_overlap:
                if is_backward:
                    win_pin_end_guide = guide_latents
                    guide_latents = None
                elif (continuation.is_bridge or continuation.is_loop) and is_last and deferred_end_head is not None:
                    win_pin_end_guide = deferred_end_head
                    guide_latents = [tail_guide]
            # Clear any Window 1 Guide so it does not re-pin over subsequent continuation overlaps.
            _set_engine_guide(engine, None)
            engine.set_guide_latents(guide_latents)
            engine.set_capture_latents(True)
            has_first = engine.first_frame is not None
            has_last = engine.last_frame is not None
            c_key = (win_prompt_text, has_first, has_last)
            if c_key not in cond_cache:
                _preencode_remaining_prompts(idx)
            cur_c = cond_cache[c_key]
            if getattr(p, "cfg_scale", 1.0) != 1.0:
                uc_key = (neg_prompt_text, has_first, has_last)
                if uc_key not in uc_cache:
                    _preencode_remaining_prompts(idx)
                cur_uc = uc_cache.get(uc_key, cur_uc)
            win_saved_vh = None
            if vh is not None and vh_draft is not None:
                draft_w, draft_h = vh_draft
                win_saved_vh = video_hires.prepare_stage1_state(engine, p, draft_w, draft_h)
                if win_pin_end_guide is not None:
                    if is_backward:
                        win_saved_vh["guide_latents"] = win_pin_end_guide
                    elif guide_latents:
                        win_saved_vh["guide_latents"] = [guide_latents[0], win_pin_end_guide]
                shape = engine.prepare(request.frames, draft_w, draft_h, win_seed)
                upscaler_path, regen_lora = ensure_run_state(p).video_hires.files
                engine.stage2_hook = video_hires.make_stage2_hook(
                    p, request, vh,
                    draft_w=draft_w, draft_h=draft_h,
                    upscaler_path=upscaler_path, regen_lora=regen_lora,
                    seed=win_seed, saved_state=win_saved_vh,
                    setup_attention_fn=set_sparse_attention,
                    reserve_video_fn=reserve_video or (lambda _p: None),
                    reserve_low_rank_fn=(_st.reserve_low_rank_fn if (_st := get_run_state(p)) is not None else None),
                    base_unet=base_unet,
                    cond_override=(cur_c, cur_uc, orig_kwargs.get("image_conditioning")),
                )
            else:
                shape = engine.prepare(request.frames, request.width, request.height, win_seed)
            win_end_pinned = False
            if win_pin_end_guide is not None:
                stage1_end_guide = (
                    video_hires.downsample_guide_latents(win_pin_end_guide, vh_draft[1] // 16, vh_draft[0] // 16)
                    if (vh is not None and vh_draft is not None)
                    else win_pin_end_guide
                )
                win_end_pinned = sampling_setup.apply_end_overlap_pin(p, engine, continuation, stage1_end_guide)
            # prepare() creates a fresh Generation object, so re-apply attention and VRAM reserve per window.
            set_sparse_attention(p)
            if reserve_video is not None:
                reserve_video(p)
            win_rng = build_window_rng(p, shape, win_seed)
            win_noise = win_rng.next().to(device=orig_x.device, dtype=orig_x.dtype)
            if win_end_pinned and getattr(engine, "generation", None) is not None:
                _gen = engine.generation
                win_noise = sampler_hooks.mask_noise_for_pin(
                    _gen.shapes,
                    win_noise,
                    _gen.pinned_video,
                    _gen.video_denoise_mask,
                    device=orig_x.device,
                    dtype=orig_x.dtype,
                    pinned_audio=_gen.pinned_audio,
                    audio_mask=_gen.audio_denoise_mask,
                    audio_scale=_gen.audio_scale,
                )
            p_win = copy.copy(p)
            p_win.prompt = win_prompt
            p_win.seeds = [win_seed]
            p_win.rng = win_rng
            p_win.modified_noise = win_noise
            call_args, call_kwargs = _build_window_sampler_call(
                is_img2img, orig_args, orig_kwargs, p_win, win_noise, cur_c, cur_uc
            )

            direction_tag = (
                " loop"
                if continuation.is_loop
                else (" bridge" if continuation.is_bridge else (" backward" if is_backward else ""))
            )
            print(f"[MiniMax H3] Continuation{direction_tag} window {idx + 1}/{continuation.windows}: "
                  f"seed {win_seed}, overlap {continuation.overlap_frames}f")
            from .native import oom_recovery

            def _re_reserve(_attempt: int) -> None:
                nonlocal win_rng, win_noise, call_args, call_kwargs
                if reserve_video is not None:
                    reserve_video(p)
                win_rng = build_window_rng(p, shape, win_seed)
                win_noise = win_rng.next().to(device=orig_x.device, dtype=orig_x.dtype)
                if win_end_pinned and getattr(engine, "generation", None) is not None:
                    _gen = engine.generation
                    win_noise = sampler_hooks.mask_noise_for_pin(
                        _gen.shapes,
                        win_noise,
                        _gen.pinned_video,
                        _gen.video_denoise_mask,
                        device=orig_x.device,
                        dtype=orig_x.dtype,
                        pinned_audio=_gen.pinned_audio,
                        audio_mask=_gen.audio_denoise_mask,
                        audio_scale=_gen.audio_scale,
                    )
                p_win.rng = win_rng
                p_win.modified_noise = win_noise
                call_args, call_kwargs = _build_window_sampler_call(
                    is_img2img, orig_args, orig_kwargs, p_win, win_noise, cur_c, cur_uc
                )

            def _sample():
                patches.begin_sampling()
                try:
                    return sample_fn(*call_args, **call_kwargs)
                finally:
                    patches.end_sampling()

            with h3_progress.stage(f"Window {idx + 1}/{continuation.windows}"):
                samples = oom_recovery.run_window_stage("continuation_window", _sample, on_retry=_re_reserve)
                if is_interrupted():
                    was_interrupted = True
                    if win_end_pinned:
                        sampling_setup.clear_end_overlap_pin(p)
                    if win_saved_vh is not None:
                        video_hires.restore_full_res_state(engine, win_saved_vh)
                        ensure_run_state(p).video_hires.saved_full_res = None
                    if hasattr(engine, "stage2_hook"):
                        engine.stage2_hook = None
                    print(f"[MiniMax H3] Continuation stopped after {completed}/{continuation.windows} windows.")
                    break
                desmear = (_st.desmear.settings if (_st := get_run_state(p)) is not None else None)
                desmear_model = (_st.desmear.model_path if (_st := get_run_state(p)) is not None else None)
                if win_saved_vh is None and desmear is not None and desmear.active and desmear_model:
                    import torch as _torch

                    from . import temporal_desmear

                    orig_gen = engine.generation
                    orig_v, orig_a = orig_gen.shapes.unpack(samples[:1].float())
                    orig_v_cpu = orig_v.detach().cpu().float()
                    orig_a_cpu = (orig_a / orig_gen.audio_scale).detach().cpu().float()
                    repaired_v, holds = temporal_desmear.desmear_latent(
                        orig_v_cpu,
                        orig_a_cpu if request.include_audio else None,
                        p=p,
                        engine=engine,
                        settings=desmear,
                        model_path=desmear_model,
                        width=request.width,
                        height=request.height,
                        seed=win_seed,
                        cur_c=cur_c,
                        cur_uc=cur_uc,
                        image_cond=orig_kwargs.get("image_conditioning"),
                        setup_attention_fn=set_sparse_attention,
                        reserve_video_fn=reserve_video or (lambda _p: None),
                        reserve_low_rank_fn=(_st.reserve_low_rank_fn if (_st := get_run_state(p)) is not None else None),
                        init_dev=samples.device,
                        init_dtype=samples.dtype,
                    )
                    if holds is not None:
                        temporal_desmear.prepare_hold_decode(
                            engine, holds, request.width, request.height, win_seed,
                            orig_video_latent=orig_v_cpu,
                            orig_audio_latent=orig_a_cpu,
                            include_audio=request.include_audio,
                            output_fps_multiplier=fps_mult,
                        )
                        zeros_a = _torch.zeros(engine.generation.shapes.audio, dtype=_torch.float32)
                        samples = engine.generation.shapes.pack(repaired_v, zeros_a).to(device=samples.device, dtype=samples.dtype)
                    elif fps_mult > 1:
                        engine.generation.output_fps_multiplier = fps_mult
                engine.decode_first_stage(samples)
                if win_end_pinned:
                    sampling_setup.clear_end_overlap_pin(p)
            if win_saved_vh is not None:
                ensure_run_state(p).video_hires.saved_full_res = None
            gen = engine.generation
            if is_interrupted() or gen.frames is None:
                was_interrupted = True
                print(f"[MiniMax H3] Continuation stopped after {completed}/{continuation.windows} windows.")
                break
            win_frames = frames_to_uint8(gen.frames)
            win_audio = waveform_to_numpy(gen.waveform) if request.include_audio else None
            gen.frames = None
            gen.waveform = None
            gen.pinned_audio = None
            if match_luma_enabled:
                from . import seam_color

                ov_v = continuation.overlap_frames * fps_mult
                decay_n = 12 * fps_mult
                if not is_backward and prev_tail_frames is not None and len(win_frames) > ov_v:
                    win_frames = win_frames.copy()
                    win_frames[ov_v:] = seam_color.correct_seam_color(
                        prev_tail_frames, win_frames[ov_v:], decay_frames=decay_n
                    )
                elif is_backward and acc_frames is not None and len(acc_frames) > 0 and len(win_frames) > ov_v:
                    end_pos = len(win_frames) - ov_v
                    win_frames = win_frames.copy()
                    win_frames[:end_pos] = seam_color.correct_seam_color(
                        acc_frames[:12], win_frames[:end_pos], decay_frames=decay_n, reverse=True
                    )
                if not is_backward and len(win_frames) > 0:
                    prev_tail_frames = win_frames[-12:].copy()
            if stream_blender is not None:
                stream_blender.push_next(win_frames)
                acc_frame_count = stream_blender.total_frames
                acc_audio = _append_window_audio(
                    acc_audio, win_audio, continuation.overlap_frames, continuation.crossfade_frames
                )
            elif (
                not is_backward
                and not continuation.auto_trim_frozen_tail
                and (non_stream_blender is not None or _is_valid_uint8_frames(acc_frames))
            ):
                if non_stream_blender is None:
                    non_stream_blender = _ForwardFrameBlender(
                        lambda chunk: non_stream_chunks.append(chunk.copy()),
                        overlap_frames=continuation.overlap_frames * fps_mult,
                        crossfade_frames=continuation.crossfade_frames * fps_mult,
                    )
                    non_stream_blender.push_first(acc_frames)
                    acc_frames = None
                    first_frames = None
                non_stream_blender.push_next(win_frames)
                acc_frame_count = non_stream_blender.total_frames
                acc_audio = _append_window_audio(
                    acc_audio, win_audio, continuation.overlap_frames, continuation.crossfade_frames
                )
            else:
                blend_fn = extend.prepend_window if is_backward else extend.append_window
                acc_frames, acc_audio = blend_fn(
                    acc_frames, acc_audio, win_frames, win_audio,
                    overlap_frames=continuation.overlap_frames,
                    crossfade_frames=continuation.crossfade_frames,
                    fps_multiplier=fps_mult,
                )
                acc_frame_count = len(acc_frames)
            last_video_latent, last_audio_latent = gen.video_latent, gen.audio_latent
            completed += 1
            # Release per-window intermediates before the next window loads models.
            samples = None
            win_noise = None
            call_args = None
            call_kwargs = None
            p_win = None
            win_frames = None
            win_audio = None
            try:
                import torch as _torch

                if _torch.cuda.is_available():
                    _torch.cuda.empty_cache()
            except Exception:
                pass
            if last_video_latent is not None:
                win_spec = [
                    extend.window_spec_entry(
                        0, int(last_video_latent.shape[2]),
                        overlap_frames=(0 if is_backward else continuation.overlap_frames),
                        prompt=win_prompt,
                        seed=win_seed,
                    )
                ]
                full_video_latent, full_audio_latent, window_specs = extend.stitch_latent_and_specs(
                    full_video_latent, full_audio_latent, window_specs,
                    last_video_latent, last_audio_latent, win_spec,
                    overlap_frames=continuation.overlap_frames, prepend=is_backward,
                )
                trailing_ov = (
                    continuation.overlap_frames
                    if ((continuation.is_bridge or continuation.is_loop) and is_last and deferred_end_head is not None)
                    else 0
                )
                last_running_total = prev_total_frames + max(
                    0, acc_frame_count // fps_mult - (continuation.overlap_frames if cont_source else 0) - trailing_ov
                )
                extend.save_single_window_checkpoint(
                    checkpoint_path, last_video_latent, last_audio_latent,
                    width=request.width, height=request.height,
                    prompt=win_prompt, seed=win_seed, reference_prompt=prompts[0],
                    frames=request.frames, previous_video=prev_video_path,
                    window_index=base_window_index + completed, total_frames=last_running_total,
                    direction=continuation.direction,
                )
                if (
                    save_full_enabled
                    and full_video_latent is not None
                    and completed > 1
                    and not is_last
                    and completed % FULL_CHECKPOINT_INTERVAL == 0
                ):
                    extend.save_full_clip_checkpoint(
                        full_checkpoint_path, full_video_latent, full_audio_latent,
                        width=request.width, height=request.height, seed=win_seed,
                        window_specs=window_specs, previous_video=stream_full_prev_video,
                        window_index=base_window_index + completed, total_frames=last_running_total,
                        direction=continuation.direction,
                    )
                    last_full_saved_completed = completed
                    last_full_saved_prev_video = stream_full_prev_video

        if non_stream_blender is not None:
            import numpy as np

            non_stream_blender.flush()
            acc_frames = (
                non_stream_chunks[0]
                if len(non_stream_chunks) == 1
                else np.concatenate(non_stream_chunks, axis=0)
            )
            non_stream_chunks.clear()

        if stream_blender is not None and writer is not None and stream_target is not None:
            stream_blender.flush()
            writer.finalize(
                stream_target,
                audio=acc_audio,
                sample_rate=SAMPLE_RATE,
                metadata=stream_infotext,
            )
            stream_wrote_video = True
            stream_written_frames = int(getattr(writer, "frame_count", 0) or stream_blender.emitted_frames)

        if save_full_enabled and full_video_latent is not None and completed > 1:
            desired_full_prev_video = stream_full_prev_video if stream_wrote_video else prev_video_path
            if (
                last_full_saved_completed != completed
                or last_full_saved_prev_video != desired_full_prev_video
            ):
                extend.save_full_clip_checkpoint(
                    full_checkpoint_path, full_video_latent, full_audio_latent,
                    width=request.width, height=request.height, seed=base_seed + completed - 1,
                    window_specs=window_specs, previous_video=desired_full_prev_video,
                    window_index=base_window_index + completed, total_frames=last_running_total,
                    direction=continuation.direction,
                )
                last_full_saved_completed = completed
                last_full_saved_prev_video = desired_full_prev_video
            wrote_final_full = bool(stream_wrote_video and last_full_saved_completed == completed)
    except BaseException:
        if writer is not None and not stream_wrote_video:
            writer.abort()
        if (
            save_full_enabled
            and full_video_latent is not None
            and completed > 1
            and last_full_saved_completed != completed
        ):
            try:
                extend.save_full_clip_checkpoint(
                    full_checkpoint_path, full_video_latent, full_audio_latent,
                    width=request.width, height=request.height, seed=base_seed + completed - 1,
                    window_specs=window_specs, previous_video=prev_video_path,
                    window_index=base_window_index + completed, total_frames=last_running_total,
                    direction=continuation.direction,
                )
            except Exception:
                pass
        raise
    finally:
        p.prompt = orig_prompt
        p.seeds = orig_seeds
        p.rng = orig_rng
        ensure_run_state(p).continuation.deferred_last = None
        ensure_run_state(p).continuation.deferred_first = None
        ensure_run_state(p).continuation.end_head = None
        if base_unet is not None:
            engine.forge_objects.unet = base_unet
        if hasattr(engine, "stage2_hook"):
            engine.stage2_hook = None
        if orig_guide is not None:
            _set_engine_guide(engine, orig_guide)
        try:
            from .native import progress as _h3_progress

            _h3_progress.set_stage(None)
        except Exception:
            pass
        try:
            from . import detail

            detail.clear_lora_cache()
        except Exception:
            pass

    ensure_run_state(p).continuation.full_result = (full_video_latent, full_audio_latent, window_specs)
    if stream_result is not None:
        if stream_wrote_video and stream_target is not None:
            stream_result["wrote_video"] = True
            stream_result["output_path"] = stream_target
            stream_result["total_frames"] = int(stream_written_frames)
            stream_result["wrote_final_full"] = bool(wrote_final_full)
        else:
            stream_result["wrote_video"] = False
            stream_result["wrote_final_full"] = False
    return (acc_frames, acc_audio, last_video_latent, last_audio_latent,
            completed, base_seed + completed - 1, was_interrupted)


def _temp_sibling(output_path, label: str) -> Path:
    stem = Path(output_path).stem
    return Path(output_path).with_name(f".{stem}-{secrets.token_hex(4)}-{label}.mp4")


def _can_xfade(total_a: int, total_b: int, blend: int) -> bool:
    fade = blend / FPS
    return blend > 0 and total_a / FPS > fade and total_b / FPS > fade


def _slice_bridge_segment(frames, audio, overlap: int, overlap_samples: int):
    if len(frames) <= 2 * overlap:
        raise H3Error(
            f"Bridge video ({len(frames)} frames) is not longer than twice the {overlap}-frame overlap."
        )
    export_frames = frames[overlap:len(frames) - overlap]
    export_audio = audio
    if audio is not None:
        if audio.shape[1] <= 2 * overlap_samples:
            raise H3Error(
                f"Bridge audio ({audio.shape[1]} samples) is not longer than twice the {overlap}-frame overlap "
                f"({2 * overlap_samples} samples)."
            )
        export_audio = audio[:, overlap_samples:audio.shape[1] - overlap_samples]
    return export_frames, export_audio


def _slice_single_segment(frames, audio, overlap: int, overlap_samples: int, is_backward: bool):
    if len(frames) <= overlap:
        raise H3Error(f"Continuation video ({len(frames)} frames) is not longer than the {overlap}-frame overlap.")
    export_frames = frames[:-overlap] if is_backward else frames[overlap:]
    export_audio = audio
    if audio is not None:
        if audio.shape[1] <= overlap_samples:
            raise H3Error(
                f"Continuation audio ({audio.shape[1]} samples) is not longer than the {overlap}-frame overlap "
                f"({overlap_samples} samples)."
            )
        export_audio = audio[:, :-overlap_samples] if is_backward else audio[:, overlap_samples:]
    return export_frames, export_audio


def _apply_single_window_seam_color(
    frames,
    *,
    overlap_v: int,
    mult: int,
    is_backward: bool,
    is_bridge: bool,
    is_loop: bool,
    prev_video_path: str,
    end_video_path: str,
    ffmpeg: str,
):
    from . import media as _media
    from . import seam_color

    if frames is None or len(frames) <= overlap_v:
        return frames
    decay_n = 12 * max(1, int(mult))
    out = frames.copy()
    if is_bridge:
        if prev_video_path and len(out) > 2 * overlap_v:
            tail_ref = _media.read_boundary_frames(prev_video_path, 4, which="tail", ffmpeg=ffmpeg)
            if tail_ref is not None:
                out[overlap_v : len(out) - overlap_v] = seam_color.correct_seam_color(
                    tail_ref, out[overlap_v : len(out) - overlap_v], decay_frames=decay_n
                )
        if end_video_path and len(out) > 2 * overlap_v:
            head_ref = _media.read_boundary_frames(end_video_path, 4, which="head", ffmpeg=ffmpeg)
            if head_ref is not None:
                out[overlap_v : len(out) - overlap_v] = seam_color.correct_seam_color(
                    head_ref, out[overlap_v : len(out) - overlap_v], decay_frames=decay_n, reverse=True
                )
        return out
    if is_loop:
        return out
    if is_backward and prev_video_path:
        head_ref = _media.read_boundary_frames(prev_video_path, 4, which="head", ffmpeg=ffmpeg)
        if head_ref is not None:
            end_pos = len(out) - overlap_v
            out[:end_pos] = seam_color.correct_seam_color(
                head_ref, out[:end_pos], decay_frames=decay_n, reverse=True
            )
        return out
    if not is_backward and prev_video_path:
        tail_ref = _media.read_boundary_frames(prev_video_path, 4, which="tail", ffmpeg=ffmpeg)
        if tail_ref is not None:
            out[overlap_v:] = seam_color.correct_seam_color(
                tail_ref, out[overlap_v:], decay_frames=decay_n
            )
        return out
    return out


def _audio_blend_cap_samples(blend_frames: int) -> int:
    from .contracts import MAX_AUDIO_CROSSFADE_SECONDS

    if blend_frames <= 0:
        return 0
    return round(min(blend_frames / float(FPS), MAX_AUDIO_CROSSFADE_SECONDS) * SAMPLE_RATE)


def _prepare_lossless_stitch_wav(
    target_video: Path,
    stitched_pcm,
    *,
    expected_samples: int,
    save_sidecar: bool,
) -> tuple[Path, bool]:
    """Write stitched PCM either to its final `.h3audio.wav` sidecar or a temp sibling WAV."""
    from . import audio_seam

    if save_sidecar:
        wav_path = audio_seam.save_audio_sidecar(stitched_pcm, target_video, expected_samples=expected_samples)
        return wav_path, False
    tmp_wav = _temp_sibling(target_video, "audio-tmp").with_suffix(".wav")
    saved = audio_seam.save_audio_sidecar(stitched_pcm, tmp_wav, expected_samples=expected_samples)
    return saved, True


def _maybe_save_segment_sidecar(audio, video_path: str | Path, frames_count: int, save_enabled: bool) -> None:
    if not save_enabled or audio is None or frames_count <= 0:
        return
    from . import audio_seam

    if not audio_seam.lossless_audio_sidecar_enabled():
        return
    try:
        audio_seam.save_audio_sidecar(audio, video_path, expected_samples=round(frames_count / float(FPS) * SAMPLE_RATE))
    except Exception:
        pass


def _stitch_bridge(output_path, frames, audio, export_frames, overlap, blend, overlap_samples, blend_samples,
                   prev_video_path, prev_total_frames, end_video_path, end_total_frames,
                   *, info_text, cancelled, processed, ffmpeg, export_video_fn, stitch_videos_fn,
                   fps: int = FPS, prev_audio_source_path: str = "", save_sidecar: bool = False):
    from . import audio_seam
    from . import media as _media

    mult = max(1, int(fps or FPS) // FPS)
    fps_kw = {"fps": fps} if fps != FPS else {}
    overlap_v = overlap * mult
    export_base_frames = len(export_frames) // mult
    stitched_target = Path(output_path).with_name(Path(output_path).stem + "-stitched.mp4")
    can_start = bool(prev_video_path) and _can_xfade(prev_total_frames, export_base_frames, blend)
    can_end = bool(end_video_path) and _can_xfade(end_total_frames, export_base_frames, blend)
    b_start = blend if can_start else 0
    b_end = blend if can_end else 0
    bs_start = blend_samples if can_start else 0
    bs_end = blend_samples if can_end else 0
    if blend > 0 and ((prev_video_path and not can_start) or (end_video_path and not can_end)):
        processed.comments += "H3 bridge stitch skipped crossfade on a short seam; used clean cut instead.\n"

    use_smart = audio_seam.smart_audio_seam_enabled()
    use_sidecar = audio_seam.lossless_audio_sidecar_enabled()
    ext_wav_path = None
    ext_wav_is_temp = False
    stitch_ext_kw: dict = {}

    if (
        audio is not None
        and stitch_videos_fn is _media.stitch_videos
        and (use_smart or use_sidecar)
    ):
        prev_pcm = None
        end_pcm = None
        if prev_video_path:
            prev_pcm, _ = audio_seam.load_or_decode_audio(
                prev_audio_source_path or prev_video_path,
                expected_samples=round(prev_total_frames / float(FPS) * SAMPLE_RATE),
                ffmpeg=ffmpeg,
            )
        if end_video_path:
            end_pcm, _ = audio_seam.load_or_decode_audio(
                end_video_path,
                expected_samples=round(end_total_frames / float(FPS) * SAMPLE_RATE),
                ffmpeg=ffmpeg,
            )
        if (not prev_video_path or prev_pcm is not None) and (not end_video_path or end_pcm is not None):
            cur_pcm = audio
            if prev_pcm is not None:
                cur_pcm = audio_seam.smart_weld_append(
                    prev_pcm,
                    cur_pcm,
                    overlap_samples,
                    _audio_blend_cap_samples(b_start),
                    gain_match=use_smart,
                    smart_weld=use_smart,
                )
            if end_pcm is not None:
                cur_pcm = audio_seam.smart_weld_prepend(
                    cur_pcm,
                    end_pcm,
                    overlap_samples,
                    _audio_blend_cap_samples(b_end),
                    gain_match=use_smart,
                    smart_weld=use_smart,
                )
            total_expected_f = (
                (prev_total_frames if prev_video_path else 0)
                + export_base_frames
                + (end_total_frames if end_video_path else 0)
            )
            ext_wav_path, ext_wav_is_temp = _prepare_lossless_stitch_wav(
                stitched_target,
                cur_pcm,
                expected_samples=round(total_expected_f / float(FPS) * SAMPLE_RATE),
                save_sidecar=bool(save_sidecar and use_sidecar),
            )
            stitch_ext_kw = {"external_audio_wav": ext_wav_path}

    blend_tmp = None
    mid_tmp = None
    try:
        if b_start > 0 or b_end > 0:
            blend_frames = frames[overlap_v - b_start * mult:len(frames) - overlap_v + b_end * mult]
            blend_audio = None
            if audio is not None:
                start_s = overlap_samples - bs_start
                end_s = audio.shape[1] - overlap_samples + bs_end
                if start_s < 0 or end_s <= start_s:
                    raise H3Error("Bridge audio is too short to crossfade across the overlap seams.")
                blend_audio = audio[:, start_s:end_s]
            blend_tmp = _temp_sibling(output_path, "bridge-blend")
            export_video_fn(
                blend_frames, blend_audio, blend_tmp, ffmpeg=ffmpeg, infotext=info_text, cancelled=cancelled, **fps_kw
            )
            bridge_in = blend_tmp
        else:
            bridge_in = output_path

        if prev_video_path and end_video_path:
            if stitch_videos_fn is _media.stitch_videos and (b_start > 0 or b_end > 0 or ext_wav_path is not None):
                final_video_path = _media.stitch_three_videos(
                    prev_video_path,
                    bridge_in,
                    end_video_path,
                    stitched_target,
                    crossfade_first=b_start,
                    crossfade_second=b_end,
                    first_frames=prev_total_frames,
                    middle_frames=export_base_frames + b_start + b_end,
                    ffmpeg=ffmpeg,
                    infotext=info_text,
                    cancelled=cancelled,
                    **fps_kw,
                    **stitch_ext_kw,
                )
            else:
                mid_tmp = _temp_sibling(output_path, "bridge-mid")
                stitch_videos_fn(
                    prev_video_path, bridge_in, mid_tmp,
                    crossfade_frames=b_start, first_frames=prev_total_frames,
                    ffmpeg=ffmpeg, infotext=info_text, cancelled=cancelled, **fps_kw,
                )
                final_video_path = stitch_videos_fn(
                    mid_tmp, end_video_path, stitched_target,
                    crossfade_frames=b_end, first_frames=prev_total_frames + export_base_frames + b_end,
                    ffmpeg=ffmpeg, infotext=info_text, cancelled=cancelled, **fps_kw,
                )
            total_frames = prev_total_frames + export_base_frames + end_total_frames
            stitched_prev = prev_video_path
        elif prev_video_path:
            final_video_path = stitch_videos_fn(
                prev_video_path, bridge_in, stitched_target,
                crossfade_frames=b_start, first_frames=prev_total_frames,
                ffmpeg=ffmpeg, infotext=info_text, cancelled=cancelled, **fps_kw,
                **stitch_ext_kw,
            )
            total_frames = prev_total_frames + export_base_frames
            stitched_prev = prev_video_path
        else:
            final_video_path = stitch_videos_fn(
                bridge_in, end_video_path, stitched_target,
                crossfade_frames=b_end, first_frames=export_base_frames + b_end,
                ffmpeg=ffmpeg, infotext=info_text, cancelled=cancelled, **fps_kw,
                **stitch_ext_kw,
            )
            total_frames = export_base_frames + end_total_frames
            stitched_prev = ""
    finally:
        unlink_quiet(blend_tmp, mid_tmp)
        if ext_wav_is_temp and ext_wav_path is not None:
            unlink_quiet(ext_wav_path)
    processed.comments += f"H3 stitched bridge continuation saved to {final_video_path}\n"
    return final_video_path, total_frames, stitched_prev


def export_and_stitch_continuation(output, frames, audio, continuation, prev_video_path,
                                   prev_total_frames, info_text, cancelled, processed,
                                   end_video_path: str = "", end_total_frames: int = 0,
                                   bridge_completed: bool = True, *,
                                   ffmpeg: str, export_video_fn, stitch_videos_fn,
                                   fps: int = FPS, source_frames: int = 0,
                                   prev_audio_source_path: str = ""):
    """Trim overlap(s), export the new segment, and optionally stitch with validated Start/End MP4s."""
    from . import audio_seam
    from . import media as _media

    out_fps = max(1, int(fps or FPS))
    mult = max(1, out_fps // FPS)
    fps_kw = {"fps": out_fps} if out_fps != FPS else {}
    overlap = continuation.overlap_frames
    overlap_v = overlap * mult
    blend = max(0, min(continuation.crossfade_frames, overlap))
    blend_v = blend * mult
    overlap_samples = extend.overlap_audio_samples(overlap)
    blend_samples = round(blend / FPS * SAMPLE_RATE)
    is_loop = bool(continuation.is_loop and bridge_completed)
    is_bridge = bool(continuation.is_bridge and bridge_completed)
    is_backward = continuation.is_backward
    save_sidecar = bool(getattr(continuation, "save_latent", False)) and audio_seam.lossless_audio_sidecar_enabled()
    use_smart = audio_seam.smart_audio_seam_enabled()

    if (
        getattr(continuation, "match_luma", False)
        and continuation.stitch_previous
        and stitch_videos_fn is _media.stitch_videos
        and (prev_video_path or end_video_path)
    ):
        frames = _apply_single_window_seam_color(
            frames,
            overlap_v=overlap_v,
            mult=mult,
            is_backward=is_backward,
            is_bridge=is_bridge,
            is_loop=is_loop,
            prev_video_path=prev_video_path,
            end_video_path=end_video_path,
            ffmpeg=ffmpeg,
        )

    if is_loop:
        if 0 < int(source_frames) <= overlap:
            if len(frames) <= overlap_v:
                raise H3Error("Loop generation is too short to trim the trailing overlap.")
            export_frames = frames[:-overlap_v]
            export_audio = None
            if audio is not None:
                if audio.shape[1] <= overlap_samples:
                    raise H3Error("Loop audio is too short to trim the trailing overlap.")
                export_audio = audio[:, :-overlap_samples]
            if blend > 0:
                import numpy as np

                b_v = min(blend_v, overlap_v, len(frames) - overlap_v)
                if b_v > 0:
                    export_frames = np.array(frames[:-overlap_v], copy=True)
                    tail_start = len(frames) - overlap_v
                    extend._mix_video_seam(
                        frames[tail_start : tail_start + b_v],
                        frames[:b_v],
                        out=export_frames[:b_v],
                    )
                if audio is not None:
                    b_samples = min(_audio_blend_cap_samples(blend), overlap_samples, audio.shape[1] - overlap_samples)
                    if b_samples > 0:
                        if use_smart:
                            export_audio = audio_seam.smart_weld_wrap_inplace(
                                audio, overlap_samples, b_samples, gain_match=True, smart_weld=True
                            )
                        else:
                            export_audio = np.array(audio[:, :-overlap_samples], dtype=np.float32, copy=True)
                            tail_a_start = audio.shape[1] - overlap_samples
                            export_audio[:, :b_samples] = extend._mix_audio_seam(
                                audio[:, tail_a_start : tail_a_start + b_samples].astype(np.float32, copy=False),
                                audio[:, :b_samples].astype(np.float32, copy=False),
                            )
            output_path = export_video_fn(
                export_frames, export_audio, output, ffmpeg=ffmpeg, infotext=info_text, cancelled=cancelled, **fps_kw
            )
            total_frames = len(export_frames) // mult
            _maybe_save_segment_sidecar(export_audio, output_path, total_frames, save_sidecar)
            processed.comments += f"H3 seamless latent loop saved to {output_path} ({total_frames}f)\n"
            return output_path, output_path, export_frames, export_audio, total_frames, ""
        export_frames, export_audio = _slice_bridge_segment(frames, audio, overlap_v, overlap_samples)
        output_path = export_video_fn(
            export_frames, export_audio, output, ffmpeg=ffmpeg, infotext=info_text, cancelled=cancelled, **fps_kw
        )
        export_base_frames = len(export_frames) // mult
        _maybe_save_segment_sidecar(export_audio, output_path, export_base_frames, save_sidecar)
        final_video_path = output_path
        total_frames = export_base_frames
        stitched_prev = ""
        if continuation.stitch_previous and prev_video_path:
            loop_target = Path(output_path).with_name(Path(output_path).stem + "-loop.mp4")
            b = blend if _can_xfade(prev_total_frames, export_base_frames, blend) else 0
            stitched_ok = False
            ext_wav_path = None
            ext_wav_is_temp = False
            stitch_ext_kw: dict = {}
            if audio is not None and stitch_videos_fn is _media.stitch_videos and (use_smart or save_sidecar):
                prev_pcm, _ = audio_seam.load_or_decode_audio(
                    prev_audio_source_path or prev_video_path,
                    expected_samples=round(prev_total_frames / float(FPS) * SAMPLE_RATE),
                    ffmpeg=ffmpeg,
                )
                if prev_pcm is not None:
                    loop_pcm = audio_seam.smart_weld_loop(
                        prev_pcm,
                        audio,
                        overlap_samples,
                        _audio_blend_cap_samples(b),
                        target_samples=round((prev_total_frames + export_base_frames) / float(FPS) * SAMPLE_RATE),
                        gain_match=use_smart,
                        smart_weld=use_smart,
                    )
                    ext_wav_path, ext_wav_is_temp = _prepare_lossless_stitch_wav(
                        loop_target,
                        loop_pcm,
                        expected_samples=round((prev_total_frames + export_base_frames) / float(FPS) * SAMPLE_RATE),
                        save_sidecar=save_sidecar,
                    )
                    stitch_ext_kw = {"external_audio_wav": ext_wav_path}
            if b > 0:
                b_v = b * mult
                b_samples = round(b / FPS * SAMPLE_RATE)
                use_dual_loop_stitch = (
                    stitch_videos_fn is _media.stitch_videos
                    and prev_total_frames > 2 * b
                    and export_base_frames > b
                    and len(frames) >= len(frames) - overlap_v + b_v
                )
                blend_end = (len(frames) - overlap_v + b_v) if use_dual_loop_stitch else (len(frames) - overlap_v)
                blend_frames = frames[overlap_v - b_v : blend_end]
                blend_audio = None
                if audio is not None:
                    a_tail_trim = overlap_samples - b_samples if use_dual_loop_stitch else overlap_samples
                    if audio.shape[1] <= overlap_samples - b_samples + a_tail_trim:
                        raise H3Error("Loop audio is too short to crossfade across the overlap seam.")
                    blend_audio = audio[:, overlap_samples - b_samples : audio.shape[1] - a_tail_trim]
                blend_tmp = _temp_sibling(output_path, "blend")
                try:
                    export_video_fn(
                        blend_frames, blend_audio, blend_tmp,
                        ffmpeg=ffmpeg, infotext=info_text, cancelled=cancelled, **fps_kw,
                    )
                    if use_dual_loop_stitch:
                        try:
                            final_video_path = _media.stitch_loop_videos(
                                prev_video_path,
                                blend_tmp,
                                loop_target,
                                crossfade_frames=b,
                                first_frames=prev_total_frames,
                                bridge_frames=export_base_frames,
                                ffmpeg=ffmpeg,
                                infotext=info_text,
                                cancelled=cancelled,
                                **fps_kw,
                                **stitch_ext_kw,
                            )
                            stitched_ok = True
                        except GenerationCancelled:
                            raise
                        except H3Error as dual_exc:
                            msg = (
                                f"Dual-seam loop stitch failed ({dual_exc}); "
                                "falling back to single-seam crossfade stitch."
                            )
                            print(f"[MiniMax H3] {msg}")
                            processed.comments += f"H3 warning: {msg}\n"
                            single_frames = frames[overlap_v - b_v : len(frames) - overlap_v]
                            single_audio = (
                                audio[:, overlap_samples - b_samples : audio.shape[1] - overlap_samples]
                                if audio is not None
                                else None
                            )
                            export_video_fn(
                                single_frames, single_audio, blend_tmp,
                                ffmpeg=ffmpeg, infotext=info_text, cancelled=cancelled, **fps_kw,
                            )
                    if not stitched_ok:
                        try:
                            final_video_path = stitch_videos_fn(
                                prev_video_path, blend_tmp, loop_target,
                                crossfade_frames=b, first_frames=prev_total_frames,
                                ffmpeg=ffmpeg, infotext=info_text, cancelled=cancelled, **fps_kw,
                                **stitch_ext_kw,
                            )
                            stitched_ok = True
                        except GenerationCancelled:
                            raise
                        except H3Error as xfade_exc:
                            msg = (
                                f"Crossfade loop stitch failed ({xfade_exc}); "
                                "falling back to clean cut stitch."
                            )
                            print(f"[MiniMax H3] {msg}")
                            processed.comments += f"H3 warning: {msg}\n"
                finally:
                    unlink_quiet(blend_tmp)
            if not stitched_ok:
                try:
                    final_video_path = stitch_videos_fn(
                        prev_video_path, output_path, loop_target,
                        crossfade_frames=0, first_frames=prev_total_frames,
                        ffmpeg=ffmpeg, infotext=info_text, cancelled=cancelled, **fps_kw,
                        **stitch_ext_kw,
                    )
                    stitched_ok = True
                    if b == 0 and blend > 0:
                        processed.comments += "H3 loop stitch skipped crossfade (segment too short); used clean cut.\n"
                except GenerationCancelled:
                    raise
                except H3Error as cut_exc:
                    msg = (
                        f"Loop stitch failed ({cut_exc}); "
                        "keeping standalone segment so latents and metadata are still saved."
                    )
                    print(f"[MiniMax H3] {msg}")
                    processed.comments += f"H3 warning: {msg}\n"
                    final_video_path = output_path
            if ext_wav_is_temp and ext_wav_path is not None:
                unlink_quiet(ext_wav_path)
            if stitched_ok:
                total_frames = prev_total_frames + export_base_frames
                stitched_prev = prev_video_path
                processed.comments += f"H3 stitched seamless loop saved to {final_video_path} ({total_frames}f)\n"
        return output_path, final_video_path, export_frames, export_audio, total_frames, stitched_prev

    if is_bridge:
        export_frames, export_audio = _slice_bridge_segment(frames, audio, overlap_v, overlap_samples)
        output_path = export_video_fn(
            export_frames, export_audio, output, ffmpeg=ffmpeg, infotext=info_text, cancelled=cancelled, **fps_kw
        )
        export_base_frames = len(export_frames) // mult
        _maybe_save_segment_sidecar(export_audio, output_path, export_base_frames, save_sidecar)
        final_video_path = output_path
        total_frames = export_base_frames
        stitched_prev = ""
        if continuation.stitch_previous and (prev_video_path or end_video_path):
            final_video_path, total_frames, stitched_prev = _stitch_bridge(
                output_path, frames, audio, export_frames, overlap, blend, overlap_samples, blend_samples,
                prev_video_path, prev_total_frames, end_video_path, end_total_frames,
                info_text=info_text, cancelled=cancelled, processed=processed,
                ffmpeg=ffmpeg, export_video_fn=export_video_fn, stitch_videos_fn=stitch_videos_fn,
                fps=out_fps, prev_audio_source_path=prev_audio_source_path, save_sidecar=save_sidecar,
            )
        return output_path, final_video_path, export_frames, export_audio, total_frames, stitched_prev

    export_frames, export_audio = _slice_single_segment(frames, audio, overlap_v, overlap_samples, is_backward)
    output_path = export_video_fn(
        export_frames, export_audio, output, ffmpeg=ffmpeg, infotext=info_text, cancelled=cancelled, **fps_kw
    )
    final_video_path = output_path
    export_base_frames = len(export_frames) // mult
    _maybe_save_segment_sidecar(export_audio, output_path, export_base_frames, save_sidecar)
    total_frames = export_base_frames
    stitched_prev = ""

    if prev_video_path and continuation.stitch_previous:
        stitched_target = Path(output_path).with_name(Path(output_path).stem + "-stitched.mp4")
        can_xf = _can_xfade(prev_total_frames, export_base_frames, blend)
        b_eff = blend if can_xf else 0
        ext_wav_path = None
        ext_wav_is_temp = False
        stitch_ext_kw: dict = {}
        if audio is not None and stitch_videos_fn is _media.stitch_videos and (use_smart or save_sidecar):
            prev_pcm, _ = audio_seam.load_or_decode_audio(
                prev_audio_source_path or prev_video_path,
                expected_samples=round(prev_total_frames / float(FPS) * SAMPLE_RATE),
                ffmpeg=ffmpeg,
            )
            if prev_pcm is not None:
                a_blend = _audio_blend_cap_samples(b_eff)
                if is_backward:
                    stitched_pcm = audio_seam.smart_weld_prepend(
                        audio, prev_pcm, overlap_samples, a_blend, gain_match=use_smart, smart_weld=use_smart
                    )
                else:
                    stitched_pcm = audio_seam.smart_weld_append(
                        prev_pcm, audio, overlap_samples, a_blend, gain_match=use_smart, smart_weld=use_smart
                    )
                ext_wav_path, ext_wav_is_temp = _prepare_lossless_stitch_wav(
                    stitched_target,
                    stitched_pcm,
                    expected_samples=round((prev_total_frames + export_base_frames) / float(FPS) * SAMPLE_RATE),
                    save_sidecar=save_sidecar,
                )
                stitch_ext_kw = {"external_audio_wav": ext_wav_path}
        try:
            if can_xf:
                if is_backward:
                    blend_frames = frames[:len(frames) - overlap_v + blend_v]
                    blend_audio = None
                    if audio is not None:
                        keep = audio.shape[1] - overlap_samples + blend_samples
                        if keep <= 0:
                            raise H3Error("Continuation audio is too short to crossfade across the overlap seam.")
                        blend_audio = audio[:, :keep]
                else:
                    blend_frames = frames[overlap_v - blend_v:]
                    blend_audio = None
                    if audio is not None:
                        if audio.shape[1] <= overlap_samples - blend_samples:
                            raise H3Error("Continuation audio is too short to crossfade across the overlap seam.")
                        blend_audio = audio[:, overlap_samples - blend_samples:]
                blend_tmp = _temp_sibling(output_path, "blend")
                try:
                    export_video_fn(
                        blend_frames, blend_audio, blend_tmp, ffmpeg=ffmpeg, infotext=info_text, cancelled=cancelled, **fps_kw
                    )
                    first_in = blend_tmp if is_backward else prev_video_path
                    second_in = prev_video_path if is_backward else blend_tmp
                    first_count = (len(blend_frames) // mult) if is_backward else prev_total_frames
                    final_video_path = stitch_videos_fn(
                        first_in, second_in, stitched_target,
                        crossfade_frames=blend, first_frames=first_count,
                        ffmpeg=ffmpeg, infotext=info_text, cancelled=cancelled, **fps_kw,
                        **stitch_ext_kw,
                    )
                finally:
                    unlink_quiet(blend_tmp)
            else:
                first_in = output_path if is_backward else prev_video_path
                second_in = prev_video_path if is_backward else output_path
                first_count = export_base_frames if is_backward else prev_total_frames
                final_video_path = stitch_videos_fn(
                    first_in, second_in, stitched_target,
                    crossfade_frames=0, first_frames=first_count,
                    ffmpeg=ffmpeg, infotext=info_text, cancelled=cancelled, **fps_kw,
                    **stitch_ext_kw,
                )
                if blend > 0:
                    processed.comments += "H3 stitch skipped crossfade (segment too short); used clean cut instead.\n"
        finally:
            if ext_wav_is_temp and ext_wav_path is not None:
                unlink_quiet(ext_wav_path)
        total_frames = prev_total_frames + export_base_frames
        stitched_prev = prev_video_path
        dir_note = " backward" if is_backward else ""
        processed.comments += f"H3 stitched{dir_note} continuation saved to {final_video_path}\n"

    return output_path, final_video_path, export_frames, export_audio, total_frames, stitched_prev
