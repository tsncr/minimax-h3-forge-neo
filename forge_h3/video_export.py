"""Video output naming, continuation window execution, stitching, checkpoints, and sidecars."""

import json
from pathlib import Path

from . import (
    audio_seam,
    clip_naming,
    continuation_runner,
    extend,
    frame_line,
    media,
    recent_latents,
    spot_repair,
    video_hires,
    video_save,
)
from . import upscale as upscale_module
from .contracts import FPS, SAMPLE_RATE, H3Error
from .media import export_video, stitch_videos
from .native.veda import bridge as veda_bridge
from .panel_args import embed_mp4_metadata, use_relative_paths
from .sampling_setup import _reserve_low_rank, _reserve_video, _set_sparse_attention
from .video_save import allowed_video_roots, video_output_dirs

_is_img2img = video_save.is_img2img
_safe_subfolder = video_save.safe_subfolder
_frames_to_uint8 = continuation_runner.frames_to_uint8
_waveform_to_numpy = continuation_runner.waveform_to_numpy


def _run_continuation_windows(p, request, continuation, engine, first_frames, first_audio,
                              first_video_latent, first_audio_latent, checkpoint_path,
                              prev_video_path: str = "", prev_total_frames: int = 0,
                              *, stream_output_path: Path | None = None,
                              stream_ffmpeg: str = "", stream_infotext: str = "",
                              stream_fps: int = FPS, stream_result: dict | None = None):
    """Chain Windows 2..N in-memory using clean-latent tails, saving a checkpoint after every window."""
    extra_kw = {}
    if stream_output_path is not None:
        extra_kw.update(
            stream_output_path=stream_output_path,
            stream_ffmpeg=stream_ffmpeg,
            stream_infotext=stream_infotext,
            stream_fps=stream_fps,
            stream_result=stream_result,
        )
    return continuation_runner.run_continuation_windows(
        p, request, continuation, engine, first_frames, first_audio,
        first_video_latent, first_audio_latent, checkpoint_path,
        prev_video_path=prev_video_path, prev_total_frames=prev_total_frames,
        set_sparse_attention=_set_sparse_attention,
        reserve_video=_reserve_video,
        **extra_kw,
    )




def video_target(p, seed):
    """Where Forge Neo saves its own videos, named as it names its images: txt2img-videos / img2img-videos derived
    from the Videos output folder (or the single Output Directory, when Settings sets one), the image subfolder
    pattern when images are saved into subfolders, and the <counter>-<filename pattern> name, so the newest clip sorts last."""
    from modules import images, shared
    opts = shared.opts
    outdir_samples = getattr(opts, "outdir_samples", "")
    if outdir_samples:
        folder = Path(outdir_samples)
    else:
        txt2img_dir, img2img_dir, _ = video_output_dirs(opts)
        folder = img2img_dir if _is_img2img(p) else txt2img_dir
    prompts = getattr(p, "prompts", None)
    namegen = images.FilenameGenerator(p, seed, prompts[0] if prompts else p.prompt, image=None)
    to_dirs = getattr(opts, "save_to_dirs", False)
    if to_dirs:
        raw_sub = namegen.apply(getattr(opts, "directories_filename_pattern", "") or "[prompt_words]")
        safe_dir = _safe_subfolder(folder, raw_sub)
        if safe_dir is not None:
            folder = safe_dir
    tab = "img2img" if _is_img2img(p) else "txt2img"
    raw_clip_name = clip_naming.get_clip_name(tab)
    clip_subfolders: tuple[str, ...] = ()
    clip_stem = ""
    if raw_clip_name:
        try:
            clip_subfolders, clip_stem = clip_naming.sanitize_clip_name(raw_clip_name)
        except H3Error:
            clip_subfolders, clip_stem = (), ""
    if clip_subfolders:
        safe_clip_dir = clip_naming.safe_subfolder_path(
            folder, clip_subfolders, allowed_video_roots(opts, folder)
        )
        if safe_clip_dir is not None:
            folder = safe_clip_dir
    folder.mkdir(parents=True, exist_ok=True)
    pattern = (getattr(p, "override_settings", None) or {}).get("samples_filename_pattern")
    if pattern is None:
        pattern = getattr(opts, "samples_filename_pattern", "") or ("[seed]" if to_dirs else "[seed]-[prompt_spaces]")
    decoration = f"{clip_stem}-{seed}" if clip_stem else namegen.apply(pattern)
    numbered = getattr(opts, "save_images_add_number", True) or decoration == ""
    first = images.get_next_sequence_number(str(folder), "") if numbered else 0
    for n in range(500):
        if numbered:
            name = f"{first + n:05}-{decoration}" if decoration else f"{first + n:05}"
        else:
            # without the counter a name can repeat: a second clip gets a suffix instead of replacing the first
            name = decoration if n == 0 else f"{decoration}-{n}"
        target = folder / f"{name}.mp4"
        if (
            not target.exists()
            and not target.with_suffix(".json").exists()
            and not extend.continuation_path_for(target).exists()
            and not extend.full_latent_path_for(target).exists()
            and not audio_seam.audio_sidecar_path_for(target).exists()
        ):
            return target.resolve()
    raise H3Error(f"No free file name for the H3 video in {folder}.")



def _export_and_stitch_continuation(output, frames, audio, continuation, prev_video_path,
                                    prev_total_frames, infotext, cancelled, processed,
                                    end_video_path: str = "", end_total_frames: int = 0,
                                    bridge_completed: bool = True, *, fps: int = FPS,
                                    source_frames: int = 0, prev_audio_source_path: str = ""):
    """Trim overlap(s), export the new segment, and optionally stitch with validated Start/End MP4s."""
    from modules import shared

    return continuation_runner.export_and_stitch_continuation(
        output, frames, audio, continuation, prev_video_path,
        prev_total_frames, infotext, cancelled, processed,
        end_video_path=end_video_path, end_total_frames=end_total_frames,
        bridge_completed=bridge_completed,
        ffmpeg=getattr(shared.opts, "h3_ffmpeg_path", ""),
        export_video_fn=export_video,
        stitch_videos_fn=stitch_videos,
        fps=fps,
        source_frames=source_frames,
        prev_audio_source_path=prev_audio_source_path,
    )


def _finalize_continuation_checkpoints(
    *,
    p,
    processed,
    request,
    generation,
    continuation,
    cont_source,
    end_source,
    checkpoint_path,
    full_checkpoint_path,
    final_video_path,
    total_frames,
    saved_window_index,
    stitched_prev,
    stitched_end,
    completed_windows,
    last_seed,
    last_video_latent,
    last_audio_latent,
    full_video_latent,
    full_audio_latent,
    full_window_specs,
    relative_paths: bool = True,
    video_roots=(),
    wrote_final_full: bool = False,
) -> tuple[str, str]:
    """Save the trailing .h3cont checkpoint and optional combined .h3full checkpoint."""
    ckpt_prev_video = extend.portable_video_path(
        final_video_path,
        base_dir=Path(checkpoint_path).parent,
        allowed_roots=video_roots,
        relative=relative_paths,
    )
    full_prev_video = extend.portable_video_path(
        final_video_path,
        base_dir=Path(full_checkpoint_path).parent,
        allowed_roots=video_roots,
        relative=relative_paths,
    )
    direction = (
        extend.DIRECTION_LOOP
        if (continuation is not None and continuation.is_loop)
        else (
            extend.DIRECTION_BACKWARD
            if (continuation is not None and continuation.is_backward and cont_source is not None)
            else extend.DIRECTION_FORWARD
        )
    )
    saved_latent = ""
    if stitched_end and end_source is not None:
        saved_latent = extend.save_checkpoint(
            checkpoint_path, end_source.video_latent, end_source.audio_latent,
            frames=end_source.frames, width=end_source.width, height=end_source.height,
            seed=end_source.seed, previous_video=ckpt_prev_video,
            window_index=saved_window_index,
            total_frames=total_frames,
            window_specs=end_source.window_specs or None,
            direction=end_source.direction,
        )
        processed.comments += f"H3 continuation latent saved to {saved_latent}\n"
    elif continuation is not None and continuation.save_latent and last_video_latent is not None:
        if full_window_specs:
            last_prompt = (
                full_window_specs[0]["prompt"]
                if (continuation.is_backward and cont_source is not None)
                else full_window_specs[-1]["prompt"]
            )
        else:
            last_prompt = p.prompt
        saved_latent = extend.save_single_window_checkpoint(
            checkpoint_path, last_video_latent, last_audio_latent,
            width=request.width, height=request.height,
            prompt=last_prompt, seed=last_seed, reference_prompt=p.prompt,
            previous_video=ckpt_prev_video, window_index=saved_window_index,
            total_frames=total_frames, direction=direction,
        )
        processed.comments += f"H3 continuation latent saved to {saved_latent}\n"

    saved_full_latent = ""
    if continuation is not None and continuation.save_latent and continuation.save_full_latent:
        can_skip_full = (
            wrote_final_full
            and cont_source is None
            and not stitched_prev
            and not stitched_end
            and Path(full_checkpoint_path).is_file()
        )
        if can_skip_full:
            saved_full_latent = str(Path(full_checkpoint_path).resolve())
            processed.comments += f"H3 full latent saved to {saved_full_latent}\n"
        else:
            if full_video_latent is not None and full_window_specs:
                combined_v = full_video_latent
                combined_a = full_audio_latent
                combined_specs = [dict(item) for item in full_window_specs]
            elif last_video_latent is not None:
                combined_v = last_video_latent
                combined_a = last_audio_latent
                combined_specs = [
                    extend.window_spec_entry(
                        0, int(last_video_latent.shape[2]),
                        overlap_frames=0, prompt=p.prompt, seed=generation.seed,
                    )
                ]
            else:
                combined_v = combined_a = None
                combined_specs = []
            if combined_v is not None:
                loop_anchor_only = bool(
                    continuation.is_loop
                    and cont_source is not None
                    and cont_source.frames <= continuation.overlap_frames
                )
                if (
                    cont_source is not None
                    and continuation.stitch_previous
                    and not loop_anchor_only
                    and (cont_source.width, cont_source.height) == (request.width, request.height)
                ):
                    src_specs = extend.source_window_specs(cont_source)
                    combined_v, combined_a, combined_specs = extend.stitch_latent_and_specs(
                        combined_v, combined_a, combined_specs,
                        cont_source.video_latent, cont_source.audio_latent, src_specs,
                        overlap_frames=continuation.overlap_frames,
                        prepend=not continuation.is_backward,
                    )
                if (
                    stitched_end
                    and end_source is not None
                    and (end_source.width, end_source.height) == (request.width, request.height)
                ):
                    end_specs = extend.source_window_specs(end_source)
                    combined_v, combined_a, combined_specs = extend.stitch_latent_and_specs(
                        combined_v, combined_a, combined_specs,
                        end_source.video_latent, end_source.audio_latent, end_specs,
                        overlap_frames=continuation.overlap_frames,
                        prepend=False,
                    )
                if len(combined_specs) > 1 or completed_windows > 1 or bool(stitched_prev) or bool(stitched_end):
                    saved_full_latent = extend.save_full_clip_checkpoint(
                        full_checkpoint_path, combined_v, combined_a,
                        width=request.width, height=request.height,
                        seed=last_seed, window_specs=combined_specs,
                        previous_video=full_prev_video,
                        window_index=saved_window_index, total_frames=total_frames,
                        direction=direction,
                    )
                    processed.comments += f"H3 full latent saved to {saved_full_latent}\n"

    if saved_latent:
        recent_latents.record_saved(saved_latent, is_full=False)
    if saved_full_latent:
        recent_latents.record_saved(saved_full_latent, is_full=True)

    return saved_latent, saved_full_latent


def _write_video_sidecar(
    output,
    *,
    p,
    request,
    generation,
    continuation,
    cont_source,
    vh,
    export_frames,
    export_audio,
    total_frames,
    info_text,
    last_seed,
    saved_window_index,
    stitched_prev,
    stitched_end,
    bridge_completed,
    export_fps: int = FPS,
    relative_paths: bool = True,
    video_roots=(),
    segment_frames: int | None = None,
) -> Path:
    """Write the JSON metadata sidecar next to an exported H3 MP4."""
    sidecar_path = Path(output).with_suffix(".json")
    fps_mult = max(1, int(export_fps or FPS) // FPS)
    sidecar_frames = int(total_frames) * fps_mult
    sidecar = dict(prompt=p.prompt, negative_prompt=p.negative_prompt, seed=generation.seed, width=request.width,
                   height=request.height, frames=sidecar_frames, fps=export_fps, steps=p.steps, sampler=p.sampler_name,
                   scheduler=p.scheduler, cfg=p.cfg_scale, include_audio=export_audio is not None,
                   first_frame=request.first_frame, last_frame=request.last_frame, mode=request.mode,
                   references=request.references, infotext=info_text)
    if continuation is not None and continuation.active:
        sidecar["last_seed"] = last_seed
        if continuation.is_loop:
            side_dir = extend.DIRECTION_LOOP
        elif bridge_completed:
            side_dir = extend.DIRECTION_BRIDGE
        elif continuation.is_backward and cont_source is not None:
            side_dir = extend.DIRECTION_BACKWARD
        else:
            side_dir = extend.DIRECTION_FORWARD
        stored_prev = extend.portable_video_path(
            stitched_prev,
            base_dir=sidecar_path.parent,
            allowed_roots=video_roots,
            relative=relative_paths,
        )
        stored_end = extend.portable_video_path(
            stitched_end,
            base_dir=sidecar_path.parent,
            allowed_roots=video_roots,
            relative=relative_paths,
        )
        eff_seg_frames = (
            int(segment_frames)
            if segment_frames is not None
            else (len(export_frames) // fps_mult if export_frames is not None else int(total_frames))
        )
        sidecar.update(extend.metadata_sidecar_text(stored_prev, eff_seg_frames, total_frames,
                                                    saved_window_index, direction=side_dir, end_video=stored_end))
    from .run_state import get_run_state
    state = get_run_state(p)
    if state is not None and state.media.frame_instruction:
        sidecar["frame_instruction"] = frame_line.line(p.prompt, request.first_frame, request.last_frame, request.frames)
    if vh is not None and vh.active:
        sidecar["video_hires"] = vh.label()
    desmear_cfg = state.desmear.settings if state is not None else None
    if desmear_cfg is not None and desmear_cfg.active:
        sidecar["temporal_desmear"] = desmear_cfg.label()
    sr_job = state.spot_repair.job if state is not None else None
    if sr_job is not None and sr_job.spec.mode in ("repair", "bridge_bg_lock"):
        sidecar["spot_repair"] = spot_repair.job_summary(sr_job)
    attn_mode = (state.attention_mode if state is not None and state.attention_mode else veda_bridge.ATTN_DEFAULT)
    if attn_mode != veda_bridge.ATTN_DEFAULT:
        sidecar["attention_mode"] = attn_mode
    sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return sidecar_path


def _write_video(p, processed, request, generation):
    from modules import shared

    from .run_state import ensure_run_state

    state = ensure_run_state(p)
    ffmpeg = getattr(shared.opts, "h3_ffmpeg_path", "")
    embed_meta = embed_mp4_metadata(shared.opts)
    relative_paths = use_relative_paths(shared.opts)
    # [T, H, W, 3] uint8, the form FFmpeg reads (None when Window 1 skipped VAE decode in decoupled mode).
    frames = _frames_to_uint8(generation.frames) if generation.frames is not None else None
    generation.frames = None
    soundtrack = state.media.soundtrack
    audio = None
    if request.include_audio:
        audio = _waveform_to_numpy(generation.waveform) if soundtrack is None else soundtrack
    info_text = processed.infotexts[0] if processed.infotexts else processed.info
    mp4_infotext = info_text if embed_meta else ""
    target = video_target(p, generation.seed)
    continuation = state.continuation.settings
    cont_source = state.continuation.source
    end_source = state.continuation.end_source
    last_video_latent = getattr(generation, "video_latent", None)
    last_audio_latent = getattr(generation, "audio_latent", None)
    full_video_latent = None
    full_audio_latent = None
    full_window_specs = None
    last_seed = generation.seed
    completed_windows = 1
    was_interrupted = False
    checkpoint_path = extend.continuation_path_for(target)
    full_checkpoint_path = extend.full_latent_path_for(target)

    video_roots = allowed_video_roots(shared.opts, target.parent)
    prev_video_path, prev_total_frames, end_video_path, end_total_frames = (
        continuation_runner.resolve_checkpoint_videos(cont_source, end_source, video_roots, processed)
        if continuation is not None
        else ("", 0, "", 0)
    )
    stored_prev_video = extend.portable_video_path(
        prev_video_path,
        base_dir=checkpoint_path.parent,
        allowed_roots=video_roots,
        relative=relative_paths,
    )

    vh = state.video_hires.settings
    vh_windows = state.video_hires.windows or ()
    desmear = state.desmear.settings
    desmear_model = state.desmear.model_path
    export_fps = desmear.output_fps if (desmear is not None and desmear.active and desmear_model) else FPS
    fps_mult = max(1, export_fps // FPS)
    has_post_upscale = bool(state.media.upscale)
    stream_result: dict = {}
    if vh is not None and vh.is_from_latent and (
        len(vh_windows) > 1
        or state.video_hires.decoupled
        or state.video_hires.cache.desmear_only_latent is not None
    ):
        upscaler_path, regen_lora = state.video_hires.files
        can_stream_vh = cont_source is None and not has_post_upscale
        (frames, audio, last_video_latent, last_audio_latent,
         full_video_latent, full_audio_latent, full_window_specs,
         completed_windows, last_seed, was_interrupted) = video_hires.run_from_latent_windows(
            p, request, vh, p.sd_model,
            source_state=state.video_hires.source,
            windows=list(vh_windows),
            prompts=list(state.video_hires.prompts or [p.prompt] * len(vh_windows)),
            first_frames=frames,
            first_audio=audio,
            first_video_latent=last_video_latent,
            first_audio_latent=last_audio_latent,
            upscaler_path=upscaler_path,
            regen_lora=regen_lora,
            crossfade_frames=(continuation.crossfade_frames if continuation is not None else extend.DEFAULT_CROSSFADE_FRAMES),
            checkpoint_path=checkpoint_path,
            full_checkpoint_path=full_checkpoint_path,
            save_latent=bool(continuation is not None and continuation.save_latent),
            save_full_latent=bool(continuation is None or continuation.save_full_latent),
            prev_video_path=stored_prev_video,
            prev_total_frames=prev_total_frames,
            setup_attention_fn=_set_sparse_attention,
            reserve_video_fn=_reserve_video,
            reserve_low_rank_fn=_reserve_low_rank,
            desmear=(desmear if (desmear is not None and desmear.active and desmear_model) else None),
            desmear_model=(desmear_model if (desmear is not None and desmear.active and desmear_model) else None),
            stream_output_path=(target if can_stream_vh else None),
            stream_ffmpeg=ffmpeg,
            stream_infotext=mp4_infotext,
            stream_fps=export_fps,
            stream_result=stream_result,
        )
    elif continuation is not None and continuation.windows > 1:
        can_stream_cont = (
            cont_source is None
            and not continuation.is_backward
            and not continuation.is_bridge
            and not continuation.is_loop
            and not has_post_upscale
        )
        cont_stream_kw = (
            dict(
                stream_output_path=target,
                stream_ffmpeg=ffmpeg,
                stream_infotext=mp4_infotext,
                stream_fps=export_fps,
                stream_result=stream_result,
            )
            if can_stream_cont
            else {}
        )
        (frames, audio, last_video_latent, last_audio_latent,
         completed_windows, last_seed, was_interrupted) = _run_continuation_windows(
            p, request, continuation, p.sd_model, frames, audio, last_video_latent, last_audio_latent,
            checkpoint_path, prev_video_path=stored_prev_video, prev_total_frames=prev_total_frames,
            **cont_stream_kw,
        )
        full_res = state.continuation.full_result
        if full_res is not None:
            full_video_latent, full_audio_latent, full_window_specs = full_res

    # Replace the 64x64 dummy placeholder in Forge's gallery preview when decoupled mode skipped Window 1 VAE decode.
    if (
        state.video_hires.decoupled
        and frames is not None
        and len(frames) > 0
        and getattr(processed, "images", None)
    ):
        try:
            from PIL import Image

            processed.images[0] = Image.fromarray(frames[0])
        except Exception:
            pass

    expected_windows = (
        len(vh_windows)
        if (vh is not None and vh.is_from_latent and len(vh_windows) > 1)
        else (continuation.windows if continuation is not None else 1)
    )
    bridge_completed = bool(
        continuation is not None
        and continuation.is_bridge
        and end_source is not None
        and not (was_interrupted and completed_windows < expected_windows)
    )
    loop_completed = bool(
        continuation is not None
        and continuation.is_loop
        and cont_source is not None
        and not (was_interrupted and completed_windows < expected_windows)
    )
    if continuation is not None and continuation.is_bridge and not bridge_completed and was_interrupted:
        processed.comments += "H3 bridge interrupted before final window; exported partial progress without End clip.\n"
    if continuation is not None and continuation.is_loop and cont_source is not None and not loop_completed and was_interrupted:
        processed.comments += "H3 loop interrupted before final window; exported partial progress.\n"

    # When stopped cleanly between windows, finish exporting the already-completed windows instead of discarding them.
    export_cancelled = (lambda: False) if was_interrupted else (lambda: bool(shared.state.interrupted or shared.state.skipped))
    stitched_prev = ""
    streamed_video = bool(stream_result.get("wrote_video"))
    if state.spot_repair.remux_source_mp4 and frames is None and audio is not None:
        sr_job = state.spot_repair.job
        remuxed = media.remux_video_with_audio(
            state.spot_repair.remux_source_mp4,
            audio,
            target,
            ffmpeg=ffmpeg,
            infotext=mp4_infotext,
        )
        remux_frames = int(sr_job.frames) * fps_mult if sr_job is not None else int(request.frames) * fps_mult
        stream_result = {"wrote_video": True, "output_path": str(remuxed), "total_frames": remux_frames}
        streamed_video = True
        try:
            thumb = media.read_frame(remuxed, which="first", ffmpeg=ffmpeg)
            if thumb is not None and getattr(processed, "images", None):
                processed.images[0] = thumb
        except Exception:
            pass
    if continuation is not None and cont_source is not None:
        trimmed_tail = int(getattr(state.continuation, "source_trimmed_tail_frames", 0) or 0)
        if trimmed_tail > 0 and prev_video_path and prev_total_frames > 0 and continuation.stitch_previous:
            trimmed_prev_tmp = continuation_runner._temp_sibling(target, "prevtrim")
            try:
                media.trim_video(prev_video_path, trimmed_prev_tmp, prev_total_frames, ffmpeg=ffmpeg)
                output, final_video_path, export_frames, export_audio, total_frames, stitched_prev = (
                    _export_and_stitch_continuation(
                        target, frames, audio, continuation, str(trimmed_prev_tmp),
                        prev_total_frames, mp4_infotext, export_cancelled, processed,
                        end_video_path=end_video_path, end_total_frames=end_total_frames,
                        bridge_completed=(bridge_completed or loop_completed),
                        fps=export_fps,
                        source_frames=int(cont_source.frames),
                        prev_audio_source_path=prev_video_path,
                    )
                )
                if stitched_prev == str(trimmed_prev_tmp):
                    stitched_prev = prev_video_path
            finally:
                video_save.unlink_quiet(trimmed_prev_tmp)
        else:
            output, final_video_path, export_frames, export_audio, total_frames, stitched_prev = (
                _export_and_stitch_continuation(
                    target, frames, audio, continuation, prev_video_path,
                    prev_total_frames, mp4_infotext, export_cancelled, processed,
                    end_video_path=end_video_path, end_total_frames=end_total_frames,
                    bridge_completed=(bridge_completed or loop_completed),
                    fps=export_fps,
                    source_frames=int(cont_source.frames),
                )
            )
    elif streamed_video:
        export_frames = frames
        export_audio = audio
        output = str(stream_result["output_path"])
        final_video_path = output
        total_frames = int(stream_result["total_frames"]) // fps_mult
        if (
            continuation is not None
            and continuation.save_latent
            and export_audio is not None
            and audio_seam.lossless_audio_sidecar_enabled()
        ):
            try:
                audio_seam.save_audio_sidecar(
                    export_audio, final_video_path,
                    expected_samples=round(total_frames / float(FPS) * SAMPLE_RATE),
                )
            except Exception:
                pass
    else:
        export_frames = frames
        export_audio = audio
        is_circular_loop = getattr(generation, "circular_loop", None) is not None
        if is_circular_loop and export_frames is not None:
            processed.comments += (
                f"H3 native circular-padding loop: decoded {len(export_frames) // fps_mult} seamless loop frames.\n"
            )
        elif (
            continuation is not None
            and continuation.is_loop
            and cont_source is None
            and export_frames is not None
            and len(export_frames) > fps_mult
        ):
            export_frames = export_frames[:-fps_mult]
            if export_audio is not None:
                drop_samples = round(1.0 / FPS * SAMPLE_RATE)
                if export_audio.shape[1] > drop_samples:
                    export_audio = export_audio[:, :-drop_samples]
            processed.comments += "H3 seamless frame loop: trimmed duplicate final frame.\n"
        output = export_video(export_frames, export_audio, target,
                              ffmpeg=ffmpeg, infotext=mp4_infotext, cancelled=export_cancelled,
                              fps=export_fps)
        final_video_path = output
        total_frames = len(export_frames) // fps_mult
        if (
            continuation is not None
            and continuation.save_latent
            and export_audio is not None
            and audio_seam.lossless_audio_sidecar_enabled()
        ):
            try:
                audio_seam.save_audio_sidecar(
                    export_audio, final_video_path,
                    expected_samples=round(total_frames / float(FPS) * SAMPLE_RATE),
                )
            except Exception:
                pass

    stitched_end = (
        end_video_path
        if (bridge_completed and continuation.stitch_previous and end_video_path)
        else ""
    )
    window_index = (cont_source.window_index if cont_source is not None else 0) + completed_windows
    saved_window_index = (
        window_index + (end_source.window_index or 1)
        if (stitched_end and end_source is not None)
        else window_index
    )
    saved_latent, saved_full_latent = _finalize_continuation_checkpoints(
        p=p,
        processed=processed,
        request=request,
        generation=generation,
        continuation=continuation,
        cont_source=cont_source,
        end_source=end_source,
        checkpoint_path=checkpoint_path,
        full_checkpoint_path=full_checkpoint_path,
        final_video_path=final_video_path,
        total_frames=total_frames,
        saved_window_index=saved_window_index,
        stitched_prev=stitched_prev,
        stitched_end=stitched_end,
        completed_windows=completed_windows,
        last_seed=last_seed,
        last_video_latent=last_video_latent,
        last_audio_latent=last_audio_latent,
        full_video_latent=full_video_latent,
        full_audio_latent=full_audio_latent,
        full_window_specs=full_window_specs,
        relative_paths=relative_paths,
        video_roots=video_roots,
        wrote_final_full=bool(stream_result.get("wrote_final_full")),
    )
    sidecar_path = _write_video_sidecar(
        output,
        p=p,
        request=request,
        generation=generation,
        continuation=continuation,
        cont_source=cont_source,
        vh=vh,
        export_frames=export_frames,
        export_audio=export_audio,
        total_frames=total_frames,
        info_text=info_text,
        last_seed=last_seed,
        saved_window_index=saved_window_index,
        stitched_prev=stitched_prev,
        stitched_end=stitched_end,
        bridge_completed=bridge_completed,
        export_fps=export_fps,
        relative_paths=relative_paths,
        video_roots=video_roots,
        segment_frames=(total_frames if streamed_video else None),
    )
    processed.video_path = final_video_path
    h3_files = [final_video_path, str(sidecar_path)]
    if saved_latent:
        h3_files.append(saved_latent)
    if saved_full_latent:
        h3_files.append(saved_full_latent)
    sr_saved = state.spot_repair.saved_checkpoint
    if sr_saved and sr_saved not in h3_files:
        h3_files.append(sr_saved)
        processed.comments += f"H3 spot-repair latent saved to {sr_saved}\n"
    processed.h3_video_path = final_video_path
    processed.h3_saved_files = h3_files
    processed.comments += f"H3 video saved to {output}\n"
    chosen = state.media.upscale
    if chosen:
        # the original stays; the upscaled copy is the result the UI shows
        upscale_module.free_vram()
        larger = export_video(export_frames, export_audio, Path(output).with_name(Path(output).stem + "-upscaled.mp4"),
                              ffmpeg=ffmpeg, infotext=mp4_infotext,
                              cancelled=export_cancelled,
                              transform=upscale_module.frame_function(chosen),
                              fps=export_fps)
        processed.video_path = larger
        processed.h3_video_path = larger
        processed.h3_saved_files = [larger, *h3_files[1:]]
        processed.comments += f"H3 upscaled video saved to {larger}\n"
    for n, control in enumerate(state.media.controls):
        if not control.preprocessor or control.frames is None:
            continue
        # what the preprocessor made of the video, to check it against the result
        suffix = "-control.mp4" if n == 0 else f"-control{n + 1}.mp4"
        guide = export_video(control.frames, None,
                             Path(output).with_name(Path(output).stem + suffix),
                             ffmpeg=ffmpeg, cancelled=export_cancelled)
        processed.comments += f"H3 control video saved to {guide}\n"
