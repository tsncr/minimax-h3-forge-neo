"""MiniMax H3 transformer: embedding, packing, per-segment timesteps and the block loop.

Ported from ComfyUI comfy/ldm/minimax/model.py (MiniMaxH3Model). See dit.py for the layers.

Timestep domain: the model receives the video sigma and derives per-token timesteps t = 1 - sigma internally;
the audio stream runs on its own shifted schedule (video shift 12 / audio shift 3), mapped from the video sigma in
closed form. The sampler carries the audio latent scaled onto the video schedule; forward() undoes that scale and
converts the velocity back, so _forward only sees the stream's own latent.

MiniMax-H3-Image (ComfyUI MiniMaxH3ImageModel) is the same stack without the audio stream: the packed sequence is
[text | reference images | target image], its audio latent is empty, and its output heads are a PDD bank on the
checkpoint's own sigma grid (pdd_sigmas).
"""

import torch
import torch.nn as nn

from ..blank_reference import active as blank_active
from ..blank_reference import blank_split
from ..contracts import raise_pending_error
from . import (
    block_prefetch,
    circular_loop,
    fun_control,
    half,
    kernels,
    lora,
    oom_diag,
    oom_recovery,
    progress,
)
from .dit import (
    SEGMENT_TAG,
    DiTBlock,
    FinalLayer,
    TimeEmbedder,
    TokenRefiner,
    rope_rotation_table,
)
from .layout import (
    AUDIO_COND_TIMESTEP,
    VISUAL_COND_TIMESTEP,
    PackedLayout,
    mask_row_values,
    pack_audio,
    pad_to_patch_size,
    patchify_video,
    time_shift_sigma,
    unpack_audio,
    unpatchify_video,
)
from .streams import text_token_tags

# packed layouts kept per text length; the prompt and the negative prompt need one each
LAYOUT_CACHE_SIZE = 4


class MiniMaxH3Model(nn.Module):
    def __init__(self, hidden_size=5376, num_layers=50, token_refiner_num_layers=2,
                 num_attention_heads=56, attention_head_dim=128, ffn_hidden_size=14336,
                 latents_dim=24, audio_latents_dim=32, patch_size=(1, 2, 2), text_dim=5120,
                 timestep_input_dim=256, time_embed_hidden_size=5376, time_embed_dim=2688,
                 rope_inv_freq_len=16, norm_eps=1e-5, qk_norm_eps=1e-5, final_norm_eps=1e-5,
                 sigma_shift_video=12.0, sigma_shift_audio=3.0,
                 adaln_curve_grid=None, gate_compress=False, pdd_steps=1, pdd_sigmas=None,
                 dtype=None, device=None, **kwargs):
        super().__init__()
        self.dtype = dtype
        self.hidden_size = hidden_size
        self.patch_size = tuple(patch_size)
        self.latents_dim = latents_dim
        self.audio_latents_dim = audio_latents_dim
        self.sigma_shift_video = sigma_shift_video
        self.sigma_shift_audio = sigma_shift_audio
        self.use_adaln_curves = adaln_curve_grid is not None
        # pruned (curve-form) checkpoints replace the time embedder and full-width adaln weights with a small shared
        # basis of the time-embedding curve
        curve = {"apply_silu": not self.use_adaln_curves,
                 "adaln_dtype": torch.float32 if self.use_adaln_curves else dtype}
        video_patch_dim = latents_dim * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]

        self.video_patch_proj = nn.Linear(video_patch_dim, hidden_size, bias=True, dtype=torch.float32, device=device)
        # MiniMax-H3-Image has no audio stream (audio_latents_dim None)
        self.audio_patch_proj = None
        if audio_latents_dim is not None:
            self.audio_patch_proj = nn.Linear(audio_latents_dim, hidden_size, bias=True, dtype=torch.float32,
                                              device=device)
        self.condition_proj = nn.Linear(text_dim, hidden_size, bias=True, dtype=dtype, device=device)
        if self.use_adaln_curves:
            self.register_buffer("adaln_t_table", torch.empty(adaln_curve_grid, time_embed_dim, dtype=torch.float32, device=device))
        else:
            self.time_embedder = TimeEmbedder(timestep_input_dim, time_embed_hidden_size, time_embed_dim,
                                              dtype=torch.float32, device=device)
        self.rope = nn.Module()
        self.rope.register_buffer("inv_freq", torch.empty(rope_inv_freq_len, dtype=torch.float32, device=device))
        self.token_refiner = TokenRefiner(token_refiner_num_layers, hidden_size, num_attention_heads,
                                          attention_head_dim, ffn_hidden_size, norm_eps, qk_norm_eps,
                                          final_norm_eps, dtype=dtype, device=device)
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_attention_heads, attention_head_dim, ffn_hidden_size,
                     time_embed_dim, norm_eps, qk_norm_eps, **curve, gate_compress=gate_compress,
                     dtype=dtype, device=device)
            for _ in range(num_layers)])
        self.final_layer = FinalLayer(hidden_size, time_embed_dim, video_patch_dim, audio_latents_dim,
                                      final_norm_eps, **curve, pdd_steps=pdd_steps, dtype=dtype, device=device)
        # the sigma grid of a PDD checkpoint's heads (MiniMax-H3-Image); the engine sets the selected file's own
        self.pdd_sigmas = tuple(float(s) for s in pdd_sigmas) if pdd_sigmas is not None else None

        # set by the engine for each request (engine.Generation): stream shapes, seed, audio scale
        self.generation = None
        self._layouts = {}

    def preprocess_text_embeds(self, text_states):
        """[B, L, text_dim] Qwen states -> [B, L, hidden] refined text embeds, once per generation."""
        if text_states.shape[-1] == self.hidden_size:
            return text_states
        return self.token_refiner(self.condition_proj(text_states[0])).unsqueeze(0)

    def rope_freqs(self, position_ids, device):
        # [S, 3] float64 -> [S, 96] fp32
        pos = position_ids.to(torch.float32).to(device)
        inv = kernels.cast_to(self.rope.inv_freq, device=device)
        per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)      # [S, 3, 16]
        t_f, h_f, w_f = per_axis.unbind(dim=1)
        half = torch.cat((t_f, h_f, w_f), dim=-1)              # [S, 48]
        return torch.cat((half, half), dim=-1)                 # [S, 96]

    def _cond_rows(self, latents, rows_of, aug, seed, device, per_aug=None):
        """Concatenated condition rows with condition noise augmentation; optional per-block strengths."""
        rows = []
        for idx, z in enumerate(latents):
            a = float(per_aug[idx]) if per_aug is not None else float(aug)
            r = rows_of(z.to(torch.float32))
            if a < 1.0:
                row_seed = seed if per_aug is None else (seed + idx * 17)
                gen = torch.Generator("cpu").manual_seed(row_seed)
                noise = torch.randn(r.shape, generator=gen, dtype=torch.float32)
                r = a * r + (1.0 - a) * noise.to(r.device)
            rows.append(r.to(device))
        return torch.cat(rows, dim=0) if rows else None

    @staticmethod
    def _merge_rows(target_rows, cond_rows, update):
        if cond_rows is None:
            return target_rows
        merged = torch.empty(update.shape[0], target_rows.shape[1], dtype=torch.float32, device=target_rows.device)
        merged[~update] = cond_rows
        merged[update] = target_rows
        return merged

    def _embed_and_pack(self, video_x, audio_x, context, layout, payload, guard=None):
        device = video_x.device
        # float16 compute keeps the residual stream in float32 (half.py)
        dtype = torch.float32 if guard is not None else context.dtype
        seed = int(payload.get("seed", 0))
        cond_video = self._cond_rows(
            payload.get("cond_video_latents", []),
            lambda z: patchify_video(z, self.patch_size),
            payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP),
            seed,
            device,
            per_aug=payload.get("cond_video_noise_augs"),
        )
        cond_audio = self._cond_rows(
            payload.get("cond_audio_latents", []),
            pack_audio,
            payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP),
            seed + 1,
            device,
            per_aug=payload.get("cond_audio_noise_augs"),
        )
        all_video_rows = self._merge_rows(patchify_video(video_x.to(torch.float32), self.patch_size), cond_video,
                                          layout.img_update.to(device))
        video_embed = self.video_patch_proj(all_video_rows).to(dtype)
        audio_embed = None
        if self.audio_patch_proj is not None and layout.audio_update.numel():
            all_audio_rows = self._merge_rows(pack_audio(audio_x.to(torch.float32)), cond_audio,
                                              layout.audio_update.to(device))
            audio_embed = self.audio_patch_proj(all_audio_rows).to(dtype)
        text_states = context[0]
        if text_states.shape[-1] != self.hidden_size:
            if guard is not None:
                text_states = self.token_refiner(half.linear(self.condition_proj, text_states, half.ATTN_SCALE), guard)
            else:
                text_states = self.token_refiner(self.condition_proj(text_states))

        # segments are contiguous: assemble by slices, embed rows follow segment order
        h = torch.empty(layout.seq_len, self.hidden_size, dtype=dtype, device=device)
        voff = aoff = 0
        for a, b, kind in layout.segments:
            n = b - a
            if kind == "text":
                h[a:b] = text_states
            elif kind in ("cond", "ref_img", "video"):
                h[a:b] = video_embed[voff:voff + n]
                voff += n
            else:  # cond_audio / ref_audio / audio
                h[a:b] = audio_embed[aoff:aoff + n]
                aoff += n
        return h

    def _shifts(self, transformer_options):
        return (float(transformer_options.get("minimax_h3_sigma_shift_video", self.sigma_shift_video)),
                float(transformer_options.get("minimax_h3_sigma_shift_audio", self.sigma_shift_audio)))

    def forward(self, x, timestep, context, transformer_options={}, **kwargs):
        """Forge's call: x is the packed latent [B, 1, 1, N] of the current generation (engine.prepare)."""
        if isinstance(x, (list, tuple)):
            return self.forward_streams(x, timestep, context, transformer_options, **kwargs)
        generation = getattr(self, "generation", None)
        if generation is None:
            raise_pending_error()
            raise RuntimeError("[MiniMax H3] the H3 settings were not applied to this generation; "
                               "check the console for an earlier MiniMax H3 message")
        shapes = generation.shapes
        refs, spans = generation.refs, generation.vision_spans
        if generation.blank is not None:
            # a blank reference for part of the denoising: the conditioning carries the prompt with the black picture,
            # then the plain one; this step's sigma picks one, with or without the reference rows (blank_reference.py)
            with_len, _ = blank_split(context.shape[1], spans[-1][1] if spans else 0)
            if blank_active(float(timestep.flatten()[0]) / 1000.0, *generation.blank):
                context = context[:, :with_len]
            else:
                context = context[:, with_len:]
                refs, spans = [], []
        pinned_audio = getattr(generation, "pinned_audio", None)
        gen_audio_mask = getattr(generation, "audio_denoise_mask", None)
        pinned_video = getattr(generation, "pinned_video", None)
        video_mask = getattr(generation, "video_denoise_mask", None)
        cl = getattr(generation, "circular_loop", None)
        use_circular = bool(
            cl is not None
            and video_mask is None
            and pinned_video is None
            and pinned_audio is None
            and not generation.controls
        )
        payload_shapes = cl.padded_shapes if use_circular else shapes
        payload = self.condition_payload(context.shape[1], payload_shapes, generation.keyframes, refs, spans,
                                         generation.seed, generation.audio_scale)
        if generation.controls:
            payload["controls"] = generation.controls
        sample_sigmas = getattr(generation, "sample_sigmas_override", None)
        if sample_sigmas is None:
            sample_sigmas = transformer_options.get("sampling_sigmas")
        options = {**transformer_options, "sample_sigmas": sample_sigmas,
                   "_h3_dit_model": self}
        if generation.sparse is not None:
            options["minimax_h3_sparse"] = generation.sparse
        if getattr(generation, "veda", None) is not None:
            options["minimax_h3_veda"] = generation.veda
        if getattr(generation, "async_prefetch", False):
            options["minimax_h3_async_prefetch"] = True
        veda_runner = getattr(generation, "veda", None)
        prev_veda_step = getattr(veda_runner, "_step_counter", None) if veda_runner is not None else None
        prev_veda_last_sigma = getattr(veda_runner, "_last_sigma", None) if veda_runner is not None else None
        prev_veda_sparse = getattr(veda_runner, "_sparse_calls", None) if veda_runner is not None else None
        prev_veda_dense = getattr(veda_runner, "_dense_calls", None) if veda_runner is not None else None
        prev_cl_state = cl.snapshot() if use_circular else None

        def _run_step():
            if veda_runner is not None:
                if prev_veda_step is not None:
                    veda_runner._step_counter = prev_veda_step
                veda_runner._last_sigma = prev_veda_last_sigma
                if prev_veda_sparse is not None:
                    veda_runner._sparse_calls = prev_veda_sparse
                if prev_veda_dense is not None:
                    veda_runner._dense_calls = prev_veda_dense
            if use_circular:
                cl.restore(prev_cl_state)
            outputs = []
            # on-the-fly LoRAs keep the INT8 matmuls, with the LoRA as a low-rank term (native/lora.py)
            with lora.low_rank(self):
                for i in range(x.shape[0]):
                    video, audio = shapes.unpack(x[i:i + 1])
                    stream_kwargs = {"minimax_payload": {**payload, "fallback_latent": x[i:i + 1]}}
                    if use_circular:
                        scale = float(payload.get("audio_scale", 1.0))
                        sigma_v = float((timestep[i:i + 1].flatten()[0] / 1000.0).float().clamp(min=1e-6))
                        if scale != 1.0 and audio.numel():
                            shift_v, shift_a = self._shifts(options)
                            sigma_a = float(time_shift_sigma(
                                torch.tensor(sigma_v, dtype=torch.float32), shift_v, shift_a
                            ))
                            carry = sigma_a / sigma_v
                            audio_in = (audio * carry).to(audio.dtype)
                        else:
                            sigma_a = sigma_v
                            audio_in = audio

                        def _call_dit(v_pad, a_pad, _i=i, _payload=stream_kwargs["minimax_payload"]):
                            return self._forward(
                                [v_pad, a_pad],
                                timestep[_i:_i + 1],
                                context[_i:_i + 1],
                                {**options, "minimax_h3_item": _i},
                                minimax_payload=_payload,
                            )

                        v, a = circular_loop.run_circular_step(
                            _call_dit,
                            video,
                            audio_in,
                            sigma_v=sigma_v,
                            sigma_a=sigma_a,
                            item_idx=i,
                            state=cl,
                        )
                        if scale != 1.0 and audio.numel():
                            a = (
                                (1.0 - scale) * audio_in
                                + (1.0 + (scale - 1.0) * sigma_a) * a
                            ).to(audio.dtype)
                        outputs.append(shapes.pack(v, a))
                        continue
                    soft_pin_info = None
                    if video_mask is not None:
                        m = video_mask.to(device=video.device, dtype=video.dtype)
                        if pinned_video is not None and bool(((m > 1e-4) & (m < 1.0 - 1e-4)).any()):
                            # Differential soft-denoise masking: threshold soft mask to binary {0, 1} per step
                            # so 32-head PDD only ever receives on-distribution timesteps.
                            video_orig = video
                            sigma_v = float((timestep[i:i + 1].flatten()[0] / 1000.0).float().clamp(min=1e-6))
                            active = m >= sigma_v
                            soft_pinned = (m > 1e-4) & (~active)
                            pin_dev = pinned_video.to(device=video.device, dtype=video.dtype)
                            video = torch.where(active, video_orig, pin_dev)
                            if bool(soft_pinned.any()):
                                soft_pin_info = (soft_pinned, (video_orig - pin_dev) / sigma_v)
                            stream_kwargs["denoise_mask"] = active.to(dtype=video.dtype)
                        else:
                            stream_kwargs["denoise_mask"] = m
                            if pinned_video is not None:
                                video = torch.where(m > 0, video, pinned_video.to(device=video.device, dtype=video.dtype))
                    if pinned_audio is not None and audio.numel():
                        stream_kwargs["pinned_audio"] = pinned_audio
                        if gen_audio_mask is not None:
                            stream_kwargs["audio_denoise_mask"] = gen_audio_mask.to(
                                device=audio.device, dtype=torch.float32
                            )
                        else:
                            stream_kwargs["audio_denoise_mask"] = torch.zeros(
                                (1, 1, audio.shape[2], audio.shape[3]), device=audio.device, dtype=torch.float32
                            )
                    # the batch item (prompt / negative prompt) keeps its own sparse-attention statistics
                    v, a = self.forward_streams([video, audio], timestep[i:i + 1], context[i:i + 1],
                                                {**options, "minimax_h3_item": i}, **stream_kwargs)
                    if soft_pin_info is not None:
                        soft_pinned, target_vel = soft_pin_info
                        v = torch.where(soft_pinned, target_vel, v)
                    outputs.append(shapes.pack(v, a))
            return torch.cat(outputs)

        return oom_recovery.run_dit_step(self, _run_step, device=x.device)

    def condition_payload(self, text_len, shapes, keyframes, refs, spans, seed, audio_scale) -> dict:
        """As ComfyUI's model_base.MiniMaxH3.extra_conds: the packed layout, and the keyframe and reference latents as
        condition rows, never denoised, keyframes first; the prompt's vision spans as token tags."""
        payload = {"audio_scale": audio_scale, "seed": seed, "layout": self._layout(text_len, shapes, keyframes, refs)}
        v_latents, v_augs = [], []
        a_latents, a_augs = [], []
        has_custom_v = has_custom_a = False
        if keyframes:
            payload["keyframes"] = keyframes
            for kf in keyframes:
                if "latent" in kf:
                    v_latents.append(kf["latent"])
                    aug = float(kf.get("noise_aug", VISUAL_COND_TIMESTEP))
                    v_augs.append(aug)
                    if "noise_aug" in kf and aug < 1.0:
                        has_custom_v = True
                if "audio_latent" in kf:
                    a_latents.append(kf["audio_latent"])
                    aug = float(kf.get("audio_noise_aug", kf.get("noise_aug", AUDIO_COND_TIMESTEP)))
                    a_augs.append(aug)
                    if ("audio_noise_aug" in kf or "noise_aug" in kf) and aug < 1.0:
                        has_custom_a = True
        if refs:
            payload["refs"] = refs
            for r in refs:
                if "latent" in r:
                    v_latents.append(r["latent"])
                    aug = float(r.get("noise_aug", VISUAL_COND_TIMESTEP))
                    v_augs.append(aug)
                    if "noise_aug" in r and aug < 1.0:
                        has_custom_v = True
                if r.get("audio_latent") is not None:
                    a_latents.append(r["audio_latent"])
                    aug = float(r.get("audio_noise_aug", r.get("noise_aug", AUDIO_COND_TIMESTEP)))
                    a_augs.append(aug)
                    if ("audio_noise_aug" in r or "noise_aug" in r) and aug < 1.0:
                        has_custom_a = True
        if v_latents:
            payload["cond_video_latents"] = v_latents
            if has_custom_v:
                payload["cond_video_noise_augs"] = v_augs
        if a_latents:
            payload["cond_audio_latents"] = a_latents
            if has_custom_a:
                payload["cond_audio_noise_augs"] = a_augs
        tags = text_token_tags(text_len, spans)
        if tags is not None:
            payload["text_token_tags"] = tags
        return payload

    def _layout(self, text_len, shapes, keyframes=(), refs=()):
        # one layout per text length (prompt and negative prompt differ), rebuilt when the shapes, keyframes or
        # references change
        _, _, latent_t, lat_h, lat_w = shapes.video
        signature = (text_len, latent_t, lat_h + lat_h % 2, lat_w + lat_w % 2, shapes.audio[-1])
        key = (signature + tuple((kf["resolved_frame_index"], tuple(kf["latent"].shape) if "latent" in kf else (),
                                  tuple(kf["audio_latent"].shape) if "audio_latent" in kf else ()) for kf in keyframes)
               + tuple((r["kind"], tuple(r["latent"].shape) if "latent" in r else (), r.get("ref_audio_t", 0))
                       for r in refs))
        if key not in self._layouts:
            if len(self._layouts) >= LAYOUT_CACHE_SIZE:
                self._layouts.clear()
            self._layouts[key] = PackedLayout(*signature, keyframes=list(keyframes) or None, refs=list(refs) or None)
        return self._layouts[key]

    def forward_streams(self, x, timestep, context, transformer_options={}, minimax_payload=None,
                        denoise_mask=None, audio_denoise_mask=None, pinned_audio=None, **kwargs):
        """x: [video [1, 24, T, H, W], audio [1, 32, 2, T40]]; timestep is sigma * 1000. Returns both velocities."""
        # the sampler carries the audio as (sigma_v / sigma_a) * x_audio; undo it so the network sees the stream's
        # own latent and velocity
        scale = float((minimax_payload or {}).get("audio_scale", 1.0))
        audio_src = x[1]
        partial_audio_pin = (
            pinned_audio is not None
            and audio_denoise_mask is not None
            and bool((audio_denoise_mask > 0).any())
        )
        if pinned_audio is not None and not partial_audio_pin:
            # 2-stage video refine: feed clean unscaled Stage-1 audio directly and zero its velocity
            x = [x[0], pinned_audio.to(device=x[0].device, dtype=audio_src.dtype)]
            out = self._forward(x, timestep, context, transformer_options, minimax_payload=minimax_payload,
                                denoise_mask=denoise_mask, audio_denoise_mask=audio_denoise_mask)
            if denoise_mask is not None:
                out[0] = out[0] * denoise_mask
            out[1] = torch.zeros_like(audio_src)
            return out
        sigma_a = carry = None
        if scale != 1.0:
            shift_v, shift_a = self._shifts(transformer_options)
            sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
            sigma_a = time_shift_sigma(sigma_v, shift_v, shift_a)
            carry = (sigma_a / sigma_v).to(audio_src.dtype)
            audio_in = audio_src * carry
        else:
            audio_in = audio_src
        if partial_audio_pin:
            am = audio_denoise_mask.to(device=audio_in.device, dtype=audio_in.dtype)
            pin_a = pinned_audio.to(device=audio_in.device, dtype=audio_in.dtype)
            audio_in = torch.where(am > 0, audio_in, pin_a)
        x = [x[0], audio_in]

        out = self._forward(x, timestep, context, transformer_options, minimax_payload=minimax_payload,
                            denoise_mask=denoise_mask, audio_denoise_mask=audio_denoise_mask)

        # masked rows predict at mask * sigma; scale their velocity to match the outer x0 conversion
        if denoise_mask is not None:
            out[0] = out[0] * denoise_mask
        if audio_denoise_mask is not None:
            out[1] = out[1] * audio_denoise_mask

        if scale != 1.0:
            # d/d(sigma_v) of the carried variable
            scaled_v = ((1.0 - scale) * (audio_src * carry)
                        + (1.0 + (scale - 1.0) * sigma_a).to(out[1].dtype) * out[1])
            if partial_audio_pin:
                out[1] = torch.where(audio_denoise_mask.to(device=out[1].device) > 0, scaled_v, torch.zeros_like(out[1]))
            else:
                out[1] = scaled_v
        return out

    def _segment_timesteps(self, layout, sigma_v, t_v, t_a, payload, denoise_mask, audio_denoise_mask):
        """Timestep of every segment, plus per-row timesteps and optional per-block condition overrides."""
        vis_aug = float(payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP))
        aud_aug = float(payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP))
        # distinct timesteps are known analytically: text/pad follow video, cond rows pin near 1
        seg_t = {"text": t_v, "video": t_v, "audio": t_a,
                 "cond": max(t_v, vis_aug), "ref_img": max(t_v, vis_aug),
                 "cond_audio": max(t_a, aud_aug), "ref_audio": max(t_a, aud_aug)}

        cond_block_t = None
        v_augs = payload.get("cond_video_noise_augs")
        a_augs = payload.get("cond_audio_noise_augs")
        if v_augs or a_augs:
            cond_block_t = {}
            vi = ai = 0
            for seg_idx, (_a, _b, kind) in enumerate(layout.segments):
                if kind in ("cond", "ref_img"):
                    if v_augs and vi < len(v_augs):
                        cond_block_t[seg_idx] = max(t_v, float(v_augs[vi]))
                    vi += 1
                elif kind in ("cond_audio", "ref_audio"):
                    if a_augs and ai < len(a_augs):
                        cond_block_t[seg_idx] = max(t_a, float(a_augs[ai]))
                    ai += 1
            if not cond_block_t:
                cond_block_t = None

        # masked rows run at their own strength: mask value m puts a row at sigma = m * sigma_stream,
        # so its label is 1 - m * sigma, clamped at the cond timestep for fully preserved rows
        video_rows_t = audio_rows_t = None
        _, latent_t, lat_h, lat_w, _ = layout.signature
        if denoise_mask is not None:
            m = mask_row_values(denoise_mask[0, 0].to(torch.float32), latent_t, lat_h, lat_w)
            if m is not None:
                rows_t = (1.0 - m * sigma_v.to(m.device)).clamp(max=max(t_v, VISUAL_COND_TIMESTEP))
                if rows_t.unique().numel() == 1:
                    seg_t["video"] = float(rows_t[0])
                else:
                    video_rows_t = rows_t
        if audio_denoise_mask is not None:
            m = audio_denoise_mask[0, 0].to(torch.float32).reshape(-1)
            if not bool((m >= 1.0 - 1e-3).all()):
                rows_t = (1.0 - m * (1.0 - t_a)).clamp(max=max(t_a, AUDIO_COND_TIMESTEP))
                if rows_t.unique().numel() == 1:
                    seg_t["audio"] = float(rows_t[0])
                else:
                    audio_rows_t = rows_t
        return seg_t, video_rows_t, audio_rows_t, cond_block_t

    def _time_embedding(self, t_vals, dtype):
        if not self.use_adaln_curves:
            return self.time_embedder(t_vals).to(dtype)
        # adaln projections consume interpolated coordinates of the time-embedding curve
        table = kernels.cast_to(self.adaln_t_table, device=t_vals.device)
        pos = t_vals.clamp(0.0, 1.0) * (table.shape[0] - 1)     # t in [0,1] -> fractional grid index
        i0 = pos.floor().long().clamp(max=table.shape[0] - 2)   # keeps t=1.0 on the last interval
        return torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(1))

    def _forward(self, x, timestep, context, transformer_options={}, **kwargs):
        if context.dtype != torch.float16:
            return self._forward_once(x, timestep, context, transformer_options, **kwargs)
        # float16 forced on H3 (--fp16-unet, or an extension such as Turing FP16): fixed scales (half.py), checked
        # once per step
        guard = half.Guard()
        try:
            out = self._forward_once(x, timestep, context, transformer_options, guard=guard, **kwargs)
            if guard.overflowed():
                print("[MiniMax H3] float16 overflowed in this step: computing it again with wider scales")
                guard = half.Guard(wide=True)
                out = self._forward_once(x, timestep, context, transformer_options, guard=guard, **kwargs)
                if guard.overflowed():
                    raise RuntimeError("[MiniMax H3] this step overflows float16 even with the wider scales; let Forge "
                                       "Neo compute H3 in float32: drop --fp16-unet, or turn off the extension that "
                                       "switches it to float16")
        finally:
            transformer_options.pop(half.OPTION, None)
        return out

    def _forward_once(self, x, timestep, context, transformer_options={}, minimax_payload=None,
                      denoise_mask=None, audio_denoise_mask=None, guard=None):
        video_x, audio_x = x[0], x[1]
        orig_t, orig_h, orig_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        video_x = pad_to_patch_size(video_x, self.patch_size)
        if video_x.shape[0] != 1:
            raise ValueError("MiniMax H3 supports batch size 1")
        payload = minimax_payload or {}
        device = video_x.device
        dtype = context.dtype  # compute dtype

        latent_t, lat_h, lat_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        signature = (context.shape[1], latent_t, lat_h, lat_w, audio_x.shape[-1])
        # the engine builds the layout once per generation
        layout = payload.get("layout")
        if layout is None or layout.signature != signature:
            layout = PackedLayout(*signature, keyframes=payload.get("keyframes"), refs=payload.get("refs"))
        transformer_options["minimax_h3_layout"] = layout

        shift_v, shift_a = self._shifts(transformer_options)
        sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
        transformer_options["minimax_h3_sigma"] = float(sigma_v)
        t_v = float(1.0 - sigma_v)
        t_a = float(1.0 - time_shift_sigma(sigma_v, shift_v, shift_a))
        seg_t, video_rows_t, audio_rows_t, cond_block_t = self._segment_timesteps(
            layout, sigma_v, t_v, t_a, payload, denoise_mask, audio_denoise_mask
        )

        unique_t = {t_v, t_a} | {seg_t[k] for _, _, k in layout.segments}
        if cond_block_t:
            unique_t |= set(cond_block_t.values())
        for rows_t in (video_rows_t, audio_rows_t):
            if rows_t is not None:
                unique_t |= set(rows_t.unique().tolist())
        unique_t = sorted(unique_t)
        t_row = {t: i for i, t in enumerate(unique_t)}

        def rows_to_mod_index(rows_t, tag):
            # per-row timestep values -> per-row mod-row indices into the t_emb table
            levels = rows_t.unique()
            base = torch.tensor([t_row[v] * 3 + tag for v in levels.tolist()], dtype=torch.long, device=rows_t.device)
            return base[torch.searchsorted(levels, rows_t)]

        mod_segments = self._mod_segments(layout, seg_t, t_row, payload.get("text_token_tags"),
                                          video_rows_t, audio_rows_t, rows_to_mod_index, cond_block_t=cond_block_t)

        h = self._embed_and_pack(video_x, audio_x, context, layout, payload, guard)
        if guard is not None:
            transformer_options[half.OPTION] = guard
        t_emb = self._time_embedding(torch.tensor(unique_t, dtype=torch.float32, device=device), dtype)
        # rotation table computed once per forward, consumed by the kitchen split-half rope
        rope_freqs = rope_rotation_table(self.rope_freqs(layout.position_ids, device), dtype)

        tracker = progress.current()
        if tracker is not None:
            tracker.begin(1.0 - t_v, transformer_options.get("sample_sigmas"), len(self.blocks), device)
        controls = [run for run in payload.get("controls", ()) if run.active(float(sigma_v))]
        fallback_latent = payload.get("fallback_latent")
        with oom_diag.phase("dit_blocks"):
            if controls:
                # the Fun ControlNet streams run next to its blocks (native/fun_control.py)
                h = fun_control.apply_controls(controls, self.blocks, h, t_emb, mod_segments, rope_freqs,
                                               transformer_options, layout, fallback_latent=fallback_latent)
            else:
                def _run_block(i, block):
                    nonlocal h
                    if tracker is not None:
                        tracker.pace()
                    progress.raise_if_interrupted(fallback_latent)
                    transformer_options["block_index"] = i
                    h = block(h, t_emb, mod_segments, rope_freqs, transformer_options)
                    if tracker is not None:
                        tracker.block()

                block_prefetch.run_blocks(
                    self.blocks,
                    _run_block,
                    device=device,
                    lora_dtype=(torch.float16 if guard is not None else dtype),
                    enabled=bool(transformer_options.get("minimax_h3_async_prefetch", False)),
                )

        # target streams are single contiguous segments (audio then video, last two; the image model has no audio)
        va, vb, _ = next(s for s in layout.segments if s[2] == "video")
        video_row = rows_to_mod_index(video_rows_t, 0) // 3 if video_rows_t is not None else t_row[seg_t["video"]]
        if self.final_layer.audio_out is None:
            v = self.final_layer(h, t_emb, (va, vb, video_row), None, sigma_v, transformer_options.get("sample_sigmas"),
                                 (shift_v, shift_a), grid=self.pdd_sigmas,
                                 overlap=getattr(self.generation, "head_overlap", False))
            a = None
        else:
            aa, ab, _ = next(s for s in layout.segments if s[2] == "audio")
            audio_row = rows_to_mod_index(audio_rows_t, 0) // 3 if audio_rows_t is not None else t_row[seg_t["audio"]]
            v, a = self.final_layer(h, t_emb, (va, vb, video_row), (aa, ab, audio_row), sigma_v,
                                    transformer_options.get("sample_sigmas"), (shift_v, shift_a))
        if guard is not None:
            guard.watch(*(t for t in (v, a) if t is not None))

        video_out = unpatchify_video(v, latent_t, lat_h // 2, lat_w // 2, self.latents_dim, self.patch_size)
        video_out = video_out[:, :, :orig_t, :orig_h, :orig_w]
        audio_out = torch.zeros_like(audio_x) if a is None else -unpack_audio(a).to(audio_x.dtype)
        return [-video_out.to(video_x.dtype), audio_out]

    @staticmethod
    def _rle_mod_segments(a, b, mod_idx, max_runs=32):
        """Run-length-encode per-token mod indices into scalar segments when run count <= `max_runs`."""
        flat = mod_idx.view(-1)
        if flat.numel() == 0:
            return []
        vals, counts = torch.unique_consecutive(flat, return_counts=True)
        if vals.numel() <= max_runs:
            out = []
            pos = a
            for val, cnt in zip(vals.tolist(), counts.tolist()):
                step = int(cnt)
                out.append((pos, pos + step, int(val)))
                pos += step
            return out
        return [(a, b, mod_idx)]

    @staticmethod
    def _mod_segments(layout, seg_t, t_row, text_tags, video_rows_t, audio_rows_t, rows_to_mod_index,
                      cond_block_t=None):
        mod_segments = []
        for seg_idx, (a, b, kind) in enumerate(layout.segments):
            seg_time = cond_block_t[seg_idx] if (cond_block_t and seg_idx in cond_block_t) else seg_t[kind]
            row_base = t_row[seg_time] * 3
            if kind == "text" and text_tags is not None:
                # the presentation text span mixes tags (vision pads carry the video modality): split into tag runs
                tags = text_tags.view(-1).tolist()
                run_start = 0
                for i in range(1, b - a + 1):
                    if i == b - a or tags[i] != tags[run_start]:
                        mod_segments.append((a + run_start, a + i, row_base + int(tags[run_start])))
                        run_start = i
            elif kind == "video" and video_rows_t is not None:
                mod_segments.extend(
                    MiniMaxH3Model._rle_mod_segments(a, b, rows_to_mod_index(video_rows_t, SEGMENT_TAG[kind]))
                )
            elif kind == "audio" and audio_rows_t is not None:
                mod_segments.extend(
                    MiniMaxH3Model._rle_mod_segments(a, b, rows_to_mod_index(audio_rows_t, SEGMENT_TAG[kind]))
                )
            else:
                mod_segments.append((a, b, row_base + SEGMENT_TAG[kind]))
        return mod_segments
