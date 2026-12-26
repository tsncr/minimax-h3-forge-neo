# MiniMax H3 for Forge Neo — Fork Features

Practical guide to the capabilities added in this fork on top of upstream `minimax-h3-forge-neo`.

---

## 1. Clean-Latent Continuation, Backward Extend & Bridge

Extend H3 clips across multiple windows **without VAE decode/re-encode generational loss**. H3's causal video VAE maps pixel frames `F = 17k + 5` to latent frames `L = 5k + 2`; overlapping by `17m + 5` frames (`5, 22, 39, 56`) stays phase-aligned at both ends of a clip.

- **Unified Start / End Stitching Bar** (below the main prompt): choose `None`, `Frame`, or `Latent` for Start and End anchors, with per-frame crop/fit previews and latent boundary previews.
- **Directions**:
  - **Forward**: slices the clean tail of a `.h3cont.safetensors` / `.h3full.safetensors` latent and pins it at frame `0`.
  - **Backward**: slices the clean head of a saved latent and pins it at the end of a new preceding clip.
  - **Bridge**: pins both a Start latent tail and an End latent head to smoothly connect two clips (across 1–12 windows).
- **Multi-window inline prompts**: separate per-window prompts with a lone `---` line directly in the main prompt (or in the Continuation accordion's window prompts box); LoRA tags are preserved cleanly across windows.
- **Checkpoints**: `Save continuation latent` defaults **ON** (safe for still outputs — stills skip latent saving), saving `.h3cont.safetensors` (trailing window) and optional stitched `.h3full.safetensors` (full multi-window clip with `window_specs` prompts/seeds) next to each MP4.
- **Crossfade & Stitching**: optional MP4 stitching with pixel/audio crossfade (default 6 frames) or lossless hard-cut concat.

---

## 2. 2-Stage Video Latent Upscaling & From-Latent Refinement

Draft fast at lower spatial resolution and refine at full resolution without decoding intermediate pixels:

- **2-Stage (`0.5x`, `0.6x`)**: Stage 1 drafts the full clip at half/0.6× resolution; LBH-123-AI's 3D temporal latent upscaler enlarges the video latent; Stage 1 audio is pinned bit-exact; Stage 2 runs a short Euler refine pass (1–6 steps) using either the **Current model / LoRA** or the **Open-H3 Regenerate 2K LoRA**.
- **From latent**: load any saved `.h3cont.safetensors` or `.h3full.safetensors` checkpoint and upscale/refine it directly (with a `Latent upscale factor` slider `1.0x–4.0x` that auto-computes 32px-snapped `Width × Height`, automatic multi-window prompt/LoRA restoration, and an `Ignore latent LoRAs` override toggle).
- **Dynamic VRAM token budgeting**: automatically scales the Stage-2 refine sub-chunk token ceiling (`56k` @ 24 GiB, `88k` @ 32 GiB, `152k` @ 48 GiB) and streams large on-the-fly quantized LoRAs to avoid OOMs.

---

## 3. Veda Sparse Attention & H3-Sparse Attention

Selectable directly in the H3 prompt bar (`Attention` control):

- **Default (Dense)**: standard exact attention.
- **Veda**: learned sparse video/reference attention (`forge_h3/native/veda/`) with automatic small-grid fallback to dense attention to prevent wobble on short/small grids.
- **H3 Sparse**: native 0–100% sparse video attention keeping text, keyframe, and audio tokens exact (with VSA 10% support for FastH3).

---

## 4. Temporal De-Smear (4x) & 48 fps Output

Reduces fast-motion smearing, ghosting, and roping caused by H3's 4× temporal VAE compression (`forge_h3/temporal_desmear.py`):

- **Modes**: `Off`, `Auto (1x–4x)`, `Gentle (1x–2x)`, `Full 2x`, `Full 4x`.
- Scores motion per 17-frame H3 block in latent space (with hard-cut filtering), expands only active motion bursts using the MiniMax H3 temporal latent upscaler, and runs a short masked Euler repair pass with frozen blocks and audio pinned bit-exact.
- **Output 48 fps**: decodes the dilated frames directly to **48 fps** at zero extra GPU sampling compute; fully synced with audio duration and frame-by-frame Upscale export (`-upscaled.mp4`).

---

## 5. Trim / Salvage Latent

Salvage good opening footage from a clip that drifted or glitched late in generation (`forge_h3/extend.py:trim_checkpoint` + Continuation accordion UI):

- Slices `.h3cont.safetensors` or `.h3full.safetensors` strictly on the legal causal H3 grid (`17k + 5` frames, `>= 22`), trims matching `audio_latent` and `window_specs`, and trims the companion MP4 (handling both 24 fps and 48 fps sources).
- Includes cutoff frame preview (from companion MP4 or `taeh3.safetensors` fallback) and 1-click load into the Start anchor to re-roll the rest of the clip.

---

## 6. Multi-Frame Storyboard Live Preview & Mid-Step Interrupt

- **Multi-Frame Storyboard Preview (`Settings → MiniMax H3 → [H3] Live preview layout`)**: when Forge's Live Preview method is TAESD and `taeh3.safetensors` is present, streams `2x2` (4 frames) or `2x3` (6 frames) evenly spaced frames across the clip in fp16 at constant VRAM, and resets the preview step counter cleanly on every H3 pass/window.
- **Mid-Step Interrupt**: checks Forge's Interrupt/Skip signal inside DiT block execution so generation stops within 1–2 blocks rather than waiting for an entire step, and skips discarded video VAE decoding on cancel.

---

## 7. Privacy-Safe OOM Diagnostics

Hooks `backend.memory_management.is_oom` (`forge_h3/native/oom_diag.py`) to print a paste-ready diagnostic block *before* Forge unloads models on OOM:

- Reports GPU/VRAM allocation, fragmentation, retries, system RAM, loaded models (GPU/CPU split), H3 latent/token counts, attention mode, LoRA streaming stats, active execution phase (`text_encode`, `video_vae_encode`, `dit_blocks`, `latent_upscale`, `stage2_refine`, `desmear_upscale`, `desmear_repair`, `better_sound`, `video_vae_decode`, `audio_vae_decode`, `taeh3_preview`), and a sanitized compact traceback.
- **Strictly excludes** prompts, negative prompts, LoRA/checkpoint filenames, host usernames, drive letters, and absolute/UNC file paths.

---

## 8. Portable Relative Paths & Share-Safe MP4 Metadata

Controlled under **`Settings → MiniMax H3`**:

- **`[H3] Store relative paths in latents & sidecars` (`h3_relative_paths`, default `True`)**:
  - Stores `previous_video` in `.h3cont`/`.h3full` checkpoints and `previous_video`/`end_video` in `.json` sidecars as POSIX-style relative paths (e.g., `00042-12345.mp4` or `2026-12-26/00042-12345.mp4`) instead of raw `F:\Users\...\outputs\...` host paths.
  - Redacts Gradio temp paths (`C:\Users\...\Temp\gradio\...`, `/tmp/gradio/...`) and external absolute/UNC paths so host usernames never leak.
  - Makes `.h3cont`/`.h3full` libraries portable across Windows ↔ Linux moves while staying 100% backward-compatible with legacy absolute paths and rejecting `..` path traversal and symlink escapes.
- **`[H3] Embed prompt metadata in MP4` (`h3_embed_mp4_metadata`, default `True`)**:
  - Keep ON for drag-and-drop infotext restore in Forge Neo; turn OFF to write empty `comment=` metadata on exported and upscaled MP4s.
- **Lossless metadata strip helper (`forge_h3.media.strip_metadata`)**: atomically re-muxes any existing MP4 with `-c copy -map_metadata -1 -movflags +faststart` for share-safe exports without re-encoding.

---

## 9. Offline Companion Tools (`tools/`)

Zero-dependency standalone tools that never touch Forge Neo runtime state:

- **`tools/h3-media-lab.html`**: single-file, 100% offline, CSP-locked (`default-src 'none'`) browser studio for synchronized A/B video comparison (side-by-side & draggable wipe slider, 24/48 fps frame stepping), WebAudio A/B + Bridge loop-seam tester, `<1 ms` header-only binary diff across MP4/PNG/JSON/`.h3cont`/`.h3full`, 1-click exact-frame PNG export, and `17k + 5` trim calculator.
- **`tools/h3_orphan_reaper.py`**: Python 3.12 stdlib-only CLI (dry-run by default — never deletes files) using header-only safetensors reads to find orphaned `.h3cont`/`.h3full` checkpoints and broken `.json` sidecars, detect duplicate checkpoints/LoRAs (`--find-dupes`), safely move orphans to a reversible quarantine (`--quarantine <dir>` / `--undo <dir>`), and generate a searchable offline XSS-safe HTML gallery (`--gallery <out.html>`, with optional `--redact-prompts`).
