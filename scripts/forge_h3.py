"""Forge Neo and reForge discover this always-on script when the extension is installed."""

import sys
import traceback
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules import script_callbacks, scripts, shared

from forge_h3 import integration, reforge, ui
from forge_h3.native import compat

ENABLED = False
# reForge (Panchovix) runs H3 itself: there the extension adds what it lacks (forge_h3/reforge.py)
REFORGE = reforge.available()

_problems = (reforge if REFORGE else compat).check()

if _problems:
    (reforge if REFORGE else compat).report(_problems)
else:
    try:
        if REFORGE:
            reforge.apply()
        else:
            from forge_h3.native import patches

            patches.apply()
        ENABLED = True
    except Exception:
        print(f"[MiniMax H3] failed to enable, {'reForge' if REFORGE else 'Forge Neo'} is unchanged:")
        traceback.print_exc()

if ENABLED and not REFORGE:
    try:
        from forge_h3.native import presets

        presets.hook()  # Forge Neo's preset registry: on every load, since a UI reload clears the callbacks
    except Exception as e:
        print(f"[MiniMax H3] could not add its UI presets: {e}")


class Script(scripts.Script):
    sorting_priority = 10
    create_group = False

    def title(self):
        return "MiniMax H3"

    def show(self, is_img2img):
        return scripts.AlwaysVisible if ENABLED else False

    def ui(self, is_img2img):
        self.panel = ui.Panel(is_img2img)
        self.infotext_fields = (self.panel.infotext_fields + self.panel.frame_infotext_fields
                                + self.panel.video_infotext_fields)
        return self.panel.inputs

    def before_process(self, p, output="Video", include_audio=True, audio_shift=3.0, *media):
        # the panel's reference and guide media, and its Last frame (integration.panel_media, panel_frames)
        integration.script_before_process(p, output, include_audio, audio_shift, *media)

    def process(self, p, *args):
        # the panel's Blank reference; an API call that sends fewer arguments gets the defaults
        integration.process(p, *args[integration.PANEL_BLANK])

    def process_before_every_sampling(self, p, *args, **kwargs):
        integration.before_sampling(p, kwargs["noise"])

    def post_sample(self, p, ps, *args):
        integration.after_sampling(p)

    def postprocess(self, p, processed, *args):
        integration.postprocess(p, processed)


if REFORGE:
    from forge_h3 import reforge_ui

    class Script(scripts.Script):  # noqa: F811 - the one above is Forge Neo's
        """reForge: the fields it has no control for, and the steps around its own generation."""

        sorting_priority = 10
        create_group = False
        media_tabs = ("video",)  # reForge's Video tab too

        def title(self):
            return reforge.SCRIPT_TITLE

        def show(self, is_img2img):
            return scripts.AlwaysVisible if ENABLED else False

        def ui(self, is_img2img):
            tab = self.tabname if self.tabname in scripts.MEDIA_TABS else "img2img" if is_img2img else "txt2img"
            self.panel = reforge_ui.Panel(tab)
            self.infotext_fields = self.panel.infotext_fields
            return self.panel.inputs

        def process(self, p, *args):
            reforge.start(p, args)

        def process_before_every_sampling(self, p, *args, **kwargs):
            reforge.before_sampling(p)

        def postprocess(self, p, processed, *args):
            reforge.finish()


def settings():
    section = ("forge_h3", "MiniMax H3")
    shared.opts.add_option("h3_ffmpeg_path", shared.OptionInfo("", "H3 FFmpeg executable (empty = automatic)", section=section))
    shared.opts.add_option(
        "h3_use_nvenc",
        shared.OptionInfo(False, "[H3] Use NVENC (h264_nvenc) for MP4 export", section=section)
        .info("Off by default (uses libx264 -preset fast -crf 18). When enabled, uses h264_nvenc VBR CQ 18 for outputs up to 4096 px and automatically falls back to libx264 on failure."),
    )
    import gradio as gr

    shared.opts.add_option(integration.OUTPUT_SCALE_SETTING,
                           shared.OptionInfo("1", "[H3] Output scale", gr.Radio,
                                             {"choices": list(integration.OUTPUT_SCALES)}, section=section)
                           .info("still images only: shrinks the decoded picture with an exact area filter, for less "
                                 "pixel-level grit; from 16 MP, 3/4 gives 9 MP, 2/3 gives 7 MP, 1/2 gives 4 MP"))
    shared.opts.add_option(integration.SMALL_SIZE_SETTING,
                           shared.OptionInfo(integration.SMALL_SIZE_CANVAS, "[H3] MiniMax-H3-Image below 4 MP", gr.Radio,
                                             {"choices": list(integration.SMALL_SIZES)}, section=section)
                           .info("MiniMax-H3-Image works from about 4 MP: a smaller Width x Height is generated at 4 MP "
                                 "with the same proportions and shrunk to the size asked with an exact area filter (as "
                                 "Wan2GP does), or generated as asked; the infotext records the size generated"))
    # the H3-Image LCM sampler's fresh-noise scale at its first and last noise step (native/lcm.py, aoleg's fork)
    from forge_h3.native import lcm
    low, high = lcm.S_NOISE_RANGE
    noise_slider = {"minimum": low, "maximum": high, "step": 0.05}
    shared.opts.add_option(lcm.S_NOISE_START_SETTING,
                           shared.OptionInfo(lcm.S_NOISE_START, "[H3] LCM noise, first step", gr.Slider, noise_slider,
                                             section=section, infotext=lcm.S_NOISE_START_INFOTEXT)
                           .info("H3-Image LCM sampler: the fresh noise added after the first step, as a multiple of "
                                 "the step's sigma; above 1 adds fine detail, below 1 smooths"))
    shared.opts.add_option(lcm.S_NOISE_END_SETTING,
                           shared.OptionInfo(lcm.S_NOISE_END, "[H3] LCM noise, last step", gr.Slider, noise_slider,
                                             section=section, infotext=lcm.S_NOISE_END_INFOTEXT)
                           .info("H3-Image LCM sampler: the same at the last step that adds noise; the steps between "
                                 "run linearly from first to last. Set both alike for a flat scale"))
    from forge_h3.native import taeh3
    shared.opts.add_option(
        taeh3.LIVE_PREVIEW_GRID_SETTING,
        shared.OptionInfo(
            taeh3.DEFAULT_PREVIEW_GRID,
            "[H3] Live preview layout",
            gr.Radio,
            {"choices": list(taeh3.PREVIEW_GRID_CHOICES)},
            section=section,
        ).info(
            "video live preview contact sheet when Settings > Live previews > Live preview method is TAESD "
            "(2x2 or 2x3 evenly spaced frames from start to end, decoded chunk-by-chunk at constant VRAM; "
            "still images always show a single frame)"
        ),
    )
    shared.opts.add_option(
        integration.EMBED_MP4_METADATA_SETTING,
        shared.OptionInfo(
            True,
            "[H3] Embed prompt metadata in MP4",
            section=section,
        ).info(
            "embed Forge infotext (prompt, seed, LoRAs) in the MP4 comment tag so dragging the MP4 back into "
            "Forge restores parameters; turn off for share-safe MP4 exports with empty comment metadata"
        ),
    )
    shared.opts.add_option(
        integration.RELATIVE_PATHS_SETTING,
        shared.OptionInfo(
            True,
            "[H3] Store relative paths in latents & sidecars",
            section=section,
        ).info(
            "store POSIX-style relative paths (instead of raw drive letters/usernames) in .h3cont/.h3full "
            "checkpoints and .json sidecars for privacy and Windows/Linux portability"
        ),
    )
    from forge_h3 import audio_seam
    shared.opts.add_option(
        audio_seam.SMART_AUDIO_SEAM_SETTING,
        shared.OptionInfo(
            True,
            "[H3] Smart-weld audio seams (low-energy splice + RMS gain match)",
            section=section,
        ).info(
            "places the <= 35 ms equal-power audio crossfade at the quietest valley inside the overlap window "
            "and smoothly matches RMS level (+/- 3 dB, decaying over 1 s) across continuation seams"
        ),
    )
    shared.opts.add_option(
        audio_seam.LOSSLESS_AUDIO_SIDECAR_SETTING,
        shared.OptionInfo(
            True,
            "[H3] Save lossless PCM audio sidecar (.h3audio.wav) for chained continuations",
            section=section,
        ).info(
            "saves a 32 kHz stereo PCM sidecar next to continuation MP4s so chained extensions avoid repeated "
            "AAC decode/re-encode loss and mux AAC once at export"
        ),
    )
    from forge_h3.native import circular_loop
    shared.opts.add_option(
        circular_loop.CIRCULAR_LOOP_VIEWS_SETTING,
        shared.OptionInfo(
            circular_loop.DEFAULT_CIRCULAR_LOOP_VIEWS,
            "[H3] Native circular loop mode",
            gr.Radio,
            {"choices": list(circular_loop.CIRCULAR_LOOP_VIEWS_CHOICES)},
            section=section,
        ).info(
            "when Start anchor = None and End anchor = Loop: '1 (Fast + Rotate)' runs 1 DiT pass/step and rolls "
            "the wrap boundary each step; '2 (Clean Audio, ~1.8x)' adds a half-rotated pass for cosine-blended "
            "seam-free audio"
        ),
    )
    if REFORGE:
        reforge.add_settings(section)


if ENABLED or not REFORGE:
    script_callbacks.on_ui_settings(settings)
# a rebuilt UI starts with no panels: the ones of a previous build can never bind again
if REFORGE:
    script_callbacks.on_before_ui(reforge_ui.reset)
    script_callbacks.on_after_component(reforge_ui.capture)
    script_callbacks.on_script_unloaded(reforge_ui.reset)
else:
    if ENABLED:
        # Also called in patches.apply(); idempotent via _h3_wrapped so hooks survive UI reloads.
        script_callbacks.on_before_ui(patches.hook_ui_save)
        script_callbacks.on_before_ui(patches.hook_image_data)
        script_callbacks.on_infotext_pasted(integration.on_infotext_pasted)
    script_callbacks.on_before_ui(ui.reset)
    script_callbacks.on_after_component(ui.capture)
    script_callbacks.on_ui_tabs(ui.bind_all)
    def _on_app_started(demo=None, app=None, *_args):
        ui.check_bindings(demo, app)
        try:
            from forge_h3 import spot_repair_routes

            spot_repair_routes.register_routes(app)
        except Exception as e:
            print(f"[MiniMax H3] could not register Spot-Repair routes: {e}")

    script_callbacks.on_app_started(_on_app_started)
    script_callbacks.on_script_unloaded(ui.reset)
