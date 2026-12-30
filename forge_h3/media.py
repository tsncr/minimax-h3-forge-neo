"""Atomic local exports using the system's FFmpeg or the one imageio-ffmpeg brings (see install.py).

Video frames go to FFmpeg as raw RGB through its standard input: writing them as PNG files first is slower than
sampling a whole clip.
"""

import io
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import wave
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL.PngImagePlugin import PngInfo

from .contracts import (
    FPS,
    MAX_AUDIO_CROSSFADE_SECONDS,
    SAMPLE_RATE,
    GenerationCancelled,
    H3Error,
)

# front left/right plus the center (a mono file's only channel), renormalized so nothing clips
MIX_TO_STEREO = "pan=stereo|FL<FL+FC|FR<FR+FC"

_NVENC_MAX_DIM = 4096
_NVENC_ARGS = ("-c:v", "h264_nvenc", "-rc", "vbr", "-b:v", "0", "-preset", "p4", "-cq", "18")
_X264_FALLBACK_ARGS = ("-c:v", "libx264", "-preset", "fast", "-crf", "18")


def _nvenc_opted_in() -> bool:
    """Return True only when the user explicitly opted into NVENC via the `h3_use_nvenc` Forge Setting."""
    try:
        from modules import shared

        opts = getattr(shared, "opts", None)
        if opts is None:
            return False
        getter = getattr(opts, "get", None)
        if callable(getter):
            return bool(getter("h3_use_nvenc", False))
        return bool(getattr(opts, "h3_use_nvenc", False))
    except Exception:
        return False


def _video_encoder_args(
    ffmpeg: str = "",
    *,
    width: int | None = None,
    height: int | None = None,
    allow_nvenc: bool | None = None,
) -> list[str]:
    """Select H.264 encoder flags: `libx264 -preset fast -crf 18` by default, or opt-in NVENC VBR CQ 18 (<=4096 px)."""
    use_nvenc = _nvenc_opted_in() if allow_nvenc is None else bool(allow_nvenc)
    if (
        use_nvenc
        and (width is None or int(width) <= _NVENC_MAX_DIM)
        and (height is None or int(height) <= _NVENC_MAX_DIM)
    ):
        return list(_NVENC_ARGS)
    return list(_X264_FALLBACK_ARGS)


def _swap_nvenc_for_x264(command: list[str]) -> list[str]:
    """Replace `_NVENC_ARGS` slice in an FFmpeg command with `_X264_FALLBACK_ARGS`."""
    nv = list(_NVENC_ARGS)
    n = len(nv)
    for i in range(len(command) - n + 1):
        if command[i : i + n] == nv:
            return command[:i] + list(_X264_FALLBACK_ARGS) + command[i + n :]
    return command


def find_ffmpeg(configured=""):
    if configured:
        candidate = Path(configured).expanduser()
        if candidate.is_file():
            return str(candidate.resolve())
        raise H3Error("H3 FFmpeg executable does not exist. Correct it in Settings.")
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg
        executable = imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        raise H3Error("FFmpeg is missing and could not be installed automatically. Restart Forge with internet access, "
                      "install FFmpeg, or set H3 FFmpeg executable in Settings.") from None
    return executable


def read_audio(path, ffmpeg=""):
    """The sound of an audio or video file as stereo float32 [2, samples] at H3's 32 kHz in [-1, 1]; FFmpeg resamples.
    Mono goes to both channels at full level (plain -ac 2 lowers it by 3 dB) and surround folds into the front pair."""
    command = [find_ffmpeg(ffmpeg), "-v", "error", "-nostdin", "-i", str(path), "-vn", "-af", MIX_TO_STEREO,
               "-ar", str(SAMPLE_RATE), "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    name = Path(path).name
    try:
        result = subprocess.run(command, capture_output=True, check=False)
    except OSError as exc:
        raise H3Error(f"FFmpeg could not start to read {name}: {exc}") from None
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip().splitlines()
        raise H3Error(f"FFmpeg could not read the audio of {name}: {detail[-1] if detail else 'unknown error'}")
    samples = np.frombuffer(result.stdout, dtype="<f4")
    if not samples.size:
        raise H3Error(f"{name} has no audio.")
    return np.clip(samples.reshape(-1, 2).T, -1.0, 1.0).copy()


def delay_audio(audio, samples: int):
    """Stereo audio [2, n] starting samples later, silence before it."""
    audio = np.asarray(audio, dtype=np.float32)
    return np.concatenate([np.zeros((audio.shape[0], samples), dtype=np.float32), audio], axis=1)


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    seconds: float
    has_audio: bool


def _report(path, ffmpeg=""):
    """FFmpeg's own description of a file (imageio's bundled FFmpeg comes without ffprobe)."""
    try:
        result = subprocess.run([find_ffmpeg(ffmpeg), "-hide_banner", "-nostdin", "-i", str(path)],
                                capture_output=True, check=False)
    except OSError as exc:
        raise H3Error(f"FFmpeg could not start to read {Path(path).name}: {exc}") from None
    return result.stderr.decode("utf-8", "replace")


def _video_size(report):
    # the first real video stream: an MP3's cover art is a one-picture "(attached pic)" stream
    for line in report.splitlines():
        size = re.search(r"Stream #\S+.*?: Video: .*?(\d{2,5})x(\d{2,5})", line)
        if size and "(attached pic)" not in line:
            return int(size.group(1)), int(size.group(2))
    return None


def media_kind(path, ffmpeg="") -> str:
    """"video" for a file with moving pictures, "audio" for sound alone (cover art aside)."""
    report = _report(path, ffmpeg)
    if _video_size(report):
        return "video"
    if re.search(r"Stream #\S+.*?: Audio:", report):
        return "audio"
    raise H3Error(f"FFmpeg found no video or audio in {Path(path).name}.")


def probe_video(path, ffmpeg="") -> VideoInfo:
    """Size (as FFmpeg decodes it, phone rotation applied), duration and sound of a video."""
    name = Path(path).name
    report = _report(path, ffmpeg)
    size = _video_size(report)
    duration = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", report)
    if size is None or duration is None:
        raise H3Error(f"FFmpeg found no video in {name}.")
    width, height = size
    rotation = re.search(r"rotation of (-?\d+(?:\.\d+)?) degrees", report)
    if rotation and round(abs(float(rotation.group(1)))) % 180 == 90:
        width, height = height, width
    hours, minutes, seconds = duration.groups()
    return VideoInfo(width, height, int(hours) * 3600 + int(minutes) * 60 + float(seconds),
                     re.search(r"Stream #\S+.*?: Audio:", report) is not None)


def read_video(path, width, height, max_frames, ffmpeg="", cover=False):
    """The frames of a video at H3's 24 FPS, scaled to width x height, as uint8 [frames, height, width, 3] (at most
    max_frames from the start); cover keeps the aspect ratio and crops the center instead of stretching."""
    scale = f"scale={width}:{height}:flags=lanczos"
    if cover:
        scale = f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height}"
    command = [find_ffmpeg(ffmpeg), "-v", "error", "-nostdin", "-i", str(path), "-an",
               "-vf", f"fps={FPS},{scale}", "-frames:v", str(int(max_frames)),
               "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    name = Path(path).name
    try:
        result = subprocess.run(command, capture_output=True, check=False)
    except OSError as exc:
        raise H3Error(f"FFmpeg could not start to read {name}: {exc}") from None
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip().splitlines()
        raise H3Error(f"FFmpeg could not read the frames of {name}: {detail[-1] if detail else 'unknown error'}")
    frame = width * height * 3
    count = len(result.stdout) // frame
    return np.frombuffer(result.stdout[:count * frame], dtype=np.uint8).reshape(count, height, width, 3)


def read_frame(path, *, which: str = "first", frame_index: int | None = None, ffmpeg: str = ""):
    """Extract a single RGB PIL Image ('first' or 'last' frame) from a video using FFmpeg."""
    if which not in ("first", "last"):
        raise H3Error(f"Unsupported frame selector: {which!r} (expected 'first' or 'last').")
    from PIL import Image

    exe = find_ffmpeg(ffmpeg)
    name = Path(path).name
    if which == "first":
        commands = [
            [
                exe, "-v", "error", "-nostdin",
                *(["-ss", f"{int(frame_index) / FPS:.6f}"] if frame_index is not None and int(frame_index) > 0 else []),
                "-i", str(path), "-an", "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-",
            ]
        ]
    else:
        commands = [
            [
                exe, "-v", "error", "-nostdin", "-sseof", "-1",
                "-i", str(path), "-an", "-vf", "reverse", "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-",
            ],
            [
                exe, "-v", "error", "-nostdin",
                "-i", str(path), "-an", "-vf", "reverse", "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-",
            ],
        ]

    last_err = "empty output"
    for command in commands:
        try:
            result = subprocess.run(command, capture_output=True, check=False)
        except OSError as exc:
            raise H3Error(f"FFmpeg could not start to read {name}: {exc}") from None
        if result.returncode == 0 and result.stdout:
            img = Image.open(io.BytesIO(result.stdout)).convert("RGB")
            img.load()
            return img
        lines = result.stderr.decode("utf-8", "replace").strip().splitlines()
        last_err = lines[-1] if lines else "empty output"
    raise H3Error(f"FFmpeg could not read the {which} frame of {name}: {last_err}")


def _write_wave(audio, path, samples, sample_rate: int = SAMPLE_RATE):
    if hasattr(audio, "detach"):
        audio = audio.detach().float().cpu().numpy()
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        audio = audio[None, :]
    if audio.ndim != 2 or audio.shape[0] not in (1, 2) or not audio.shape[1]:
        raise H3Error("H3 audio must have shape [channels, samples] with one or two channels.")
    if not np.isfinite(audio).all():
        raise H3Error("H3 audio has NaN or Inf samples. Turn off Include generated audio to keep the video.")
    sr = max(1, int(sample_rate or SAMPLE_RATE))
    aligned = np.zeros((audio.shape[0], samples), dtype=np.float32)
    count = min(samples, audio.shape[1])
    aligned[:, :count] = audio[:, :count]
    pcm = (np.clip(aligned, -1, 1).T * 32767).astype("<i2")
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(pcm.shape[1])
        writer.setsampwidth(2)
        writer.setframerate(sr)
        writer.writeframes(pcm.tobytes())


def frame_array(frames) -> np.ndarray:
    """[T, H, W, 3] uint8 from PIL images or such an array; H and W even, as yuv420p needs."""
    if isinstance(frames, np.ndarray):
        array = frames
    else:
        frames = list(frames)
        if len({frame.size for frame in frames}) > 1:
            raise H3Error("H3 frames must have equal, even dimensions.")
        array = np.stack([np.asarray(frame.convert("RGB")) for frame in frames]) if frames else np.zeros((0, 2, 2, 3), np.uint8)
    if array.ndim != 4 or array.shape[-1] != 3 or array.dtype != np.uint8:
        raise H3Error("H3 frames must be RGB images.")
    if not len(array):
        raise H3Error("The H3 backend returned no frames.")
    if array.shape[1] % 2 or array.shape[2] % 2:
        raise H3Error("H3 frames must have equal, even dimensions.")
    return np.ascontiguousarray(array)


@contextmanager
def _scratch_folder(parent, prefix):
    """A work folder next to the result that inherits the output folder's permissions. tempfile's folders are private
    (on Windows only the owner, SYSTEM and Administrators) and a file moved out keeps that, so a Forge started as
    administrator would save videos the user cannot open."""
    while True:
        folder = Path(parent) / f"{prefix}{secrets.token_hex(6)}"
        try:
            folder.mkdir()
            break
        except FileExistsError:
            continue
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _make_scratch_dir(parent: Path | None, prefix: str) -> Path:
    if parent is None:
        return Path(tempfile.mkdtemp(prefix=prefix))
    parent.mkdir(parents=True, exist_ok=True)
    while True:
        folder = parent / f"{prefix}{secrets.token_hex(6)}"
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            continue


def export_video(frames, audio, output, *, ffmpeg="", infotext="", cancelled=lambda: False, transform=None,
                 fps: int = FPS):
    """frames: [T, H, W, 3] uint8 or PIL images; audio: [channels, samples] at 32 kHz, cut or padded to the clip's
    length, or None; transform: a function applied to each frame on its way to FFmpeg (an upscaler), which must give
    every frame the same even size."""
    out_fps = max(1, int(fps or FPS))
    array = frame_array(frames)
    count = len(array)
    first = np.ascontiguousarray(transform(array[0])) if transform else array[0]
    height, width = first.shape[:2]
    if first.shape[-1] != 3 or height % 2 or width % 2:
        raise H3Error("H3 frames must have equal, even dimensions.")
    target = Path(output).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    executable = find_ffmpeg(ffmpeg)
    encoder_args = _video_encoder_args(executable, width=width, height=height)
    with _scratch_folder(target.parent, ".h3-export-") as scratch:
        encoded = scratch / "result.mp4"
        base_prefix = [executable, "-hide_banner", "-loglevel", "error", "-y",
                       "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-framerate", str(out_fps),
                       "-i", "pipe:0"]
        if audio is not None:
            _write_wave(audio, scratch / "audio.wav", round(count / out_fps * SAMPLE_RATE))
            base_prefix += ["-i", str(scratch / "audio.wav"), "-map", "0:v:0", "-map", "1:a:0",
                            "-c:a", "aac", "-b:a", "192k"]
        else:
            base_prefix += ["-an"]
        errors = scratch / "ffmpeg.log"

        attempts = [encoder_args]
        if "h264_nvenc" in encoder_args:
            attempts.append(list(_X264_FALLBACK_ARGS))

        for attempt_idx, enc_args in enumerate(attempts):
            command = [
                *base_prefix, "-frames:v", str(count), *enc_args,
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                "-metadata", "comment=" + infotext, str(encoded),
            ]
            process = None
            try:
                with open(errors, "wb") as log:
                    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log,
                                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    try:
                        for n, frame in enumerate(array):
                            if cancelled():
                                raise GenerationCancelled("H3 export cancelled.")
                            if transform and n:
                                frame = np.ascontiguousarray(transform(frame))
                                if frame.shape != first.shape:
                                    raise H3Error("H3 frames must have equal, even dimensions.")
                            out_frame = first if n == 0 else frame
                            if not out_frame.flags.c_contiguous:
                                out_frame = np.ascontiguousarray(out_frame)
                            process.stdin.write(memoryview(out_frame).cast("B"))
                        process.stdin.close()
                        process.wait(timeout=600)
                    except BaseException:
                        process.kill()
                        process.wait()
                        try:
                            process.stdin.close()
                        except OSError:
                            pass
                        raise
            except BrokenPipeError:
                pass  # FFmpeg stopped reading: its own error is in the log
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise H3Error(f"H3 video export failed: {exc}") from exc
            if process is not None and not process.returncode and encoded.is_file():
                break
            if attempt_idx + 1 < len(attempts) and not cancelled():
                encoded.unlink(missing_ok=True)
                continue
            message = errors.read_text(encoding="utf-8", errors="replace")[-2000:] if errors.is_file() else ""
            raise H3Error("H3 video export failed: " + message)
        if cancelled():
            raise GenerationCancelled("H3 export cancelled.")
        os.replace(encoded, target)
    return str(target)


class StreamingVideoWriter:
    """Stream `[N, H, W, 3]` uint8 RGB frame chunks directly to FFmpeg without buffering the full clip in RAM.

    Opens a video-only FFmpeg ``Popen`` pipe on the first non-empty ``write_frames`` call and writes each frame via
    zero-copy ``memoryview``. ``finalize`` closes the pipe and performs a fast ``-c:v copy`` remux with optional
    AAC audio, ``+faststart``, and metadata into an atomic output file. Always call ``abort()`` (or use ``with``)
    on error or cancellation to terminate FFmpeg and clean up scratch files.
    """

    def __init__(
        self,
        *,
        fps: int = FPS,
        ffmpeg: str = "",
        scratch_parent: str | Path | None = None,
        cancelled=None,
    ):
        self.fps = max(1, int(fps or FPS))
        self._ffmpeg_configured = ffmpeg
        self._ffmpeg: str = ""
        self._scratch_parent = Path(scratch_parent).resolve() if scratch_parent else None
        self._cancelled = cancelled if callable(cancelled) else (lambda: False)
        self._scratch_dir: Path | None = None
        self._video_tmp: Path | None = None
        self._log_path: Path | None = None
        self._log_file = None
        self._proc: subprocess.Popen | None = None
        self._width: int = 0
        self._height: int = 0
        self._frame_count: int = 0
        self._closed: bool = False
        self._aborted: bool = False
        self._allow_nvenc: bool | None = None
        self._using_nvenc: bool = False
        self._chunks_written: int = 0

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    def __enter__(self) -> "StreamingVideoWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._closed:
            self.abort()

    def _start(self, width: int, height: int) -> None:
        if width <= 0 or height <= 0 or width % 2 or height % 2:
            raise H3Error("H3 frames must have equal, even dimensions.")
        self._ffmpeg = find_ffmpeg(self._ffmpeg_configured)
        encoder_args = _video_encoder_args(
            self._ffmpeg, width=width, height=height, allow_nvenc=self._allow_nvenc
        )
        self._using_nvenc = "h264_nvenc" in encoder_args
        self._scratch_dir = _make_scratch_dir(self._scratch_parent, ".h3-stream-")
        self._video_tmp = self._scratch_dir / "video_only.mp4"
        self._log_path = self._scratch_dir / "ffmpeg.log"
        command = [
            self._ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-framerate", str(self.fps),
            "-i", "pipe:0",
            "-an",
            *encoder_args,
            "-pix_fmt", "yuv420p",
            str(self._video_tmp),
        ]
        try:
            self._log_file = open(self._log_path, "wb")
            self._proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=self._log_file,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            self.abort()
            if self._using_nvenc:
                self._aborted = False
                self._closed = False
                self._allow_nvenc = False
                self._using_nvenc = False
                self._start(width, height)
                return
            raise H3Error(f"H3 video export failed: {exc}") from exc
        self._width = width
        self._height = height

    def _read_log_tail(self) -> str:
        if self._log_file is not None:
            try:
                self._log_file.flush()
            except OSError:
                pass
        if self._log_path is not None and self._log_path.is_file():
            return self._log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        return ""

    def _fallback_restart_x264(self, width: int, height: int) -> None:
        self.abort()
        self._aborted = False
        self._closed = False
        self._frame_count = 0
        self._allow_nvenc = False
        self._using_nvenc = False
        self._start(width, height)

    def write_frames(self, frames_uint8: np.ndarray) -> int:
        """Write a `[N, H, W, 3]` uint8 RGB array chunk zero-copy to FFmpeg's stdin pipe."""
        if self._closed or self._aborted:
            raise H3Error("StreamingVideoWriter is already closed.")
        if not isinstance(frames_uint8, np.ndarray):
            raise H3Error("H3 frames must be RGB images.")
        if frames_uint8.ndim != 4 or frames_uint8.shape[-1] != 3 or frames_uint8.dtype != np.uint8:
            raise H3Error("H3 frames must be RGB images.")
        count = int(frames_uint8.shape[0])
        if count == 0:
            return 0
        height, width = int(frames_uint8.shape[1]), int(frames_uint8.shape[2])
        if height % 2 or width % 2:
            self.abort()
            raise H3Error("H3 frames must have equal, even dimensions.")
        if self._proc is None:
            self._start(width, height)
        elif height != self._height or width != self._width:
            self.abort()
            raise H3Error("H3 frames must have equal, even dimensions.")

        for attempt in range(2):
            assert self._proc is not None and self._proc.stdin is not None
            written = 0
            try:
                for idx in range(count):
                    if self._cancelled():
                        self.abort()
                        raise GenerationCancelled("H3 export cancelled.")
                    frame = frames_uint8[idx]
                    if not frame.flags.c_contiguous:
                        frame = np.ascontiguousarray(frame)
                    self._proc.stdin.write(memoryview(frame).cast("B"))
                    written += 1
                    self._frame_count += 1
                self._chunks_written += 1
                return written
            except GenerationCancelled:
                raise
            except BrokenPipeError:
                try:
                    self._proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
                message = self._read_log_tail()
                if attempt == 0 and self._using_nvenc and self._chunks_written == 0:
                    self._fallback_restart_x264(width, height)
                    continue
                self.abort()
                raise H3Error("H3 video export failed: " + message) from None
            except OSError as exc:
                message = self._read_log_tail()
                if attempt == 0 and self._using_nvenc and self._chunks_written == 0:
                    self._fallback_restart_x264(width, height)
                    continue
                self.abort()
                raise H3Error(f"H3 video export failed: {message or exc}") from exc
        raise H3Error("H3 video export failed.")

    def finalize(
        self,
        output_path,
        audio=None,
        *,
        sample_rate: int = SAMPLE_RATE,
        metadata: dict[str, str] | str | None = None,
        infotext: str | None = None,
    ) -> str:
        """Close the video pipe and perform a fast `-c:v copy` mux with optional AAC audio, `+faststart`, and metadata."""
        if self._closed or self._aborted:
            raise H3Error("StreamingVideoWriter is already closed.")
        if self._proc is None or self._frame_count == 0 or self._video_tmp is None:
            self.abort()
            raise H3Error("The H3 backend returned no frames.")

        target = Path(output_path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        sr = max(1, int(sample_rate or SAMPLE_RATE))
        try:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except OSError:
                pass
            try:
                self._proc.wait(timeout=600)
            except subprocess.TimeoutExpired as exc:
                self._proc.kill()
                self._proc.wait()
                raise H3Error(f"H3 video export failed: {exc}") from exc
            if self._log_file is not None:
                try:
                    self._log_file.close()
                except OSError:
                    pass
                self._log_file = None
            if self._proc.returncode or not self._video_tmp.is_file():
                message = self._read_log_tail()
                raise H3Error("H3 video export failed: " + message)
            if self._cancelled():
                raise GenerationCancelled("H3 export cancelled.")

            with _scratch_folder(target.parent, ".h3-mux-") as mux_scratch:
                muxed = mux_scratch / "result.mp4"
                mux_cmd = [
                    self._ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(self._video_tmp),
                ]
                if audio is not None:
                    wav_path = mux_scratch / "audio.wav"
                    _write_wave(audio, wav_path, round(self._frame_count / self.fps * sr), sample_rate=sr)
                    mux_cmd += [
                        "-i", str(wav_path),
                        "-map", "0:v:0", "-map", "1:a:0",
                        "-c:v", "copy",
                        "-c:a", "aac", "-b:a", "192k",
                    ]
                else:
                    mux_cmd += ["-map", "0:v:0", "-c:v", "copy", "-an"]
                mux_cmd += ["-movflags", "+faststart"]
                if isinstance(metadata, dict):
                    for key, val in metadata.items():
                        mux_cmd += ["-metadata", f"{key}={val}"]
                    if infotext is not None and "comment" not in metadata:
                        mux_cmd += ["-metadata", f"comment={infotext}"]
                elif isinstance(metadata, str):
                    mux_cmd += ["-metadata", f"comment={metadata}"]
                elif infotext is not None:
                    mux_cmd += ["-metadata", f"comment={infotext}"]
                mux_cmd.append(str(muxed))

                try:
                    result = subprocess.run(
                        mux_cmd,
                        capture_output=True,
                        check=False,
                        timeout=600,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                except (OSError, subprocess.TimeoutExpired) as exc:
                    raise H3Error(f"H3 video mux failed: {exc}") from exc
                if result.returncode != 0 or not muxed.is_file():
                    detail = result.stderr.decode("utf-8", "replace")[-2000:]
                    raise H3Error("H3 video mux failed: " + detail)
                if self._cancelled():
                    raise GenerationCancelled("H3 export cancelled.")
                os.replace(muxed, target)
            self._closed = True
            return str(target)
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=10)
                except (OSError, subprocess.SubprocessError):
                    pass
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None
        if self._scratch_dir is not None:
            shutil.rmtree(self._scratch_dir, ignore_errors=True)
            self._scratch_dir = None
        self._video_tmp = None
        self._log_path = None

    def abort(self) -> None:
        """Terminate any active FFmpeg process and remove scratch files cleanly (idempotent)."""
        self._aborted = True
        self._closed = True
        self._cleanup()


def export_still(image, output, infotext):
    target = Path(output).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    info = PngInfo()
    info.add_text("parameters", infotext)
    with _scratch_folder(target.parent, ".h3-image-") as scratch:
        candidate = scratch / "result.png"
        image.save(candidate, format="PNG", pnginfo=info)
        os.replace(candidate, target)
    return str(target)


def _run_stitch_command(command: list[str], encoded: Path, *, cancelled) -> None:
    attempts = [command]
    if "h264_nvenc" in command:
        attempts.append(_swap_nvenc_for_x264(command))
    for idx, cmd in enumerate(attempts):
        if cancelled():
            raise GenerationCancelled("H3 stitch cancelled.")
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                check=False,
                timeout=600,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise H3Error(f"H3 video stitch failed: {exc}") from exc
        if result.returncode == 0 and encoded.is_file():
            return
        if idx + 1 < len(attempts) and not cancelled():
            encoded.unlink(missing_ok=True)
            continue
        detail = result.stderr.decode("utf-8", "replace")[-2000:]
        raise H3Error("H3 video stitch failed: " + detail)


def _exact_or_probed_seconds(expected_frames: int | None, probed_seconds: float) -> float:
    """Use exact frame-grid duration when probe_video's 0.01s display rounding is the only difference."""
    if expected_frames and expected_frames > 0:
        exact = expected_frames / float(FPS)
        if probed_seconds <= 0 or abs(exact - probed_seconds) <= 0.05:
            return exact
        return min(exact, probed_seconds)
    return probed_seconds


def _audio_seam_fade(video_fade_seconds: float) -> float:
    """Cap audio crossfade duration to MAX_AUDIO_CROSSFADE_SECONDS to avoid comb-filtering on tonal seams."""
    return min(max(0.0, float(video_fade_seconds)), MAX_AUDIO_CROSSFADE_SECONDS)


def read_boundary_frames(path, count: int = 4, *, which: str = "tail", ffmpeg: str = "") -> np.ndarray | None:
    """Decode the first (`head`) or last (`tail`) `count` RGB24 frames of an MP4 into uint8 `[N, H, W, 3]`."""
    src = Path(path)
    want = max(1, int(count))
    if not src.is_file():
        return None
    try:
        executable = find_ffmpeg(ffmpeg)
        info = probe_video(src, executable)
        if info.width <= 0 or info.height <= 0:
            return None
        frame_bytes = info.width * info.height * 3
        if which == "head":
            cmd = [
                executable, "-v", "error", "-i", str(src),
                "-vframes", str(want),
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ]
        else:
            seek = ["-sseof", "-1.0"] if info.seconds > 2.0 else []
            cmd = [
                executable, "-v", "error", *seek, "-i", str(src),
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ]
        result = subprocess.run(
            cmd, capture_output=True, check=False, timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        return None
    if result.returncode != 0 or not result.stdout or len(result.stdout) < frame_bytes:
        return None
    n_frames = len(result.stdout) // frame_bytes
    arr = np.frombuffer(result.stdout[: n_frames * frame_bytes], dtype=np.uint8).reshape(
        n_frames, info.height, info.width, 3
    ).copy()
    return arr[-want:] if which != "head" else arr[:want]


def stitch_videos(first_path, second_path, output, *, crossfade_frames: int = 0, first_frames: int | None = None,
                  ffmpeg: str = "", infotext: str = "", cancelled=lambda: False, fps: int = FPS,
                  external_audio_wav: str | Path | None = None):
    """Concatenate two same-size H3 MP4 segments, optionally crossfading across their boundary."""
    out_fps = max(1, int(fps or FPS))
    first = Path(first_path).resolve()
    second = Path(second_path).resolve()
    if not first.is_file() or not second.is_file():
        raise H3Error("Both video segments must exist to stitch a continuation video.")
    target = Path(output).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    executable = find_ffmpeg(ffmpeg)
    first_info = probe_video(first, executable)
    second_info = probe_video(second, executable)
    ext_wav = Path(external_audio_wav).resolve() if (external_audio_wav and Path(external_audio_wav).is_file()) else None
    both_audio = first_info.has_audio and second_info.has_audio
    one_sided_audio = ext_wav is None and (first_info.has_audio != second_info.has_audio)
    fade = max(0, int(crossfade_frames)) / FPS
    first_dur = _exact_or_probed_seconds(first_frames, first_info.seconds)
    use_xfade = crossfade_frames > 0 and first_dur > fade and second_info.seconds > fade
    if crossfade_frames > 0 and not use_xfade:
        raise H3Error(
            f"Cannot crossfade {crossfade_frames} frames across segments of {first_dur:.2f} s and "
            f"{second_info.seconds:.2f} s."
        )
    if one_sided_audio:
        raise H3Error("Cannot stitch a video with audio to a silent video segment.")
    max_w = max(first_info.width, second_info.width)
    max_h = max(first_info.height, second_info.height)
    anorm = f"aformat=sample_fmts=fltp:sample_rates={SAMPLE_RATE}:channel_layouts=stereo"
    with _scratch_folder(target.parent, ".h3-stitch-") as scratch:
        encoded = scratch / "stitched.mp4"
        if use_xfade:
            encoder_args = _video_encoder_args(executable, width=max_w, height=max_h)
            offset = max(0.0, first_dur - fade)
            v_graph = (
                f"[0:v]setpts=PTS-STARTPTS,fps={out_fps}[v0];"
                f"[1:v]setpts=PTS-STARTPTS,fps={out_fps}[v1];"
                f"[v0][v1]xfade=transition=fade:duration={fade:.6f}:offset={offset:.6f}[v]"
            )
            extra_in: list[str] = []
            if ext_wav is not None:
                filter_graph = v_graph
                extra_in = ["-i", str(ext_wav)]
                maps = ["-map", "[v]", "-map", "2:a:0", "-c:a", "aac", "-b:a", "192k"]
            elif both_audio:
                a_fade = _audio_seam_fade(fade)
                lead = max(0.0, (fade - a_fade) * 0.5)
                end0 = first_dur - lead
                a0 = f"[0:a]{anorm},apad=whole_dur={end0:.6f},atrim=start=0:end={end0:.6f},asetpts=PTS-STARTPTS[a0]"
                if lead > 0:
                    a1 = f"[1:a]{anorm},atrim=start={lead:.6f},asetpts=PTS-STARTPTS[a1]"
                else:
                    a1 = f"[1:a]{anorm},asetpts=PTS-STARTPTS[a1]"
                filter_graph = f"{v_graph};{a0};{a1};[a0][a1]acrossfade=d={a_fade:.6f}:c1=qsin:c2=qsin[a]"
                maps = ["-map", "[v]", "-map", "[a]", "-c:a", "aac", "-b:a", "192k"]
            else:
                filter_graph = v_graph
                maps = ["-map", "[v]", "-an"]
            command = [executable, "-hide_banner", "-loglevel", "error", "-y",
                       "-i", str(first), "-i", str(second), *extra_in, "-filter_complex", filter_graph, *maps,
                       *encoder_args, "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                       "-metadata", "comment=" + infotext, str(encoded)]
        elif out_fps != FPS:
            encoder_args = _video_encoder_args(executable, width=max_w, height=max_h)
            v_prefix = (
                f"[0:v]setpts=PTS-STARTPTS,fps={out_fps}[v0];"
                f"[1:v]setpts=PTS-STARTPTS,fps={out_fps}[v1];"
            )
            extra_in = []
            if ext_wav is not None:
                filter_graph = f"{v_prefix}[v0][v1]concat=n=2:v=1:a=0[v]"
                extra_in = ["-i", str(ext_wav)]
                maps = ["-map", "[v]", "-map", "2:a:0", "-c:a", "aac", "-b:a", "192k"]
            elif both_audio:
                if abs(first_dur - first_info.seconds) <= 0.15:
                    a0 = f"[0:a]{anorm},apad=whole_dur={first_dur:.6f},atrim=start=0:end={first_dur:.6f},asetpts=PTS-STARTPTS[a0]"
                else:
                    a0 = f"[0:a]{anorm},asetpts=PTS-STARTPTS[a0]"
                a1 = f"[1:a]{anorm},asetpts=PTS-STARTPTS[a1]"
                filter_graph = f"{v_prefix}{a0};{a1};[v0][a0][v1][a1]concat=n=2:v=1:a=1[v][a]"
                maps = ["-map", "[v]", "-map", "[a]", "-c:a", "aac", "-b:a", "192k"]
            else:
                filter_graph = f"{v_prefix}[v0][v1]concat=n=2:v=1:a=0[v]"
                maps = ["-map", "[v]", "-an"]
            command = [executable, "-hide_banner", "-loglevel", "error", "-y",
                       "-i", str(first), "-i", str(second), *extra_in, "-filter_complex", filter_graph, *maps,
                       *encoder_args, "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                       "-metadata", "comment=" + infotext, str(encoded)]
        else:
            listing = scratch / "concat.txt"
            escaped_first = str(first).replace("'", "'\\''")
            escaped_second = str(second).replace("'", "'\\''")
            listing.write_text(f"file '{escaped_first}'\nfile '{escaped_second}'\n", encoding="utf-8")
            if ext_wav is not None:
                command = [executable, "-hide_banner", "-loglevel", "error", "-y",
                           "-f", "concat", "-safe", "0", "-i", str(listing),
                           "-i", str(ext_wav),
                           "-map", "0:v:0", "-map", "1:a:0",
                           "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                           "-metadata", "comment=" + infotext, str(encoded)]
            else:
                command = [executable, "-hide_banner", "-loglevel", "error", "-y",
                           "-f", "concat", "-safe", "0", "-i", str(listing),
                           "-c", "copy", "-movflags", "+faststart",
                           "-metadata", "comment=" + infotext, str(encoded)]
        _run_stitch_command(command, encoded, cancelled=cancelled)
        if cancelled():
            raise GenerationCancelled("H3 stitch cancelled.")
        os.replace(encoded, target)
    return str(target)


def stitch_three_videos(
    first_path,
    middle_path,
    third_path,
    output,
    *,
    crossfade_first: int = 0,
    crossfade_second: int = 0,
    first_frames: int | None = None,
    middle_frames: int | None = None,
    ffmpeg: str = "",
    infotext: str = "",
    cancelled=lambda: False,
    fps: int = FPS,
    external_audio_wav: str | Path | None = None,
) -> str:
    """Concatenate three same-size H3 MP4 segments (start + bridge + end) in a single FFmpeg pass."""
    out_fps = max(1, int(fps or FPS))
    first = Path(first_path).resolve()
    middle = Path(middle_path).resolve()
    third = Path(third_path).resolve()
    if not first.is_file() or not middle.is_file() or not third.is_file():
        raise H3Error("All three video segments must exist to stitch a bridge continuation video.")
    target = Path(output).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    executable = find_ffmpeg(ffmpeg)
    first_info = probe_video(first, executable)
    middle_info = probe_video(middle, executable)
    third_info = probe_video(third, executable)
    ext_wav = Path(external_audio_wav).resolve() if (external_audio_wav and Path(external_audio_wav).is_file()) else None
    audio_flags = (first_info.has_audio, middle_info.has_audio, third_info.has_audio)
    if ext_wav is None and len(set(audio_flags)) > 1:
        raise H3Error("Cannot stitch a video with audio to a silent video segment.")
    all_audio = all(audio_flags)

    fade1 = max(0, int(crossfade_first)) / FPS
    fade2 = max(0, int(crossfade_second)) / FPS
    d0 = _exact_or_probed_seconds(first_frames, first_info.seconds)
    d1 = _exact_or_probed_seconds(middle_frames, middle_info.seconds)
    d2 = third_info.seconds

    use_xfade1 = crossfade_first > 0 and d0 > fade1 and d1 > fade1
    if crossfade_first > 0 and not use_xfade1:
        raise H3Error(
            f"Cannot crossfade {crossfade_first} frames across segments of {d0:.2f} s and {d1:.2f} s."
        )
    d01 = (d0 + d1 - fade1) if use_xfade1 else (d0 + d1)
    use_xfade2 = crossfade_second > 0 and d01 > fade2 and d2 > fade2
    if crossfade_second > 0 and not use_xfade2:
        raise H3Error(
            f"Cannot crossfade {crossfade_second} frames across segments of {d01:.2f} s and {d2:.2f} s."
        )

    max_w = max(first_info.width, middle_info.width, third_info.width)
    max_h = max(first_info.height, middle_info.height, third_info.height)
    with _scratch_folder(target.parent, ".h3-stitch-") as scratch:
        encoded = scratch / "stitched.mp4"
        if not use_xfade1 and not use_xfade2 and out_fps == FPS:
            listing = scratch / "concat.txt"
            lines = []
            for seg in (first, middle, third):
                escaped = str(seg).replace("'", "'\\''")
                lines.append(f"file '{escaped}'")
            listing.write_text("\n".join(lines) + "\n", encoding="utf-8")
            if ext_wav is not None:
                command = [
                    executable, "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-i", str(ext_wav),
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                    "-metadata", "comment=" + infotext, str(encoded),
                ]
            else:
                command = [
                    executable, "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-c", "copy", "-movflags", "+faststart",
                    "-metadata", "comment=" + infotext, str(encoded),
                ]
        else:
            encoder_args = _video_encoder_args(executable, width=max_w, height=max_h)
            parts: list[str] = [
                f"[0:v]setpts=PTS-STARTPTS,fps={out_fps}[v0]",
                f"[1:v]setpts=PTS-STARTPTS,fps={out_fps}[v1]",
                f"[2:v]setpts=PTS-STARTPTS,fps={out_fps}[v2]",
            ]
            if use_xfade1:
                offset1 = max(0.0, d0 - fade1)
                parts.append(f"[v0][v1]xfade=transition=fade:duration={fade1:.6f}:offset={offset1:.6f}[v01]")
            else:
                parts.append(f"[v0][v1]concat=n=2:v=1:a=0,fps={out_fps}[v01]")
            if use_xfade2:
                offset2 = max(0.0, d01 - fade2)
                parts.append(f"[v01][v2]xfade=transition=fade:duration={fade2:.6f}:offset={offset2:.6f}[v]")
            else:
                parts.append("[v01][v2]concat=n=2:v=1:a=0[v]")

            extra_in: list[str] = []
            if ext_wav is not None:
                extra_in = ["-i", str(ext_wav)]
                maps = ["-map", "[v]", "-map", "3:a:0", "-c:a", "aac", "-b:a", "192k"]
            elif all_audio:
                anorm = f"aformat=sample_fmts=fltp:sample_rates={SAMPLE_RATE}:channel_layouts=stereo"
                a_fade1 = _audio_seam_fade(fade1) if use_xfade1 else 0.0
                lead1 = max(0.0, (fade1 - a_fade1) * 0.5) if use_xfade1 else 0.0
                a_fade2 = _audio_seam_fade(fade2) if use_xfade2 else 0.0
                lead2 = max(0.0, (fade2 - a_fade2) * 0.5) if use_xfade2 else 0.0
                end0 = d0 - lead1
                end1 = d1 - lead2
                if use_xfade1 or abs(d0 - first_info.seconds) <= 0.15:
                    parts.append(
                        f"[0:a]{anorm},apad=whole_dur={end0:.6f},atrim=start=0:end={end0:.6f},asetpts=PTS-STARTPTS[a0]"
                    )
                else:
                    parts.append(f"[0:a]{anorm},asetpts=PTS-STARTPTS[a0]")
                if use_xfade1 or use_xfade2 or abs(d1 - middle_info.seconds) <= 0.15:
                    parts.append(
                        f"[1:a]{anorm},apad=whole_dur={end1:.6f},atrim=start={lead1:.6f}:end={end1:.6f},asetpts=PTS-STARTPTS[a1]"
                    )
                else:
                    parts.append(f"[1:a]{anorm},asetpts=PTS-STARTPTS[a1]")
                if lead2 > 0:
                    parts.append(f"[2:a]{anorm},atrim=start={lead2:.6f},asetpts=PTS-STARTPTS[a2]")
                else:
                    parts.append(f"[2:a]{anorm},asetpts=PTS-STARTPTS[a2]")
                if use_xfade1:
                    parts.append(f"[a0][a1]acrossfade=d={a_fade1:.6f}:c1=qsin:c2=qsin[a01]")
                else:
                    parts.append("[a0][a1]concat=n=2:v=0:a=1[a01]")
                if use_xfade2:
                    parts.append(f"[a01][a2]acrossfade=d={a_fade2:.6f}:c1=qsin:c2=qsin[a]")
                else:
                    parts.append("[a01][a2]concat=n=2:v=0:a=1[a]")
                maps = ["-map", "[v]", "-map", "[a]", "-c:a", "aac", "-b:a", "192k"]
            else:
                maps = ["-map", "[v]", "-an"]

            filter_graph = ";".join(parts)
            command = [
                executable, "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(first), "-i", str(middle), "-i", str(third), *extra_in,
                "-filter_complex", filter_graph, *maps,
                *encoder_args, "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                "-metadata", "comment=" + infotext, str(encoded),
            ]
        _run_stitch_command(command, encoded, cancelled=cancelled)
        if cancelled():
            raise GenerationCancelled("H3 stitch cancelled.")
        os.replace(encoded, target)
    return str(target)


def stitch_loop_videos(
    first_path,
    second_path,
    output,
    *,
    crossfade_frames: int = 0,
    first_frames: int | None = None,
    bridge_frames: int | None = None,
    ffmpeg: str = "",
    infotext: str = "",
    cancelled=lambda: False,
    fps: int = FPS,
    external_audio_wav: str | Path | None = None,
) -> str:
    """Stitch a source clip (`P` frames) and extended bridge (`b + M + b` frames) with dual-seam crossfade."""
    out_fps = max(1, int(fps or FPS))
    mult = max(1, out_fps // FPS)
    b = max(0, int(crossfade_frames))
    first = Path(first_path).resolve()
    second = Path(second_path).resolve()
    if not first.is_file() or not second.is_file():
        raise H3Error("Both video segments must exist to stitch a loop video.")
    executable = find_ffmpeg(ffmpeg)
    first_info = probe_video(first, executable)
    second_info = probe_video(second, executable)
    ext_wav = Path(external_audio_wav).resolve() if (external_audio_wav and Path(external_audio_wav).is_file()) else None
    if ext_wav is None and first_info.has_audio != second_info.has_audio:
        raise H3Error("Cannot stitch a video with audio to a silent video segment.")
    both_audio = first_info.has_audio and second_info.has_audio

    actual_p = max(1, round(first_info.seconds * FPS)) if first_info.seconds > 0 else 0
    if first_frames and first_frames > 0:
        p_frames = min(int(first_frames), actual_p) if actual_p > 0 else int(first_frames)
    else:
        p_frames = actual_p
    m_frames = (
        int(bridge_frames)
        if (bridge_frames and bridge_frames > 0)
        else max(0, round(second_info.seconds * FPS) - 2 * b)
    )
    if b <= 0 or p_frames <= 2 * b or m_frames <= b:
        return stitch_videos(
            first_path,
            second_path,
            output,
            crossfade_frames=0,
            first_frames=first_frames,
            ffmpeg=ffmpeg,
            infotext=infotext,
            cancelled=cancelled,
            fps=out_fps,
            external_audio_wav=ext_wav,
        )

    target = Path(output).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    max_w = max(first_info.width, second_info.width)
    max_h = max(first_info.height, second_info.height)
    encoder_args = _video_encoder_args(executable, width=max_w, height=max_h)

    b_out = b * mult
    p_out = p_frames * mult
    m_out = m_frames * mult
    fade = b / float(FPS)
    s_dur = p_frames / float(FPS)
    b_main_end = (b + m_frames) / float(FPS)
    total_dur = (p_frames + m_frames) / float(FPS)
    offset1 = max(0.0, s_dur - fade)

    scale0 = f"scale={max_w}:{max_h}:flags=lanczos," if (first_info.width, first_info.height) != (max_w, max_h) else ""
    scale1 = f"scale={max_w}:{max_h}:flags=lanczos," if (second_info.width, second_info.height) != (max_w, max_h) else ""
    norm0 = f"{scale0}format=yuv420p,setsar=1,setpts=PTS-STARTPTS,fps={out_fps}"
    norm1 = f"{scale1}format=yuv420p,setsar=1,setpts=PTS-STARTPTS,fps={out_fps}"

    v_graph = (
        f"[0:v]{norm0},trim=start_frame=0:end_frame={b_out},setpts=PTS-STARTPTS,fps={out_fps}[s_head];"
        f"[1:v]{norm0},trim=start_frame={b_out}:end_frame={p_out},setpts=PTS-STARTPTS,fps={out_fps}[s_rest];"
        f"[2:v]{norm1},trim=start_frame=0:end_frame={b_out + m_out},setpts=PTS-STARTPTS,fps={out_fps}[b_main];"
        f"[3:v]{norm1},trim=start_frame={b_out + m_out}:end_frame={b_out + m_out + b_out},setpts=PTS-STARTPTS,fps={out_fps}[b_tail];"
        f"[b_tail][s_head]blend=all_expr='A*(1-min(max((T*{out_fps}+1)/{b_out + 1},0),1))+B*min(max((T*{out_fps}+1)/{b_out + 1},0),1)'[loop_head];"
        f"[loop_head][s_rest]concat=n=2:v=1:a=0,fps={out_fps}[s_wrap];"
        f"[s_wrap][b_main]xfade=transition=fade:duration={fade:.6f}:offset={offset1:.6f}[v]"
    )
    extra_in: list[str] = []
    if ext_wav is not None:
        filter_graph = v_graph
        extra_in = ["-i", str(ext_wav)]
        maps = ["-map", "[v]", "-map", "4:a:0", "-c:a", "aac", "-b:a", "192k"]
    elif both_audio:
        anorm = f"aformat=sample_fmts=fltp:sample_rates={SAMPLE_RATE}:channel_layouts=stereo"
        a_fade = _audio_seam_fade(fade)
        lead = max(0.0, (fade - a_fade) * 0.5)
        s_cut = s_dur - lead
        a_graph = (
            f"[0:a]{anorm},apad=whole_dur={a_fade:.6f},atrim=start=0:end={a_fade:.6f},asetpts=PTS-STARTPTS,afade=t=in:st=0:d={a_fade:.6f}:curve=qsin[a_head_f];"
            f"[1:a]{anorm},apad=whole_dur={s_cut:.6f},atrim=start={a_fade:.6f}:end={s_cut:.6f},asetpts=PTS-STARTPTS[a_rest];"
            f"[2:a]{anorm},apad=whole_dur={b_main_end:.6f},atrim=start={lead:.6f}:end={b_main_end:.6f},asetpts=PTS-STARTPTS[ab_main];"
            f"[3:a]{anorm},apad=whole_dur={b_main_end + a_fade:.6f},atrim=start={b_main_end:.6f}:end={b_main_end + a_fade:.6f},asetpts=PTS-STARTPTS,afade=t=out:st=0:d={a_fade:.6f}:curve=qsin[ab_tail_f];"
            f"[a_head_f][ab_tail_f]amix=inputs=2:duration=first:normalize=0[a_loop_head];"
            f"[a_loop_head][a_rest]concat=n=2:v=0:a=1[a_wrap];"
            f"[a_wrap][ab_main]acrossfade=d={a_fade:.6f}:c1=qsin:c2=qsin,apad=whole_dur={total_dur:.6f},atrim=0:{total_dur:.6f}[a]"
        )
        filter_graph = f"{v_graph};{a_graph}"
        maps = ["-map", "[v]", "-map", "[a]", "-c:a", "aac", "-b:a", "192k"]
    else:
        filter_graph = v_graph
        maps = ["-map", "[v]", "-an"]

    with _scratch_folder(target.parent, ".h3-stitch-") as scratch:
        encoded = scratch / "stitched.mp4"
        command = [
            executable, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(first), "-i", str(first), "-i", str(second), "-i", str(second), *extra_in,
            "-filter_complex", filter_graph, *maps,
            *encoder_args, "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-metadata", "comment=" + infotext, str(encoded),
        ]
        _run_stitch_command(command, encoded, cancelled=cancelled)
        if cancelled():
            raise GenerationCancelled("H3 stitch cancelled.")
        os.replace(encoded, target)
    return str(target)


def trim_video(src_path, dst_path, keep_frames: int, *, ffmpeg: str = "") -> Path:
    """Trim an MP4 cleanly to the first `keep_frames` (on the 24 fps H3 grid, scaled for 48 fps sources)."""
    keep = int(keep_frames)
    if keep < 1:
        raise H3Error(f"Trim frame count must be >= 1; got {keep}.")
    source = Path(src_path).resolve()
    if not source.is_file():
        raise H3Error(f"Source video not found: {source.name}")
    target = Path(dst_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    executable = find_ffmpeg(ffmpeg)
    info = probe_video(source, ffmpeg=ffmpeg)
    report = _report(source, ffmpeg)
    fps_match = re.search(r"(\d+(?:\.\d+)?)\s*fps", report)
    src_fps = float(fps_match.group(1)) if fps_match else float(FPS)
    if src_fps <= 0:
        src_fps = float(FPS)
    out_vframes = max(1, round(keep * src_fps / float(FPS)))
    keep_secs = keep / float(FPS)
    with _scratch_folder(target.parent, ".h3-trim-") as scratch:
        encoded = scratch / "trimmed.mp4"
        command = [executable, "-hide_banner", "-loglevel", "error", "-y", "-i", str(source)]
        if info.has_audio:
            command += ["-af", f"atrim=end={keep_secs:.6f},asetpts=PTS-STARTPTS", "-c:a", "aac", "-b:a", "192k"]
        else:
            command += ["-an"]
        command += [
            "-frames:v", str(out_vframes), "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(encoded),
        ]
        try:
            result = subprocess.run(
                command, capture_output=True, check=False, timeout=600,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise H3Error(f"H3 video trim failed: {exc}") from exc
        if result.returncode != 0 or not encoded.is_file():
            detail = result.stderr.decode("utf-8", "replace")[-2000:]
            raise H3Error("H3 video trim failed: " + detail)
        os.replace(encoded, target)
    return target


def trim_video_range(
    src_path,
    dst_path,
    start_frame: int = 0,
    end_frame: int | None = None,
    *,
    ffmpeg: str = "",
) -> Path:
    """Trim an MP4 to `[start_frame, end_frame)` on the 24 fps H3 grid (scaled for 48 fps sources)."""
    start = int(start_frame)
    if start < 0:
        raise H3Error(f"Trim start frame must be >= 0; got {start}.")
    end: int | None = None
    if end_frame is not None:
        end = int(end_frame)
        if end <= start:
            raise H3Error(f"Trim end frame ({end}) must be greater than start frame ({start}).")
    source = Path(src_path).resolve()
    if not source.is_file():
        raise H3Error(f"Source video not found: {source.name}")
    target = Path(dst_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    executable = find_ffmpeg(ffmpeg)
    info = probe_video(source, ffmpeg=ffmpeg)
    report = _report(source, ffmpeg)
    fps_match = re.search(r"(\d+(?:\.\d+)?)\s*fps", report)
    src_fps = float(fps_match.group(1)) if fps_match else float(FPS)
    if src_fps <= 0:
        src_fps = float(FPS)
    fps_scale = src_fps / float(FPS)
    v_start = max(0, round(start * fps_scale))
    v_filter = f"trim=start_frame={v_start}"
    if end is not None:
        v_end = max(v_start + 1, round(end * fps_scale))
        v_filter += f":end_frame={v_end}"
    v_filter += ",setpts=PTS-STARTPTS"
    with _scratch_folder(target.parent, ".h3-trim-") as scratch:
        encoded = scratch / "trimmed.mp4"
        command = [executable, "-hide_banner", "-loglevel", "error", "-y", "-i", str(source), "-vf", v_filter]
        if info.has_audio:
            start_secs = start / float(FPS)
            a_filter = f"atrim=start={start_secs:.6f}"
            if end is not None:
                end_secs = end / float(FPS)
                a_filter += f":end={end_secs:.6f}"
            a_filter += ",asetpts=PTS-STARTPTS"
            command += ["-af", a_filter, "-c:a", "aac", "-b:a", "192k"]
        else:
            command += ["-an"]
        command += [
            "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(encoded),
        ]
        try:
            result = subprocess.run(
                command, capture_output=True, check=False, timeout=600,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise H3Error(f"H3 video trim failed: {exc}") from exc
        if result.returncode != 0 or not encoded.is_file():
            detail = result.stderr.decode("utf-8", "replace")[-2000:]
            raise H3Error("H3 video trim failed: " + detail)
        os.replace(encoded, target)
    return target


def extract_preview_clip(
    src_path,
    dst_path,
    start_frame: int = 0,
    end_frame: int | None = None,
    *,
    ffmpeg: str = "",
    max_width: int = 640,
) -> Path:
    """Extract a fast low-latency H.264 preview clip for `[start_frame, end_frame)` on the 24 fps H3 grid."""
    start = int(start_frame)
    if start < 0:
        raise H3Error(f"Preview start frame must be >= 0; got {start}.")
    end: int | None = None
    if end_frame is not None:
        end = int(end_frame)
        if end <= start:
            raise H3Error(f"Preview end frame ({end}) must be greater than start frame ({start}).")
    source = Path(src_path).resolve()
    if not source.is_file():
        raise H3Error(f"Source video not found: {source.name}")
    target = Path(dst_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    executable = find_ffmpeg(ffmpeg)
    info = probe_video(source, ffmpeg=ffmpeg)
    max_w = max(64, (int(max_width) // 2) * 2)
    vf = f"scale='trunc(min(iw,{max_w})/2)*2':-2"
    with _scratch_folder(target.parent, ".h3-prev-") as scratch:
        encoded = scratch / "preview.mp4"
        command = [executable, "-hide_banner", "-loglevel", "error", "-y"]
        if start > 0:
            command += ["-ss", f"{start / float(FPS):.6f}"]
        command += ["-i", str(source)]
        if end is not None:
            command += ["-t", f"{(end - start) / float(FPS):.6f}"]
        command += ["-vf", vf]
        if info.has_audio:
            command += ["-c:a", "aac", "-b:a", "128k"]
        else:
            command += ["-an"]
        command += [
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(encoded),
        ]
        try:
            result = subprocess.run(
                command, capture_output=True, check=False, timeout=120,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise H3Error(f"H3 video preview failed: {exc}") from exc
        if result.returncode != 0 or not encoded.is_file():
            detail = result.stderr.decode("utf-8", "replace")[-2000:]
            raise H3Error("H3 video preview failed: " + detail)
        os.replace(encoded, target)
    return target


def export_preview_frames(
    frames_rgb_uint8: list,
    dst_path,
    *,
    fps: int = FPS,
    ffmpeg: str = "",
    max_width: int = 640,
) -> Path:
    """Encode RGB uint8 arrays or PIL Images into a silent H.264 preview MP4 (TAEH3 fallback)."""
    if not frames_rgb_uint8:
        raise H3Error("Cannot build video preview from an empty frame list.")
    arrays: list[np.ndarray] = []
    for frame in frames_rgb_uint8:
        arr = np.asarray(frame.convert("RGB") if hasattr(frame, "convert") else frame)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise H3Error(f"Preview frame must have shape [H, W, 3]; got {arr.shape}.")
        if arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)
        arrays.append(np.ascontiguousarray(arr))
    height, width = int(arrays[0].shape[0]), int(arrays[0].shape[1])
    target = Path(dst_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    executable = find_ffmpeg(ffmpeg)
    max_w = max(64, (int(max_width) // 2) * 2)
    vf = f"scale='trunc(min(iw,{max_w})/2)*2':-2"
    rate = max(1, int(fps))
    with _scratch_folder(target.parent, ".h3-prev-") as scratch:
        encoded = scratch / "preview.mp4"
        command = [
            executable, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(rate), "-i", "-",
            "-vf", vf, "-an",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(encoded),
        ]
        try:
            proc = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            assert proc.stdin is not None
            try:
                for arr in arrays:
                    proc.stdin.write(arr.tobytes())
            except BrokenPipeError:
                pass
            finally:
                proc.stdin.close()
            stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
            returncode = proc.wait(timeout=120)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise H3Error(f"H3 video preview failed: {exc}") from exc
        if returncode != 0 or not encoded.is_file():
            detail = stderr_bytes.decode("utf-8", "replace")[-2000:]
            raise H3Error("H3 video preview failed: " + detail)
        os.replace(encoded, target)
    return target


def remux_video_with_audio(
    src_video,
    audio,
    output,
    *,
    ffmpeg: str = "",
    infotext: str = "",
    sample_rate: int = SAMPLE_RATE,
) -> str:
    """Losslessly copy the video stream of `src_video` and mux a new AAC track from `audio`."""
    source = Path(src_video).resolve()
    if not source.is_file():
        raise H3Error(f"Source video not found: {source.name}")
    target = Path(output).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    executable = find_ffmpeg(ffmpeg)
    samples = int(audio.shape[-1])
    with _scratch_folder(target.parent, ".h3-remux-") as scratch:
        wav_path = scratch / "audio.wav"
        _write_wave(audio, wav_path, samples, sample_rate=sample_rate)
        encoded = scratch / "remuxed.mp4"
        command = [
            executable, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(source), "-i", str(wav_path),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart",
        ]
        if infotext:
            command += ["-metadata", f"comment={infotext}"]
        command.append(str(encoded))
        try:
            result = subprocess.run(
                command, capture_output=True, check=False, timeout=300,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise H3Error(f"H3 audio remux failed: {exc}") from exc
        if result.returncode != 0 or not encoded.is_file():
            detail = result.stderr.decode("utf-8", "replace")[-2000:]
            raise H3Error("H3 audio remux failed: " + detail)
        os.replace(encoded, target)
    return str(target)


def strip_metadata(src_path, dst_path, *, ffmpeg: str = "") -> Path:
    """Losslessly copy an MP4 with all container metadata stripped for share-safe exports."""
    source = Path(src_path).resolve()
    if not source.is_file():
        raise H3Error(f"Source video not found: {source.name}")
    target = Path(dst_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    executable = find_ffmpeg(ffmpeg)
    with _scratch_folder(target.parent, ".h3-strip-") as scratch:
        cleaned = scratch / "clean.mp4"
        command = [
            executable, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(source),
            "-c", "copy",
            "-map_metadata", "-1",
            "-movflags", "+faststart",
            str(cleaned),
        ]
        try:
            result = subprocess.run(
                command, capture_output=True, check=False, timeout=600,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise H3Error(f"H3 metadata strip failed: {exc}") from exc
        if result.returncode != 0 or not cleaned.is_file():
            detail = result.stderr.decode("utf-8", "replace")[-2000:]
            raise H3Error("H3 metadata strip failed: " + detail)
        os.replace(cleaned, target)
    return target
