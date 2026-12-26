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
import wave
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL.PngImagePlugin import PngInfo

from .contracts import FPS, SAMPLE_RATE, GenerationCancelled, H3Error

# front left/right plus the center (a mono file's only channel), renormalized so nothing clips
MIX_TO_STEREO = "pan=stereo|FL<FL+FC|FR<FR+FC"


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


def _write_wave(audio, path, samples):
    if hasattr(audio, "detach"):
        audio = audio.detach().float().cpu().numpy()
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        audio = audio[None, :]
    if audio.ndim != 2 or audio.shape[0] not in (1, 2) or not audio.shape[1]:
        raise H3Error("H3 audio must have shape [channels, samples] with one or two channels.")
    if not np.isfinite(audio).all():
        raise H3Error("H3 audio has NaN or Inf samples. Turn off Include generated audio to keep the video.")
    aligned = np.zeros((audio.shape[0], samples), dtype=np.float32)
    count = min(samples, audio.shape[1])
    aligned[:, :count] = audio[:, :count]
    pcm = (np.clip(aligned, -1, 1).T * 32767).astype("<i2")
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(pcm.shape[1])
        writer.setsampwidth(2)
        writer.setframerate(SAMPLE_RATE)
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
    with _scratch_folder(target.parent, ".h3-export-") as scratch:
        encoded = scratch / "result.mp4"
        command = [executable, "-hide_banner", "-loglevel", "error", "-y",
                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-framerate", str(out_fps),
                   "-i", "pipe:0"]
        if audio is not None:
            _write_wave(audio, scratch / "audio.wav", round(count / out_fps * SAMPLE_RATE))
            command += ["-i", str(scratch / "audio.wav"), "-map", "0:v:0", "-map", "1:a:0",
                        "-c:a", "aac", "-b:a", "192k"]
        else:
            command += ["-an"]
        command += ["-frames:v", str(count), "-c:v", "libx264", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    "-metadata", "comment=" + infotext, str(encoded)]
        errors = scratch / "ffmpeg.log"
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
                        process.stdin.write((first if n == 0 else frame).tobytes())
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
        if process.returncode or not encoded.is_file():
            message = errors.read_text(encoding="utf-8", errors="replace")[-2000:] if errors.is_file() else ""
            raise H3Error("H3 video export failed: " + message)
        if cancelled():
            raise GenerationCancelled("H3 export cancelled.")
        os.replace(encoded, target)
    return str(target)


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


def stitch_videos(first_path, second_path, output, *, crossfade_frames: int = 0, first_frames: int | None = None,
                  ffmpeg: str = "", infotext: str = "", cancelled=lambda: False, fps: int = FPS):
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
    both_audio = first_info.has_audio and second_info.has_audio
    one_sided_audio = first_info.has_audio != second_info.has_audio
    fade = max(0, int(crossfade_frames)) / FPS
    first_dur = (min(first_frames / FPS, first_info.seconds)
                 if first_frames and first_frames > 0 else first_info.seconds)
    use_xfade = crossfade_frames > 0 and first_dur > fade and second_info.seconds > fade
    if crossfade_frames > 0 and not use_xfade:
        raise H3Error(
            f"Cannot crossfade {crossfade_frames} frames across segments of {first_dur:.2f} s and "
            f"{second_info.seconds:.2f} s."
        )
    if one_sided_audio:
        raise H3Error("Cannot stitch a video with audio to a silent video segment.")
    with _scratch_folder(target.parent, ".h3-stitch-") as scratch:
        encoded = scratch / "stitched.mp4"
        if use_xfade:
            offset = max(0.0, first_dur - fade)
            if out_fps != FPS:
                v_graph = f"[0:v]fps={out_fps}[v0];[1:v]fps={out_fps}[v1];[v0][v1]xfade=transition=fade:duration={fade:.6f}:offset={offset:.6f}[v]"
            else:
                v_graph = f"[0:v][1:v]xfade=transition=fade:duration={fade:.6f}:offset={offset:.6f}[v]"
            if both_audio:
                filter_graph = f"{v_graph};[0:a][1:a]acrossfade=d={fade:.6f}:c1=tri:c2=tri[a]"
                maps = ["-map", "[v]", "-map", "[a]", "-c:a", "aac", "-b:a", "192k"]
            else:
                filter_graph = v_graph
                maps = ["-map", "[v]", "-an"]
            command = [executable, "-hide_banner", "-loglevel", "error", "-y",
                       "-i", str(first), "-i", str(second), "-filter_complex", filter_graph, *maps,
                       "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                       "-metadata", "comment=" + infotext, str(encoded)]
        elif out_fps != FPS:
            if both_audio:
                filter_graph = f"[0:v]fps={out_fps}[v0];[1:v]fps={out_fps}[v1];[v0][0:a][v1][1:a]concat=n=2:v=1:a=1[v][a]"
                maps = ["-map", "[v]", "-map", "[a]", "-c:a", "aac", "-b:a", "192k"]
            else:
                filter_graph = f"[0:v]fps={out_fps}[v0];[1:v]fps={out_fps}[v1];[v0][v1]concat=n=2:v=1:a=0[v]"
                maps = ["-map", "[v]", "-an"]
            command = [executable, "-hide_banner", "-loglevel", "error", "-y",
                       "-i", str(first), "-i", str(second), "-filter_complex", filter_graph, *maps,
                       "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                       "-metadata", "comment=" + infotext, str(encoded)]
        else:
            listing = scratch / "concat.txt"
            escaped_first = str(first).replace("'", "'\\''")
            escaped_second = str(second).replace("'", "'\\''")
            listing.write_text(f"file '{escaped_first}'\nfile '{escaped_second}'\n", encoding="utf-8")
            command = [executable, "-hide_banner", "-loglevel", "error", "-y",
                       "-f", "concat", "-safe", "0", "-i", str(listing),
                       "-c", "copy", "-movflags", "+faststart",
                       "-metadata", "comment=" + infotext, str(encoded)]
        if cancelled():
            raise GenerationCancelled("H3 stitch cancelled.")
        try:
            result = subprocess.run(command, capture_output=True, check=False, timeout=600,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise H3Error(f"H3 video stitch failed: {exc}") from exc
        if result.returncode != 0 or not encoded.is_file():
            detail = result.stderr.decode("utf-8", "replace")[-2000:]
            raise H3Error("H3 video stitch failed: " + detail)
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
