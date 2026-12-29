# Tools

## compress_mp4.bat (Windows)

Shrinks an MP4 to a target file size with two-pass H.264 (ffmpeg), handy for
sharing generated clips where uploads have a size limit. Can optionally strip audio.

Requires `ffmpeg` and `ffprobe` on PATH (or next to the script).

```bat
compress_mp4.bat clip.mp4 10                 :: about 10 MB
compress_mp4.bat clip.mp4 9.5 -na            :: about 9.5 MB, no audio
compress_mp4.bat clip.mp4 25 -o small.mp4    :: custom output name
```

Or drag a video onto the script and it will prompt for the size and whether to
strip audio. `PRESET`, `SAFETY_PCT` and `MIN_VIDEO_KBPS` can be tweaked at the
top of the file.
