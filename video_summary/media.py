"""Downloading videos and extracting their audio."""

from __future__ import annotations

import shutil
from pathlib import Path

from .config import WORK_DIRECTORY
from .shell import run_command


def prepare_work_directory() -> None:
    """Recreate the scratch directory used for downloads and transcripts."""
    if WORK_DIRECTORY.exists():
        shutil.rmtree(WORK_DIRECTORY)
    WORK_DIRECTORY.mkdir()


def download_video(url: str) -> Path:
    """Download a video with yt-dlp and return the resulting file."""
    video_template = WORK_DIRECTORY / "video.%(ext)s"
    run_command(["yt-dlp", "--no-playlist", "-o", str(video_template), url])

    videos = [path for path in WORK_DIRECTORY.iterdir() if path.name != ".part"]
    if len(videos) != 1:
        raise RuntimeError("yt-dlp did not produce exactly one video file.")
    return videos[0]


def extract_audio(video_path: Path) -> Path:
    """Extract a 16 kHz mono WAV track from a video file."""
    audio_path = WORK_DIRECTORY / "audio.wav"
    run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(audio_path),
        ]
    )
    return audio_path
