"""Download a video, extract its audio, and transcribe it with Whisper."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from dotenv import load_dotenv

import whisper

load_dotenv()


def identify_speakers(audio_path: Path, token: str) -> list[tuple[float, float, str]]:
    """Return diarization turns for an audio file using pyannote.audio."""
    try:
        from pyannote.audio import Pipeline
        from pyannote.audio.pipelines.speaker_diarization import DiarizeOutput
        from pyannote.core import Annotation
    except ImportError as error:
        raise RuntimeError(
            "Speaker identification requires pyannote.audio. "
            "Install the dependencies with: pip install -r requirements.txt"
        ) from error

    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=token)
    if pipeline is None:
        raise RuntimeError("Failed to load pyannote speaker diarization pipeline.")

    diarization = pipeline(str(audio_path))
    if isinstance(diarization, DiarizeOutput):
        annotation = diarization.speaker_diarization
    elif isinstance(diarization, Annotation):
        annotation = diarization
    else:
        raise RuntimeError(
            f"Unexpected diarization output type: {type(diarization).__name__}"
        )

    return [
        (float(turn.start), float(turn.end), str(speaker))
        for turn, speaker in annotation
    ]


def speaker_for_segment(
    start: float, end: float, speaker_turns: list[tuple[float, float, str]]
) -> str:
    """Return the speaker with the greatest overlap with a Whisper segment."""
    speaker_overlaps: dict[str, float] = {}
    for turn_start, turn_end, speaker in speaker_turns:
        overlap = max(0.0, min(end, turn_end) - max(start, turn_start))
        if overlap:
            speaker_overlaps[speaker] = speaker_overlaps.get(speaker, 0.0) + overlap
    if not speaker_overlaps:
        return "UNKNOWN"
    return max(speaker_overlaps, key=lambda speaker: speaker_overlaps[speaker])


def format_transcript(
    result: Mapping[str, Any], speaker_turns: list[tuple[float, float, str]] | None
) -> str:
    """Format Whisper segments, optionally prefixing each with a speaker label."""
    if speaker_turns is None:
        transcript = result.get("text")
        if not isinstance(transcript, str):
            raise RuntimeError("Whisper did not return a text transcript.")
        return transcript.strip()

    segments = result.get("segments")
    if not isinstance(segments, list):
        raise RuntimeError("Whisper did not return timestamped transcript segments.")

    lines: list[str] = []
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        start = segment.get("start")
        end = segment.get("end")
        text = segment.get("text")
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            continue
        if not isinstance(text, str) or not text.strip():
            continue
        speaker = speaker_for_segment(float(start), float(end), speaker_turns)
        lines.append(f"[{speaker}] {text.strip()}")
    return "\n".join(lines)


def run_command(command: list[str]) -> None:
    """Run a required external command and show its output in the terminal."""
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"Command failed with exit code {error.returncode}: {command[0]}"
        ) from error


def require_command(command: str) -> None:
    if shutil.which(command) is None:
        raise RuntimeError(
            f"{command} was not found on PATH. Install it and try again."
        )


def summarize_with_openrouter(transcript: str, model: str) -> str:
    """Return a concise summary of a transcript using the OpenRouter API."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY must be set when using --summarize.")

    request_body = json.dumps(
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        # "Summarize the following video transcript concisely. "
                        # "Include the main points and any important conclusions.\n\n"
                        "reformat this text to be easily readable\n\n"
                        f"{transcript}"
                    ),
                }
            ],
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=request_body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenRouter API request failed: {detail}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"Could not reach the OpenRouter API: {error.reason}") from error

    try:
        summary = payload["choices"][0]["message"]["content"]
    except (IndexError, KeyError, TypeError) as error:
        raise RuntimeError("OpenRouter did not return a text summary.") from error
    if not isinstance(summary, str):
        raise RuntimeError("OpenRouter did not return a text summary.")
    return summary.strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a video URL, extract audio with ffmpeg, and transcribe it with Whisper."
    )
    parser.add_argument("url", help="Video URL supported by yt-dlp")
    parser.add_argument(
        "-m", "--model", default="base", help="Whisper model name (default: base)"
    )
    parser.add_argument("-l", "--language", help="Spoken language code, for example en")
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="Summarize the transcript with OpenRouter using OPENROUTER_API_KEY",
        default=True,
    )
    parser.add_argument(
        "--llm-model",
        default="deepseek/deepseek-v4.1-flash",
        help="OpenRouter model for --summarize (default: deepseek/deepseek-v4.1-flash)",
    )
    parser.add_argument(
        "--speakers",
        action="store_true",
        help="Identify speakers and label each transcript segment",
        default=True,
    )
    parser.add_argument(
        "--hf-token",
        help="Hugging Face access token (defaults to HUGGINGFACE_TOKEN)",
        default=os.environ.get("HUGGINGFACE_TOKEN"),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Transcript file to create (default: print to standard output)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require_command("yt-dlp")
    require_command("ffmpeg")

    working_directory = Path(__file__).resolve().parent / ".whisper-work"
    if working_directory.exists():
        shutil.rmtree(working_directory)
    working_directory.mkdir()

    video_template = working_directory / "video.%(ext)s"
    run_command(["yt-dlp", "--no-playlist", "-o", str(video_template), args.url])

    videos = [path for path in working_directory.iterdir() if path.name != ".part"]
    if len(videos) != 1:
        raise RuntimeError("yt-dlp did not produce exactly one video file.")

    audio_path = working_directory / "audio.wav"
    run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(videos[0]),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(audio_path),
        ]
    )

    model = whisper.load_model(args.model)
    result = model.transcribe(str(audio_path), language=args.language)

    speaker_turns = None
    if args.speakers:
        token = args.hf_token or os.environ.get("HUGGINGFACE_TOKEN")
        if not token:
            raise RuntimeError(
                "Set HUGGINGFACE_TOKEN or pass --hf-token when using --speakers."
            )
        speaker_turns = identify_speakers(audio_path, token)

    print(args.url)
    text = format_transcript(result, speaker_turns)
    print(text)

    if args.summarize and len(text) > 200:
        text = summarize_with_openrouter(text, args.llm_model)
        print(text)

    if args.output:
        output_path = args.output.expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")
        print(f"Output saved to {output_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
