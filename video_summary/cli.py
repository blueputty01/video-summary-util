"""Command-line entry point for the video transcription pipeline."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from .diarization import identify_speakers
from .media import download_video, extract_audio, prepare_work_directory
from .shell import require_command
from .summarize import summarize_with_openrouter
from .transcribe import transcribe
from .transcript import format_transcript
from .whisper_cpp import build_whisper_cpp, coreml_available

load_dotenv()

DEFAULT_MODEL = "base"
DEFAULT_LLM_MODEL = "deepseek/deepseek-v4.1-flash"
MIN_SUMMARY_LENGTH = 200


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a video URL, extract audio with ffmpeg, and transcribe it with whisper.cpp."
    )
    parser.add_argument("url", help="Video URL supported by yt-dlp")
    parser.add_argument(
        "-m", "--model", default=DEFAULT_MODEL, help="Whisper model name (default: base)"
    )
    parser.add_argument("-l", "--language", help="Spoken language code, for example en")
    parser.add_argument(
        "--coreml",
        action=argparse.BooleanOptionalAction,
        default=coreml_available(),
        help="Run the encoder on the Apple Neural Engine via Core ML "
        "(default: enabled on Apple Silicon)",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Build whisper.cpp with Core ML support before transcribing",
    )
    parser.add_argument(
        "--summarize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Summarize the transcript with OpenRouter using OPENROUTER_API_KEY "
        "(default: enabled)",
    )
    parser.add_argument(
        "--llm-model",
        default=DEFAULT_LLM_MODEL,
        help=f"OpenRouter model for --summarize (default: {DEFAULT_LLM_MODEL})",
    )
    parser.add_argument(
        "--speakers",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Identify speakers and label each transcript segment "
        "(default: enabled)",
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


def resolve_speaker_turns(
    audio_path: Path, enabled: bool, hf_token: str | None
) -> list[tuple[float, float, str]] | None:
    """Return diarization turns when speaker labels are requested."""
    if not enabled:
        return None
    token = hf_token or os.environ.get("HUGGINGFACE_TOKEN")
    if not token:
        raise RuntimeError(
            "Set HUGGINGFACE_TOKEN or pass --hf-token when using --speakers."
        )
    return identify_speakers(audio_path, token)


def write_output(output: Path, text: str) -> None:
    """Write the final transcript to disk, creating parent directories."""
    output_path = output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text + "\n", encoding="utf-8")
    print(f"Output saved to {output_path}")


def main() -> int:
    args = parse_args()
    require_command("yt-dlp")
    require_command("ffmpeg")

    if args.build:
        build_whisper_cpp()

    prepare_work_directory()
    video_path = download_video(args.url)
    audio_path = extract_audio(video_path)

    segments = transcribe(audio_path, args.model, args.language, args.coreml)
    speaker_turns = resolve_speaker_turns(audio_path, args.speakers, args.hf_token)

    print(args.url)
    text = format_transcript(segments, speaker_turns)
    print(text)

    if args.summarize and len(text) > MIN_SUMMARY_LENGTH:
        text = summarize_with_openrouter(text, args.llm_model)
        print(text)

    if args.output:
        write_output(args.output, text)
    return 0


def run() -> int:
    """Run the CLI, converting expected failures into a clean error message."""
    try:
        return main()
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
