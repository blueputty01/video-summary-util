"""Download a video, extract its audio, and transcribe it with whisper.cpp."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parent
WORK_DIRECTORY = REPO_ROOT / ".whisper-work"
MODEL_DIRECTORY = REPO_ROOT / ".whisper-models"
WHISPER_CPP_DIRECTORY = REPO_ROOT / ".whisper-cpp"
COREML_VENV_DIRECTORY = REPO_ROOT / ".whisper-coreml-venv"
COREML_VENV_PYTHON = COREML_VENV_DIRECTORY / "bin" / "python"
COREML_REQUIREMENTS = REPO_ROOT / "requirements-coreml.txt"
WHISPER_CACHE_DIRECTORY = Path.home() / ".cache" / "whisper"
WHISPER_CPP_REPOSITORY = "https://github.com/ggml-org/whisper.cpp"
COREML_PYTHON_CANDIDATES = ("python3.13", "python3.12", "python3.11")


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


def parse_transcription(payload: Mapping[str, Any]) -> list[tuple[float, float, str]]:
    """Return (start, end, text) segments in seconds from whisper.cpp JSON output."""
    transcription = payload.get("transcription")
    if not isinstance(transcription, list):
        raise RuntimeError("whisper.cpp did not return transcript segments.")

    segments: list[tuple[float, float, str]] = []
    for entry in transcription:
        if not isinstance(entry, dict):
            continue
        offsets = entry.get("offsets")
        text = entry.get("text")
        if not isinstance(offsets, dict) or not isinstance(text, str):
            continue
        start = offsets.get("from")
        end = offsets.get("to")
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            continue
        if not text.strip():
            continue
        segments.append((float(start) / 1000.0, float(end) / 1000.0, text.strip()))
    return segments


def format_transcript(
    segments: list[tuple[float, float, str]],
    speaker_turns: list[tuple[float, float, str]] | None,
) -> str:
    """Format transcript segments, optionally prefixing each with a speaker label."""
    if speaker_turns is None:
        return " ".join(text for _, _, text in segments).strip()

    lines: list[str] = []
    for start, end, text in segments:
        speaker = speaker_for_segment(start, end, speaker_turns)
        lines.append(f"[{speaker}] {text}")
    return "\n".join(lines)


def run_command(command: list[str], cwd: Path | None = None) -> None:
    """Run a required external command and show its output in the terminal."""
    try:
        subprocess.run(command, check=True, cwd=cwd)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"Command failed with exit code {error.returncode}: {command[0]}"
        ) from error


def require_command(command: str) -> None:
    if shutil.which(command) is None:
        raise RuntimeError(
            f"{command} was not found on PATH. Install it and try again."
        )


def find_whisper_cli(use_coreml: bool) -> Path:
    """Return the whisper.cpp CLI, preferring a Core ML build when requested."""
    local_binary = WHISPER_CPP_DIRECTORY / "build" / "bin" / "whisper-cli"
    system_binary = shutil.which("whisper-cli")

    if use_coreml and local_binary.is_file():
        return local_binary
    if system_binary is not None:
        return Path(system_binary)
    if local_binary.is_file():
        return local_binary

    raise RuntimeError(
        "whisper-cli was not found. Build whisper.cpp with Core ML support "
        "(see README.md) or install it with: brew install whisper-cpp"
    )


def build_whisper_cpp() -> Path:
    """Clone and build whisper.cpp with Core ML support, returning the CLI path."""
    require_command("git")
    require_command("cmake")

    if not WHISPER_CPP_DIRECTORY.exists():
        print(f"Cloning whisper.cpp into {WHISPER_CPP_DIRECTORY} ...")
        run_command(
            [
                "git",
                "clone",
                "--depth",
                "1",
                WHISPER_CPP_REPOSITORY,
                str(WHISPER_CPP_DIRECTORY),
            ]
        )

    print("Building whisper.cpp with Core ML support ...")
    run_command(
        [
            "cmake",
            "-B",
            str(WHISPER_CPP_DIRECTORY / "build"),
            "-S",
            str(WHISPER_CPP_DIRECTORY),
            "-DWHISPER_COREML=1",
            "-DWHISPER_COREML_ALLOW_FALLBACK=ON",
            "-DWHISPER_BUILD_TESTS=OFF",
            "-DWHISPER_BUILD_SERVER=OFF",
            "-DCMAKE_BUILD_TYPE=Release",
        ]
    )
    run_command(
        [
            "cmake",
            "--build",
            str(WHISPER_CPP_DIRECTORY / "build"),
            "-j",
            "--config",
            "Release",
        ]
    )
    return find_whisper_cli(True)


def coreml_available() -> bool:
    """Return whether Core ML inference can run on this machine."""
    return sys.platform == "darwin" and platform.machine() == "arm64"


def find_coreml_python() -> str:
    """Return a Python interpreter suitable for Core ML model conversion."""
    for candidate in COREML_PYTHON_CANDIDATES:
        path = shutil.which(candidate)
        if path is not None:
            return path
    raise RuntimeError(
        "Core ML model conversion needs Python 3.11-3.13 (coremltools does not "
        "ship working binaries for newer versions). Install one, for example: "
        "brew install python@3.12"
    )


def ensure_coreml_venv() -> Path:
    """Create the conversion virtual environment and return its interpreter."""
    if COREML_VENV_PYTHON.is_file():
        return COREML_VENV_PYTHON

    python = find_coreml_python()
    print(f"Creating Core ML conversion environment with {python} ...")
    run_command([python, "-m", "venv", str(COREML_VENV_DIRECTORY)])
    run_command(
        [
            str(COREML_VENV_PYTHON),
            "-m",
            "pip",
            "install",
            "--quiet",
            "--upgrade",
            "pip",
        ]
    )
    run_command(
        [
            str(COREML_VENV_PYTHON),
            "-m",
            "pip",
            "install",
            "--quiet",
            "-r",
            str(COREML_REQUIREMENTS),
        ]
    )
    return COREML_VENV_PYTHON


def ensure_ggml_model(model: str) -> Path:
    """Return the ggml model path, converting it from the Whisper cache if needed."""
    model_path = MODEL_DIRECTORY / f"ggml-{model}.bin"
    if model_path.is_file():
        return model_path

    source = WHISPER_CACHE_DIRECTORY / f"{model}.pt"
    if not source.is_file():
        raise RuntimeError(
            f"Neither {model_path} nor {source} exists. Download the model first, "
            f"for example: python -c \"import whisper; whisper.load_model('{model}')\""
        )

    converter = WHISPER_CPP_DIRECTORY / "models" / "convert-pt-to-ggml.py"
    if not converter.is_file():
        raise RuntimeError(
            f"{converter} is missing. Build whisper.cpp first (see README.md)."
        )

    spec = importlib.util.find_spec("whisper")
    if spec is None or spec.origin is None:
        raise RuntimeError(
            "The openai-whisper package is required to convert models to ggml. "
            "Install the dependencies with: pip install -r requirements.txt"
        )
    whisper_package = Path(spec.origin).parent
    MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    print(f"Converting {source} to ggml format ...")
    run_command(
        [
            sys.executable,
            str(converter),
            str(source),
            str(whisper_package.parent),
            str(MODEL_DIRECTORY),
        ]
    )

    converted = MODEL_DIRECTORY / "ggml-model.bin"
    if not converted.is_file():
        raise RuntimeError("Model conversion did not produce a ggml model file.")
    converted.replace(model_path)
    return model_path


def ensure_coreml_model(model: str, model_path: Path) -> Path:
    """Return the Core ML encoder path, converting it from the ggml model if needed."""
    coreml_path = model_path.with_name(f"{model_path.stem}-encoder.mlmodelc")
    if coreml_path.exists():
        return coreml_path

    require_command("xcrun")
    python = ensure_coreml_venv()
    converter = WHISPER_CPP_DIRECTORY / "models" / "convert-whisper-to-coreml.py"
    if not converter.is_file():
        raise RuntimeError(
            f"{converter} is missing. Build whisper.cpp first (see README.md)."
        )

    print(f"Generating Core ML encoder for {model} (this can take a few minutes) ...")
    run_command(
        [
            str(python),
            str(converter),
            "--model",
            model,
            "--encoder-only",
            "True",
            "--optimize-ane",
            "True",
        ],
        cwd=WHISPER_CPP_DIRECTORY,
    )

    package = WHISPER_CPP_DIRECTORY / "models" / f"coreml-encoder-{model}.mlpackage"
    if not package.exists():
        raise RuntimeError("Core ML conversion did not produce an mlpackage.")

    compiled = WHISPER_CPP_DIRECTORY / "build" / "coreml"
    if compiled.exists():
        shutil.rmtree(compiled)
    compiled.mkdir(parents=True)
    run_command(["xcrun", "coremlc", "compile", str(package), str(compiled)])

    produced = compiled / f"coreml-encoder-{model}.mlmodelc"
    if not produced.exists():
        raise RuntimeError("coremlc did not produce an mlmodelc directory.")
    if coreml_path.exists():
        shutil.rmtree(coreml_path)
    shutil.move(str(produced), str(coreml_path))
    return coreml_path


def transcribe(
    audio_path: Path, model: str, language: str | None, use_coreml: bool
) -> list[tuple[float, float, str]]:
    """Transcribe an audio file with whisper.cpp and return timestamped segments."""
    whisper_cli = find_whisper_cli(use_coreml)
    model_path = ensure_ggml_model(model)

    # Only the local build is guaranteed to have Core ML compiled in.
    coreml_binary = WHISPER_CPP_DIRECTORY / "build" / "bin" / "whisper-cli"
    if use_coreml and whisper_cli == coreml_binary:
        ensure_coreml_model(model, model_path)
    elif use_coreml:
        print(
            "Warning: whisper-cli was built without Core ML support; "
            "running on CPU. Build it with --build to enable Core ML.",
            file=sys.stderr,
        )

    output_prefix = WORK_DIRECTORY / "transcript"
    json_path = output_prefix.with_suffix(".json")
    json_path.unlink(missing_ok=True)

    command = [
        str(whisper_cli),
        "-m",
        str(model_path),
        "-f",
        str(audio_path),
        "-oj",
        "-of",
        str(output_prefix),
        "-np",
    ]
    if language:
        command += ["-l", language]
    run_command(command)

    if not json_path.is_file():
        raise RuntimeError("whisper.cpp did not produce a JSON transcript.")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError("whisper.cpp returned an unexpected JSON transcript.")
    return parse_transcription(payload)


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
        description="Download a video URL, extract audio with ffmpeg, and transcribe it with whisper.cpp."
    )
    parser.add_argument("url", help="Video URL supported by yt-dlp")
    parser.add_argument(
        "-m", "--model", default="base", help="Whisper model name (default: base)"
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

    if args.build:
        build_whisper_cpp()

    if WORK_DIRECTORY.exists():
        shutil.rmtree(WORK_DIRECTORY)
    WORK_DIRECTORY.mkdir()

    video_template = WORK_DIRECTORY / "video.%(ext)s"
    run_command(["yt-dlp", "--no-playlist", "-o", str(video_template), args.url])

    videos = [path for path in WORK_DIRECTORY.iterdir() if path.name != ".part"]
    if len(videos) != 1:
        raise RuntimeError("yt-dlp did not produce exactly one video file.")

    audio_path = WORK_DIRECTORY / "audio.wav"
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

    segments = transcribe(audio_path, args.model, args.language, args.coreml)

    speaker_turns = None
    if args.speakers:
        token = args.hf_token or os.environ.get("HUGGINGFACE_TOKEN")
        if not token:
            raise RuntimeError(
                "Set HUGGINGFACE_TOKEN or pass --hf-token when using --speakers."
            )
        speaker_turns = identify_speakers(audio_path, token)

    print(args.url)
    text = format_transcript(segments, speaker_turns)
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
