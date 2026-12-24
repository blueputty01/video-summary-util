"""Running whisper.cpp transcription."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .config import WORK_DIRECTORY
from .models import ensure_coreml_model, ensure_ggml_model
from .shell import run_command
from .transcript import Segment, parse_transcription
from .whisper_cpp import LOCAL_WHISPER_CLI, find_whisper_cli


def transcribe(
    audio_path: Path, model: str, language: str | None, use_coreml: bool
) -> list[Segment]:
    """Transcribe an audio file with whisper.cpp and return timestamped segments."""
    whisper_cli = find_whisper_cli(use_coreml)
    model_path = ensure_ggml_model(model)

    # Only the local build is guaranteed to have Core ML compiled in.
    if use_coreml and whisper_cli == LOCAL_WHISPER_CLI:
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
