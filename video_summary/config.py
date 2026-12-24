"""Shared paths and constants for the transcription pipeline."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

WORK_DIRECTORY = REPO_ROOT / ".whisper-work"
MODEL_DIRECTORY = REPO_ROOT / ".whisper-models"
WHISPER_CPP_DIRECTORY = REPO_ROOT / ".whisper-cpp"
COREML_VENV_DIRECTORY = REPO_ROOT / ".whisper-coreml-venv"
COREML_VENV_PYTHON = COREML_VENV_DIRECTORY / "bin" / "python"
COREML_REQUIREMENTS = REPO_ROOT / "requirements-coreml.txt"

WHISPER_CACHE_DIRECTORY = Path.home() / ".cache" / "whisper"
WHISPER_CPP_REPOSITORY = "https://github.com/ggml-org/whisper.cpp"

COREML_PYTHON_CANDIDATES = ("python3.13", "python3.12", "python3.11")
