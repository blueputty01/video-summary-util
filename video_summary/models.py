"""Preparing ggml and Core ML model files for whisper.cpp."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

from .config import (
    COREML_PYTHON_CANDIDATES,
    COREML_REQUIREMENTS,
    COREML_VENV_DIRECTORY,
    COREML_VENV_PYTHON,
    MODEL_DIRECTORY,
    WHISPER_CACHE_DIRECTORY,
    WHISPER_CPP_DIRECTORY,
)
from .shell import require_command, run_command, status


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
    status(f"Creating Core ML conversion environment with {python} ...")
    run_command([python, "-m", "venv", str(COREML_VENV_DIRECTORY)])
    run_command(
        [str(COREML_VENV_PYTHON), "-m", "pip", "install", "--quiet", "--upgrade", "pip"]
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
    status(f"Converting {source} to ggml format ...")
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

    status(f"Generating Core ML encoder for {model} (this can take a few minutes) ...")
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
