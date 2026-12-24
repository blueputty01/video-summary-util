"""Locating and building the whisper.cpp CLI."""

from __future__ import annotations

import platform
import shutil
import sys
from pathlib import Path

from .config import WHISPER_CPP_DIRECTORY, WHISPER_CPP_REPOSITORY
from .shell import require_command, run_command, status

LOCAL_WHISPER_CLI = WHISPER_CPP_DIRECTORY / "build" / "bin" / "whisper-cli"


def coreml_available() -> bool:
    """Return whether Core ML inference can run on this machine."""
    return sys.platform == "darwin" and platform.machine() == "arm64"


def find_whisper_cli(use_coreml: bool) -> Path:
    """Return the whisper.cpp CLI, preferring a Core ML build when requested."""
    system_binary = shutil.which("whisper-cli")

    if use_coreml and LOCAL_WHISPER_CLI.is_file():
        return LOCAL_WHISPER_CLI
    if system_binary is not None:
        return Path(system_binary)
    if LOCAL_WHISPER_CLI.is_file():
        return LOCAL_WHISPER_CLI

    raise RuntimeError(
        "whisper-cli was not found. Build whisper.cpp with Core ML support "
        "(see README.md) or install it with: brew install whisper-cpp"
    )


def build_whisper_cpp() -> Path:
    """Clone and build whisper.cpp with Core ML support, returning the CLI path."""
    require_command("git")
    require_command("cmake")

    if not WHISPER_CPP_DIRECTORY.exists():
        status(f"Cloning whisper.cpp into {WHISPER_CPP_DIRECTORY} ...")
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

    status("Building whisper.cpp with Core ML support ...")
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
