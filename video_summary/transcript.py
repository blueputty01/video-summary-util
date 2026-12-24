"""Parsing and formatting of whisper.cpp transcript output."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

Segment = tuple[float, float, str]
SpeakerTurn = tuple[float, float, str]


def parse_transcription(payload: Mapping[str, Any]) -> list[Segment]:
    """Return (start, end, text) segments in seconds from whisper.cpp JSON output."""
    transcription = payload.get("transcription")
    if not isinstance(transcription, list):
        raise RuntimeError("whisper.cpp did not return transcript segments.")

    segments: list[Segment] = []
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


def speaker_for_segment(
    start: float, end: float, speaker_turns: list[SpeakerTurn]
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
    segments: list[Segment], speaker_turns: list[SpeakerTurn] | None
) -> str:
    """Format transcript segments, optionally prefixing each with a speaker label."""
    if speaker_turns is None:
        return " ".join(text for _, _, text in segments).strip()

    lines: list[str] = []
    for start, end, text in segments:
        speaker = speaker_for_segment(start, end, speaker_turns)
        lines.append(f"[{speaker}] {text}")
    return "\n".join(lines)
