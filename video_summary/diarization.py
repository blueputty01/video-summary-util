"""Speaker diarization via pyannote.audio."""

from __future__ import annotations

from pathlib import Path

from .transcript import SpeakerTurn


def identify_speakers(audio_path: Path, token: str) -> list[SpeakerTurn]:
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
