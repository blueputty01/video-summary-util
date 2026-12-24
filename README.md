# video-summary-util

Download a video, extract its audio, transcribe it with
[whisper.cpp](https://github.com/ggml-org/whisper.cpp), optionally label
speakers, and optionally reformat the transcript with an LLM.

## Requirements

- `yt-dlp` and `ffmpeg` on `PATH`
- Python 3.14 for the main script (`pip install -r requirements.txt`)
- On Apple Silicon, `cmake` and Xcode command line tools for the Core ML build
- Python 3.11-3.13 for Core ML model conversion (see below)

## Usage

```bash
python main.py <video-url> [-m base] [-l en] [-o transcript.txt]
```

## Layout

`main.py` is a thin entry point; the pipeline lives in the `video_summary`
package:

| Module | Responsibility |
| --- | --- |
| `cli.py` | Argument parsing and pipeline orchestration |
| `config.py` | Shared paths and constants |
| `media.py` | yt-dlp download and ffmpeg audio extraction |
| `whisper_cpp.py` | Locating and building the whisper.cpp CLI |
| `models.py` | ggml and Core ML model preparation |
| `transcribe.py` | Running whisper.cpp transcription |
| `transcript.py` | Parsing and formatting transcript segments |
| `diarization.py` | Speaker identification via pyannote.audio |
| `summarize.py` | OpenRouter transcript reformatting |
| `shell.py` | External command helpers |

## whisper.cpp backend

Transcription runs through the `whisper.cpp` CLI. The script looks for a local
build first (`.whisper-cpp/build/bin/whisper-cli`) and otherwise falls back to a
`whisper-cli` on `PATH`.

Build the local binary with Core ML support:

```bash
python main.py --build <video-url>
```

This clones `whisper.cpp` into `.whisper-cpp` and builds it with
`-DWHISPER_COREML=1`. Note that the Homebrew `whisper-cpp` formula is built
*without* Core ML, so it cannot be used for ANE inference.

## Core ML support

On Apple Silicon the encoder runs on the Apple Neural Engine via Core ML, which
is typically several times faster than CPU-only inference. Core ML is enabled by
default there; disable it with `--no-coreml`.

Core ML needs an encoder model next to the ggml model, named
`ggml-<model>-encoder.mlmodelc`. The script generates it on first use:

1. Converts `~/.cache/whisper/<model>.pt` to ggml with whisper.cpp's
   `convert-pt-to-ggml.py` (download the `.pt` first with
   `python -c "import whisper; whisper.load_model('base')"`).
2. Creates `.whisper-coreml-venv` from Python 3.11-3.13 and installs
   `requirements-coreml.txt`.
3. Runs `convert-whisper-to-coreml.py` and compiles the result with
   `xcrun coremlc`.

The first run on a device is slow because the ANE service compiles the model to
a device-specific format; later runs are fast.

## Speaker labels

Speaker labels are on by default; disable them with `--no-speakers`.
`--speakers` uses `pyannote.audio` and requires `HUGGINGFACE_TOKEN` (or
`--hf-token`).

## Summaries

Summaries are on by default; disable them with `--no-summarize`. `--summarize`
reformats the transcript with OpenRouter and requires `OPENROUTER_API_KEY`. Set
`--llm-model` to choose the model.

## Development

This repository is versioned with [Jujutsu](https://jj-vcs.github.io/jj/) (`jj`)
rather than plain Git. Use `jj status`, `jj log`, `jj describe`, and
`jj bookmark` instead of `git add`/`git commit`/`git branch`. See
[AGENTS.md](./AGENTS.md) for details.
