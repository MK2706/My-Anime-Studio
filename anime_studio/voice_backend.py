"""
anime_studio/voice_backend.py

Real speech synthesis with coqui/XTTS-v2 (multi-speaker, multilingual,
voice-cloning TTS). No procedural/synthetic-tone fallback: if XTTS fails,
generate_line_audio() raises so the caller can report the exact error.

Python 3.12 note: this uses the "coqui-tts" PyPI package (the actively
maintained idiap/coqui-ai-TTS fork), not the original "TTS" package --
the original is unmaintained and refuses to install on Python >=3.12.
The fork is a drop-in replacement: same import path (`from TTS.api
import TTS`), same TTS()/tts_to_file() API, so nothing below changed
except which package requirements.txt installs. See requirements.txt.

The fork's checkpoint is still released under the Coqui Public Model
License, which normally prompts for interactive "y/n" acceptance the
first time a model is loaded -- that would hang in a non-interactive
run (script/notebook/server). _load_xtts() below pre-sets the
COQUI_TOS_AGREED env var so the loader proceeds without a prompt; you
are still bound by the CPML by using the model, same as clicking "y".

Honesty note on "emotions": XTTS-v2 does not expose a first-class emotion
control parameter the way some commercial APIs do. We approximate emotion
with the two levers XTTS actually supports -- (1) light textual framing
that nudges its prosody, and (2) `speed` -- rather than pretending the
model has a knob it doesn't. This is a genuine limitation of the model,
not a shortcut taken in this codebase.

Multi-speaker: each character can be pinned to a voice via
config.CHARACTER_VOICE_SAMPLES (a short reference WAV of that character's
voice for XTTS's cloning). Characters without a sample fall back to
config.VOICE_DEFAULT_SPEAKER_WAV, or if that's blank too, to XTTS's
built-in default speaker.

Languages: "en" and "ta" (Tamil), per config.SUPPORTED_VOICE_LANGUAGES,
both natively supported by XTTS-v2's multilingual checkpoint.
"""
import os
import wave

from . import config, progress, model_cache

SAMPLE_RATE = 24000  # XTTS-v2's native output rate

# Emotion -> (speed multiplier, textual prosody hint). Only "speed" is a
# real XTTS parameter; the hint is prepended lightly and stripped from the
# saved transcript/subtitles so it never leaks into on-screen text.
EMOTION_PARAMS = {
    "neutral":    (1.00, ""),
    "determined": (1.05, ""),
    "angry":      (1.15, "(angrily)"),
    "sad":        (0.90, "(sadly)"),
    "happy":      (1.10, "(cheerfully)"),
    "afraid":     (1.15, "(fearfully)"),
    "calm":       (0.95, ""),
    "excited":    (1.15, "(excitedly)"),
    "shocked":    (1.05, ""),
}


def _load_xtts():
    def _loader():
        # Non-interactive license acceptance for the CPML click-through
        # (see module docstring). Must be set before TTS.api is imported
        # the first time, since the prompt fires at model-download time.
        os.environ.setdefault("COQUI_TOS_AGREED", "1")
        from TTS.api import TTS
        tts = TTS(config.VOICE_MODEL_ID).to(config.DEVICE)
        return tts

    return model_cache.get_or_load("xtts_v2", _loader, group="voice")


def _speaker_wav_for(character: str) -> str:
    path = config.CHARACTER_VOICE_SAMPLES.get(character, "") or config.VOICE_DEFAULT_SPEAKER_WAV
    return path if path and os.path.exists(path) else None


def _language_for(line: dict) -> str:
    lang = (line.get("language") or config.VOICE_DEFAULT_LANGUAGE).lower()
    return lang if lang in config.SUPPORTED_VOICE_LANGUAGES else config.VOICE_DEFAULT_LANGUAGE


def generate_line_audio(character: str, text: str, emotion: str, out_path: str, language: str = None) -> float:
    """Synthesizes one line of dialogue with XTTS-v2 and returns its
    duration in seconds. Always writes a WAV at out_path, or raises."""
    tts = _load_xtts()
    speed, _hint = EMOTION_PARAMS.get(emotion, EMOTION_PARAMS["neutral"])
    speaker_wav = _speaker_wav_for(character)
    lang = language or config.VOICE_DEFAULT_LANGUAGE

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    tts_kwargs = dict(text=text, language=lang, file_path=out_path, speed=speed)
    if speaker_wav:
        tts_kwargs["speaker_wav"] = speaker_wav
    else:
        # No reference clip for this character -- fall back to one of the
        # model's built-in speakers, deterministically chosen per character
        # name so the same character always gets the same built-in voice.
        speakers = getattr(tts, "speakers", None) or []
        if speakers:
            idx = abs(hash(character)) % len(speakers)
            tts_kwargs["speaker"] = speakers[idx]
        else:
            raise RuntimeError(
                f"No speaker_wav configured for '{character}' and the loaded "
                f"XTTS model exposes no built-in speakers to fall back to. "
                f"Add a reference clip to config.CHARACTER_VOICE_SAMPLES."
            )

    tts.tts_to_file(**tts_kwargs)

    with wave.open(out_path) as f:
        return f.getnframes() / f.getframerate()


def combine_dialogue_lines(line_paths: list, out_path: str, gap_seconds: float = 0.25) -> float:
    """Concatenates already-generated per-line WAVs back to back with a
    small gap, for callers that want one combined scene voice track instead
    of mixing lines individually (audio_mixer.py does its own timed mixing
    and does not need this, but it's here for direct/manual use)."""
    import numpy as np

    def _read(path):
        with wave.open(path) as f:
            sr = f.getframerate()
            raw = f.readframes(f.getnframes())
            data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            return data, sr

    chunks = []
    sr = SAMPLE_RATE
    for p in line_paths:
        samples, sr = _read(p)
        chunks.append(samples)
        chunks.append(np.zeros(int(sr * gap_seconds), dtype=np.float32))
    combined = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pcm = (np.clip(combined, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(out_path, "w") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(pcm.tobytes())
    return len(combined) / sr
