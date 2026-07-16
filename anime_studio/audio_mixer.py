#!/usr/bin/env python
# coding: utf-8

# In[1]:


"""
anime_studio/audio_mixer.py

For each scene: generate one voice line per piece of dialogue (back to back,
with a small gap), lay a mood music pad underneath at low volume for the
whole scene, and drop SFX cues in near the start of the action (simple but
effective placement: cues fire ~1/3 into the scene, spaced out). Produces:
  - Scenes/<id>/audio/line_XX.wav      (also used for subtitle timing)
  - Scenes/<id>/audio/mixed.wav        (full scene mix)
  - a list of {character, text, start, end} for subtitles
"""
import os
import wave

import numpy as np

from . import voice_backend, audio_fx, progress

SAMPLE_RATE = 22050
LINE_GAP = 0.25


def _read_wav_mono(path) -> np.ndarray:
    with wave.open(path) as f:
        n = f.getnframes()
        raw = f.readframes(n)
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return data


def _write_wav(path, samples, sr=SAMPLE_RATE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    samples = np.clip(samples, -1.0, 1.0)
    pcm = (samples * 32767).astype(np.int16)
    with wave.open(path, "w") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(pcm.tobytes())


def _mix_at(base: np.ndarray, addition: np.ndarray, start_sample: int, gain=1.0):
    end_sample = start_sample + len(addition)
    if end_sample > len(base):
        base = np.pad(base, (0, end_sample - len(base)))
    base[start_sample:end_sample] += addition * gain
    return base


def mix_scene_audio(shot: dict, scene_dir: str) -> dict:
    audio_dir = os.path.join(scene_dir, "audio")
    os.makedirs(audio_dir, exist_ok=True)

    cursor = 0.0
    line_meta = []
    voice_track = np.zeros(1, dtype=np.float32)

    for i, line in enumerate(shot["lines"]):
        char = line.get("character", "Narrator")
        text = line.get("text", "")
        emotion = line.get("emotion", "neutral")
        line_path = os.path.join(audio_dir, f"line_{i:02d}.wav")
        dur = voice_backend.generate_line_audio(char, text, emotion, line_path)
        samples = _read_wav_mono(line_path)
        start_sample = int(cursor * SAMPLE_RATE)
        voice_track = _mix_at(voice_track, samples, start_sample)
        line_meta.append({"character": char, "text": text, "start": cursor, "end": cursor + dur})
        cursor += dur + LINE_GAP

    total_duration = max(cursor, shot["duration"])
    n_total = int(total_duration * SAMPLE_RATE)
    if len(voice_track) < n_total:
        voice_track = np.pad(voice_track, (0, n_total - len(voice_track)))

    # music bed
    music_path = os.path.join(audio_dir, "music.wav")
    audio_fx.generate_scene_music(shot["mood"], total_duration, music_path)
    music = _read_wav_mono(music_path)
    if len(music) < n_total:
        music = np.pad(music, (0, n_total - len(music)))
    else:
        music = music[:n_total]

    voice_only_path = os.path.join(audio_dir, "voice.wav")
    _write_wav(voice_only_path, voice_track[:n_total] if len(voice_track) >= n_total
               else np.pad(voice_track, (0, n_total - len(voice_track))))

    mixed = voice_track.copy()
    mixed[:n_total] += music[:n_total] * 0.35

    # sfx cues, spaced through the scene
    cues = shot.get("sfx_cues") or ["ambience"]
    for idx, cue in enumerate(cues):
        cue_path = os.path.join(audio_dir, f"sfx_{cue}_{idx}.wav")
        audio_fx.generate_sfx(cue, cue_path, duration_s=0.6)
        cue_samples = _read_wav_mono(cue_path)
        cue_time = total_duration * (0.3 + 0.4 * idx / max(1, len(cues)))
        mixed = _mix_at(mixed, cue_samples, int(cue_time * SAMPLE_RATE), gain=0.8)

    mixed_path = os.path.join(audio_dir, "mixed.wav")
    _write_wav(mixed_path, mixed)
    progress.info(f"Scene {shot['id']} audio mixed: voice+music+sfx ({total_duration:.1f}s)")

    return {
        "mixed_path": mixed_path,
        "voice_path": voice_only_path,
        "duration": total_duration,
        "lines": line_meta,
    }


# In[ ]:




