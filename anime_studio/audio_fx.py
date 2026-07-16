"""
anime_studio/audio_fx.py

Real background music and sound effects generation.

Music:  facebook/musicgen-large, via the `transformers` MusicgenForConditionalGeneration
        (no separate audiocraft install needed).
SFX:    facebook/audiogen-medium, via `audiocraft`'s AudioGen class (this
        checkpoint is not published for transformers, so it needs the
        audiocraft package: `pip install audiocraft`).

No procedural/synthesized fallback for either -- generate_scene_music() and
generate_sfx() raise on failure so the caller can log the exact error and
move on to the next scene, per the project's error-handling requirements.

Mixing with voice happens in audio_mixer.py; this module only produces the
individual WAV assets.
"""
import os

from . import config, progress, director, model_cache

MOOD_PROMPTS = {
    # canonical lighting/mood key -> MusicGen text prompt
    "sunrise":            "gentle hopeful anime orchestral theme, soft strings, sunrise",
    "morning":            "light peaceful anime background music, morning, soft piano",
    "noon":               "upbeat warm anime background score, daytime",
    "harsh sun":          "tense warm anime background score, daytime heat",
    "sunset":             "bittersweet emotional anime theme, sunset, strings and piano",
    "dusk":               "melancholic anime background music, dusk",
    "blue_hour":          "quiet reflective anime ambient theme, twilight",
    "night":              "dark suspenseful anime background score, night",
    "moonlight":          "calm mysterious anime theme, moonlight, soft synth pads",
    "firelight":          "warm intimate anime theme, campfire, acoustic",
    "candlelight":        "soft intimate anime theme, candlelight, gentle piano",
    "neon":               "energetic synthwave anime city theme, neon",
    "rain_reflections":   "melancholic anime theme with rain ambience, piano",
    "forest_light_rays":  "magical peaceful anime forest theme, light strings",
    "dramatic_backlight": "epic dramatic anime orchestral theme, tension building",
    "natural":            "gentle neutral anime background theme",
    # explicit mood words a scene's music_mood field may use directly
    "happy":              "upbeat cheerful anime background music",
    "sad":                "slow sad emotional anime piano theme",
    "emotional":          "emotional heartfelt anime orchestral theme",
    "action":             "intense fast-paced anime action battle theme, drums and strings",
    "horror":             "dark horror anime tension theme, dissonant strings",
    "suspense":           "suspenseful anime score, tense strings, slow build",
    "fantasy":            "epic fantasy anime adventure theme, orchestral",
    "peaceful":           "calm peaceful anime ambient theme, soft instruments",
}

SFX_PROMPTS = {
    "wind":         "howling wind blowing, outdoor ambience",
    "rain":         "steady rain falling ambience",
    "thunder":      "loud thunder clap and rumble",
    "footstep":     "footsteps on ground, walking",
    "fire":         "crackling fire burning",
    "sword_clash":  "metal sword blades clashing",
    "water":        "flowing water stream ambience",
    "crowd":        "crowd of people murmuring and reacting",
    "birds":        "birds chirping outdoors",
    "explosion":    "loud explosion blast",
    "punch":        "punch impact hit sound",
    "ambience":     "quiet room tone ambience",
}


def _load_musicgen():
    def _loader():
        from transformers import AutoProcessor, MusicgenForConditionalGeneration
        processor = AutoProcessor.from_pretrained(config.MUSIC_MODEL_ID)
        model = MusicgenForConditionalGeneration.from_pretrained(config.MUSIC_MODEL_ID)
        model = model.to(config.DEVICE)
        if config.USE_FP16:
            model = model.half()
        return processor, model

    return model_cache.get_or_load("musicgen_large", _loader, group="audio")


def _load_audiogen():
    def _loader():
        from audiocraft.models import AudioGen
        model = AudioGen.get_pretrained(config.SFX_MODEL_ID)
        return model

    return model_cache.get_or_load("audiogen_medium", _loader, group="audio")


def _write_wav_from_array(path, samples, sr):
    import numpy as np
    import wave
    os.makedirs(os.path.dirname(path), exist_ok=True)
    samples = np.clip(samples, -1.0, 1.0)
    pcm = (samples * 32767).astype(np.int16)
    with wave.open(path, "w") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(pcm.tobytes())


def _prompt_for_mood(mood: str) -> str:
    return MOOD_PROMPTS.get(mood, MOOD_PROMPTS["natural"])


def generate_scene_music(mood: str, duration_s: float, out_path: str) -> str:
    """Generates a music bed matching the scene's mood, trimmed/looped to
    `duration_s`, with facebook/musicgen-large."""
    processor, model = _load_musicgen()
    prompt = _prompt_for_mood(mood)

    import torch
    inputs = processor(text=[prompt], padding=True, return_tensors="pt").to(config.DEVICE)

    # MusicGen generates in ~50 tokens/sec chunks; convert seconds -> tokens
    max_new_tokens = int(duration_s * 50)
    with torch.no_grad():
        audio_values = model.generate(
            **inputs,
            do_sample=True,
            guidance_scale=config.MUSIC_GUIDANCE_SCALE,
            max_new_tokens=max(1, max_new_tokens),
        )

    sr = model.config.audio_encoder.sampling_rate
    samples = audio_values[0, 0].to(torch.float32).cpu().numpy()
    _write_wav_from_array(out_path, samples, sr)
    return out_path


def generate_sfx(name: str, out_path: str, duration_s: float = 2.0) -> str:
    """Generates a sound effect with facebook/audiogen-medium. `name` is
    looked up in SFX_PROMPTS; unknown names fall back to a generic ambience
    prompt built from the name itself so new SFX keywords still work
    without editing this file."""
    model = _load_audiogen()
    prompt = SFX_PROMPTS.get(name, f"{name.replace('_', ' ')} sound effect")

    model.set_generation_params(duration=duration_s)
    wav = model.generate([prompt])  # shape: [1, channels, samples]

    samples = wav[0].mean(dim=0).cpu().numpy()  # downmix to mono
    _write_wav_from_array(out_path, samples, model.sample_rate)
    return out_path
