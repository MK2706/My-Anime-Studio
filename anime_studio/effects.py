#!/usr/bin/env python
# coding: utf-8

"""
anime_studio/effects.py

Procedural particle/atmosphere overlays (offline, no assets needed).

Honesty note, same as the other backends: these are lightweight synthetic
overlays -- drawn frame-by-frame with PIL and encoded to a short silent
clip -- not a VFX-house particle sim. They are composited onto the scene
clip with an ffmpeg `blend=all_mode=screen` (screen blend only ever
brightens, so drawing particles on black and screening them onto the shot
adds light specks/streaks without ever punching a hole in the artwork).
That works well for embers, snow, dust, fireflies, and rain/light streaks;
for effects that should darken instead of brighten (fog, smoke) we use an
`overlay` blend at partial opacity instead. If you later plug in a real
image/video model, these can be replaced with rendered VFX passes using the
exact same function signature.

Each generator returns a path to a short (`LOOP_SECONDS`) H.264 mp4 that
video_assembler.py loops and blends under/over the scene clip.
"""
import hashlib
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import config

WIDTH, HEIGHT = config.VIDEO_WIDTH, config.VIDEO_HEIGHT
FPS = config.VIDEO_FPS
LOOP_SECONDS = 3.0
N_FRAMES = int(LOOP_SECONDS * FPS)

# effect name -> ("screen" brighten-only, or "overlay" for fog/smoke) blend mode
BLEND_MODE = {
    "falling_leaves": "screen",
    "cherry_blossoms": "screen",
    "dust_particles": "screen",
    "floating_ash": "screen",
    "rain": "screen",
    "snow": "screen",
    "wind_lines": "screen",
    "smoke": "overlay",
    "fog": "overlay",
    "fire_embers": "screen",
    "lens_flare": "screen",
    "god_rays": "screen",
}


def _rng_for(name):
    seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    return np.random.default_rng(seed)


def _particle_frames(name, n_particles, draw_fn):
    """Shared driver: seeds n_particles with a start pos/velocity, then
    calls draw_fn(draw, x, y, i, t) per particle per frame, looping
    seamlessly over N_FRAMES."""
    rng = _rng_for(name)
    starts_x = rng.uniform(0, WIDTH, n_particles)
    starts_y = rng.uniform(0, HEIGHT, n_particles)
    vel_x = rng.uniform(-1, 1, n_particles)
    vel_y = rng.uniform(0.5, 1.0, n_particles)
    speed = rng.uniform(20, 80, n_particles)

    frames = []
    for f in range(N_FRAMES):
        t = f / N_FRAMES
        img = Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))
        draw = ImageDraw.Draw(img)
        for i in range(n_particles):
            x = (starts_x[i] + vel_x[i] * speed[i] * t * LOOP_SECONDS) % WIDTH
            y = (starts_y[i] + vel_y[i] * speed[i] * t * LOOP_SECONDS) % HEIGHT
            draw_fn(draw, x, y, i, t)
        frames.append(img)
    return frames


def _draw_rain(draw, x, y, i, t):
    draw.line([(x, y), (x - 2, y + 22)], fill=(180, 200, 230), width=1)


def _draw_snow(draw, x, y, i, t):
    r = 1.5 + (i % 3)
    draw.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255))


def _draw_dust(draw, x, y, i, t):
    r = 1
    draw.ellipse([x - r, y - r, x + r, y + r], fill=(200, 190, 150))


def _draw_ash(draw, x, y, i, t):
    r = 1 + (i % 2)
    fade = int(150 + 100 * np.sin(t * 6 + i))
    draw.ellipse([x - r, y - r, x + r, y + r], fill=(min(255, fade), 90, 30))


def _draw_embers(draw, x, y, i, t):
    r = 1.5 + (i % 2)
    draw.ellipse([x - r, y - r, x + r, y + r], fill=(255, 140, 40))


def _draw_leaves(draw, x, y, i, t):
    wobble = 8 * np.sin(t * 10 + i)
    draw.ellipse([x - 4 + wobble, y - 6, x + 4 + wobble, y + 6], fill=(150, 110, 40))


def _draw_petals(draw, x, y, i, t):
    wobble = 10 * np.sin(t * 8 + i)
    draw.ellipse([x - 3 + wobble, y - 5, x + 3 + wobble, y + 5], fill=(255, 200, 215))


def _draw_wind_lines(draw, x, y, i, t):
    draw.line([(x, y), (x + 30, y - 4)], fill=(230, 230, 230), width=1)


def _generate_particle_clip(name, n_particles, draw_fn, out_path):
    frames = _particle_frames(name, n_particles, draw_fn)
    if BLEND_MODE.get(name) != "overlay":
        # slight blur reads as soft light specks rather than hard-edged shapes
        frames = [f.filter(ImageFilter.GaussianBlur(0.6)) for f in frames]
    _frames_to_mp4(frames, out_path)
    return out_path


def _generate_fog(out_path):
    rng = _rng_for("fog")
    frames = []
    base = rng.normal(0.5, 0.15, (HEIGHT // 8, WIDTH // 8))
    for f in range(N_FRAMES):
        t = f / N_FRAMES
        shift = int(t * (WIDTH // 8))
        layer = np.roll(base, shift, axis=1)
        layer = np.clip(layer, 0, 1)
        img = Image.fromarray((layer * 120).astype(np.uint8)).resize((WIDTH, HEIGHT))
        img = img.convert("RGB").filter(ImageFilter.GaussianBlur(12))
        frames.append(img)
    _frames_to_mp4(frames, out_path)
    return out_path


def _generate_smoke(out_path):
    return _generate_fog(out_path)  # same soft moving-noise technique reads fine as smoke too


def _generate_lens_flare(out_path):
    frames = []
    cx, cy = WIDTH * 0.78, HEIGHT * 0.22
    for f in range(N_FRAMES):
        t = f / N_FRAMES
        pulse = 0.85 + 0.15 * np.sin(t * 2 * np.pi)
        img = Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))
        draw = ImageDraw.Draw(img)
        for i, r in enumerate([90, 55, 25]):
            alpha = int(200 * pulse / (i + 1))
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(alpha, alpha, min(255, alpha + 40)))
        for i, frac in enumerate([0.3, 0.55, 0.8]):
            fx, fy = cx * (1 - frac), cy * (1 - frac) + HEIGHT * frac
            r = 10 - i * 2
            draw.ellipse([fx - r, fy - r, fx + r, fy + r], fill=(120, 120, 140))
        frames.append(img.filter(ImageFilter.GaussianBlur(8)))
    _frames_to_mp4(frames, out_path)
    return out_path


def _generate_god_rays(out_path):
    frames = []
    for f in range(N_FRAMES):
        t = f / N_FRAMES
        img = Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))
        draw = ImageDraw.Draw(img)
        origin = (WIDTH * 0.5, -HEIGHT * 0.2)
        n_rays = 7
        for i in range(n_rays):
            angle = (i / n_rays - 0.5) * 1.4 + 0.05 * np.sin(t * 2 * np.pi + i)
            length = HEIGHT * 1.6
            x2 = origin[0] + length * np.sin(angle)
            y2 = origin[1] + length * np.cos(angle)
            draw.line([origin, (x2, y2)], fill=(120, 110, 70), width=40)
        frames.append(img.filter(ImageFilter.GaussianBlur(20)))
    _frames_to_mp4(frames, out_path)
    return out_path


def _frames_to_mp4(frames, out_path):
    import subprocess
    import tempfile
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for i, frame in enumerate(frames):
            frame.save(os.path.join(tmp, f"f_{i:04d}.png"))
        cmd = [
            "ffmpeg", "-y", "-framerate", str(FPS),
            "-i", os.path.join(tmp, "f_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", out_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed encoding particle clip: {result.stderr[-800:]}")
    return out_path


_GENERATORS = {
    "rain": lambda p: _generate_particle_clip("rain", 140, _draw_rain, p),
    "snow": lambda p: _generate_particle_clip("snow", 90, _draw_snow, p),
    "dust_particles": lambda p: _generate_particle_clip("dust_particles", 60, _draw_dust, p),
    "floating_ash": lambda p: _generate_particle_clip("floating_ash", 50, _draw_ash, p),
    "fire_embers": lambda p: _generate_particle_clip("fire_embers", 45, _draw_embers, p),
    "falling_leaves": lambda p: _generate_particle_clip("falling_leaves", 35, _draw_leaves, p),
    "cherry_blossoms": lambda p: _generate_particle_clip("cherry_blossoms", 40, _draw_petals, p),
    "wind_lines": lambda p: _generate_particle_clip("wind_lines", 25, _draw_wind_lines, p),
    "smoke": lambda p: _generate_smoke(p),
    "fog": lambda p: _generate_fog(p),
    "lens_flare": lambda p: _generate_lens_flare(p),
    "god_rays": lambda p: _generate_god_rays(p),
}


def generate_effect_clip(effect_name: str, out_path: str) -> str:
    """Builds (or returns existing) short looping overlay clip for one effect."""
    if os.path.exists(out_path):
        return out_path
    gen = _GENERATORS.get(effect_name)
    if gen is None:
        raise ValueError(f"Unknown effect: {effect_name}")
    return gen(out_path)


def blend_filter_for(effect_name: str) -> str:
    return BLEND_MODE.get(effect_name, "screen")
