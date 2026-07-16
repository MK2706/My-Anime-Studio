#!/usr/bin/env python
# coding: utf-8

"""
anime_studio/director.py

The "virtual director": rule-based logic that automatically decides, for
every scene, the shot type, camera movement, lighting profile, particle
effects, and the transition used to cut INTO that scene from the previous
one. This replaces the old one-line `camera_motion()` heuristic in
scene_planner.py with something that actually reasons about excitement,
emotion, dialogue pacing, scene position, and keywords in the action notes
-- the same signals a human storyboard artist would use.

Important honesty note (same spirit as the other backend modules): this is
a STILL-IMAGE pipeline. A "crane shot" or "orbit" on a single static image
is necessarily an approximation (a pan/zoom/rotate on that still), not a
true 3D camera move. The mapping below picks the closest 2D Ken-Burns-style
move that reads the same way emotionally, and says so in comments. When
Phase 2 swaps in real animated/rendered clips per scene, these same shot
type + movement decisions carry over unchanged -- only the rendering
backend in video_assembler.py needs to change.
"""
import re

# --------------------------------------------------------------- SHOT TYPES
# Ordered roughly tight -> wide isn't required; each entry just needs a
# `distance` bucket (used for scoring) and keywords that count as an
# explicit author override if present in scene["camera"].
SHOT_TYPES = {
    "extreme_wide_shot":     {"distance": "very_wide", "keywords": ["extreme wide", "vista", "skyline"]},
    "establishing_shot":     {"distance": "very_wide", "keywords": ["establishing"]},
    "wide_shot":             {"distance": "wide",       "keywords": ["wide shot", "wide"]},
    "full_body_shot":        {"distance": "wide",       "keywords": ["full body"]},
    "cowboy_shot":           {"distance": "medium_wide","keywords": ["cowboy"]},
    "medium_shot":           {"distance": "medium",     "keywords": ["medium shot", "medium"]},
    "medium_close_up":       {"distance": "medium_close","keywords": ["medium close"]},
    "close_up":              {"distance": "close",      "keywords": ["close-up", "close up", "closeup"]},
    "extreme_close_up":      {"distance": "very_close",  "keywords": ["extreme close"]},
    "over_the_shoulder":     {"distance": "medium",      "keywords": ["over the shoulder", "ots"]},
    "point_of_view":         {"distance": "medium",      "keywords": ["pov", "point of view"]},
    "first_person_view":     {"distance": "close",       "keywords": ["first person", "fpv"]},
    "dutch_angle":           {"distance": "medium",      "keywords": ["dutch"]},
    "low_angle":             {"distance": "medium",      "keywords": ["low angle"]},
    "high_angle":            {"distance": "medium",      "keywords": ["high angle"]},
    "birds_eye_view":        {"distance": "very_wide",   "keywords": ["bird's-eye", "birds eye", "aerial"]},
    "worms_eye_view":        {"distance": "medium",      "keywords": ["worm's-eye", "worms eye"]},
    "side_profile":          {"distance": "medium",      "keywords": ["side profile", "profile"]},
    "three_quarter_view":    {"distance": "medium",      "keywords": ["three-quarter", "three quarter"]},
    "back_shot":             {"distance": "medium",      "keywords": ["back shot", "from behind"]},
    "silhouette_shot":       {"distance": "wide",        "keywords": ["silhouette"]},
    "reflection_shot":       {"distance": "medium",      "keywords": ["reflection"]},
    "through_objects_shot":  {"distance": "medium",      "keywords": ["through the", "foreground frame"]},
    "framed_shot":           {"distance": "medium",      "keywords": ["framed"]},
    "tracking_shot":         {"distance": "medium",      "keywords": ["tracking"]},
    "dolly_shot":            {"distance": "medium",      "keywords": ["dolly"]},
    "crane_shot":            {"distance": "wide",        "keywords": ["crane"]},
    "arc_shot":              {"distance": "medium",      "keywords": ["arc shot"]},
    "orbit_shot":            {"distance": "medium",      "keywords": ["orbit"]},
}

# --------------------------------------------------------------- MOVEMENTS
# Each shot type has a small pool of movements that make sense for it;
# choose_camera_movement() narrows that pool further using excitement and
# emotion, then picks deterministically (hashed on scene id) so re-running
# the same story gives the same cut, not a random one each time.
MOVEMENT_POOL_BY_DISTANCE = {
    "very_wide":     ["slow_pull_out", "reveal_camera", "crane_up", "orbit_character", "static_hold"],
    "wide":          ["slow_push_in", "pan_left", "pan_right", "crane_down", "tracking_character"],
    "medium_wide":   ["slow_push_in", "tracking_character", "pan_right"],
    "medium":        ["slow_push_in", "slow_pull_out", "focus_pull", "handheld"],
    "medium_close":  ["slow_push_in", "focus_pull"],
    "close":         ["slow_push_in", "fast_zoom", "dramatic_shake"],
    "very_close":    ["fast_zoom", "focus_pull", "static_hold"],
}

HIGH_EXCITEMENT_MOVEMENTS = [
    "fast_zoom", "whip_pan", "dramatic_shake", "speed_ramp", "follow_running", "handheld",
]
LOW_EXCITEMENT_MOVEMENTS = ["slow_push_in", "slow_pull_out", "static_hold", "tilt_up", "tilt_down"]

EMOTION_SHOT_BIAS = {
    # emotion -> shot types that read well for it (used as a nudge, not a hard rule)
    "shocked":    ["close_up", "extreme_close_up", "dutch_angle"],
    "angry":      ["close_up", "low_angle"],
    "afraid":     ["dutch_angle", "high_angle", "close_up"],
    "sad":        ["medium_close_up", "close_up", "silhouette_shot"],
    "determined": ["low_angle", "medium_shot", "cowboy_shot"],
    "happy":      ["medium_shot", "three_quarter_view"],
    "calm":       ["wide_shot", "establishing_shot"],
    "excited":    ["medium_close_up", "tracking_shot"],
    "neutral":    ["medium_shot"],
}

ACTION_KEYWORD_SHOTS = {
    ("sword", "clash", "blade", "duel", "punch", "kick", "fight"): ["low_angle", "arc_shot", "tracking_shot"],
    ("run", "chase", "flee"): ["tracking_shot", "cowboy_shot"],
    ("explo", "blast", "boom"): ["wide_shot", "low_angle"],
}


def _dominant_emotion(scene: dict) -> str:
    lines = scene.get("lines", [])
    if not lines:
        return "neutral"
    # last line usually carries the scene's emotional button/payoff
    return lines[-1].get("emotion", "neutral")


def _keyword_shot_hints(action_notes: str) -> list:
    notes = (action_notes or "").lower()
    hints = []
    for keywords, shots in ACTION_KEYWORD_SHOTS.items():
        if any(k in notes for k in keywords):
            hints.extend(shots)
    return hints


def _explicit_shot_override(camera_field: str):
    camera_field = (camera_field or "").lower()
    for shot_name, spec in SHOT_TYPES.items():
        if any(k in camera_field for k in spec["keywords"]):
            return shot_name
    return None


def _stable_pick(pool: list, seed_text: str) -> str:
    """Deterministic 'random' choice so the same story always cuts the same
    way, instead of a fresh dice roll (and different result) every run."""
    if not pool:
        return "static_hold"
    h = abs(hash(seed_text)) 
    return pool[h % len(pool)]


def choose_shot_type(scene: dict, scene_index: int, total_scenes: int) -> str:
    override = _explicit_shot_override(scene.get("camera", ""))
    if override:
        return override

    # opening scene of the episode reads as an establishing shot by default
    if scene_index == 0:
        return "establishing_shot"

    excitement = float(scene.get("excitement", 0.5))
    emotion = _dominant_emotion(scene)
    candidates = list(EMOTION_SHOT_BIAS.get(emotion, ["medium_shot"]))
    candidates.extend(_keyword_shot_hints(scene.get("action_notes", "")))

    if excitement >= 0.85:
        candidates = [c for c in candidates if c not in ("wide_shot", "establishing_shot")] or candidates
        candidates.append("low_angle")
    elif excitement <= 0.25:
        candidates.append("wide_shot")

    return _stable_pick(candidates, scene.get("id", "") + "_shot")


def choose_camera_movement(shot_type: str, scene: dict) -> str:
    distance = SHOT_TYPES.get(shot_type, {}).get("distance", "medium")
    pool = list(MOVEMENT_POOL_BY_DISTANCE.get(distance, ["slow_push_in"]))

    excitement = float(scene.get("excitement", 0.5))
    if excitement >= 0.8:
        pool = [m for m in HIGH_EXCITEMENT_MOVEMENTS if m in pool] or HIGH_EXCITEMENT_MOVEMENTS
    elif excitement <= 0.3:
        pool = [m for m in LOW_EXCITEMENT_MOVEMENTS if m in pool] or pool

    notes = (scene.get("action_notes", "") or "").lower()
    if any(k in notes for k in ("run", "chase", "flee")):
        return "follow_running"
    if any(k in notes for k in ("sword", "clash", "punch", "kick", "duel")):
        pool = ["dramatic_shake", "arc_shot_orbit", "whip_pan"] if excitement > 0.6 else pool

    return _stable_pick(pool, scene.get("id", "") + "_move")


# ------------------------------------------------------------- LIGHTING ---
# Canonical lighting keys understood by image_backend / audio_fx. Free text
# in scene["lighting"] is matched by substring so authors can keep writing
# natural phrases ("harsh midday sun") and still land on a known preset.
LIGHTING_KEYWORDS = {
    "sunrise":            ["sunrise", "dawn"],
    "morning":            ["morning"],
    "noon":               ["noon", "midday", "harsh sun"],
    "sunset":             ["sunset", "dusk"],
    "blue_hour":          ["blue hour", "twilight"],
    "night":              ["night"],
    "moonlight":          ["moonlit", "moonlight"],
    "firelight":          ["firelit", "firelight", "campfire"],
    "candlelight":        ["candlelit", "candlelight"],
    "neon":               ["neon"],
    "rain_reflections":   ["rain"],
    "forest_light_rays":  ["forest light", "light rays through"],
    "dramatic_backlight": ["dramatic backlight", "backlit"],
    "natural":            ["natural", "day"],
}


def choose_lighting_profile(scene: dict) -> str:
    text = (scene.get("lighting", "") or "").lower()
    for key, keywords in LIGHTING_KEYWORDS.items():
        if any(k in text for k in keywords):
            return key
    return "natural"


# --------------------------------------------------------------- EFFECTS -
EFFECT_KEYWORDS = {
    "falling_leaves":  ["leaves", "leaf", "forest"],
    "cherry_blossoms": ["cherry blossom", "sakura", "petals"],
    "dust_particles":  ["dust"],
    "floating_ash":    ["ash", "ember"],
    "rain":            ["rain", "downpour"],
    "snow":            ["snow"],
    "wind_lines":      ["wind", "gust"],
    "smoke":           ["smoke"],
    "fog":             ["fog", "mist"],
    "fire_embers":     ["fire", "flame", "explo", "blast"],
    "lens_flare":      ["sun", "harsh sun", "backlight"],
    "god_rays":        ["light rays", "volumetric"],
}


def detect_effects(scene: dict) -> list:
    haystack = f"{scene.get('action_notes', '')} {scene.get('lighting', '')} {scene.get('summary', '')}".lower()
    hits = []
    for effect, keywords in EFFECT_KEYWORDS.items():
        if any(k in haystack for k in keywords):
            hits.append(effect)
    return hits[:3]  # cap so scenes don't get visually noisy/overloaded


# ------------------------------------------------------------ TRANSITIONS
TRANSITIONS = ["fade", "cross_fade", "whip", "flash", "blur", "match_cut_hold"]


def choose_transition_in(prev_scene: dict, scene: dict, scene_index: int) -> str:
    """Transition used to cut INTO `scene` from `prev_scene` (None for the
    very first scene, which just fades up from black)."""
    if prev_scene is None or scene_index == 0:
        return "fade"

    excitement = float(scene.get("excitement", 0.5))
    prev_excitement = float(prev_scene.get("excitement", 0.5))
    same_location = prev_scene.get("location") == scene.get("location")

    if excitement >= 0.85 and prev_excitement < excitement:
        return "flash" if excitement >= 0.95 else "whip"
    if same_location:
        return "match_cut_hold"
    if abs(excitement - prev_excitement) < 0.15:
        return "cross_fade"
    return "fade"
