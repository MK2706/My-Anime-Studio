"""
anime_studio/story_engine.py

Two ways to feed your story in, both ending up normalized to the same
internal structure used by every downstream stage:

1. STORY_INPUT_FORMAT = "markup" (default): write a plain-text screenplay-
   style .txt/.story file using the tag-per-line format documented below.
   parse_story_text() extracts everything automatically -- no Python code
   to write or edit per episode.

2. STORY_INPUT_FORMAT = "dict": write the story as a plain Python dict (see
   sample_story.py) and pass it to load_story() directly.

You are never asked to write dialogue/scenes as Python -- format 1 is the
recommended path; format 2 is kept only for anyone who prefers a plain data
structure.

--------------------------------------------------------------- MARKUP FORMAT

One tag per line, "TAG: value". Blank lines are ignored. A new EPISODE or
SCENE tag starts a new episode/scene. A CHARACTER tag starts a new dialogue
line, and every tag after it (APPEARANCE/CLOTHING/EXPRESSION/EMOTION/
LANGUAGE/DIALOGUE) attaches to that line until the next CHARACTER tag.

    EPISODE: ep01 | The Messenger
    SCENE: sc01
    LOCATION: Silver Pine Forest
    BACKGROUND: tall silver pines, dappled sunlight, needle-covered path
    WEATHER: light breeze
    TIME: day
    CAMERA: wide shot
    CAMERA_MOVE: slow push in
    LIGHTING: natural
    ACTION: footsteps on fallen leaves, distant wind
    DURATION: auto
    MUSIC_MOOD: peaceful
    SFX: wind, footstep
    SUMMARY: Aiko walks alone through the forest, lost in thought.

    CHARACTER: Aiko
    APPEARANCE: long black hair tied back, amber eyes, pale skin
    CLOTHING: forest-green traveling cloak over dark leather armor
    EXPRESSION: distant, thoughtful
    EMOTION: calm
    LANGUAGE: en
    DIALOGUE: Three years since I've been home.

    CHARACTER: Aiko
    EMOTION: sad
    DIALOGUE: I wonder if the village even remembers me.

Only APPEARANCE/CLOTHING need to be written the first time a character
appears anywhere in the story (character_manager.py reuses the first
description it finds for that character's reference portrait, for every
scene after that). EXPRESSION/EMOTION/LANGUAGE default sensibly if omitted
(EMOTION -> "neutral", LANGUAGE -> config.VOICE_DEFAULT_LANGUAGE).

Recognized SCENE-level tags (all optional except LOCATION, which defaults
to "Unknown location" if omitted): LOCATION, BACKGROUND, WEATHER, TIME,
CAMERA, CAMERA_MOVE, LIGHTING, ACTION, DURATION, MUSIC_MOOD, SFX, SUMMARY,
POSE_REFERENCE (path to an image, for pose-controlled generation).

Recognized per-line tags: CHARACTER, APPEARANCE, CLOTHING, EXPRESSION,
EMOTION, LANGUAGE, DIALOGUE.

Unknown tags are ignored (not an error) so you can annotate freely.
"""
import re

from . import config, progress

WORDS_PER_SECOND = 2.3      # rough speaking pace used for duration estimate
MIN_LINE_SECONDS = 1.0
ACTION_PADDING = 1.5         # extra seconds per scene for non-dialogue action

_TAG_LINE = re.compile(r"^([A-Z_]+)\s*:\s*(.*)$")

SCENE_TAGS = {
    "LOCATION", "BACKGROUND", "WEATHER", "TIME", "CAMERA", "CAMERA_MOVE",
    "LIGHTING", "ACTION", "DURATION", "MUSIC_MOOD", "SFX", "SUMMARY",
    "POSE_REFERENCE",
}
LINE_TAGS = {"CHARACTER", "APPEARANCE", "CLOTHING", "EXPRESSION", "EMOTION", "LANGUAGE", "DIALOGUE"}


# ------------------------------------------------------------ MARKUP PARSER

def parse_story_text(text: str, title: str = "Untitled") -> dict:
    """Parses the tag-per-line screenplay markup described in this module's
    docstring into the same story-dict shape load_story() normalizes.
    Requires no per-episode code changes -- every field is extracted from
    the tags themselves."""
    episodes = []
    ep = None
    scene = None
    pending_line = None

    def _flush_line():
        nonlocal pending_line
        if pending_line and pending_line.get("character"):
            scene["lines"].append(pending_line)
        pending_line = None

    def _flush_scene():
        _flush_line()
        if scene is not None:
            ep["scenes"].append(scene)

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _TAG_LINE.match(line)
        if not m:
            continue
        tag, value = m.group(1), m.group(2).strip()

        if tag == "EPISODE":
            if ep is not None:
                _flush_scene()
                episodes.append(ep)
            if "|" in value:
                ep_id, ep_title = [p.strip() for p in value.split("|", 1)]
            else:
                ep_id, ep_title = value.strip() or f"ep{len(episodes) + 1:02d}", value
            ep = {"id": ep_id, "title": ep_title, "scenes": []}
            scene = None
            pending_line = None
            continue

        if ep is None:
            # story with no explicit EPISODE tag -- assume a single episode
            ep = {"id": "ep01", "title": title, "scenes": []}

        if tag == "SCENE":
            _flush_scene()
            scene = {"id": value.strip() or f"sc{len(ep['scenes']) + 1:02d}", "lines": []}
            pending_line = None
            continue

        if scene is None:
            scene = {"id": f"sc{len(ep['scenes']) + 1:02d}", "lines": []}

        if tag == "CHARACTER":
            _flush_line()
            pending_line = {"character": value, "emotion": "neutral", "text": ""}
            continue

        if tag in LINE_TAGS and pending_line is not None:
            if tag == "DIALOGUE":
                pending_line["text"] = value
            elif tag == "APPEARANCE":
                pending_line["appearance"] = value
            elif tag == "CLOTHING":
                pending_line["clothing"] = value
            elif tag == "EXPRESSION":
                pending_line["expression"] = value
            elif tag == "EMOTION":
                pending_line["emotion"] = value.lower() or "neutral"
            elif tag == "LANGUAGE":
                pending_line["language"] = value.lower()
            continue

        if tag in SCENE_TAGS:
            _flush_line()  # a new scene-level tag after a dialogue line closes that line
            key_map = {
                "LOCATION": "location", "BACKGROUND": "background", "WEATHER": "weather",
                "TIME": "time_of_day", "CAMERA": "camera", "CAMERA_MOVE": "camera_move",
                "LIGHTING": "lighting", "ACTION": "action_notes", "DURATION": "duration",
                "MUSIC_MOOD": "music_mood", "SFX": "sfx", "SUMMARY": "summary",
                "POSE_REFERENCE": "pose_reference_image",
            }
            scene[key_map[tag]] = value
            continue
        # any other tag is silently ignored -- forward-compatible with
        # annotations that don't affect generation

    if ep is not None:
        _flush_scene()
        episodes.append(ep)

    return {"title": title, "episodes": episodes}


def parse_story_file(path: str, title: str = None) -> dict:
    """Reads a markup story file from disk and parses it. `title` defaults
    to the filename (without extension) if not given."""
    import os
    if title is None:
        title = os.path.splitext(os.path.basename(path))[0].replace("_", " ").title()
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    story = parse_story_text(text, title=title)
    return load_story(story)


# ------------------------------------------------------------ NORMALIZATION

def estimate_scene_seconds(scene: dict) -> float:
    total = ACTION_PADDING
    for line in scene.get("lines", []):
        words = len((line.get("text") or "").split())
        total += max(MIN_LINE_SECONDS, words / WORDS_PER_SECOND) + 0.25
    # more excitement/action -> a little longer for camera movement to read
    total += 1.5 * float(scene.get("excitement", 0.5))
    return round(total, 2)


def _excitement_from_scene(scene: dict) -> float:
    """If the markup didn't set an explicit excitement value, estimate one
    from action-note keywords and emotion so shot/camera selection still
    has a meaningful signal to work with."""
    if "excitement" in scene:
        return float(scene["excitement"])
    notes = (scene.get("action_notes", "") or "").lower()
    high_kw = ("explo", "blast", "fight", "chase", "run", "sword", "clash", "duel", "scream")
    low_kw = ("calm", "quiet", "rest", "sleep", "peaceful")
    if any(k in notes for k in high_kw):
        return 0.85
    if any(k in notes for k in low_kw):
        return 0.25
    return 0.5


def _duration_override(scene: dict):
    raw = str(scene.get("duration", "auto")).strip().lower()
    if raw in ("", "auto"):
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _normalize_scene(scene: dict, idx: int) -> dict:
    scene = dict(scene)
    scene.setdefault("id", f"sc{idx:02d}")
    scene.setdefault("location", "Unknown location")
    scene.setdefault("time_of_day", "day")
    scene.setdefault("camera", "wide shot")
    scene.setdefault("lighting", "natural")
    scene.setdefault("weather", "")
    scene.setdefault("background", "")
    scene.setdefault("action_notes", "")
    scene.setdefault("summary", "")
    scene.setdefault("lines", [])
    scene["excitement"] = _excitement_from_scene(scene)

    for line in scene["lines"]:
        line.setdefault("emotion", "neutral")
        line.setdefault("language", config.VOICE_DEFAULT_LANGUAGE)
        line.setdefault("appearance", "")
        line.setdefault("clothing", "")
        line.setdefault("expression", "")

    override = _duration_override(scene)
    if override is not None:
        scene["_duration_override"] = override

    if scene.get("music_mood"):
        scene["mood"] = scene["music_mood"]

    return scene


def _normalize_episode(ep: dict, idx: int) -> dict:
    ep = dict(ep)
    ep.setdefault("id", f"ep{idx:02d}")
    ep.setdefault("title", ep["id"])
    ep["scenes"] = [_normalize_scene(s, i + 1) for i, s in enumerate(ep.get("scenes", []))]
    return ep


def load_story(story: dict) -> dict:
    """Validates/normalizes a story dict, whether it came from
    parse_story_text() or was hand-written (see sample_story.py)."""
    story = dict(story)
    story.setdefault("title", "Untitled")
    story["episodes"] = [_normalize_episode(ep, i + 1) for i, ep in enumerate(story.get("episodes", []))]
    progress.stage(f"Story loaded: '{story['title']}' "
                    f"({len(story['episodes'])} episode(s))")
    for ep in story["episodes"]:
        progress.info(f"{ep['id']} '{ep['title']}': {len(ep['scenes'])} scene(s)")
    return story
