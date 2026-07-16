"""
anime_studio/character_manager.py

Collects every unique character mentioned across the story (with their
appearance/clothing description, parsed automatically by story_engine) and
generates ONE reference portrait per character. That reference image is
then fed into every later scene render as an IP-Adapter conditioning image
so hairstyle, facial features, clothing, colors, accessories, and
proportions stay consistent across every scene the character appears in --
the same trick environment_generator.py uses for locations, applied to
characters.
"""
import os
import re

from . import image_backend, progress


def _slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", (name or "character").strip()) or "character"


def collect_characters(story_structure: dict) -> dict:
    """Returns {character_name: {"appearance": ..., "clothing": ...}} built
    from the FIRST time each character is described anywhere in the story
    (later scenes may reuse the same character without repeating the
    description -- only the first mention needs it)."""
    characters = {}
    for ep in story_structure.get("episodes", []):
        for scene in ep.get("scenes", []):
            for line in scene.get("lines", []):
                name = (line.get("character") or "").strip()
                if not name:
                    continue
                entry = characters.setdefault(name, {"appearance": "", "clothing": ""})
                if not entry["appearance"] and line.get("appearance"):
                    entry["appearance"] = line["appearance"]
                if not entry["clothing"] and line.get("clothing"):
                    entry["clothing"] = line["clothing"]
    return characters


def generate_character_references(story_structure: dict, characters_dir: str) -> dict:
    """Renders one reference portrait per character with animagine-xl-4.0
    and returns {character_name: reference_image_path} for use as
    IP-Adapter conditioning in every subsequent scene render.

    Characters with no appearance/clothing description at all are skipped
    (nothing to keep consistent) -- their scenes render without an
    IP-Adapter reference image.
    """
    os.makedirs(characters_dir, exist_ok=True)
    characters = collect_characters(story_structure)
    result = {}
    items = [(n, d) for n, d in characters.items() if d["appearance"] or d["clothing"]]
    from . import config
    iterator = enumerate(items, 1)
    if config.SHOW_PROGRESS_BARS:
        from tqdm import tqdm
        iterator = enumerate(tqdm(items, desc="Character references"), 1)
    for i, (name, desc) in iterator:
        progress.stage(f"Character reference {i}/{len(items)}: {name}")
        desc_text = ", ".join(x for x in (desc["appearance"], desc["clothing"]) if x)
        path = os.path.join(characters_dir, f"{_slugify(name)}.png")
        prompt = image_backend.build_character_portrait_prompt(name, desc["appearance"], desc["clothing"])
        ref_path = None
        try:
            image_backend.generate_character_portrait(prompt, path)
            ref_path = path
        except Exception as e:
            progress.error(f"Character reference for '{name}' failed: {e}")
        result[name] = {"ref": ref_path, "desc": desc_text}

    # characters that were only ever mentioned without an appearance/clothing
    # description still get a description-only entry so scene prompts can
    # reference them consistently, just without an IP-Adapter image
    for name, desc in characters.items():
        if name not in result:
            result[name] = {"ref": None, "desc": ""}
    return result
