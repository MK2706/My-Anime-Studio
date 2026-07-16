#!/usr/bin/env python
# coding: utf-8

# In[1]:


"""
anime_studio/environment_generator.py

Collects every unique location mentioned across the story and generates ONE
reference image per location (reused for every scene set there), which is
how we keep "environment consistency" the user asked for -- we don't
regenerate a new random background every time a scene revisits the same
place, we render the location once and cache it.
"""
import os
import re

from . import image_backend, progress


def _slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name.strip()) or "location"


def collect_locations(story_structure: dict) -> list:
    seen = []
    for ep in story_structure.get("episodes", []):
        for scene in ep.get("scenes", []):
            loc = scene.get("location", "").strip()
            if loc and loc not in seen:
                seen.append(loc)
    return seen


def generate_environments(story_structure: dict, environments_dir: str) -> dict:
    os.makedirs(environments_dir, exist_ok=True)
    locations = collect_locations(story_structure)
    result = {}
    for i, loc in enumerate(locations, 1):
        progress.stage(f"Environment reference {i}/{len(locations)} created: {loc}")
        path = os.path.join(environments_dir, f"{_slugify(loc)}.png")
        # reuse a representative scene dict just for the renderer's prompt-building
        fake_scene = {"location": loc, "time_of_day": "day", "camera": "wide shot", "lighting": "natural"}
        try:
            image_backend.generate_scene_image(fake_scene, path)
            result[loc] = path
        except Exception as e:
            progress.error(f"Environment reference for '{loc}' failed: {e}")
            progress.warn(f"Scenes at '{loc}' will render individually instead of reusing a cached plate")
    return result


# In[ ]:




