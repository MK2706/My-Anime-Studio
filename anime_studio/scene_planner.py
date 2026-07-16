#!/usr/bin/env python
# coding: utf-8

# In[1]:


"""
anime_studio/scene_planner.py

Turns each raw scene dict (from story_engine) into a fully-specified SHOT:
    - which image to show (environment reference, or a fresh render if the
      scene needs a distinct framing)
    - estimated duration (from dialogue length + action beats)
    - which SFX cues fire and when (parsed from action_notes)
    - shot type + camera movement, chosen automatically by director.py
      (excitement, emotion, position in the episode, and action-note
      keywords all feed into the choice -- see director.py for the rules)
    - particle effects (rain/snow/embers/leaves/fog/etc), also auto-detected
    - the transition used to cut INTO this scene from the previous one
"""
import os
import re

from . import image_backend, story_engine, progress, director, config

SFX_KEYWORDS = {
    "footstep": ["footstep", "walk", "run", "chase"],
    "punch": ["punch", "hit", "strike", "kick"],
    "sword_clash": ["sword", "clash", "blade", "duel"],
    "explosion": ["explo", "blast", "boom"],
    "wind": ["wind", "gust", "storm"],
    "rain": ["rain", "downpour"],
    "crowd": ["crowd", "cheer", "villagers", "market"],
    "ambience": [],  # default/fallback, always included quietly under every scene
}


def detect_sfx(action_notes: str, explicit: str = "") -> list:
    notes = (action_notes or "").lower()
    hits = []
    for tag, keywords in SFX_KEYWORDS.items():
        if tag == "ambience":
            continue
        if any(k in notes for k in keywords):
            hits.append(tag)
    if explicit:
        for item in explicit.split(","):
            item = item.strip().lower().replace(" ", "_")
            if item and item not in hits:
                hits.append(item)
    return hits


def camera_motion(camera: str) -> str:
    """Legacy heuristic, kept only as a fallback for any code that still
    calls it directly. Real shot/movement selection now lives in
    director.py (choose_shot_type / choose_camera_movement), which reasons
    about excitement, emotion, and action keywords instead of just the
    free-text `camera` field."""
    camera = (camera or "").lower()
    if "aerial" in camera or "wide" in camera:
        return "zoom_out"
    if "close" in camera:
        return "zoom_in"
    if "tracking" in camera:
        return "pan_right"
    return "zoom_in_slow"


def plan_scenes(episode: dict, environments: dict, scenes_dir: str, characters: dict = None) -> list:
    characters = characters or {}
    shots = []
    scenes = episode.get("scenes", [])
    prev_scene = None
    for scene_index, scene in enumerate(scenes):
        scene_dir = os.path.join(scenes_dir, scene["id"])
        os.makedirs(scene_dir, exist_ok=True)

        shot_type = director.choose_shot_type(scene, scene_index, len(scenes))
        camera_movement = director.choose_camera_movement(shot_type, scene)
        lighting_profile = director.choose_lighting_profile(scene)
        fx = director.detect_effects(scene)
        transition_in = director.choose_transition_in(prev_scene, scene, scene_index)

        # collect this scene's speaking characters' reference images (for
        # IP-Adapter consistency) and short appearance/clothing descriptions
        # (folded into the prompt so even characters without a reference
        # image get consistent wording scene to scene)
        scene_characters = [l.get("character") for l in scene.get("lines", []) if l.get("character")]
        ref_paths = [characters[c]["ref"] for c in scene_characters if c in characters and characters[c].get("ref")]
        scene["_character_descs"] = [
            f"{c} ({characters[c]['desc']})" for c in scene_characters
            if c in characters and characters[c].get("desc")
        ]

        image_path = os.path.join(scene_dir, "shot.png")
        loc = scene.get("location", "")
        is_tight_shot = shot_type in (
            "close_up", "extreme_close_up", "medium_close_up", "over_the_shoulder",
            "point_of_view", "first_person_view",
        )
        pose_ref = scene.get("pose_reference_image")  # optional, set by story markup
        try:
            if pose_ref and os.path.exists(pose_ref) and config.ENABLE_POSE_CONTROL and scene.get("action_notes"):
                image_backend.generate_pose_conditioned_image(scene, pose_ref, image_path)
            elif loc in environments and os.path.exists(environments[loc]) and not is_tight_shot:
                # reuse the cached environment reference for consistency, but
                # generate a scene-specific render if the director called for a
                # tight framing that the wide environment plate can't sell
                import shutil
                shutil.copy(environments[loc], image_path)
            else:
                image_backend.generate_scene_image(scene, image_path, character_ref_paths=ref_paths)
        except Exception as e:
            progress.error(f"Image generation failed for scene {scene['id']}: {e}")
            progress.warn(f"Skipping scene {scene['id']} (no placeholder will be substituted)")
            prev_scene = scene
            continue

        shot = {
            "id": scene["id"],
            "location": loc,
            "summary": scene.get("summary", ""),
            "lines": scene.get("lines", []),
            "duration": scene.get("_duration_override") or story_engine.estimate_scene_seconds(scene),
            "sfx_cues": detect_sfx(scene.get("action_notes", ""), scene.get("sfx", "")),
            "shot_type": shot_type,
            "camera_motion": camera_movement,  # kept name for video_assembler compatibility
            "effects": fx,
            "transition_in": transition_in,
            "image_path": image_path,
            "mood": scene.get("music_mood") or lighting_profile,
            "excitement": float(scene.get("excitement", 0.5)),
        }
        shots.append(shot)
        progress.info(
            f"Scene {scene['id']} planned: {shot['duration']:.1f}s, "
            f"shot={shot_type}, camera={camera_movement}, transition_in={transition_in}, "
            f"fx={fx or ['none']}, sfx={shot['sfx_cues'] or ['ambience']}"
        )
        prev_scene = scene
    return shots


# In[ ]:




