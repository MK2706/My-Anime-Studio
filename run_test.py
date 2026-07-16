#!/usr/bin/env python3
"""
run_test.py

Runs the full production pipeline end-to-end on a story you write yourself.

Usage:
    python3 run_test.py path/to/your_story.txt
    python3 run_test.py                          # uses sample_story.md if present,
                                                   # else falls back to sample_story.py's dict

Story input:
    - A plain-text markup file (see anime_studio/story_engine.py's module
      docstring for the tag format) is the recommended input -- no code
      to write per episode.
    - anime_studio/sample_story.py's STORY dict is still supported
      (set STORY_INPUT_FORMAT=dict or pass a .py-imported dict directly)
      for anyone who prefers writing the structure by hand.

Output goes to ./output/<episode_id>/ with this structure:
    Characters/<slug>.png          character reference portraits (IP-Adapter)
    Environments/<slug>.png        location reference plates
    Scenes/<scene_id>/shot.png, audio/*.wav, audio/mixed.wav, clip.mp4
    episode.mp4
    trailer.mp4
    subtitles.srt
    thumbnail.png
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

from anime_studio import config, progress, model_cache
from anime_studio import story_engine, environment_generator, character_manager, scene_planner
from anime_studio import audio_mixer, video_assembler


def _log_memory(label: str) -> None:
    snap = model_cache.snapshot()
    if snap is None:
        progress.info(f"[{label}] CPU mode (no CUDA)")
    else:
        progress.info(f"[{label}] {snap}")


def load_input_story(argv):
    if len(argv) > 1:
        story_path = argv[1]
        progress.stage(f"Parsing story markup: {story_path}")
        return story_engine.load_story(story_engine.parse_story_text(open(story_path, encoding="utf-8").read(),
                                                                       title=os.path.splitext(os.path.basename(story_path))[0]))

    default_markup = os.path.join(os.path.dirname(__file__), "sample_story.txt")
    if os.path.exists(default_markup):
        progress.stage(f"Parsing story markup: {default_markup}")
        return story_engine.load_story(story_engine.parse_story_text(open(default_markup, encoding="utf-8").read(),
                                                                       title="Sample Story"))

    progress.stage("No story file given -- falling back to anime_studio/sample_story.py's dict")
    from anime_studio.sample_story import STORY
    return story_engine.load_story(STORY)


def run():
    t0 = time.time()
    story = load_input_story(sys.argv)

    for episode in story["episodes"]:
        ep_dir = os.path.join(config.OUTPUT_ROOT, episode["id"])
        environments_dir = os.path.join(ep_dir, "Environments")
        characters_dir = os.path.join(ep_dir, "Characters")
        scenes_dir = os.path.join(ep_dir, "Scenes")
        os.makedirs(ep_dir, exist_ok=True)

        progress.stage(f"Episode {episode['id']}: generating environments")
        environments = environment_generator.generate_environments(story, environments_dir)

        progress.stage(f"Episode {episode['id']}: generating character references")
        characters = character_manager.generate_character_references(story, characters_dir)

        progress.stage(f"Episode {episode['id']}: planning scenes")
        shots = scene_planner.plan_scenes(episode, environments, scenes_dir, characters=characters)
        if not shots:
            progress.error(f"Episode {episode['id']}: every scene failed to generate an image; skipping episode")
            continue

        # Every image-family model (animagine_xl_4.0, pose_controlnet_sd15,
        # sd_x4_upscaler, openpose_detector) is done being needed once every
        # scene has its shot image -- unload them BEFORE loading xtts_v2 /
        # musicgen / audiogen, or all of these end up resident on the GPU
        # simultaneously and you get a CUDA OOM on the audio stage instead
        # of a clean, predictable hand-off between stages.
        progress.stage(f"Episode {episode['id']}: releasing image models before audio stage")
        _log_memory("before releasing image models")
        model_cache.clear_group("image")
        _log_memory("after releasing image models")

        progress.stage(f"Episode {episode['id']}: mixing audio + rendering clips")
        clip_paths = []
        rendered_shots = []
        srt_sections = []
        offset = 0.0
        for shot in shots:
            scene_dir = os.path.join(scenes_dir, shot["id"])
            try:
                mix_result = audio_mixer.mix_scene_audio(shot, scene_dir)
                clip_path = video_assembler.render_scene_clip(shot, mix_result, scene_dir)
            except Exception as e:
                progress.error(f"Scene {shot['id']} failed during audio/video rendering: {e}")
                progress.warn(f"Skipping scene {shot['id']} in the final assembly")
                continue
            clip_paths.append(clip_path)
            rendered_shots.append(shot)
            srt_sections.append((offset, mix_result["lines"]))
            offset += mix_result["duration"]

        if not clip_paths:
            progress.error(f"Episode {episode['id']}: no scenes rendered successfully; skipping episode")
            continue

        # xtts_v2 (voice), musicgen_large and audiogen_medium (audio) are
        # done being needed now that every scene has its mixed audio track.
        # video_assembler / lipsync below only shell out to ffmpeg/Wav2Lip
        # subprocesses -- no in-process model needs the GPU from here on,
        # so release voice + audio before final assembly.
        progress.stage(f"Episode {episode['id']}: releasing voice/audio models before final assembly")
        _log_memory("before releasing voice/audio models")
        model_cache.clear_group("voice")
        model_cache.clear_group("audio")
        _log_memory("after releasing voice/audio models")

        progress.stage(f"Episode {episode['id']}: final assembly")
        episode_path = os.path.join(ep_dir, "episode.mp4")
        video_assembler.assemble_episode(rendered_shots, clip_paths, episode_path)
        progress.info(f"Episode video: {episode_path}")

        trailer_path = os.path.join(ep_dir, "trailer.mp4")
        video_assembler.make_trailer(clip_paths, trailer_path)
        progress.info(f"Trailer: {trailer_path}")

        srt_path = os.path.join(ep_dir, "subtitles.srt")
        video_assembler.write_srt(srt_sections, srt_path)
        progress.info(f"Subtitles: {srt_path}")

        thumb_path = os.path.join(ep_dir, "thumbnail.png")
        video_assembler.make_thumbnail(rendered_shots[0]["image_path"], thumb_path)
        progress.info(f"Thumbnail: {thumb_path}")

        # Belt-and-braces: make sure nothing from this episode (including
        # anything left behind by a caught exception above) is still
        # cached before the next episode's image stage starts back up.
        model_cache.clear_all()

    progress.stage(f"DONE in {time.time() - t0:.1f}s -> check ./{config.OUTPUT_ROOT}/")
    _log_memory("final")


if __name__ == "__main__":
    run()
