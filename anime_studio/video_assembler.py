"""
anime_studio/video_assembler.py

Turns each scene's still image + mixed audio into a directed video clip:
  1. A movement filter (ffmpeg zoompan/crop) approximating the camera move
     director.py chose for that shot (push in, pan, tilt, crane, orbit,
     whip pan, handheld shake, etc).
  2. Any particle/atmosphere effects (rain, snow, embers, leaves, fog...)
     the director detected, composited on top via effects.py.
Then assembles every scene into one episode using real cinematic cuts
(crossfade / whip-blur / flash-to-white / quick match-cut) instead of a
hard concat, based on each shot's `transition_in`, and still produces a
quick trailer + SRT + thumbnail same as before.

Honesty note: this remains a STILL-IMAGE pipeline (Phase 1). Every camera
"movement" below is a 2D pan/zoom/crop/shake applied to one flat image, not
a true 3D camera move -- crane/orbit/dolly read as their 2D equivalent,
which is the best a Ken-Burns-style renderer can do without a real 3D scene
or an animated source clip. When Phase 2 swaps in real generated video per
shot, only render_scene_clip() needs to change; shot_type/camera_motion/
effects/transition_in from the planner carry over unchanged.
"""
import os
import subprocess

from . import config, progress, effects, lipsync

# ---------------------------------------------------------- CAMERA MOVEMENT
# Every name here matches a value director.choose_camera_movement() can
# return. `on` = current output frame index (0..frames-1), used instead of
# a wall-clock `t` since zoompan only exposes frame counters in its expr.
MOVEMENT_FILTERS = {
    "static_hold":
        "zoompan=z='1.03':d={frames}:s={w}x{h}:fps={fps}",

    "slow_push_in":
        "zoompan=z='min(zoom+0.0007,1.15)':d={frames}:s={w}x{h}:fps={fps}",

    "slow_pull_out":
        "zoompan=z='if(lte(zoom,1.0),1.18,max(1.0,zoom-0.0007))':d={frames}:s={w}x{h}:fps={fps}",

    "reveal_camera":
        "zoompan=z='if(lte(zoom,1.0),1.32,max(1.0,zoom-0.0011))':d={frames}:s={w}x{h}:fps={fps}",

    "fast_zoom":
        "zoompan=z='min(zoom+0.006,1.35)':d={frames}:s={w}x{h}:fps={fps}",

    "speed_ramp":
        "zoompan=z='min(1.5,1.0+0.000018*on*on)':d={frames}:s={w}x{h}:fps={fps}",

    "pan_left":
        "zoompan=z='1.15':x='max(0,(iw-iw/zoom)/2-on*1.3)':y='(ih-ih/zoom)/2':d={frames}:s={w}x{h}:fps={fps}",

    "pan_right":
        "zoompan=z='1.15':x='min(iw-iw/zoom,(iw-iw/zoom)/2+on*1.3)':y='(ih-ih/zoom)/2':d={frames}:s={w}x{h}:fps={fps}",

    "tilt_up":
        "zoompan=z='1.15':x='(iw-iw/zoom)/2':y='max(0,(ih-ih/zoom)/2-on*1.0)':d={frames}:s={w}x{h}:fps={fps}",

    "tilt_down":
        "zoompan=z='1.15':x='(iw-iw/zoom)/2':y='min(ih-ih/zoom,(ih-ih/zoom)/2+on*1.0)':d={frames}:s={w}x{h}:fps={fps}",

    "crane_up":
        "zoompan=z='max(1.0,1.22-on*0.0009)':x='(iw-iw/zoom)/2':y='max(0,(ih-ih/zoom)/2-on*0.8)':d={frames}:s={w}x{h}:fps={fps}",

    "crane_down":
        "zoompan=z='max(1.0,1.22-on*0.0009)':x='(iw-iw/zoom)/2':y='min(ih-ih/zoom,(ih-ih/zoom)/2+on*0.8)':d={frames}:s={w}x{h}:fps={fps}",

    "tracking_character":
        "zoompan=z='1.16':x='min(iw-iw/zoom,(iw-iw/zoom)/2+on*1.6)':y='(ih-ih/zoom)/2':d={frames}:s={w}x{h}:fps={fps}",

    "follow_running":
        "zoompan=z='1.18':x='min(iw-iw/zoom,(iw-iw/zoom)/2+on*2.4)':"
        "y='(ih-ih/zoom)/2+6*sin(on/3)':d={frames}:s={w}x{h}:fps={fps}",

    "orbit_character":
        "zoompan=z='1.18':x='(iw-iw/zoom)/2+45*sin(on/18)':"
        "y='(ih-ih/zoom)/2+12*cos(on/18)':d={frames}:s={w}x{h}:fps={fps}",

    "arc_shot_orbit":
        "zoompan=z='1.15+0.05*sin(on/20)':x='(iw-iw/zoom)/2+55*sin(on/16)':"
        "y='(ih-ih/zoom)/2':d={frames}:s={w}x{h}:fps={fps}",

    "handheld":
        "zoompan=z='1.06':x='(iw-iw/zoom)/2+5*sin(on/2.3)':"
        "y='(ih-ih/zoom)/2+4*cos(on/2.9)':d={frames}:s={w}x{h}:fps={fps}",

    "dramatic_shake":
        "zoompan=z='1.1':x='(iw-iw/zoom)/2+16*sin(on*1.7)':"
        "y='(ih-ih/zoom)/2+14*cos(on*2.1)':d={frames}:s={w}x{h}:fps={fps}",

    "whip_pan":
        "zoompan=z='1.2':x='min(iw-iw/zoom,(iw-iw/zoom)*on/{frames})':"
        "y='(ih-ih/zoom)/2':d={frames}:s={w}x{h}:fps={fps}",

    # focus_pull can't really be done on a single flat image (true rack
    # focus needs depth data); approximated as a small, slow zoom pulse.
    "focus_pull":
        "zoompan=z='1.08+0.03*sin(on/10)':d={frames}:s={w}x{h}:fps={fps}",
}
DEFAULT_MOVEMENT = "slow_push_in"

# ---------------------------------------------------------- TRANSITIONS
# our transition name -> (ffmpeg xfade transition, duration seconds)
XFADE_STYLES = {
    "fade":           ("fade", 0.6),
    "cross_fade":     ("dissolve", 0.7),
    "whip":           ("hblur", 0.35),
    "flash":          ("fadewhite", 0.3),
    "blur":           ("hblur", 0.5),
    "match_cut_hold": ("fade", 0.18),
}
DEFAULT_TRANSITION = "fade"


def _run(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {' '.join(cmd)}\n{result.stderr[-1500:]}")


def _probe_duration(path: str) -> float:
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration",
           "-of", "default=noprint_wrappers=1:nokey=1", path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return float(result.stdout.strip())


def render_scene_clip(shot: dict, mix_result: dict, scene_dir: str) -> str:
    frames = max(1, int(mix_result["duration"] * config.VIDEO_FPS))
    w, h, fps = config.VIDEO_WIDTH, config.VIDEO_HEIGHT, config.VIDEO_FPS
    movement_key = shot.get("camera_motion", DEFAULT_MOVEMENT)
    template = MOVEMENT_FILTERS.get(movement_key, MOVEMENT_FILTERS[DEFAULT_MOVEMENT])
    move_filter = template.format(frames=frames, w=w, h=h, fps=fps)

    base_clip = os.path.join(scene_dir, "clip_base.mp4")
    cmd = [
        "ffmpeg", "-y", "-loop", "1", "-i", shot["image_path"],
        "-i", mix_result["mixed_path"],
        "-filter_complex", f"[0:v]scale={w*2}x{h*2},{move_filter}[v]",
        "-map", "[v]", "-map", "1:a",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        "-t", str(mix_result["duration"]),
        base_clip,
    ]
    _run(cmd)

    if config.ENABLE_LIPSYNC and shot.get("lines"):
        synced_clip = os.path.join(scene_dir, "clip_lipsync.mp4")
        try:
            lipsync.apply_lipsync(base_clip, mix_result["voice_path"], synced_clip)
            os.replace(synced_clip, base_clip)
        except Exception as e:
            # Lip sync is an enhancement on top of a still-image shot; many
            # shots (wide/establishing, no visible face) have nothing for
            # Wav2Lip to sync. Report the exact failure and keep the base
            # clip rather than failing the whole scene.
            progress.warn(f"Lip sync skipped for scene {shot['id']}: {e}")

    clip_path = os.path.join(scene_dir, "clip.mp4")
    fx_list = shot.get("effects") or []
    if not fx_list:
        os.replace(base_clip, clip_path)
    else:
        clip_path = _apply_effects(base_clip, fx_list, mix_result["duration"], scene_dir, clip_path)
        os.remove(base_clip) if os.path.exists(base_clip) else None

    progress.info(
        f"Scene {shot['id']} clip rendered ({mix_result['duration']:.1f}s, "
        f"shot={shot.get('shot_type', '?')}, move={movement_key}, fx={fx_list or ['none']})"
    )
    return clip_path


def _apply_effects(base_clip: str, fx_list: list, duration: float, scene_dir: str, out_path: str) -> str:
    """Composites each detected particle/atmosphere effect onto the base
    clip, one at a time (simplest to reason about / debug), looping each
    short overlay clip to the scene's duration and blending it in with the
    mode effects.blend_filter_for() specifies (screen for bright particles,
    overlay for fog/smoke)."""
    fx_dir = os.path.join(scene_dir, "fx")
    os.makedirs(fx_dir, exist_ok=True)
    current = base_clip

    for i, fx_name in enumerate(fx_list):
        try:
            fx_clip = effects.generate_effect_clip(fx_name, os.path.join(fx_dir, f"{fx_name}.mp4"))
        except Exception as e:
            progress.warn(f"effect '{fx_name}' failed ({e}); skipping")
            continue

        blend_mode = effects.blend_filter_for(fx_name)
        step_out = os.path.join(fx_dir, f"step_{i}.mp4")
        opacity = "0.55" if blend_mode == "overlay" else "1.0"
        filter_complex = (
            f"[1:v]loop=loop=-1:size=9999,trim=duration={duration}[fxloop];"
            f"[0:v][fxloop]blend=all_mode={blend_mode}:all_opacity={opacity}[v]"
        )
        cmd = [
            "ffmpeg", "-y", "-i", current, "-i", fx_clip,
            "-filter_complex", filter_complex,
            "-map", "[v]", "-map", "0:a",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-t", str(duration),
            step_out,
        ]
        _run(cmd)
        current = step_out

    if current == base_clip:
        os.replace(base_clip, out_path)
    else:
        os.replace(current, out_path)
    return out_path


def write_srt(all_lines_by_scene: list, out_path: str):
    """all_lines_by_scene: list of (scene_offset, lines) where lines are the
    subtitle dicts {character, text, start, end} returned by audio_mixer,
    and scene_offset is that scene's start time within the full episode."""
    def fmt(t):
        h = int(t // 3600); m = int((t % 3600) // 60); s = t % 60
        return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")

    idx = 1
    with open(out_path, "w") as f:
        for offset, lines in all_lines_by_scene:
            for line in lines:
                start = offset + line["start"]
                end = offset + line["end"]
                f.write(f"{idx}\n{fmt(start)} --> {fmt(end)}\n{line['character']}: {line['text']}\n\n")
                idx += 1
    return out_path


def concat_clips(clip_paths: list, out_path: str):
    """Simple hard-cut concat (used for the trailer, where quick cuts are
    the point). For the full episode, use assemble_episode() instead, which
    applies real crossfade/whip/flash transitions between scenes."""
    list_file = out_path + ".txt"
    with open(list_file, "w") as f:
        for p in clip_paths:
            f.write(f"file '{os.path.abspath(p)}'\n")
    cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_file, "-c", "copy", out_path]
    _run(cmd)
    os.remove(list_file)
    return out_path


def assemble_episode(shots: list, clip_paths: list, out_path: str):
    """Joins every scene clip into the final episode using the transition
    each shot's director.choose_transition_in() picked (fade / cross_fade /
    whip / flash / match_cut_hold), via ffmpeg's xfade (video) + acrossfade
    (audio) filters chained pairwise. Falls back to a straight copy if
    there's only one clip."""
    if len(clip_paths) == 1:
        import shutil
        shutil.copy(clip_paths[0], out_path)
        return out_path

    durations = [_probe_duration(p) for p in clip_paths]

    inputs = []
    for p in clip_paths:
        inputs += ["-i", p]

    v_label = "0:v"
    a_label = "0:a"
    filter_parts = []
    cumulative = durations[0]

    for i in range(1, len(clip_paths)):
        transition_name = shots[i].get("transition_in", DEFAULT_TRANSITION)
        xfade_name, xfade_dur = XFADE_STYLES.get(transition_name, XFADE_STYLES[DEFAULT_TRANSITION])
        xfade_dur = min(xfade_dur, max(0.1, durations[i - 1] - 0.1), max(0.1, durations[i] - 0.1))
        offset = max(0.0, cumulative - xfade_dur)

        v_out = f"v{i}"
        a_out = f"a{i}"
        filter_parts.append(
            f"[{v_label}][{i}:v]xfade=transition={xfade_name}:duration={xfade_dur}:offset={offset}[{v_out}]"
        )
        filter_parts.append(
            f"[{a_label}][{i}:a]acrossfade=d={xfade_dur}[{a_out}]"
        )
        v_label, a_label = v_out, a_out
        cumulative = cumulative - xfade_dur + durations[i]

    filter_complex = ";".join(filter_parts)
    cmd = [
        "ffmpeg", "-y", *inputs,
        "-filter_complex", filter_complex,
        "-map", f"[{v_label}]", "-map", f"[{a_label}]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        out_path,
    ]
    _run(cmd)
    return out_path


def make_trailer(clip_paths: list, out_path: str, seconds_per_clip: float = 2.0):
    snippet_paths = []
    for i, clip in enumerate(clip_paths):
        snippet = clip + ".trailer.mp4"
        cmd = ["ffmpeg", "-y", "-i", clip, "-t", str(seconds_per_clip),
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", snippet]
        _run(cmd)
        snippet_paths.append(snippet)
    concat_clips(snippet_paths, out_path)
    for s in snippet_paths:
        os.remove(s)
    return out_path


def make_thumbnail(image_path: str, out_path: str):
    cmd = ["ffmpeg", "-y", "-i", image_path, "-vf",
           f"scale={config.VIDEO_WIDTH}:{config.VIDEO_HEIGHT}", out_path]
    _run(cmd)
    return out_path
