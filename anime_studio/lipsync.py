"""
anime_studio/lipsync.py

Automatic lip sync with Wav2Lip.

Wav2Lip has no pip package or Hugging Face pipeline -- the standard way to
use it is to clone the official repo and run its inference script against
a checkpoint file. This module wraps that as a subprocess call rather than
re-implementing the model, so setup is:

    git clone https://github.com/Rudrabha/Wav2Lip third_party/Wav2Lip
    # download wav2lip_gan.pth into third_party/Wav2Lip/checkpoints/
    # (see the Wav2Lip repo's README for the download link)

Paths default to config.WAV2LIP_REPO_DIR / config.WAV2LIP_CHECKPOINT and
can be overridden with the WAV2LIP_REPO_DIR / WAV2LIP_CHECKPOINT env vars.

Honesty note: Wav2Lip needs a detectable face in the input frames. Anime
key-visual stills (wide/establishing shots, backs-turned, silhouettes,
non-humanoid framing) frequently won't have one. apply_lipsync() raises a
clear RuntimeError in that case rather than silently returning the
un-synced clip; the caller (video_assembler.py) decides whether to keep the
scene without lip sync or fail the scene entirely.
"""
import os
import subprocess

from . import config, progress


def _inference_script_path() -> str:
    return os.path.join(config.WAV2LIP_REPO_DIR, "inference.py")


def is_available() -> bool:
    return os.path.exists(_inference_script_path()) and os.path.exists(config.WAV2LIP_CHECKPOINT)


def apply_lipsync(video_path: str, audio_path: str, out_path: str) -> str:
    """Runs Wav2Lip's inference script to sync mouth movement in
    `video_path` to the speech in `audio_path`, writing the result to
    `out_path`. Raises RuntimeError with Wav2Lip's own stderr on failure
    (including "no face detected" cases)."""
    if not is_available():
        raise RuntimeError(
            f"Wav2Lip is not set up. Expected inference script at "
            f"'{_inference_script_path()}' and checkpoint at "
            f"'{config.WAV2LIP_CHECKPOINT}'. See lipsync.py's module "
            f"docstring for setup steps."
        )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cmd = [
        "python3", _inference_script_path(),
        "--checkpoint_path", config.WAV2LIP_CHECKPOINT,
        "--face", video_path,
        "--audio", audio_path,
        "--outfile", out_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Wav2Lip failed on {video_path}:\n{result.stderr[-2000:]}")

    progress.info(f"Lip sync applied: {out_path}")
    return out_path
