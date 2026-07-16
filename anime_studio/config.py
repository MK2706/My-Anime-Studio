"""
anime_studio/config.py

Single place to configure the production pipeline. Every backend below is
now a fixed, real, open-source Hugging Face model (no more "procedural"
offline stand-ins, no more paid API hooks) -- this file only controls
*how* those models run (resolution, sampling settings, device, output
folders), not *whether* real models run.

No API keys / auth tokens are hardcoded anywhere in this project. If a
model you pick is gated on the Hugging Face Hub, authenticate once with
`huggingface-cli login` in your environment (Kaggle: add HF token as a
Kaggle secret and run `login(token=...)` from `kaggle_secrets`) -- this
file never stores a token itself.
"""
import os

# ---------------------------------------------------------------- DEVICE
# Resolved once, at import time, and reused everywhere so every module
# agrees on the same device/precision without re-detecting CUDA per call.
import torch  # noqa: E402  (import kept here so config is the single source of truth)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
USE_FP16 = DEVICE == "cuda"

# ---------------------------------------------------------------- MODELS
# Hugging Face model IDs. Swap these to try alternatives -- nothing else
# in the codebase hardcodes a model id outside of this file.
IMAGE_MODEL_ID = "cagliostrolab/animagine-xl-3.1"          # anime image generation (SDXL)
IP_ADAPTER_REPO = "h94/IP-Adapter"                          # character consistency
IP_ADAPTER_SDXL_SUBFOLDER = "sdxl_models"
IP_ADAPTER_SDXL_WEIGHT = "ip-adapter_sdxl.bin"

# The specified ControlNet (control_v11p_sd15_openpose) is a Stable
# Diffusion 1.5 ControlNet, not SDXL -- there is no SDXL-native release of
# this exact checkpoint. Architecturally it cannot be attached to the
# animagine-xl-4.0 (SDXL) unet directly. We honor the requested model by
# running it on an SD1.5 base for a dedicated pose-conditioned pass; see
# image_backend.generate_pose_conditioned_image() for details.
POSE_CONTROLNET_ID = "lllyasviel/control_v11p_sd15_openpose"
POSE_BASE_SD_MODEL_ID = "runwayml/stable-diffusion-v1-5"

UPSCALER_MODEL_ID = "stabilityai/stable-diffusion-x4-upscaler"

VOICE_MODEL_ID = "tts_models/multilingual/multi-dataset/xtts_v2"   # multi-speaker, multilingual TTS
MUSIC_MODEL_ID = "facebook/musicgen-large"
SFX_MODEL_ID = "facebook/audiogen-medium"

WAV2LIP_CHECKPOINT = os.environ.get(
    "WAV2LIP_CHECKPOINT", "./third_party/Wav2Lip/checkpoints/wav2lip_gan.pth"
)
WAV2LIP_REPO_DIR = os.environ.get("WAV2LIP_REPO_DIR", "./third_party/Wav2Lip")

# ---------------------------------------------------------------- TOGGLES
ENABLE_IP_ADAPTER = True
IP_ADAPTER_SCALE = 0.6        # conditioning strength used whenever a real
                               # character reference image is supplied (see
                               # image_backend._patch_pipe_for_optional_ip_adapter)
ENABLE_POSE_CONTROL = True     # only fires when a scene has action_notes implying a pose
ENABLE_UPSCALING = True
ENABLE_LIPSYNC = True

# ---------------------------------------------------------------- IMAGE GEN
IMAGE_WIDTH = 1024          # native SDXL-friendly resolution for generation
IMAGE_HEIGHT = 1024
OUTPUT_FRAME_WIDTH = 1280   # final 16:9 frame the video pipeline composites onto
OUTPUT_FRAME_HEIGHT = 720

NEGATIVE_PROMPT = (
    "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, "
    "fewer digits, cropped, worst quality, low quality, normal quality, "
    "jpeg artifacts, signature, watermark, username, blurry, photo, realistic, 3d render"
)
GUIDANCE_SCALE = 7.0
NUM_INFERENCE_STEPS = 28
SEED = 42                    # global default seed; can be overridden per scene/character

# ---------------------------------------------------------------- VOICE
# Character -> reference WAV used to condition XTTS-v2's voice cloning.
# Leave empty for a character to fall back to VOICE_DEFAULT_SPEAKER_WAV.
CHARACTER_VOICE_SAMPLES = {
    # "Aiko": "./anime_studio/assets/voices/aiko_ref.wav",
}
VOICE_DEFAULT_SPEAKER_WAV = os.environ.get("VOICE_DEFAULT_SPEAKER_WAV", "")
VOICE_DEFAULT_LANGUAGE = "en"     # "en" or "ta" (Tamil) -- XTTS-v2 supports both
SUPPORTED_VOICE_LANGUAGES = ("en", "ta")

# ---------------------------------------------------------------- MUSIC / SFX
MUSIC_SAMPLE_RATE = 32000
SFX_SAMPLE_RATE = 16000
MUSIC_GUIDANCE_SCALE = 3.0
SFX_GUIDANCE_SCALE = 3.0

# ---------------------------------------------------------------- STORY
# "markup" = plain-text screenplay-style story file, tag-per-line, parsed
#   automatically with no per-episode code (see story_engine.parse_story_text).
# "dict"   = hand-written Python dict (see sample_story.py) passed straight
#   through story_engine.load_story() for normalization.
STORY_INPUT_FORMAT = os.environ.get("STORY_INPUT_FORMAT", "markup")

# ---------------------------------------------------------------- OUTPUT
OUTPUT_ROOT = os.environ.get("ANIME_STUDIO_OUTPUT", "./output")

VIDEO_WIDTH = OUTPUT_FRAME_WIDTH
VIDEO_HEIGHT = OUTPUT_FRAME_HEIGHT
VIDEO_FPS = 24

# ---------------------------------------------------------------- PERFORMANCE
BATCH_SIZE = int(os.environ.get("ANIME_STUDIO_BATCH_SIZE", "1"))
SHOW_PROGRESS_BARS = True   # tqdm bars around per-scene/per-character generation loops
ENABLE_ATTENTION_SLICING_ON_CPU = True
ENABLE_VAE_SLICING = True
