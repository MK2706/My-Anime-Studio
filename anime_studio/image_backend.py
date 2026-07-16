"""
anime_studio/image_backend.py

Real, open-source anime image generation. No procedural/placeholder
fallback: if the model fails, generate_scene_image() raises so the caller
(scene_planner) can log the exact error and skip that scene, instead of
silently substituting a fake image.

Models used (see config.py for the exact ids):
    - cagliostrolab/animagine-xl-4.0   -- primary anime image generation (SDXL)
    - h94/IP-Adapter                   -- character consistency across scenes
    - lllyasviel/control_v11p_sd15_openpose -- pose control (SD1.5; see the
      note on generate_pose_conditioned_image for why this runs as a
      separate pass instead of being bolted onto the SDXL pipeline)
    - stabilityai/stable-diffusion-x4-upscaler -- upscaling before video render
"""
import os

import torch
from PIL import Image

from . import config, progress, director, model_cache

WIDTH, HEIGHT = config.OUTPUT_FRAME_WIDTH, config.OUTPUT_FRAME_HEIGHT


# ------------------------------------------------------------ PIPELINE LOADING

def _load_animagine_pipeline():
    """Loads cagliostrolab/animagine-xl-4.0 via Diffusers, CUDA+FP16 if
    available, else CPU+FP32. Cached for the whole run by model_cache."""
    def _loader():
        from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler

        pipe = StableDiffusionXLPipeline.from_pretrained(
            config.IMAGE_MODEL_ID,
            torch_dtype=config.DTYPE,
            use_safetensors=True,
        )
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
        pipe = pipe.to(config.DEVICE)

        if config.DEVICE == "cpu" and config.ENABLE_ATTENTION_SLICING_ON_CPU:
            pipe.enable_attention_slicing()
        if config.ENABLE_VAE_SLICING:
            pipe.enable_vae_slicing()

        if config.ENABLE_IP_ADAPTER:
            try:
                pipe.load_ip_adapter(
                    config.IP_ADAPTER_REPO,
                    subfolder=config.IP_ADAPTER_SDXL_SUBFOLDER,
                    weight_name=config.IP_ADAPTER_SDXL_WEIGHT,
                )
                pipe.set_ip_adapter_scale(config.IP_ADAPTER_SCALE)
                _patch_pipe_for_optional_ip_adapter(pipe)
            except Exception as e:
                # Character consistency degrades gracefully to prompt-only
                # consistency; image generation itself must still work.
                progress.warn(f"IP-Adapter failed to load ({e}); "
                               f"continuing without character-reference conditioning")
        return pipe

    return model_cache.get_or_load("animagine_xl_4.0", _loader, group="image")


def _patch_pipe_for_optional_ip_adapter(pipe) -> None:
    """Fixes: "UNet2DConditionModel has the config param `encoder_hid_dim_type`
    set to 'ip_image_proj' which requires the keyword argument `image_embeds`".

    Cause: calling pipe.load_ip_adapter(...) once (above) permanently
    reconfigures this pipe's UNet so every later pipe(...) call must pass
    ip_adapter_image / ip_adapter_image_embeds -- even calls that don't
    want IP-Adapter conditioning at all, such as environment plates
    (environment_generator.py) and the very first character portrait for
    each character (character_manager.py generates the portrait *before*
    any reference image of that character exists, so it can't pass one).

    Fix: patch this specific pipe instance (not the whole
    StableDiffusionXLPipeline class -- that would also affect any other
    SDXL pipe instance in the process) so that:
      - a call with no reference image gets a neutral blank image auto-
        supplied and the adapter scale forced to 0.0 (no conditioning
        effect, just satisfies the UNet's required kwarg);
      - a call that DOES pass a real reference image gets the adapter
        scale restored to config.IP_ADAPTER_SCALE first.

    That second branch matters: without it, the first blank-image call
    leaves the scale at 0.0 and every later call -- including real scene
    renders that pass an actual character reference -- would silently
    render with zero character-consistency conditioning.
    """
    import types

    original_call = pipe.__class__.__call__

    def _call_with_ip_adapter_fallback(self, *args, **kwargs):
        needs_ip_adapter = (
            getattr(self.unet.config, "encoder_hid_dim_type", None) == "ip_image_proj"
        )
        has_image = kwargs.get("ip_adapter_image") is not None
        has_embeds = kwargs.get("ip_adapter_image_embeds") is not None

        if needs_ip_adapter:
            if has_image or has_embeds:
                self.set_ip_adapter_scale(config.IP_ADAPTER_SCALE)
            else:
                kwargs["ip_adapter_image"] = Image.new("RGB", (224, 224), color=(128, 128, 128))
                self.set_ip_adapter_scale(0.0)

        return original_call(self, *args, **kwargs)

    pipe.__call__ = types.MethodType(_call_with_ip_adapter_fallback, pipe)


def _load_pose_pipeline():
    """lllyasviel/control_v11p_sd15_openpose is a Stable Diffusion 1.5
    ControlNet -- it cannot be attached to the SDXL unet used by
    animagine-xl-4.0 (different architectures / cross-attention dims).
    There is no official SDXL release of this exact checkpoint, so pose
    control runs as its own SD1.5 + ControlNet pass on a plain SD1.5 base
    model. Use this when a scene's action needs an explicit body pose;
    the animagine-xl-4.0 pass remains the primary renderer for everything
    else."""
    def _loader():
        from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler

        controlnet = ControlNetModel.from_pretrained(config.POSE_CONTROLNET_ID, torch_dtype=config.DTYPE)
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            config.POSE_BASE_SD_MODEL_ID, controlnet=controlnet, torch_dtype=config.DTYPE, safety_checker=None,
        )
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        pipe = pipe.to(config.DEVICE)
        if config.DEVICE == "cpu" and config.ENABLE_ATTENTION_SLICING_ON_CPU:
            pipe.enable_attention_slicing()
        return pipe

    return model_cache.get_or_load("pose_controlnet_sd15", _loader, group="image")


def _load_upscaler():
    def _loader():
        from diffusers import StableDiffusionUpscalePipeline

        pipe = StableDiffusionUpscalePipeline.from_pretrained(
            config.UPSCALER_MODEL_ID, torch_dtype=config.DTYPE,
        )
        pipe = pipe.to(config.DEVICE)
        if config.DEVICE == "cpu" and config.ENABLE_ATTENTION_SLICING_ON_CPU:
            pipe.enable_attention_slicing()
        return pipe

    return model_cache.get_or_load("sd_x4_upscaler", _loader, group="image")


def _load_openpose_detector():
    """Extracts an OpenPose skeleton image from a reference pose image
    (controlnet_aux). Only needed if the scene supplies a real pose
    reference photo/drawing -- otherwise pose control is skipped, since
    synthesizing a skeleton out of thin air from text alone isn't
    meaningfully "pose control"."""
    def _loader():
        from controlnet_aux import OpenposeDetector
        return OpenposeDetector.from_pretrained("lllyasviel/ControlNet")

    return model_cache.get_or_load("openpose_detector", _loader, group="image")


# ------------------------------------------------------------------ PROMPTS

def _build_prompt(scene: dict, character_descs: list = None) -> str:
    location = scene.get("location", "an unknown place")
    camera = scene.get("camera", "wide shot")
    lighting = scene.get("lighting", "natural")
    summary = scene.get("summary", "")
    weather = scene.get("weather", "")
    action = scene.get("action_notes", "")

    parts = [
        "masterpiece, best quality, anime key visual, cel-shaded, studio anime art style",
        f"{camera} of {location}",
        f"{lighting} lighting",
    ]
    if weather:
        parts.append(f"weather: {weather}")
    if action:
        parts.append(f"action: {action}")
    if character_descs:
        parts.append(", ".join(character_descs))
    if summary:
        parts.append(f"scene context: {summary}")
    return ", ".join(p for p in parts if p)


def build_character_portrait_prompt(name: str, appearance: str, clothing: str) -> str:
    parts = ["masterpiece, best quality, anime character portrait, cel-shaded, clean line art, neutral background"]
    if appearance:
        parts.append(appearance)
    if clothing:
        parts.append(f"wearing {clothing}")
    return ", ".join(parts)


def _seed_generator(seed: int):
    g = torch.Generator(device=config.DEVICE if config.DEVICE == "cuda" else "cpu")
    g.manual_seed(seed)
    return g


# ------------------------------------------------------------------ GENERATION

def generate_character_portrait(prompt: str, out_path: str, seed: int = None) -> str:
    pipe = _load_animagine_pipeline()
    generator = _seed_generator(seed if seed is not None else config.SEED)
    image = pipe(
        prompt=prompt,
        negative_prompt=config.NEGATIVE_PROMPT,
        num_inference_steps=config.NUM_INFERENCE_STEPS,
        guidance_scale=config.GUIDANCE_SCALE,
        height=config.IMAGE_HEIGHT,
        width=config.IMAGE_WIDTH,
        generator=generator,
    ).images[0]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    image.save(out_path)
    return out_path


def generate_scene_image(
    scene: dict,
    out_path: str,
    character_ref_paths: list = None,
    seed: int = None,
    guidance_scale: float = None,
    num_inference_steps: int = None,
    negative_prompt: str = None,
) -> str:
    """Generates one scene image with animagine-xl-4.0, conditioned on up to
    one IP-Adapter reference image per call for character consistency
    (diffusers' SDXL IP-Adapter path takes a single conditioning image list;
    when multiple characters are present in a scene we condition on the
    first-billed character and rely on the text prompt + each character's
    own portrait-derived description for the rest).

    Raises on failure -- callers must not substitute a placeholder image.
    """
    pipe = _load_animagine_pipeline()

    character_descs = scene.get("_character_descs", [])
    prompt = _build_prompt(scene, character_descs)
    negative = negative_prompt or config.NEGATIVE_PROMPT
    generator = _seed_generator(seed if seed is not None else config.SEED)

    kwargs = dict(
        prompt=prompt,
        negative_prompt=negative,
        num_inference_steps=num_inference_steps or config.NUM_INFERENCE_STEPS,
        guidance_scale=guidance_scale or config.GUIDANCE_SCALE,
        height=config.IMAGE_HEIGHT,
        width=config.IMAGE_WIDTH,
        generator=generator,
    )

    if config.ENABLE_IP_ADAPTER and character_ref_paths:
        try:
            ref_image = Image.open(character_ref_paths[0]).convert("RGB")
            kwargs["ip_adapter_image"] = ref_image
        except Exception as e:
            progress.warn(f"Could not load character reference image "
                           f"'{character_ref_paths[0]}' ({e}); generating without it")

    image = pipe(**kwargs).images[0]

    # letterbox/resize the square SDXL output onto the 16:9 working frame
    canvas = Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))
    scaled_w = HEIGHT * image.width // image.height
    resized = image.resize((scaled_w, HEIGHT), Image.LANCZOS)
    canvas.paste(resized, ((WIDTH - scaled_w) // 2, 0))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path)

    if config.ENABLE_UPSCALING:
        try:
            upscale_image(out_path)
        except Exception as e:
            # Upscaling is a quality enhancement, not the primary generation
            # step -- report it clearly but keep the base render.
            progress.warn(f"Upscaling failed for {out_path} ({e}); keeping base render")

    return out_path


def generate_pose_conditioned_image(scene: dict, pose_reference_image_path: str, out_path: str, seed: int = None) -> str:
    """Runs the SD1.5 + control_v11p_sd15_openpose pass described in
    _load_pose_pipeline(). Only called when a scene explicitly supplies a
    pose reference image (a photo or sketch of the desired body pose) --
    see scene_planner.py."""
    pose_pipe = _load_pose_pipeline()
    detector = _load_openpose_detector()

    ref = Image.open(pose_reference_image_path).convert("RGB")
    skeleton = detector(ref)

    prompt = _build_prompt(scene)
    generator = _seed_generator(seed if seed is not None else config.SEED)

    image = pose_pipe(
        prompt=prompt,
        negative_prompt=config.NEGATIVE_PROMPT,
        image=skeleton,
        num_inference_steps=config.NUM_INFERENCE_STEPS,
        guidance_scale=config.GUIDANCE_SCALE,
        generator=generator,
    ).images[0]

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    image.save(out_path)
    return out_path


def upscale_image(path: str) -> str:
    """Upscales `path` in place with stable-diffusion-x4-upscaler, then
    resizes back down to the working frame size (upscale-then-downsample is
    a cheap way to recover detail/sharpness without changing the pipeline's
    frame size contract downstream)."""
    pipe = _load_upscaler()
    low_res = Image.open(path).convert("RGB")

    # the x4 upscaler is a diffusion model conditioned on a low-res input;
    # keep its input modest so a full-frame image doesn't blow up VRAM
    small = low_res.resize((low_res.width // 2, low_res.height // 2), Image.LANCZOS)
    upscaled = pipe(prompt="", image=small, num_inference_steps=20).images[0]
    final = upscaled.resize((WIDTH, HEIGHT), Image.LANCZOS)
    final.save(path)
    return path
