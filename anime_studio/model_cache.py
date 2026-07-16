"""
anime_studio/model_cache.py

Centralized GPU/CPU memory lifecycle management for every backend that
loads a large model (image_backend, voice_backend, audio_fx).

Why this exists
----------------
Running story -> environments -> characters -> scenes -> voice -> music ->
sfx -> video in one process, the naive approach loads every model the
first time it's asked for and never lets any of them go. On a single
consumer/Kaggle/Colab GPU that means animagine-xl-4.0 (SDXL, image),
xtts_v2 (voice), musicgen-large and audiogen-medium (music/sfx) are all
sitting on the GPU at once by the time you reach the audio stage --
which is the single largest cause of a CUDA OOM in a pipeline like this.

This module fixes that with two pieces:
  1. get_or_load(key, loader_fn, group=...) -- a cache so repeated calls
     for the same model within a stage don't reload it, AND so we know
     which "group" (family) each loaded model belongs to.
  2. clear_group(group) / clear(key) / clear_all() -- the actual unload:
     drop every Python reference to the cached object(s), then run the
     full GPU/CPU release sequence (gc.collect -> empty_cache ->
     ipc_collect -> synchronize), and log a before/after memory snapshot
     so you can SEE the memory actually came back instead of hoping it did.

Call clear_group(...) at the boundary between stages that use different
model families (see run_test.py): once every scene's image is generated,
clear_group("image") before voice/music/sfx load; once every scene's
audio is mixed, clear_group("audio") before video assembly.
"""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Callable, Optional

from . import progress

# key -> loaded object
_CACHE: dict = {}
# key -> group name (e.g. "image", "voice", "audio")
_GROUPS: dict = {}


def _torch():
    try:
        import torch
        return torch
    except ImportError:
        return None


@dataclass
class MemorySnapshot:
    allocated_mb: float
    reserved_mb: float
    free_mb: float
    total_mb: float

    def __str__(self) -> str:
        return (
            f"allocated={self.allocated_mb:.0f}MB "
            f"reserved={self.reserved_mb:.0f}MB "
            f"free={self.free_mb:.0f}MB / {self.total_mb:.0f}MB"
        )


def snapshot() -> Optional[MemorySnapshot]:
    """Point-in-time GPU memory read. Returns None on CPU-only setups."""
    torch = _torch()
    if torch is None or not torch.cuda.is_available():
        return None
    free_b, total_b = torch.cuda.mem_get_info()
    return MemorySnapshot(
        allocated_mb=torch.cuda.memory_allocated() / 1024**2,
        reserved_mb=torch.cuda.memory_reserved() / 1024**2,
        free_mb=free_b / 1024**2,
        total_mb=total_b / 1024**2,
    )


def is_loaded(key: str) -> bool:
    return key in _CACHE


def loaded_keys() -> list:
    return list(_CACHE.keys())


def get_or_load(key: str, loader_fn: Callable, group: str = "default"):
    """Returns the cached object for `key`, loading it with `loader_fn()`
    (no args) the first time it's requested. `group` tags this model as
    belonging to a family (e.g. "image", "voice", "audio") so it can be
    unloaded together with the rest of that family via clear_group()."""
    if key in _CACHE:
        return _CACHE[key]

    before = snapshot()
    progress.stage(f"Loading model: {key}")
    t0 = time.time()
    obj = loader_fn()
    _CACHE[key] = obj
    _GROUPS[key] = group
    after = snapshot()
    dt = time.time() - t0
    if before and after:
        progress.info(
            f"Model ready: {key} (group={group}, {dt:.1f}s, "
            f"GPU {before.allocated_mb:.0f}MB -> {after.allocated_mb:.0f}MB)"
        )
    else:
        progress.info(f"Model ready: {key} (group={group}, {dt:.1f}s, CPU mode)")
    return obj


def _release(keys) -> None:
    """Drops every reference to the given cache keys, then runs the full
    GPU/CPU cleanup sequence exactly once (not once per key -- empty_cache
    etc. are global, repeating them per key just wastes time)."""
    if not keys:
        return
    before = snapshot()

    for key in keys:
        obj = _CACHE.pop(key, None)
        _GROUPS.pop(key, None)
        if obj is None:
            continue
        # Move known diffusers/torch-nn objects to CPU first where possible
        # -- this immediately frees their CUDA blocks instead of waiting on
        # the allocator, and is a safe no-op for objects without a .to().
        try:
            if hasattr(obj, "to"):
                obj.to("cpu")
        except Exception:
            pass
        del obj

    gc.collect()
    torch = _torch()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
        torch.cuda.synchronize()

    after = snapshot()
    if before and after:
        freed = before.allocated_mb - after.allocated_mb
        progress.info(
            f"Unloaded {keys} -> freed {freed:.0f}MB "
            f"({before.allocated_mb:.0f}MB -> {after.allocated_mb:.0f}MB allocated)"
        )
        if freed < 0:
            progress.warn(
                f"Allocated GPU memory INCREASED after unloading {keys} "
                f"({before.allocated_mb:.0f}MB -> {after.allocated_mb:.0f}MB). "
                "Something else still holds a reference to one of these "
                "models (a global, a hook, or a list it was stored in)."
            )


def clear(key: str = None) -> None:
    """Frees a specific cached model, or every cached model if key is None."""
    _release([key] if key is not None else list(_CACHE.keys()))


def clear_group(group: str) -> None:
    """Frees every cached model tagged with `group` (e.g. "image", "voice",
    "audio"). Safe to call even if nothing in that group is loaded."""
    keys = [k for k, g in _GROUPS.items() if g == group]
    if not keys:
        progress.info(f"No loaded models in group '{group}' to unload")
        return
    _release(keys)


def clear_all() -> None:
    """Frees every cached model, regardless of group."""
    _release(list(_CACHE.keys()))
