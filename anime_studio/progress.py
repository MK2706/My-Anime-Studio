"""
anime_studio/progress.py

Tiny console logger so every stage prints a clear, consistent line.
"""

def stage(msg: str):
    print(f"\n=== {msg} ===")


def info(msg: str):
    print(f"  - {msg}")


def warn(msg: str):
    print(f"  ! WARNING: {msg}")


def error(msg: str):
    print(f"  X ERROR: {msg}")
