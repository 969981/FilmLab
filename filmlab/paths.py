"""Where FilmLab keeps its files.

Installed (frozen) builds live in Program Files, which is read-only for normal users, so
settings, presets, the AI-edit cache and the AI model go to %LOCALAPPDATA%\\FilmLab.
Running from source keeps everything next to the code, as before.
"""
from __future__ import annotations

import os
import shutil
import sys

FROZEN = bool(getattr(sys, "frozen", False))
SOURCE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR = os.path.dirname(sys.executable) if FROZEN else SOURCE_DIR
DATA_DIR = (os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "FilmLab")
            if FROZEN else SOURCE_DIR)
os.makedirs(DATA_DIR, exist_ok=True)

USER_PRESETS = os.path.join(DATA_DIR, "user_presets.json")
SETTINGS_FILE = os.path.join(DATA_DIR, "settings.json")
CACHE_DIR = os.path.join(DATA_DIR, "cache")

LOCAL_REPO = "black-forest-labs/FLUX.2-klein-4B"
LEGACY_DIR = r"C:\FilmLab"                     # where the development version kept its files


def _has_model(models_dir):
    snaps = os.path.join(models_dir, "hub", "models--" + LOCAL_REPO.replace("/", "--"), "snapshots")
    return os.path.isdir(snaps)


def models_dir():
    """AI model location: $FILMLAB_MODELS, then a per-user copy, then an existing download from
    the development version (so 16 GB are not downloaded twice), else the per-user folder."""
    env = os.environ.get("FILMLAB_MODELS")
    if env:
        return env
    user = os.path.join(DATA_DIR, "models")
    for cand in (user, os.path.join(LEGACY_DIR, "models"), os.path.join(SOURCE_DIR, "models")):
        if _has_model(cand):
            return cand
    return user


def migrate_legacy():
    """First run of an installed build: bring over presets/settings from the development folder."""
    if not FROZEN:
        return
    for name in ("user_presets.json", "settings.json"):
        src, dst = os.path.join(LEGACY_DIR, name), os.path.join(DATA_DIR, name)
        if os.path.exists(src) and not os.path.exists(dst):
            try:
                shutil.copy2(src, dst)
            except OSError:
                pass
    old = os.path.join(LEGACY_DIR, "presets_utilizator.json")
    if os.path.exists(old) and not os.path.exists(USER_PRESETS):
        try:
            shutil.copy2(old, USER_PRESETS)
        except OSError:
            pass
