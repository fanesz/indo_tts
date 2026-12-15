"""
Manajemen direktori global cache untuk `indo-stt`.

Semua model (~1-2 GB), cache kompilasi OpenVINO GPU, dan profil hasil
auto-benchmark disimpan di satu lokasi global per device sehingga tidak
perlu diduplikasi di tiap project:
- Windows : %LOCALAPPDATA%\\indo-stt
- Linux   : ~/.cache/indo-stt
- macOS   : ~/Library/Caches/indo-stt
(Bisa di-override via environment variable `INDO_STT_HOME`).
"""

from __future__ import annotations

import os
import platform
from pathlib import Path


def get_app_home() -> Path:
    """Kembalikan root directory global cache untuk `indo-stt`."""
    env_home = os.environ.get("INDO_STT_HOME")
    if env_home:
        return Path(env_home).expanduser().resolve()

    system = platform.system()
    if system == "Windows":
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / "indo-stt"
        return Path.home() / "AppData" / "Local" / "indo-stt"
    if system == "Darwin":
        return Path.home() / "Library" / "Caches" / "indo-stt"
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / "indo-stt"
    return Path.home() / ".cache" / "indo-stt"


APP_HOME = get_app_home()
MODELS_DIR = APP_HOME / "models"
DEFAULT_FW_MODEL_DIR = MODELS_DIR / "faster-whisper-large-v3-turbo"
DEFAULT_OV_MODEL_DIR = MODELS_DIR / "whisper-large-v3-turbo-int8-ov"
DEFAULT_OV_CACHE_DIR = APP_HOME / "ov_cache"
DEFAULT_PROFILE_PATH = APP_HOME / "profile.json"
