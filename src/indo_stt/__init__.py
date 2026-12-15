"""
indo-stt: Cross-device Indonesian Speech-to-Text dengan Global Shared Cache & Live Streaming.
"""

from indo_stt.cli import IndoSTT
from indo_stt.hardware_optimizer import detect_hardware, select_optimal_profile
from indo_stt.live_stt import LiveSTTProcessor
from indo_stt.paths import APP_HOME, get_app_home

__all__ = [
    "APP_HOME",
    "IndoSTT",
    "LiveSTTProcessor",
    "detect_hardware",
    "get_app_home",
    "select_optimal_profile",
]
