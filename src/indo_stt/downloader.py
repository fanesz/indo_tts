"""
Downloader model Whisper Large-v3-Turbo ke global shared cache (`indo_stt.paths`).
"""

from __future__ import annotations

from pathlib import Path
from huggingface_hub import snapshot_download

from indo_stt.paths import DEFAULT_FW_MODEL_DIR, DEFAULT_OV_MODEL_DIR

DEFAULT_OV_MODEL_ID = "OpenVINO/whisper-large-v3-turbo-int8-ov"
DEFAULT_FW_MODEL_ID = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"


def download_ov_model(
    model_id: str = DEFAULT_OV_MODEL_ID,
    local_dir: Path = DEFAULT_OV_MODEL_DIR,
    force: bool = False,
) -> Path:
    """Unduh model OpenVINO Whisper Large-v3-Turbo (INT8) ke global cache."""
    local_dir = Path(local_dir)
    if local_dir.exists() and any(local_dir.glob("*.xml")) and not force:
        print(f"[OK] Model OpenVINO sudah ada di: {local_dir}")
        return local_dir

    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Mengunduh model OpenVINO '{model_id}' ke '{local_dir}'...")
    print("[INFO] Ukuran model sekitar ~850 MB - 1 GB. Mohon tunggu...")

    snapshot_download(repo_id=model_id, local_dir=str(local_dir))
    print(f"[OK] Model OpenVINO berhasil diunduh ke: {local_dir}")
    return local_dir


def download_fw_model(
    model_id: str = DEFAULT_FW_MODEL_ID,
    local_dir: Path = DEFAULT_FW_MODEL_DIR,
    force: bool = False,
) -> Path:
    """Unduh model CTranslate2 (`faster-whisper`) Whisper Large-v3-Turbo ke global cache."""
    local_dir = Path(local_dir)
    if local_dir.exists() and (local_dir / "model.bin").exists() and not force:
        print(f"[OK] Model faster-whisper sudah ada di: {local_dir}")
        return local_dir

    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Mengunduh model faster-whisper '{model_id}' ke '{local_dir}'...")
    print("[INFO] Ukuran model sekitar ~1.6 GB. Mohon tunggu...")

    snapshot_download(repo_id=model_id, local_dir=str(local_dir))
    print(f"[OK] Model faster-whisper berhasil diunduh ke: {local_dir}")
    return local_dir


def download_by_backend(backend: str = "auto", force: bool = False) -> None:
    """Unduh model sesuai backend (`auto`, `faster-whisper`, `openvino`, atau `all`)."""
    target = backend.lower()
    if target == "auto":
        from indo_stt.hardware_optimizer import detect_hardware, get_ranked_candidates

        hw = detect_hardware()
        ranked = get_ranked_candidates(hw)
        if not ranked:
            raise RuntimeError("Tidak ada runtime STT yang tersedia di environment ini.")
        top = ranked[0]
        target = top.backend
        print(f"[AUTO] CPU        : {hw.cpu_name}")
        if hw.nvidia_gpus:
            print(f"[AUTO] NVIDIA GPU : {hw.nvidia_gpus[0]['name']} (CUDA ready={hw.cuda_available})")
        if hw.intel_ov_gpus:
            print(f"[AUTO] Intel iGPU : {', '.join(hw.intel_ov_gpus)}")
        if hw.cuda_hint:
            print(f"[HINT] {hw.cuda_hint}")
        print(f"[AUTO] Memilih model untuk backend prioritas #1: {top.label}")

    if target in ("faster-whisper", "all"):
        download_fw_model(force=force)
    if target in ("openvino", "all"):
        download_ov_model(force=force)
