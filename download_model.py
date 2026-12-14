"""
Script untuk mengunduh model Whisper Large-v3-Turbo untuk Indonesian STT:
- OpenVINO INT8 (`OpenVINO/whisper-large-v3-turbo-int8-ov`) untuk Intel Iris Xe / CPU
- CTranslate2 / faster-whisper (`mobiuslabsgmbh/faster-whisper-large-v3-turbo`) untuk NVIDIA CUDA / CPU

Mode default (`--backend auto`) otomatis mendeteksi hardware perangkat saat ini
dan mengunduh model yang paling optimal.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from huggingface_hub import snapshot_download

DEFAULT_MODEL_ID = "OpenVINO/whisper-large-v3-turbo-int8-ov"
DEFAULT_LOCAL_DIR = Path(__file__).parent / "models" / "whisper-large-v3-turbo-int8-ov"

DEFAULT_FW_MODEL_ID = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
DEFAULT_FW_LOCAL_DIR = Path(__file__).parent / "models" / "faster-whisper-large-v3-turbo"


def download_model(
    model_id: str = DEFAULT_MODEL_ID,
    local_dir: Path = DEFAULT_LOCAL_DIR,
    force: bool = False,
) -> Path:
    """Unduh model OpenVINO Whisper Large-v3-Turbo (INT8)."""
    local_dir = Path(local_dir)
    if local_dir.exists() and any(local_dir.glob("*.xml")) and not force:
        print(f"[OK] Model OpenVINO sudah ada di: {local_dir}")
        return local_dir

    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Mengunduh model OpenVINO '{model_id}' ke '{local_dir}'...")
    print("[INFO] Ukuran model sekitar ~850 MB - 1 GB. Mohon tunggu...")

    snapshot_download(
        repo_id=model_id,
        local_dir=str(local_dir),
    )

    print(f"[OK] Model OpenVINO berhasil diunduh ke: {local_dir}")
    return local_dir


def download_fw_model(
    model_id: str = DEFAULT_FW_MODEL_ID,
    local_dir: Path = DEFAULT_FW_LOCAL_DIR,
    force: bool = False,
) -> Path:
    """Unduh model CTranslate2 (`faster-whisper`) Whisper Large-v3-Turbo."""
    local_dir = Path(local_dir)
    if local_dir.exists() and (local_dir / "model.bin").exists() and not force:
        print(f"[OK] Model faster-whisper sudah ada di: {local_dir}")
        return local_dir

    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Mengunduh model faster-whisper '{model_id}' ke '{local_dir}'...")
    print("[INFO] Ukuran model sekitar ~1.6 GB. Mohon tunggu...")

    snapshot_download(
        repo_id=model_id,
        local_dir=str(local_dir),
    )

    print(f"[OK] Model faster-whisper berhasil diunduh ke: {local_dir}")
    return local_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download model Whisper Large-v3-Turbo (OpenVINO & faster-whisper) untuk STT Bahasa Indonesia."
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "faster-whisper", "openvino", "all"],
        default="auto",
        help="Backend tujuan: auto (deteksi hardware terbaik), faster-whisper, openvino, atau all.",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help="Override Repo ID Hugging Face untuk model yang diunduh.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override folder tujuan penyimpanan model (untuk mode single backend).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Unduh ulang meskipun file model sudah ada.",
    )
    args = parser.parse_args()

    target_backend = args.backend
    if target_backend == "auto":
        from hardware_optimizer import detect_hardware, get_ranked_candidates

        hw = detect_hardware()
        ranked = get_ranked_candidates(hw)
        if not ranked:
            raise RuntimeError("Tidak ada runtime STT yang tersedia di environment ini.")
        top = ranked[0]
        target_backend = top.backend
        print(f"[AUTO] Hardware CPU: {hw.cpu_name}")
        if hw.nvidia_gpus:
            print(
                f"[AUTO] NVIDIA GPU  : {hw.nvidia_gpus[0]['name']} (CUDA ready={hw.cuda_available})"
            )
        if hw.intel_ov_gpus:
            print(f"[AUTO] Intel iGPU  : {', '.join(hw.intel_ov_gpus)}")
        if hw.cuda_hint:
            print(f"[HINT] {hw.cuda_hint}")
        print(f"[AUTO] Memilih model untuk backend prioritas #1: {top.label}")

    if target_backend in ("faster-whisper", "all"):
        fw_id = args.model_id if (args.model_id and target_backend == "faster-whisper") else DEFAULT_FW_MODEL_ID
        fw_dir = Path(args.output_dir) if (args.output_dir and target_backend == "faster-whisper") else DEFAULT_FW_LOCAL_DIR
        download_fw_model(fw_id, fw_dir, force=args.force)

    if target_backend in ("openvino", "all"):
        ov_id = args.model_id if (args.model_id and target_backend == "openvino") else DEFAULT_MODEL_ID
        ov_dir = Path(args.output_dir) if (args.output_dir and target_backend == "openvino") else DEFAULT_LOCAL_DIR
        download_model(ov_id, ov_dir, force=args.force)


if __name__ == "__main__":
    main()
