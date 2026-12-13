"""
Script untuk mengunduh model OpenVINO Whisper Large-v3-Turbo (INT8)
dari Hugging Face Hub ke folder lokal ./models/
"""

import argparse
from pathlib import Path
from huggingface_hub import snapshot_download

DEFAULT_MODEL_ID = "OpenVINO/whisper-large-v3-turbo-int8-ov"
DEFAULT_LOCAL_DIR = Path(__file__).parent / "models" / "whisper-large-v3-turbo-int8-ov"


def download_model(
    model_id: str = DEFAULT_MODEL_ID,
    local_dir: Path = DEFAULT_LOCAL_DIR,
    force: bool = False,
) -> Path:
    local_dir = Path(local_dir)
    if local_dir.exists() and any(local_dir.glob("*.xml")) and not force:
        print(f"[OK] Model sudah ada di: {local_dir}")
        return local_dir

    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Mengunduh model '{model_id}' ke '{local_dir}'...")
    print("[INFO] Ukuran model sekitar ~850 MB - 1 GB. Mohon tunggu...")

    snapshot_download(
        repo_id=model_id,
        local_dir=str(local_dir),
    )

    print(f"[OK] Model berhasil diunduh ke: {local_dir}")
    return local_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download model OpenVINO Whisper Large-v3-Turbo (INT8) untuk STT Bahasa Indonesia."
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help=f"Repo ID Hugging Face (default: {DEFAULT_MODEL_ID})",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_LOCAL_DIR),
        help=f"Folder tujuan penyimpanan model (default: {DEFAULT_LOCAL_DIR})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Unduh ulang meskipun file model sudah ada.",
    )
    args = parser.parse_args()
    download_model(args.model_id, Path(args.output_dir), force=args.force)


if __name__ == "__main__":
    main()
