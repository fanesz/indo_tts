"""
Indonesian Speech-to-Text (STT) menggunakan OpenVINO GenAI + Whisper Large-v3-Turbo (INT8)
Dioptimalkan untuk Intel Core i7-1255U + Intel Iris Xe iGPU.

Mendukung:
- Bahasa Indonesia baku & bahasa gaul / kasual / code-switching (Indo-Inggris)
- Transkripsi file audio (.wav, .mp3, .m4a, .flac, .ogg)
- Rekam langsung dari mikrofon (Push-to-Talk via terminal)
"""

from __future__ import annotations

import argparse
import queue
import sys
import time
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import openvino as ov
import openvino_genai as ov_genai
import sounddevice as sd

DEFAULT_MODEL_DIR = Path(__file__).parent / "models" / "whisper-large-v3-turbo-int8-ov"
DEFAULT_CACHE_DIR = Path(__file__).parent / ".ov_cache"
SAMPLE_RATE = 16000
SILENCE_RMS_THRESHOLD = 0.003

# Prompt default agar Whisper tidak memaksa mengubah bahasa gaul ke EYD kaku
DEFAULT_SLANG_PROMPT = (
    "Ini transkrip obrolan santai bahasa Indonesia sehari-hari. "
    "Pakai gaya bahasa gaul dan kasual kayak gue, lu, gak, banget, udah, gimana, "
    "sih, deh, dong, kok, bgt, kepo, mager, gabut, santuy, dan campur bahasa Inggris "
    "kayak literally, which is, actually, btw, meeting, deadline."
)


def detect_best_device(preferred: str = "AUTO") -> str:
    """Pilih device terbaik: prioritaskan Intel GPU (Iris Xe), fallback ke CPU."""
    core = ov.Core()
    available = core.available_devices
    pref = preferred.upper()

    if pref == "AUTO":
        if "GPU" in available:
            return "GPU"
        return "CPU"

    if pref in available:
        return pref

    print(
        f"[WARN] Device '{pref}' tidak ditemukan (tersedia: {available}). "
        "Fallback ke 'CPU'."
    )
    return "CPU"


def trim_silence(audio: np.ndarray, top_db: int = 28) -> np.ndarray:
    """Potong keheningan di awal/akhir audio untuk mencegah halusinasi & hemat waktu."""
    if audio.size == 0:
        return audio
    trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    return trimmed if trimmed.size > 0 else audio


class IndoSTT:
    def __init__(
        self,
        model_dir: Path | str = DEFAULT_MODEL_DIR,
        device: str = "AUTO",
        initial_prompt: Optional[str] = DEFAULT_SLANG_PROMPT,
        return_timestamps: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists() or not any(self.model_dir.glob("*.xml")):
            raise FileNotFoundError(
                f"Model tidak ditemukan di '{self.model_dir}'.\n"
                "Jalankan dulu: python download_model.py"
            )

        self.device = detect_best_device(device)
        print(f"[INFO] Memuat model dari '{self.model_dir}' pada device: {self.device}...")
        if self.device == "GPU":
            print(
                "[INFO] Kompilasi pertama di Intel Iris Xe (GPU) biasanya butuh "
                "beberapa detik, setelah itu akan jauh lebih cepat."
            )

        t0 = time.perf_counter()
        pipeline_kwargs = {}
        if self.device == "GPU":
            DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            pipeline_kwargs["CACHE_DIR"] = str(DEFAULT_CACHE_DIR)
        self.pipe = ov_genai.WhisperPipeline(str(self.model_dir), self.device, **pipeline_kwargs)
        load_time = time.perf_counter() - t0
        print(f"[OK] Model siap digunakan ({load_time:.2f} detik).")

        self.config = self.pipe.get_generation_config()
        self.config.language = "<|id|>"
        self.config.task = "transcribe"
        self.config.return_timestamps = return_timestamps
        if initial_prompt:
            self.config.initial_prompt = initial_prompt
        self.pipe.set_generation_config(self.config)

    def transcribe_array(
        self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE, do_trim: bool = True
    ) -> tuple[str, float, float]:
        """Transkrip array audio float32. Return: (teks, durasi_audio, waktu_inferensi)."""
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        audio = audio.astype(np.float32)

        if sample_rate != SAMPLE_RATE:
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE)

        if do_trim:
            audio = trim_silence(audio)

        duration = len(audio) / SAMPLE_RATE
        rms = float(np.sqrt(np.mean(audio**2))) if audio.size > 0 else 0.0
        if duration < 0.2 or rms < SILENCE_RMS_THRESHOLD:
            return "", duration, 0.0

        t0 = time.perf_counter()
        result = self.pipe.generate(audio.tolist(), self.config)
        elapsed = time.perf_counter() - t0

        text = result.texts[0].strip() if hasattr(result, "texts") and result.texts else str(result).strip()
        return text, duration, elapsed

    def transcribe_file(self, audio_path: Path | str, do_trim: bool = True) -> tuple[str, float, float]:
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"File audio tidak ditemukan: {audio_path}")

        audio, sr = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
        return self.transcribe_array(audio, sample_rate=sr, do_trim=do_trim)


def record_from_mic() -> np.ndarray:
    """Rekam audio dari mikrofon (Push-to-Talk: Enter untuk mulai, Enter untuk berhenti)."""
    q: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, frames, time_info, status):
        if status:
            print(f"[WARN] Audio status: {status}", file=sys.stderr)
        q.put(indata.copy())

    input("\nTekan [ENTER] untuk MULAI merekam (atau Ctrl+C untuk keluar)...")
    print("[REC] Sedang merekam... Tekan [ENTER] lagi untuk BERHENTI & transkrip.")

    chunks: list[np.ndarray] = []
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=callback):
        input()

    while not q.empty():
        chunks.append(q.get())

    if not chunks:
        return np.array([], dtype=np.float32)

    return np.concatenate(chunks, axis=0).flatten()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Indonesian STT (Support Bahasa Gaul) dengan OpenVINO Whisper Large-v3-Turbo INT8."
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Path ke file audio (.wav, .mp3, .m4a, dll.) untuk ditranskrip.",
    )
    parser.add_argument(
        "--mic",
        action="store_true",
        help="Mode rekam langsung dari mikrofon (Push-to-Talk).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="AUTO",
        choices=["AUTO", "GPU", "CPU"],
        help="Device OpenVINO: AUTO (prioritas Intel Iris Xe GPU), GPU, atau CPU.",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=str(DEFAULT_MODEL_DIR),
        help="Folder model OpenVINO.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=DEFAULT_SLANG_PROMPT,
        help="Initial prompt untuk memandu gaya bahasa/kosakata.",
    )
    parser.add_argument(
        "--no-slang-prompt",
        action="store_true",
        help="Nonaktifkan prompt bahasa gaul default.",
    )
    parser.add_argument(
        "--no-trim",
        action="store_true",
        help="Jangan potong keheningan (silence trimming).",
    )
    args = parser.parse_args()

    if not args.file and not args.mic:
        parser.print_help()
        print("\nContoh:")
        print("  python stt.py --mic")
        print("  python stt.py --file contoh_suara.wav")
        sys.exit(0)

    prompt = None if args.no_slang_prompt else args.prompt
    stt = IndoSTT(
        model_dir=args.model_dir,
        device=args.device,
        initial_prompt=prompt,
    )

    if args.file:
        text, duration, elapsed = stt.transcribe_file(args.file, do_trim=not args.no_trim)
        rtf = elapsed / duration if duration > 0 else 0.0
        print("\n=== HASIL TRANSKRIP ===")
        print(text)
        print(f"\n[STAT] Durasi audio: {duration:.2f}s | Waktu proses: {elapsed:.2f}s | RTF: {rtf:.2f}x")
        return

    if args.mic:
        print("\n=== MODE MIKROFON AKTIF ===")
        print("Tips: Bicara santai saja, termasuk bahasa gaul atau campur Inggris.")
        try:
            while True:
                audio = record_from_mic()
                if audio.size == 0:
                    print("[INFO] Tidak ada audio terekam.")
                    continue
                print("[INFO] Memproses transkrip...")
                text, duration, elapsed = stt.transcribe_array(audio, do_trim=not args.no_trim)
                rtf = elapsed / duration if duration > 0 else 0.0
                print(f"\n>> {text}")
                print(f"   (audio: {duration:.2f}s | proses: {elapsed:.2f}s | RTF: {rtf:.2f}x)")
        except KeyboardInterrupt:
            print("\n[INFO] Selesai.")


if __name__ == "__main__":
    main()
