"""
Indonesian Speech-to-Text (STT) Cross-Device & Real-Time Streaming.
Otomatis mendeteksi dan mengoptimalkan runtime terbaik untuk tiap perangkat:
- NVIDIA GPU (mis. RTX 3060) -> faster-whisper CTranslate2 CUDA (float16 / int8_float16)
- Intel Iris Xe / Arc iGPU   -> OpenVINO GenAI GPU (INT8)
- CPU                        -> Backend INT8 tercepat sesuai hasil auto-benchmark

Mendukung:
- Mode Live Streaming Real-Time kata-per-kata (`--live` / `--stream`) dengan Silero VAD
- Mode Push-to-Talk (`--mic`)
- Mode File Audio (`--file`)
- Bahasa Indonesia baku & bahasa gaul / kasual / code-switching (Indo-Inggris)
"""

from __future__ import annotations

import argparse
import queue
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd

from backends import (
    DEFAULT_OV_MODEL_DIR,
    DEFAULT_SLANG_PROMPT,
    SAMPLE_RATE,
    BaseSTTBackend,
    create_backend,
)
from hardware_optimizer import (
    detect_hardware,
    print_hardware_report,
    select_optimal_profile,
)
from live_stt import LiveSTTProcessor

DEFAULT_MODEL_DIR = DEFAULT_OV_MODEL_DIR


def detect_best_device(preferred: str = "AUTO") -> str:
    """Helper kompatibilitas untuk cek device terbaik pada OpenVINO/CUDA."""
    hw = detect_hardware()
    pref = preferred.upper()
    if pref == "AUTO":
        if hw.cuda_available:
            return "CUDA"
        if hw.intel_ov_gpus:
            return "GPU"
        return "CPU"
    return pref


def list_microphones() -> None:
    """Tampilkan daftar perangkat input audio (mikrofon) yang tersedia."""
    devices = sd.query_devices()
    default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
    print("\n=== DAFTAR MIKROFON (INPUT AUDIO) ===")
    for idx, dev in enumerate(devices):
        if dev["max_input_channels"] > 0:
            mark = " (DEFAULT)" if idx == default_in else ""
            print(
                f"  [{idx:>2}] {dev['name']} | channels={dev['max_input_channels']} "
                f"| sr={int(dev['default_samplerate'])}Hz{mark}"
            )
    print("=" * 38)


class IndoSTT:
    """Wrapper utama STT dengan auto-hardware optimization dan dukungan live streaming."""

    def __init__(
        self,
        model_dir: Optional[Path | str] = None,
        device: str = "AUTO",
        backend: str = "auto",
        compute_type: str = "auto",
        initial_prompt: Optional[str] = DEFAULT_SLANG_PROMPT,
        force_benchmark: bool = False,
        auto_download: bool = True,
    ) -> None:
        self.initial_prompt = initial_prompt
        self.hw_info, self.profile = select_optimal_profile(
            backend_override=backend,
            device_override=device,
            compute_type_override=compute_type,
            force_benchmark=force_benchmark,
            model_dir=model_dir,
            initial_prompt=initial_prompt,
        )
        print(
            f"[AUTO] Profil aktif: {self.profile.candidate.label} "
            f"[sumber: {self.profile.source}]"
        )
        self.backend: BaseSTTBackend = create_backend(
            candidate=self.profile.candidate,
            initial_prompt=initial_prompt,
            model_dir=model_dir,
            auto_download=auto_download,
        )

    def transcribe_array(
        self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE, do_trim: bool = True
    ) -> tuple[str, float, float]:
        return self.backend.transcribe_array(
            audio, sample_rate=sample_rate, do_trim=do_trim
        )

    def transcribe_file(
        self, audio_path: Path | str, do_trim: bool = True
    ) -> tuple[str, float, float]:
        return self.backend.transcribe_file(audio_path, do_trim=do_trim)

    def close(self) -> None:
        self.backend.close()


def record_from_mic(mic_device: Optional[int | str] = None) -> np.ndarray:
    """Rekam audio dari mikrofon (Push-to-Talk: Enter untuk mulai, Enter untuk berhenti)."""
    q: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, frames, time_info, status):
        if status:
            print(f"[WARN] Audio status: {status}", file=sys.stderr)
        q.put(indata.copy())

    input("\nTekan [ENTER] untuk MULAI merekam (atau Ctrl+C untuk keluar)...")
    print("[REC] Sedang merekam... Tekan [ENTER] lagi untuk BERHENTI & transkrip.")

    chunks: list[np.ndarray] = []
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=mic_device,
        callback=callback,
    ):
        input()

    while not q.empty():
        chunks.append(q.get())

    if not chunks:
        return np.array([], dtype=np.float32)

    return np.concatenate(chunks, axis=0).flatten()


def _parse_mic_device(val: Optional[str]) -> Optional[int | str]:
    if val is None:
        return None
    try:
        return int(val)
    except ValueError:
        return val


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Indonesian STT Cross-Device (Auto-Optimize RTX CUDA / Intel Iris Xe / CPU) + Live Streaming."
    )
    parser.add_argument(
        "--live",
        "--stream",
        dest="live",
        action="store_true",
        help="Mode real-time streaming dari mikrofon (otomatis Silero VAD, teks muncul kata-per-kata).",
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
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "faster-whisper", "openvino"],
        help="Backend STT: auto (terbaik sesuai hardware), faster-whisper, atau openvino.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="AUTO",
        choices=["AUTO", "CUDA", "GPU", "CPU", "cuda", "gpu", "cpu", "auto"],
        help="Device target: AUTO, CUDA (NVIDIA), GPU (Intel Iris Xe), atau CPU.",
    )
    parser.add_argument(
        "--compute-type",
        type=str,
        default="auto",
        choices=["auto", "float16", "int8_float16", "int8"],
        help="Presisi komputasi: auto, float16, int8_float16, atau int8.",
    )
    parser.add_argument(
        "--benchmark",
        "--recheck",
        dest="benchmark",
        action="store_true",
        help="Paksa auto-benchmark ulang semua backend tersedia dan simpan ke .stt_profile.json.",
    )
    parser.add_argument(
        "--show-hardware",
        action="store_true",
        help="Tampilkan informasi deteksi hardware & profil optimasi aktif.",
    )
    parser.add_argument(
        "--list-mics",
        action="store_true",
        help="Tampilkan daftar perangkat mikrofon (input audio) yang tersedia.",
    )
    parser.add_argument(
        "--mic-device",
        type=str,
        default=None,
        help="Index atau nama perangkat mikrofon (lihat via --list-mics).",
    )
    parser.add_argument(
        "--silence-ms",
        type=int,
        default=550,
        help="Durasi jeda hening (ms) untuk mengakhiri kalimat di mode --live (default: 550).",
    )
    parser.add_argument(
        "--vad-threshold",
        type=float,
        default=0.45,
        help="Threshold Silero VAD (0.0-1.0) untuk deteksi ucapan di mode --live (default: 0.45).",
    )
    parser.add_argument(
        "--partial-interval",
        type=float,
        default=0.0,
        help="Interval update partial (detik) di mode --live (0 = otomatis sesuai hasil benchmark).",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="Override folder model lokal.",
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

    if args.list_mics:
        list_microphones()
        if not (args.live or args.mic or args.file or args.show_hardware or args.benchmark):
            return

    if not any([args.live, args.mic, args.file, args.show_hardware, args.benchmark]):
        parser.print_help()
        print("\nContoh:")
        print("  python stt.py --live")
        print("  python stt.py --benchmark --show-hardware")
        print("  python stt.py --file contoh_suara.wav")
        print("  python stt.py --mic")
        sys.exit(0)

    prompt = None if args.no_slang_prompt else args.prompt

    # Mode cek hardware / benchmark saja tanpa menjalankan audio
    if (args.show_hardware or args.benchmark) and not (args.live or args.mic or args.file):
        hw, profile = select_optimal_profile(
            backend_override=args.backend,
            device_override=args.device.upper() if args.device != "auto" else "AUTO",
            compute_type_override=args.compute_type,
            force_benchmark=args.benchmark,
            model_dir=args.model_dir,
            initial_prompt=prompt,
        )
        print_hardware_report(hw, profile)
        return

    stt = IndoSTT(
        model_dir=args.model_dir,
        device=args.device.upper() if args.device != "auto" else "AUTO",
        backend=args.backend,
        compute_type=args.compute_type,
        initial_prompt=prompt,
        force_benchmark=args.benchmark,
    )

    if args.show_hardware:
        print_hardware_report(stt.hw_info, stt.profile)

    mic_dev = _parse_mic_device(args.mic_device)

    try:
        if args.file:
            text, duration, elapsed = stt.transcribe_file(
                args.file, do_trim=not args.no_trim
            )
            rtf = elapsed / duration if duration > 0 else 0.0
            print("\n=== HASIL TRANSKRIP ===")
            print(text)
            print(
                f"\n[STAT] Durasi audio: {duration:.2f}s | Waktu proses: {elapsed:.2f}s | RTF: {rtf:.2f}x"
            )
            return

        if args.live:
            stt.backend.warmup()
            live = LiveSTTProcessor(
                backend=stt.backend,
                tuning=stt.profile.tuning,
                base_prompt=prompt,
                vad_threshold=args.vad_threshold,
                silence_ms=args.silence_ms,
                mic_device=mic_dev,
                partial_interval_override=args.partial_interval,
            )
            live.run_mic_live()
            return

        if args.mic:
            print("\n=== MODE MIKROFON PUSH-TO-TALK AKTIF ===")
            print("Tips: Bicara santai saja, termasuk bahasa gaul atau campur Inggris.")
            try:
                while True:
                    audio = record_from_mic(mic_device=mic_dev)
                    if audio.size == 0:
                        print("[INFO] Tidak ada audio terekam.")
                        continue
                    print("[INFO] Memproses transkrip...")
                    text, duration, elapsed = stt.transcribe_array(
                        audio, do_trim=not args.no_trim
                    )
                    rtf = elapsed / duration if duration > 0 else 0.0
                    print(f"\n>> {text}")
                    print(
                        f"   (audio: {duration:.2f}s | proses: {elapsed:.2f}s | RTF: {rtf:.2f}x)"
                    )
            except KeyboardInterrupt:
                print("\n[INFO] Selesai.")
    finally:
        stt.close()


if __name__ == "__main__":
    main()
