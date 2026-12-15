"""
CLI entrypoint & API utama untuk package `indo-stt`.
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd

from indo_stt.backends import (
    DEFAULT_SLANG_PROMPT,
    SAMPLE_RATE,
    BaseSTTBackend,
    create_backend,
    is_model_downloaded,
)
from indo_stt.downloader import download_by_backend
from indo_stt.hardware_optimizer import (
    detect_hardware,
    print_hardware_report,
    select_optimal_profile,
)
from indo_stt.live_stt import LiveSTTProcessor
from indo_stt.paths import (
    APP_HOME,
    DEFAULT_FW_MODEL_DIR,
    DEFAULT_OV_CACHE_DIR,
    DEFAULT_OV_MODEL_DIR,
    DEFAULT_PROFILE_PATH,
)


def list_microphones() -> None:
    """Tampilkan daftar perangkat input audio (mikrofon) yang tersedia."""
    devices = sd.query_devices()
    default_in = (
        sd.default.device[0]
        if isinstance(sd.default.device, (list, tuple))
        else sd.default.device
    )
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
    """Wrapper utama STT dengan auto-hardware optimization & global shared cache."""

    def __init__(
        self,
        model_dir: Optional[Path | str] = None,
        device: str = "AUTO",
        backend: str = "auto",
        compute_type: str = "auto",
        initial_prompt: Optional[str] = DEFAULT_SLANG_PROMPT,
        force_benchmark: bool = False,
        auto_download: bool = True,
        quiet: bool = False,
    ) -> None:
        self.initial_prompt = initial_prompt
        self.hw_info, self.profile = select_optimal_profile(
            backend_override=backend,
            device_override=device,
            compute_type_override=compute_type,
            force_benchmark=force_benchmark,
            model_dir=model_dir,
            initial_prompt=initial_prompt,
            quiet=quiet,
        )
        log_stream = sys.stderr if quiet else sys.stdout
        print(
            f"[AUTO] Profil aktif: {self.profile.candidate.label} "
            f"[sumber: {self.profile.source}]",
            file=log_stream,
        )
        self.backend: BaseSTTBackend = create_backend(
            candidate=self.profile.candidate,
            initial_prompt=initial_prompt,
            model_dir=model_dir,
            auto_download=auto_download,
            quiet=quiet,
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


def _record_from_mic(mic_device: Optional[int | str] = None) -> np.ndarray:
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


def _add_runtime_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "faster-whisper", "openvino"],
        help="Backend STT: auto, faster-whisper, atau openvino.",
    )
    p.add_argument(
        "--device",
        type=str,
        default="AUTO",
        choices=["AUTO", "CUDA", "GPU", "CPU", "cuda", "gpu", "cpu", "auto"],
        help="Device target: AUTO, CUDA, GPU, atau CPU.",
    )
    p.add_argument(
        "--compute-type",
        type=str,
        default="auto",
        choices=["auto", "float16", "int8_float16", "int8"],
        help="Presisi komputasi: auto, float16, int8_float16, atau int8.",
    )
    p.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="Override folder model lokal.",
    )
    p.add_argument(
        "--prompt",
        type=str,
        default=DEFAULT_SLANG_PROMPT,
        help="Initial prompt untuk gaya bahasa/kosakata.",
    )
    p.add_argument(
        "--no-slang-prompt",
        action="store_true",
        help="Nonaktifkan prompt bahasa gaul default.",
    )


def _add_streaming_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mic-device", type=str, default=None, help="Index/nama mikrofon (lihat `indo-stt mics`).")
    p.add_argument("--silence-ms", type=int, default=550, help="Durasi jeda akhir kalimat (ms, default: 550).")
    p.add_argument("--vad-threshold", type=float, default=0.45, help="Threshold Silero VAD 0.0-1.0 (default: 0.45).")
    p.add_argument("--partial-interval", type=float, default=0.0, help="Interval partial (detik, 0=otomatis).")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="indo-stt",
        description="Indonesian Speech-to-Text global CLI (RTX CUDA / Intel Iris Xe / CPU) + Live Streaming.",
    )
    sub = parser.add_subparsers(dest="command")

    p_live = sub.add_parser("live", help="Mode live real-time streaming dari mikrofon (kata-per-kata).")
    _add_runtime_flags(p_live)
    _add_streaming_flags(p_live)
    p_live.add_argument(
        "--json",
        action="store_true",
        help="Keluarkan output JSON Lines ke stdout (ideal untuk Tauri / Rust / Node child process).",
    )

    p_serve = sub.add_parser("serve", help="Jalankan WebSocket server lokal (ws://127.0.0.1:8765) untuk multi-app.")
    _add_runtime_flags(p_serve)
    _add_streaming_flags(p_serve)
    p_serve.add_argument("--host", type=str, default="127.0.0.1", help="Host WebSocket (default: 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8765, help="Port WebSocket (default: 8765).")

    p_file = sub.add_parser("file", help="Transkrip file audio (.wav, .mp3, .m4a, .ogg, .flac).")
    p_file.add_argument("path", type=str, help="Path file audio.")
    _add_runtime_flags(p_file)
    p_file.add_argument("--no-trim", action="store_true", help="Jangan potong keheningan.")
    p_file.add_argument("--json", action="store_true", help="Output JSON.")

    p_mic = sub.add_parser("mic", help="Mode Push-to-Talk di terminal.")
    _add_runtime_flags(p_mic)
    p_mic.add_argument("--mic-device", type=str, default=None, help="Index/nama mikrofon.")
    p_mic.add_argument("--no-trim", action="store_true", help="Jangan potong keheningan.")

    p_dl = sub.add_parser("download", help="Unduh model ke global shared cache.")
    p_dl.add_argument(
        "--backend",
        choices=["auto", "faster-whisper", "openvino", "all"],
        default="auto",
        help="Backend model yang diunduh (default: auto sesuai hardware).",
    )
    p_dl.add_argument("--force", action="store_true", help="Unduh ulang meskipun sudah ada.")

    p_hw = sub.add_parser("hardware", help="Cek hardware & jalankan auto-benchmark.")
    p_hw.add_argument("--benchmark", action="store_true", help="Paksa benchmark ulang semua backend.")

    sub.add_parser("mics", help="Tampilkan daftar mikrofon yang tersedia.")
    sub.add_parser("paths", help="Tampilkan lokasi global shared cache.")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        print("\nContoh cepat:")
        print("  indo-stt live")
        print("  indo-stt live --json")
        print("  indo-stt serve --port 8765")
        print("  indo-stt hardware --benchmark")
        print("  indo-stt paths")
        sys.exit(0)

    if args.command == "mics":
        list_microphones()
        return

    if args.command == "paths":
        print("\n=== GLOBAL SHARED CACHE (indo-stt) ===")
        print(f"APP_HOME            : {APP_HOME}")
        print(f"faster-whisper      : {DEFAULT_FW_MODEL_DIR} (ready={is_model_downloaded('faster-whisper')})")
        print(f"openvino            : {DEFAULT_OV_MODEL_DIR} (ready={is_model_downloaded('openvino')})")
        print(f"openvino GPU cache  : {DEFAULT_OV_CACHE_DIR}")
        print(f"profile.json        : {DEFAULT_PROFILE_PATH} (exists={DEFAULT_PROFILE_PATH.exists()})")
        print("=" * 40)
        return

    if args.command == "download":
        download_by_backend(backend=args.backend, force=args.force)
        return

    if args.command == "hardware":
        hw, profile = select_optimal_profile(force_benchmark=args.benchmark)
        print_hardware_report(hw, profile)
        return

    prompt = None if args.no_slang_prompt else args.prompt
    quiet_stdout = bool(getattr(args, "json", False))
    dev = args.device.upper() if args.device != "auto" else "AUTO"

    stt = IndoSTT(
        model_dir=args.model_dir,
        device=dev,
        backend=args.backend,
        compute_type=args.compute_type,
        initial_prompt=prompt,
        quiet=quiet_stdout,
    )

    try:
        if args.command == "file":
            text, duration, elapsed = stt.transcribe_file(args.path, do_trim=not args.no_trim)
            rtf = elapsed / duration if duration > 0 else 0.0
            if args.json:
                print(
                    json.dumps(
                        {
                            "type": "final",
                            "text": text,
                            "duration": round(duration, 3),
                            "infer_s": round(elapsed, 3),
                            "rtf": round(rtf, 3),
                            "backend": stt.profile.candidate.label,
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                print("\n=== HASIL TRANSKRIP ===")
                print(text)
                print(f"\n[STAT] Durasi audio: {duration:.2f}s | Waktu proses: {elapsed:.2f}s | RTF: {rtf:.2f}x")
            return

        if args.command == "live":
            stt.backend.warmup()
            live = LiveSTTProcessor(
                backend=stt.backend,
                tuning=stt.profile.tuning,
                base_prompt=prompt,
                vad_threshold=args.vad_threshold,
                silence_ms=args.silence_ms,
                mic_device=_parse_mic_device(args.mic_device),
                partial_interval_override=args.partial_interval,
                json_output=args.json,
            )
            live.run_mic_live()
            return

        if args.command == "serve":
            from indo_stt.server import run_websocket_server

            stt.backend.warmup()
            run_websocket_server(
                backend=stt.backend,
                tuning=stt.profile.tuning,
                base_prompt=prompt,
                host=args.host,
                port=args.port,
                vad_threshold=args.vad_threshold,
                silence_ms=args.silence_ms,
                mic_device=_parse_mic_device(args.mic_device),
                partial_interval=args.partial_interval,
            )
            return

        if args.command == "mic":
            mic_dev = _parse_mic_device(args.mic_device)
            print("\n=== MODE MIKROFON PUSH-TO-TALK AKTIF ===")
            try:
                while True:
                    audio = _record_from_mic(mic_device=mic_dev)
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
    finally:
        stt.close()


if __name__ == "__main__":
    main()
