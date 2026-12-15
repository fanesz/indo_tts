"""
Multi-backend abstraction layer untuk `indo-stt`:
- FasterWhisperBackend (CTranslate2: NVIDIA CUDA float16/int8_float16 & CPU int8)
- OpenVINOBackend (OpenVINO GenAI: Intel Iris Xe / Arc GPU & Intel CPU)
"""

from __future__ import annotations

import os
import re
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import librosa
import numpy as np

from indo_stt.hardware_optimizer import BackendCandidate, register_nvidia_dll_dirs
from indo_stt.paths import (
    DEFAULT_FW_MODEL_DIR,
    DEFAULT_OV_CACHE_DIR,
    DEFAULT_OV_MODEL_DIR,
)

register_nvidia_dll_dirs()

SAMPLE_RATE = 16000
SILENCE_RMS_THRESHOLD = 0.003

DEFAULT_FW_MODEL_ID = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
DEFAULT_OV_MODEL_ID = "OpenVINO/whisper-large-v3-turbo-int8-ov"

DEFAULT_SLANG_PROMPT = (
    "Ini transkrip obrolan santai bahasa Indonesia sehari-hari. "
    "Pakai gaya bahasa gaul dan kasual kayak gue, lu, gak, banget, udah, gimana, "
    "sih, deh, dong, kok, bgt, kepo, mager, gabut, santuy, dan campur bahasa Inggris "
    "kayak literally, which is, actually, btw, meeting, deadline."
)

_HALLUCINATION_PHRASES = {
    "terima kasih",
    "terima kasih sudah menonton",
    "terima kasih telah menonton",
    "selamat menonton",
    "subtitle by",
    "amara.org",
    "silakan subscribe",
    "jangan lupa subscribe",
    "thank you",
    "thanks for watching",
}


def trim_silence(audio: np.ndarray, top_db: int = 28) -> np.ndarray:
    """Potong keheningan di awal/akhir audio untuk mencegah halusinasi & hemat waktu."""
    if audio.size == 0:
        return audio
    trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    return trimmed if trimmed.size > 0 else audio


def clean_transcript(text: str, duration: float, rms: float) -> str:
    """Bersihkan output transkrip dan saring halusinasi Whisper pada audio hening/sangat pendek."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return ""
    if duration < 1.2 and rms < 0.008:
        norm = re.sub(r"[^\w\s]", "", cleaned.lower()).strip()
        if not norm or norm in _HALLUCINATION_PHRASES or set(cleaned) <= {".", ",", "-", " "}:
            return ""
    return cleaned


def _prepare_audio(
    audio: np.ndarray, sample_rate: int, do_trim: bool
) -> tuple[np.ndarray, float, float]:
    """Konversi audio ke mono float32 16kHz dan hitung durasi + RMS."""
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = np.asarray(audio, dtype=np.float32)

    if sample_rate != SAMPLE_RATE and audio.size > 0:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE)

    if do_trim and audio.size > 0:
        audio = trim_silence(audio)

    duration = len(audio) / SAMPLE_RATE
    rms = float(np.sqrt(np.mean(audio**2))) if audio.size > 0 else 0.0
    return audio, duration, rms


def is_model_downloaded(backend: str, model_dir: Optional[Path] = None) -> bool:
    """Cek apakah file model untuk backend tertentu sudah tersedia di global cache."""
    b = backend.lower()
    if b == "faster-whisper":
        target = Path(model_dir) if model_dir else DEFAULT_FW_MODEL_DIR
        return target.exists() and (target / "model.bin").exists()
    target = Path(model_dir) if model_dir else DEFAULT_OV_MODEL_DIR
    return target.exists() and any(target.glob("*.xml"))


class BaseSTTBackend(ABC):
    """Antarmuka seragam untuk seluruh runtime STT."""

    def __init__(
        self,
        candidate: BackendCandidate,
        initial_prompt: Optional[str] = DEFAULT_SLANG_PROMPT,
    ) -> None:
        self.candidate = candidate
        self.initial_prompt = initial_prompt

    @abstractmethod
    def transcribe_array(
        self,
        audio: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        do_trim: bool = True,
        initial_prompt: Optional[str] = None,
        beam_size: int = 1,
        is_partial: bool = False,
    ) -> tuple[str, float, float]:
        """Transkrip array audio. Return: (teks, durasi_audio, waktu_inferensi)."""

    def transcribe_file(
        self, audio_path: Path | str, do_trim: bool = True
    ) -> tuple[str, float, float]:
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"File audio tidak ditemukan: {audio_path}")
        audio, sr = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
        return self.transcribe_array(audio, sample_rate=sr, do_trim=do_trim)

    def warmup(self) -> None:
        """Jalankan inferensi singkat agar kernel GPU/CPU siap sebelum streaming."""
        t = np.linspace(0, 0.6, int(0.6 * SAMPLE_RATE), endpoint=False, dtype=np.float32)
        sig = (0.04 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        self.transcribe_array(sig, sample_rate=SAMPLE_RATE, do_trim=False, beam_size=1, is_partial=True)

    def close(self) -> None:
        return None


class FasterWhisperBackend(BaseSTTBackend):
    """Backend cepat berbasis CTranslate2 (CUDA float16/int8_float16 & CPU int8)."""

    def __init__(
        self,
        candidate: BackendCandidate,
        model_dir: Path | str = DEFAULT_FW_MODEL_DIR,
        initial_prompt: Optional[str] = DEFAULT_SLANG_PROMPT,
        auto_download: bool = True,
        quiet: bool = False,
    ) -> None:
        super().__init__(candidate, initial_prompt=initial_prompt)
        register_nvidia_dll_dirs()
        from faster_whisper import WhisperModel

        self.model_dir = Path(model_dir)
        if not is_model_downloaded("faster-whisper", self.model_dir):
            if not auto_download:
                raise FileNotFoundError(
                    f"Model faster-whisper tidak ditemukan di '{self.model_dir}'.\n"
                    "Jalankan dulu: indo-stt download --backend faster-whisper"
                )
            from indo_stt.downloader import download_fw_model

            download_fw_model(local_dir=self.model_dir)

        log_stream = sys.stderr if quiet else sys.stdout
        if not quiet:
            print(
                f"[INFO] Memuat model faster-whisper dari '{self.model_dir}' "
                f"pada {candidate.device.upper()} ({candidate.compute_type})...",
                file=log_stream,
            )

        t0 = time.perf_counter()
        kwargs: dict = {
            "device": candidate.device,
            "compute_type": candidate.compute_type,
            "local_files_only": True,
        }
        if candidate.device == "cpu":
            kwargs["cpu_threads"] = max(1, (os.cpu_count() or 4) // 2)

        self.model = WhisperModel(str(self.model_dir), **kwargs)
        load_time = time.perf_counter() - t0
        if not quiet:
            print(
                f"[OK] Model faster-whisper siap digunakan ({load_time:.2f} detik).",
                file=log_stream,
            )

    def transcribe_array(
        self,
        audio: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        do_trim: bool = True,
        initial_prompt: Optional[str] = None,
        beam_size: int = 1,
        is_partial: bool = False,
    ) -> tuple[str, float, float]:
        effective_trim = False if is_partial else do_trim
        prepared, duration, rms = _prepare_audio(audio, sample_rate, effective_trim)
        if duration < 0.2 or rms < SILENCE_RMS_THRESHOLD:
            return "", duration, 0.0

        prompt = initial_prompt if initial_prompt is not None else self.initial_prompt
        t0 = time.perf_counter()
        segments, _ = self.model.transcribe(
            prepared,
            language="id",
            task="transcribe",
            beam_size=max(1, beam_size),
            best_of=1,
            initial_prompt=prompt,
            condition_on_previous_text=False,
            vad_filter=False,
            without_timestamps=True,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.2,
            repetition_penalty=1.1,
            no_repeat_ngram_size=3,
        )
        parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
        elapsed = time.perf_counter() - t0
        text = clean_transcript(" ".join(parts), duration, rms)
        return text, duration, elapsed

    def close(self) -> None:
        if hasattr(self, "model"):
            del self.model


class OpenVINOBackend(BaseSTTBackend):
    """Backend OpenVINO GenAI (dioptimalkan untuk Intel Iris Xe / Arc iGPU & Intel CPU)."""

    def __init__(
        self,
        candidate: BackendCandidate,
        model_dir: Path | str = DEFAULT_OV_MODEL_DIR,
        initial_prompt: Optional[str] = DEFAULT_SLANG_PROMPT,
        return_timestamps: bool = False,
        auto_download: bool = True,
        quiet: bool = False,
    ) -> None:
        super().__init__(candidate, initial_prompt=initial_prompt)
        import openvino_genai as ov_genai

        self.model_dir = Path(model_dir)
        if not is_model_downloaded("openvino", self.model_dir):
            if not auto_download:
                raise FileNotFoundError(
                    f"Model OpenVINO tidak ditemukan di '{self.model_dir}'.\n"
                    "Jalankan dulu: indo-stt download --backend openvino"
                )
            from indo_stt.downloader import download_ov_model

            download_ov_model(local_dir=self.model_dir)

        log_stream = sys.stderr if quiet else sys.stdout
        if not quiet:
            print(
                f"[INFO] Memuat model OpenVINO dari '{self.model_dir}' "
                f"pada device: {candidate.device}...",
                file=log_stream,
            )
            if candidate.device == "GPU":
                print(
                    "[INFO] Kompilasi pertama di Intel GPU biasanya butuh beberapa detik, "
                    "setelah itu akan memakai cache.",
                    file=log_stream,
                )

        t0 = time.perf_counter()
        pipeline_kwargs: dict = {}
        if candidate.device == "GPU":
            DEFAULT_OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            pipeline_kwargs["CACHE_DIR"] = str(DEFAULT_OV_CACHE_DIR)
        self.pipe = ov_genai.WhisperPipeline(
            str(self.model_dir), candidate.device, **pipeline_kwargs
        )
        load_time = time.perf_counter() - t0
        if not quiet:
            print(
                f"[OK] Model OpenVINO siap digunakan ({load_time:.2f} detik).",
                file=log_stream,
            )

        self.config = self.pipe.get_generation_config()
        self.config.language = "<|id|>"
        self.config.task = "transcribe"
        self.config.return_timestamps = return_timestamps
        if initial_prompt:
            self.config.initial_prompt = initial_prompt
        self.pipe.set_generation_config(self.config)

    def transcribe_array(
        self,
        audio: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        do_trim: bool = True,
        initial_prompt: Optional[str] = None,
        beam_size: int = 1,
        is_partial: bool = False,
    ) -> tuple[str, float, float]:
        effective_trim = False if is_partial else do_trim
        prepared, duration, rms = _prepare_audio(audio, sample_rate, effective_trim)
        if duration < 0.2 or rms < SILENCE_RMS_THRESHOLD:
            return "", duration, 0.0

        prompt = initial_prompt if initial_prompt is not None else self.initial_prompt
        if prompt is not None and getattr(self.config, "initial_prompt", None) != prompt:
            self.config.initial_prompt = prompt

        t0 = time.perf_counter()
        result = self.pipe.generate(prepared.tolist(), self.config)
        elapsed = time.perf_counter() - t0

        raw_text = (
            result.texts[0].strip()
            if hasattr(result, "texts") and result.texts
            else str(result).strip()
        )
        text = clean_transcript(raw_text, duration, rms)
        return text, duration, elapsed

    def close(self) -> None:
        if hasattr(self, "pipe"):
            del self.pipe


def create_backend(
    candidate: BackendCandidate,
    initial_prompt: Optional[str] = DEFAULT_SLANG_PROMPT,
    model_dir: Optional[Path | str] = None,
    auto_download: bool = True,
    quiet: bool = False,
) -> BaseSTTBackend:
    """Factory untuk membuat instance backend STT sesuai kandidat yang dipilih."""
    if candidate.backend == "faster-whisper":
        target_dir = Path(model_dir) if model_dir else DEFAULT_FW_MODEL_DIR
        return FasterWhisperBackend(
            candidate=candidate,
            model_dir=target_dir,
            initial_prompt=initial_prompt,
            auto_download=auto_download,
            quiet=quiet,
        )
    target_dir = Path(model_dir) if model_dir else DEFAULT_OV_MODEL_DIR
    return OpenVINOBackend(
        candidate=candidate,
        model_dir=target_dir,
        initial_prompt=initial_prompt,
        auto_download=auto_download,
        quiet=quiet,
    )
