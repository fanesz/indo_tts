"""
Real-Time Streaming STT Engine (`live`) untuk `indo-stt`.

Mendukung:
- Terminal interaktif (flicker-free ANSI rendering)
- Output JSON Lines (`--json`) untuk integrasi Tauri / Rust / Electron / Node
- Callback event untuk WebSocket server (`indo-stt serve`)
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

import colorama
import numpy as np
import sounddevice as sd

from indo_stt.backends import SAMPLE_RATE, SILENCE_RMS_THRESHOLD, BaseSTTBackend
from indo_stt.hardware_optimizer import StreamingTuning

CHUNK_SAMPLES = 512  # 32ms pada 16kHz
CHUNK_MS = 32


class StreamingSileroVAD:
    """Wrapper stateful untuk `silero_vad_v6.onnx` per chunk 512 samples (32ms @ 16kHz)."""

    def __init__(self, threshold: float = 0.45) -> None:
        self.threshold = threshold
        self.context_size = 64
        self.session = None
        self.using_onnx = False

        try:
            import onnxruntime as ort
            from faster_whisper.utils import get_assets_path

            model_path = os.path.join(get_assets_path(), "silero_vad_v6.onnx")
            if os.path.exists(model_path):
                opts = ort.SessionOptions()
                opts.inter_op_num_threads = 1
                opts.intra_op_num_threads = 1
                opts.enable_cpu_mem_arena = False
                opts.log_severity_level = 4
                self.session = ort.InferenceSession(
                    model_path,
                    providers=["CPUExecutionProvider"],
                    sess_options=opts,
                )
                self.using_onnx = True
        except Exception:
            self.session = None
            self.using_onnx = False

        self.reset()

    def reset(self) -> None:
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros((1, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, self.context_size), dtype=np.float32)

    def prob(self, chunk_512: np.ndarray) -> float:
        arr = np.asarray(chunk_512, dtype=np.float32).reshape(-1)
        if arr.size < CHUNK_SAMPLES:
            arr = np.pad(arr, (0, CHUNK_SAMPLES - arr.size))
        elif arr.size > CHUNK_SAMPLES:
            arr = arr[:CHUNK_SAMPLES]

        if self.session is None:
            rms = float(np.sqrt(np.mean(arr**2)))
            return min(1.0, rms / max(SILENCE_RMS_THRESHOLD * 4.0, 1e-6))

        frame = arr.reshape(1, CHUNK_SAMPLES)
        x = np.concatenate([self.context, frame], axis=1)
        self.context = frame[:, -self.context_size :]

        out, self.h, self.c = self.session.run(
            None,
            {"input": x, "h": self.h, "c": self.c},
        )
        return float(np.asarray(out).reshape(-1)[0])


class LocalAgreementStabilizer:
    """Menstabilkan output kata-per-kata antar partial inference berurutan."""

    def __init__(self) -> None:
        self.confirmed_words: list[str] = []
        self.prev_words: list[str] = []

    @staticmethod
    def _norm(word: str) -> str:
        return re.sub(r"[^\w]", "", word.lower())

    def update(self, hypothesis_text: str) -> tuple[str, str]:
        cur_words = hypothesis_text.strip().split()
        if not cur_words:
            return " ".join(self.confirmed_words), ""

        lcp = 0
        limit = min(len(self.prev_words), len(cur_words))
        while lcp < limit and self._norm(self.prev_words[lcp]) == self._norm(cur_words[lcp]):
            lcp += 1

        if lcp > len(self.confirmed_words):
            self.confirmed_words.extend(cur_words[len(self.confirmed_words) : lcp])

        tentative_words = cur_words[len(self.confirmed_words) :]
        self.prev_words = cur_words
        return " ".join(self.confirmed_words), " ".join(tentative_words)

    def reset(self) -> None:
        self.confirmed_words.clear()
        self.prev_words.clear()


class LiveTerminalRenderer:
    """Renderer terminal in-place tanpa flicker dengan warna ANSI Windows."""

    def __init__(self) -> None:
        colorama.just_fix_windows_console()
        self.is_tty = sys.stdout.isatty()
        self._last_plain_line = ""

    def render_ready(
        self, backend_label: str, vad_mode: str, threshold: float, silence_ms: int, partial_interval: float
    ) -> None:
        print("\n=== MODE LIVE STREAMING AKTIF ===")
        print(f"Backend: {backend_label} | VAD: {vad_mode} (threshold={threshold}, jeda={silence_ms}ms)")
        print(f"Partial interval dasar: {partial_interval:.2f}s (adaptif) | Tekan Ctrl+C untuk berhenti.\n")

    def render_speech_start(self) -> None:
        return None

    def render_partial(self, confirmed: str, tentative: str, infer_s: float = 0.0) -> None:
        parts = [p for p in (confirmed.strip(), tentative.strip()) if p]
        if not parts:
            return

        prefix = "[LIVE] "
        cols = shutil.get_terminal_size((100, 24)).columns
        max_body = max(20, cols - len(prefix) - 2)

        full_text = " ".join(parts)
        if len(full_text) > max_body:
            visible = "..." + full_text[-(max_body - 3) :]
            conf_len = len(confirmed.strip())
            cut_idx = len(full_text) - (max_body - 3)
            if cut_idx >= conf_len:
                vis_conf = ""
                vis_tent = visible
            else:
                vis_conf = (
                    "..." + confirmed.strip()[-(conf_len - cut_idx - 3) :]
                    if conf_len - cut_idx > 3
                    else ""
                )
                vis_tent = tentative.strip()
        else:
            vis_conf = confirmed.strip()
            vis_tent = tentative.strip()

        if not self.is_tty:
            line = f"{prefix}{vis_conf} {vis_tent}".strip()
            if line != self._last_plain_line:
                self._last_plain_line = line
                print(line, flush=True)
            return

        if vis_conf and vis_tent:
            body = f"{vis_conf} \x1b[90m{vis_tent}\x1b[0m"
        elif vis_conf:
            body = vis_conf
        else:
            body = f"\x1b[90m{vis_tent}\x1b[0m"

        sys.stdout.write(f"\r\x1b[2K\x1b[36m{prefix}\x1b[0m{body}")
        sys.stdout.flush()

    def render_final(self, text: str, duration: float, infer_s: float) -> None:
        if self.is_tty:
            sys.stdout.write("\r\x1b[2K")
        ts = time.strftime("%H:%M:%S")
        print(
            f"\x1b[32m[{ts}]\x1b[0m {text}  "
            f"\x1b[90m(audio: {duration:.2f}s | proses: {infer_s:.2f}s)\x1b[0m",
            flush=True,
        )
        self._last_plain_line = ""

    def render_stopped(self) -> None:
        self.clear_live()
        print("[INFO] Live streaming selesai.")

    def clear_live(self) -> None:
        if self.is_tty:
            sys.stdout.write("\r\x1b[2K")
            sys.stdout.flush()


class JsonLinesRenderer:
    """Renderer JSON Lines ke stdout untuk child-process / Tauri sidecar."""

    def _emit(self, payload: dict) -> None:
        print(json.dumps(payload, ensure_ascii=False), flush=True)

    def render_ready(
        self, backend_label: str, vad_mode: str, threshold: float, silence_ms: int, partial_interval: float
    ) -> None:
        self._emit(
            {
                "type": "ready",
                "backend": backend_label,
                "vad": vad_mode,
                "threshold": threshold,
                "silence_ms": silence_ms,
                "partial_interval": round(partial_interval, 3),
            }
        )

    def render_speech_start(self) -> None:
        self._emit({"type": "speech_start"})

    def render_partial(self, confirmed: str, tentative: str, infer_s: float = 0.0) -> None:
        text = " ".join(p for p in (confirmed.strip(), tentative.strip()) if p)
        if not text:
            return
        self._emit(
            {
                "type": "partial",
                "confirmed": confirmed.strip(),
                "tentative": tentative.strip(),
                "text": text,
                "infer_s": round(infer_s, 3),
            }
        )

    def render_final(self, text: str, duration: float, infer_s: float) -> None:
        self._emit(
            {
                "type": "final",
                "text": text,
                "duration": round(duration, 3),
                "infer_s": round(infer_s, 3),
            }
        )

    def render_stopped(self) -> None:
        self._emit({"type": "stopped"})

    def clear_live(self) -> None:
        return None


class CallbackRenderer:
    """Renderer yang mengirim dict event ke callback (untuk WebSocket server)."""

    def __init__(self, on_event: Callable[[dict], None]) -> None:
        self.on_event = on_event

    def render_ready(
        self, backend_label: str, vad_mode: str, threshold: float, silence_ms: int, partial_interval: float
    ) -> None:
        self.on_event(
            {
                "type": "ready",
                "backend": backend_label,
                "vad": vad_mode,
                "threshold": threshold,
                "silence_ms": silence_ms,
                "partial_interval": round(partial_interval, 3),
            }
        )

    def render_speech_start(self) -> None:
        self.on_event({"type": "speech_start"})

    def render_partial(self, confirmed: str, tentative: str, infer_s: float = 0.0) -> None:
        text = " ".join(p for p in (confirmed.strip(), tentative.strip()) if p)
        if not text:
            return
        self.on_event(
            {
                "type": "partial",
                "confirmed": confirmed.strip(),
                "tentative": tentative.strip(),
                "text": text,
                "infer_s": round(infer_s, 3),
            }
        )

    def render_final(self, text: str, duration: float, infer_s: float) -> None:
        self.on_event(
            {
                "type": "final",
                "text": text,
                "duration": round(duration, 3),
                "infer_s": round(infer_s, 3),
            }
        )

    def render_stopped(self) -> None:
        self.on_event({"type": "stopped"})

    def clear_live(self) -> None:
        return None


@dataclass
class SimulatedUtterance:
    utterance_id: int
    partials: list[tuple[str, str, float]]
    final_text: str
    duration: float
    infer_s: float


class LiveSTTProcessor:
    """Pengelola pipeline audio kontinu -> Silero VAD -> partial + final STT."""

    def __init__(
        self,
        backend: BaseSTTBackend,
        tuning: StreamingTuning,
        base_prompt: Optional[str] = None,
        vad_threshold: float = 0.45,
        silence_ms: int = 550,
        pre_roll_ms: int = 300,
        max_utterance_s: float = 20.0,
        mic_device: Optional[int | str] = None,
        partial_interval_override: float = 0.0,
        json_output: bool = False,
        on_event: Optional[Callable[[dict], None]] = None,
    ) -> None:
        self.backend = backend
        self.tuning = tuning
        self.base_prompt = base_prompt
        self.vad_threshold = vad_threshold
        self.silence_ms = silence_ms
        self.pre_roll_ms = pre_roll_ms
        self.max_utterance_s = max_utterance_s
        self.mic_device = mic_device
        self.base_partial_interval = (
            partial_interval_override
            if partial_interval_override > 0.0
            else tuning.partial_interval
        )

        self.vad = StreamingSileroVAD(threshold=vad_threshold)
        self.stabilizer = LocalAgreementStabilizer()
        if on_event is not None:
            self.renderer = CallbackRenderer(on_event)
        elif json_output:
            self.renderer = JsonLinesRenderer()
        else:
            self.renderer = LiveTerminalRenderer()
        self._recent_words: deque[str] = deque(maxlen=18)

    def _build_rolling_prompt(self) -> Optional[str]:
        if not self._recent_words:
            return self.base_prompt
        tail = " ".join(self._recent_words)
        if self.base_prompt:
            return f"{self.base_prompt} Konteks sebelumnya: {tail}"
        return tail

    def _remember_final_text(self, text: str) -> None:
        for word in text.strip().split():
            self._recent_words.append(word)

    def run_mic_live(self, external_stop: Optional[threading.Event] = None) -> None:
        """Jalankan mode live microphone streaming (real-time kata-per-kata)."""
        audio_queue: queue.Queue[np.ndarray] = queue.Queue()
        final_queue: queue.Queue[tuple[int, np.ndarray]] = queue.Queue()
        stop_event = threading.Event()
        state_lock = threading.Lock()

        shared = {
            "active_chunks": [],
            "active_samples": 0,
            "utterance_id": 0,
            "speaking": False,
        }

        def audio_callback(indata, frames, time_info, status):
            if status:
                print(f"[WARN] Audio status: {status}", file=sys.stderr)
            audio_queue.put(indata[:, 0].copy())

        def inference_worker() -> None:
            effective_interval = self.base_partial_interval
            last_partial_ts = 0.0
            last_partial_samples = 0
            last_utt_seen = -1

            while not stop_event.is_set() or not final_queue.empty():
                try:
                    utt_id, final_audio = final_queue.get_nowait()
                    prompt = self._build_rolling_prompt()
                    text, dur, infer_s = self.backend.transcribe_array(
                        final_audio,
                        sample_rate=SAMPLE_RATE,
                        do_trim=True,
                        initial_prompt=prompt,
                        beam_size=self.tuning.final_beam_size,
                        is_partial=False,
                    )
                    self.stabilizer.reset()
                    last_partial_samples = 0
                    if text:
                        self.renderer.render_final(text, dur, infer_s)
                        self._remember_final_text(text)
                    else:
                        self.renderer.clear_live()
                    continue
                except queue.Empty:
                    pass

                now = time.perf_counter()
                snapshot: Optional[np.ndarray] = None
                snap_utt_id = -1
                snap_samples = 0

                with state_lock:
                    if shared["utterance_id"] != last_utt_seen:
                        last_utt_seen = shared["utterance_id"]
                        last_partial_samples = 0
                        self.stabilizer.reset()

                    if (
                        shared["speaking"]
                        and shared["active_samples"] >= int(0.35 * SAMPLE_RATE)
                        and (shared["active_samples"] - last_partial_samples) >= int(0.25 * SAMPLE_RATE)
                        and (now - last_partial_ts) >= effective_interval
                    ):
                        snapshot = np.concatenate(shared["active_chunks"]).astype(np.float32)
                        snap_utt_id = shared["utterance_id"]
                        snap_samples = shared["active_samples"]

                if snapshot is not None:
                    prompt = self._build_rolling_prompt()
                    hyp_text, _, infer_s = self.backend.transcribe_array(
                        snapshot,
                        sample_rate=SAMPLE_RATE,
                        do_trim=False,
                        initial_prompt=prompt,
                        beam_size=self.tuning.partial_beam_size,
                        is_partial=True,
                    )
                    last_partial_ts = time.perf_counter()
                    last_partial_samples = snap_samples
                    effective_interval = max(self.base_partial_interval, infer_s * 1.15)

                    with state_lock:
                        still_same_utt = (
                            shared["speaking"] and shared["utterance_id"] == snap_utt_id
                        )
                    if still_same_utt and hyp_text:
                        confirmed, tentative = self.stabilizer.update(hyp_text)
                        self.renderer.render_partial(confirmed, tentative, infer_s)
                else:
                    time.sleep(0.02)

        worker = threading.Thread(target=inference_worker, daemon=True)
        worker.start()

        pre_roll_frames = max(1, self.pre_roll_ms // CHUNK_MS)
        silence_frames_limit = max(2, self.silence_ms // CHUNK_MS)
        max_samples = int(self.max_utterance_s * SAMPLE_RATE)
        pre_roll: deque[np.ndarray] = deque(maxlen=pre_roll_frames)

        vad_mode = "Silero VAD ONNX" if self.vad.using_onnx else "Energy VAD fallback"
        self.renderer.render_ready(
            backend_label=self.backend.candidate.label,
            vad_mode=vad_mode,
            threshold=self.vad_threshold,
            silence_ms=self.silence_ms,
            partial_interval=self.base_partial_interval,
        )

        speech_streak = 0
        silence_streak = 0
        speaking = False
        pending_buf = np.array([], dtype=np.float32)

        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=CHUNK_SAMPLES,
                device=self.mic_device,
                callback=audio_callback,
            ):
                while external_stop is None or not external_stop.is_set():
                    try:
                        chunk = audio_queue.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if pending_buf.size > 0:
                        pending_buf = np.concatenate([pending_buf, chunk])
                    else:
                        pending_buf = chunk

                    while pending_buf.size >= CHUNK_SAMPLES:
                        frame = pending_buf[:CHUNK_SAMPLES]
                        pending_buf = pending_buf[CHUNK_SAMPLES:]

                        prob = self.vad.prob(frame)
                        is_speech = prob >= self.vad_threshold

                        if not speaking:
                            pre_roll.append(frame)
                            speech_streak = speech_streak + 1 if is_speech else 0

                            if speech_streak >= 2:
                                speaking = True
                                silence_streak = 0
                                speech_streak = 0
                                initial_frames = list(pre_roll)
                                pre_roll.clear()
                                with state_lock:
                                    shared["active_chunks"] = initial_frames
                                    shared["active_samples"] = sum(
                                        len(c) for c in initial_frames
                                    )
                                    shared["speaking"] = True
                                self.renderer.render_speech_start()
                        else:
                            with state_lock:
                                shared["active_chunks"].append(frame)
                                shared["active_samples"] += len(frame)
                                cur_samples = shared["active_samples"]

                            silence_streak = 0 if is_speech else silence_streak + 1

                            if silence_streak >= silence_frames_limit or cur_samples >= max_samples:
                                with state_lock:
                                    utt_audio = np.concatenate(shared["active_chunks"]).astype(
                                        np.float32
                                    )
                                    utt_id = shared["utterance_id"]
                                    shared["active_chunks"] = []
                                    shared["active_samples"] = 0
                                    shared["utterance_id"] += 1
                                    shared["speaking"] = False
                                speaking = False
                                silence_streak = 0
                                self.vad.reset()
                                final_queue.put((utt_id, utt_audio))

        except KeyboardInterrupt:
            pass
        finally:
            with state_lock:
                if shared["speaking"] and shared["active_samples"] >= int(0.4 * SAMPLE_RATE):
                    utt_audio = np.concatenate(shared["active_chunks"]).astype(np.float32)
                    utt_id = shared["utterance_id"]
                    shared["active_chunks"] = []
                    shared["active_samples"] = 0
                    shared["speaking"] = False
                    final_queue.put((utt_id, utt_audio))
            stop_event.set()
            worker.join(timeout=15.0)
            self.renderer.render_stopped()

    def simulate_stream(
        self,
        audio: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        emit_to_terminal: bool = True,
    ) -> list[SimulatedUtterance]:
        """Simulasikan aliran 32ms chunk secara deterministik tanpa mikrofon."""
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        audio = np.asarray(audio, dtype=np.float32)
        if sample_rate != SAMPLE_RATE:
            import librosa

            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE)

        self.vad.reset()
        self.stabilizer.reset()

        pre_roll_frames = max(1, self.pre_roll_ms // CHUNK_MS)
        silence_frames_limit = max(2, self.silence_ms // CHUNK_MS)
        max_samples = int(self.max_utterance_s * SAMPLE_RATE)
        partial_step_samples = max(CHUNK_SAMPLES, int(self.base_partial_interval * SAMPLE_RATE))

        pre_roll: deque[np.ndarray] = deque(maxlen=pre_roll_frames)
        active_chunks: list[np.ndarray] = []
        active_samples = 0
        last_partial_samples = 0
        speaking = False
        speech_streak = 0
        silence_streak = 0
        utt_id = 0
        partials: list[tuple[str, str, float]] = []
        results: list[SimulatedUtterance] = []

        def finalize_current() -> None:
            nonlocal active_chunks, active_samples, last_partial_samples, speaking, silence_streak, utt_id, partials
            utt_audio = np.concatenate(active_chunks).astype(np.float32)
            prompt = self._build_rolling_prompt()
            text, dur, infer_s = self.backend.transcribe_array(
                utt_audio,
                sample_rate=SAMPLE_RATE,
                do_trim=True,
                initial_prompt=prompt,
                beam_size=self.tuning.final_beam_size,
                is_partial=False,
            )
            if emit_to_terminal and text:
                self.renderer.render_final(text, dur, infer_s)
            if text:
                self._remember_final_text(text)
            results.append(
                SimulatedUtterance(
                    utterance_id=utt_id,
                    partials=list(partials),
                    final_text=text,
                    duration=dur,
                    infer_s=infer_s,
                )
            )
            utt_id += 1
            active_chunks = []
            active_samples = 0
            last_partial_samples = 0
            speaking = False
            silence_streak = 0
            partials = []
            self.stabilizer.reset()
            self.vad.reset()

        total_chunks = len(audio) // CHUNK_SAMPLES
        for idx in range(total_chunks):
            frame = audio[idx * CHUNK_SAMPLES : (idx + 1) * CHUNK_SAMPLES]
            prob = self.vad.prob(frame)
            is_speech = prob >= self.vad_threshold

            if not speaking:
                pre_roll.append(frame)
                speech_streak = speech_streak + 1 if is_speech else 0
                if speech_streak >= 2:
                    speaking = True
                    silence_streak = 0
                    speech_streak = 0
                    active_chunks = list(pre_roll)
                    active_samples = sum(len(c) for c in active_chunks)
                    pre_roll.clear()
                    if emit_to_terminal:
                        self.renderer.render_speech_start()
            else:
                active_chunks.append(frame)
                active_samples += len(frame)
                silence_streak = 0 if is_speech else silence_streak + 1

                if (
                    active_samples >= int(0.45 * SAMPLE_RATE)
                    and (active_samples - last_partial_samples) >= partial_step_samples
                ):
                    snap = np.concatenate(active_chunks).astype(np.float32)
                    prompt = self._build_rolling_prompt()
                    hyp, _, infer_s = self.backend.transcribe_array(
                        snap,
                        sample_rate=SAMPLE_RATE,
                        do_trim=False,
                        initial_prompt=prompt,
                        beam_size=self.tuning.partial_beam_size,
                        is_partial=True,
                    )
                    last_partial_samples = active_samples
                    if hyp:
                        conf, tent = self.stabilizer.update(hyp)
                        partials.append((conf, tent, infer_s))
                        if emit_to_terminal:
                            self.renderer.render_partial(conf, tent, infer_s)

                if silence_streak >= silence_frames_limit or active_samples >= max_samples:
                    finalize_current()

        if speaking and active_samples >= int(0.4 * SAMPLE_RATE):
            finalize_current()

        return results
