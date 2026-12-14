"""
Hardware Auto-Detector & Auto-Optimizer untuk Indonesian STT.

Mendeteksi hardware perangkat saat ini (NVIDIA CUDA GPU, Intel Iris Xe / Arc GPU,
dan CPU), menyaring kombinasi runtime yang tidak optimal (mis. OpenVINO GPU di
kartu NVIDIA via OpenCL), menjalankan benchmark otomatis saat pertama kali (atau
saat --benchmark), memilih backend + konfigurasi streaming tercepat, dan
menyimpan hasilnya per hardware fingerprint ke `.stt_profile.json`.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

DEFAULT_PROFILE_PATH = Path(__file__).parent / ".stt_profile.json"

# Simpan handle os.add_dll_directory agar tidak terkena garbage collection.
_DLL_DIR_HANDLES: list[object] = []
_REGISTERED_DLL_PATHS: set[str] = set()


def register_nvidia_dll_dirs() -> list[str]:
    """
    Daftarkan folder DLL NVIDIA (`nvidia/*/bin`) di environment Python Windows
    agar `ctranslate2` dapat menemukan cublas/cudnn secara otomatis.
    """
    added: list[str] = []
    candidate_roots: list[Path] = []

    venv_nvidia = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if venv_nvidia.exists():
        candidate_roots.append(venv_nvidia)

    spec = importlib.util.find_spec("nvidia")
    if spec and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            p = Path(loc)
            if p.exists() and p not in candidate_roots:
                candidate_roots.append(p)

    new_path_entries: list[str] = []
    for root in candidate_roots:
        for bin_dir in sorted(root.glob("*/bin")):
            if not bin_dir.is_dir() or not any(bin_dir.glob("*.dll")):
                continue
            dir_str = str(bin_dir.resolve())
            if dir_str in _REGISTERED_DLL_PATHS:
                continue
            if hasattr(os, "add_dll_directory"):
                try:
                    _DLL_DIR_HANDLES.append(os.add_dll_directory(dir_str))
                except OSError:
                    pass
            _REGISTERED_DLL_PATHS.add(dir_str)
            new_path_entries.append(dir_str)
            added.append(dir_str)

    if new_path_entries:
        cur_path = os.environ.get("PATH", "")
        existing = set(cur_path.split(os.pathsep)) if cur_path else set()
        prepend = [d for d in new_path_entries if d not in existing]
        if prepend:
            os.environ["PATH"] = os.pathsep.join(prepend) + (
                os.pathsep + cur_path if cur_path else ""
            )

    return added


@dataclass
class HardwareInfo:
    cpu_name: str
    cpu_cores: int
    nvidia_gpus: list[dict] = field(default_factory=list)
    cuda_available: bool = False
    cuda_compute_types: list[str] = field(default_factory=list)
    cuda_hint: Optional[str] = None
    intel_ov_gpus: list[str] = field(default_factory=list)
    skipped_ov_gpus: list[tuple[str, str]] = field(default_factory=list)
    ov_available: bool = False
    fw_available: bool = False
    fingerprint: str = ""


@dataclass
class BackendCandidate:
    backend: str       # "faster-whisper" | "openvino"
    device: str        # "cuda" | "GPU" | "cpu" | "CPU"
    compute_type: str  # "float16" | "int8_float16" | "int8" | "INT8"
    label: str
    priority: int

    @property
    def key(self) -> str:
        return f"{self.backend}:{self.device}:{self.compute_type}"


@dataclass
class StreamingTuning:
    partial_interval: float
    partial_beam_size: int
    final_beam_size: int


@dataclass
class BenchmarkEntry:
    candidate_key: str
    label: str
    load_s: float
    infer_s: float
    rtf: float
    ok: bool
    error: Optional[str] = None


@dataclass
class SelectedProfile:
    fingerprint: str
    candidate: BackendCandidate
    tuning: StreamingTuning
    benchmarks: list[BenchmarkEntry] = field(default_factory=list)
    source: str = "heuristic"  # "cache" | "benchmark" | "heuristic" | "manual"


def _detect_nvidia_gpus() -> list[dict]:
    gpus: list[dict] = []
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            for line in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if not parts or not parts[0]:
                    continue
                vram_mb = 0
                if len(parts) > 1:
                    try:
                        vram_mb = int(float(parts[1]))
                    except ValueError:
                        vram_mb = 0
                gpus.append({"name": parts[0], "vram_mb": vram_mb})
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        pass
    return gpus


def _detect_cpu_name_fallback() -> str:
    if platform.system() == "Windows":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if val and str(val).strip():
                    return str(val).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def detect_hardware() -> HardwareInfo:
    """Deteksi kapabilitas CPU, NVIDIA CUDA, dan Intel OpenVINO pada device ini."""
    register_nvidia_dll_dirs()

    cpu_name = _detect_cpu_name_fallback()
    cpu_cores = os.cpu_count() or 4
    nvidia_gpus = _detect_nvidia_gpus()

    fw_available = False
    cuda_available = False
    cuda_compute_types: list[str] = []
    cuda_hint: Optional[str] = None

    try:
        import ctranslate2

        fw_available = importlib.util.find_spec("faster_whisper") is not None
        try:
            cuda_count = ctranslate2.get_cuda_device_count()
        except Exception as exc:
            cuda_count = 0
            if nvidia_gpus:
                cuda_hint = (
                    f"GPU NVIDIA terdeteksi tetapi CUDA runtime gagal dimuat ({exc}). "
                    "Jalankan: pip install -r requirements-cuda.txt"
                )

        if cuda_count > 0:
            try:
                supported = sorted(ctranslate2.get_supported_compute_types("cuda"))
                if supported:
                    cuda_available = True
                    cuda_compute_types = supported
            except Exception as exc:
                if nvidia_gpus:
                    cuda_hint = (
                        f"CUDA device ditemukan tetapi compute types gagal dicek ({exc}). "
                        "Jalankan: pip install -r requirements-cuda.txt"
                    )
        elif nvidia_gpus and cuda_hint is None:
            cuda_hint = (
                "GPU NVIDIA terdeteksi tetapi CUDA library belum lengkap. "
                "Jalankan: pip install -r requirements-cuda.txt"
            )
    except ImportError:
        fw_available = False
        if nvidia_gpus:
            cuda_hint = (
                "GPU NVIDIA terdeteksi tetapi faster-whisper/ctranslate2 belum terpasang. "
                "Jalankan: pip install -r requirements.txt -r requirements-cuda.txt"
            )

    ov_available = False
    intel_ov_gpus: list[str] = []
    skipped_ov_gpus: list[tuple[str, str]] = []

    try:
        import openvino as ov

        ov_available = importlib.util.find_spec("openvino_genai") is not None
        core = ov.Core()
        devs = core.available_devices
        if "CPU" in devs:
            try:
                ov_cpu = str(core.get_property("CPU", "FULL_DEVICE_NAME")).strip()
                if ov_cpu:
                    cpu_name = ov_cpu
            except Exception:
                pass
        if "GPU" in devs:
            try:
                gpu_name = str(core.get_property("GPU", "FULL_DEVICE_NAME")).strip()
            except Exception:
                gpu_name = "Unknown GPU"
            if "intel" in gpu_name.lower():
                intel_ov_gpus.append(gpu_name)
            else:
                skipped_ov_gpus.append(
                    (
                        gpu_name,
                        "OpenVINO GPU hanya optimal untuk Intel iGPU/Arc; untuk NVIDIA gunakan faster-whisper CUDA",
                    )
                )
    except ImportError:
        ov_available = False

    fp_payload = {
        "cpu_name": cpu_name,
        "nvidia_gpus": [g["name"] for g in nvidia_gpus],
        "intel_ov_gpus": intel_ov_gpus,
        "cuda_available": cuda_available,
        "fw_available": fw_available,
        "ov_available": ov_available,
    }
    fingerprint = hashlib.sha256(
        json.dumps(fp_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    return HardwareInfo(
        cpu_name=cpu_name,
        cpu_cores=cpu_cores,
        nvidia_gpus=nvidia_gpus,
        cuda_available=cuda_available,
        cuda_compute_types=cuda_compute_types,
        cuda_hint=cuda_hint,
        intel_ov_gpus=intel_ov_gpus,
        skipped_ov_gpus=skipped_ov_gpus,
        ov_available=ov_available,
        fw_available=fw_available,
        fingerprint=fingerprint,
    )


def get_ranked_candidates(hw: HardwareInfo) -> list[BackendCandidate]:
    """Urutkan kandidat backend terbaik berdasarkan hardware yang terdeteksi."""
    candidates: list[BackendCandidate] = []
    prio = 1

    if hw.fw_available and hw.cuda_available:
        max_vram = max((g.get("vram_mb", 0) for g in hw.nvidia_gpus), default=0)
        ct_set = set(hw.cuda_compute_types)
        if "float16" in ct_set and (max_vram >= 4096 or max_vram == 0):
            candidates.append(
                BackendCandidate(
                    backend="faster-whisper",
                    device="cuda",
                    compute_type="float16",
                    label="faster-whisper (CUDA float16)",
                    priority=prio,
                )
            )
            prio += 1
        if "int8_float16" in ct_set:
            candidates.append(
                BackendCandidate(
                    backend="faster-whisper",
                    device="cuda",
                    compute_type="int8_float16",
                    label="faster-whisper (CUDA int8_float16)",
                    priority=prio,
                )
            )
            prio += 1
        if not any(c.device == "cuda" for c in candidates):
            fallback_ct = "int8" if "int8" in ct_set else "float32"
            candidates.append(
                BackendCandidate(
                    backend="faster-whisper",
                    device="cuda",
                    compute_type=fallback_ct,
                    label=f"faster-whisper (CUDA {fallback_ct})",
                    priority=prio,
                )
            )
            prio += 1

    if hw.ov_available and hw.intel_ov_gpus:
        candidates.append(
            BackendCandidate(
                backend="openvino",
                device="GPU",
                compute_type="INT8",
                label="openvino (Intel GPU INT8)",
                priority=prio,
            )
        )
        prio += 1

    if hw.fw_available:
        candidates.append(
            BackendCandidate(
                backend="faster-whisper",
                device="cpu",
                compute_type="int8",
                label="faster-whisper (CPU int8)",
                priority=prio,
            )
        )
        prio += 1

    if hw.ov_available:
        candidates.append(
            BackendCandidate(
                backend="openvino",
                device="CPU",
                compute_type="INT8",
                label="openvino (CPU INT8)",
                priority=prio,
            )
        )

    return candidates


def derive_streaming_tuning(rtf: Optional[float]) -> StreamingTuning:
    """Hitung parameter live-streaming otomatis berdasarkan kecepatan (RTF) device."""
    if rtf is None:
        return StreamingTuning(partial_interval=0.75, partial_beam_size=1, final_beam_size=1)
    if rtf < 0.25:
        return StreamingTuning(partial_interval=0.35, partial_beam_size=1, final_beam_size=2)
    if rtf < 0.60:
        return StreamingTuning(partial_interval=0.65, partial_beam_size=1, final_beam_size=1)
    return StreamingTuning(partial_interval=1.0, partial_beam_size=1, final_beam_size=1)


def load_cached_profile(
    fingerprint: str, profile_path: Path = DEFAULT_PROFILE_PATH
) -> Optional[SelectedProfile]:
    """Muat profil optimal dari `.stt_profile.json` jika fingerprint hardware cocok."""
    if not profile_path.exists():
        return None
    try:
        raw = json.loads(profile_path.read_text(encoding="utf-8"))
        if raw.get("fingerprint") != fingerprint:
            return None
        cand_raw = raw["candidate"]
        tun_raw = raw["tuning"]
        bms = [BenchmarkEntry(**b) for b in raw.get("benchmarks", [])]
        return SelectedProfile(
            fingerprint=fingerprint,
            candidate=BackendCandidate(**cand_raw),
            tuning=StreamingTuning(**tun_raw),
            benchmarks=bms,
            source="cache",
        )
    except Exception:
        return None


def save_cached_profile(
    profile: SelectedProfile, profile_path: Path = DEFAULT_PROFILE_PATH
) -> None:
    """Simpan profil optimal ke `.stt_profile.json`."""
    payload = {
        "fingerprint": profile.fingerprint,
        "candidate": asdict(profile.candidate),
        "tuning": asdict(profile.tuning),
        "benchmarks": [asdict(b) for b in profile.benchmarks],
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    profile_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def generate_calibration_audio() -> tuple[np.ndarray, int]:
    """
    Buat klip audio kalibrasi (~2.5-3.0 detik, 16kHz mono float32).
    Menggunakan Windows SAPI TTS bila tersedia, dengan fallback sinyal sintetis.
    """
    sr = 16000
    if platform.system() == "Windows":
        tmp_path: Optional[Path] = None
        try:
            import soundfile as sf

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_path = Path(tf.name)
            ps_script = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$s.SetOutputToWaveFile('{str(tmp_path)}'); "
                "$s.Speak('Halo, ini adalah tes kalibrasi kecepatan speech to text.'); "
                "$s.Dispose()"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_script],
                capture_output=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 1000:
                audio, file_sr = sf.read(str(tmp_path), dtype="float32")
                if audio.ndim > 1:
                    audio = np.mean(audio, axis=1)
                if file_sr != sr:
                    import librosa

                    audio = librosa.resample(audio, orig_sr=file_sr, target_sr=sr)
                if len(audio) >= int(1.0 * sr):
                    return audio.astype(np.float32), sr
        except Exception:
            pass
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    duration = 2.6
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    env = 0.5 * (1.0 + np.sin(2.0 * np.pi * 3.2 * t))
    sig = (
        0.12 * np.sin(2.0 * np.pi * 165.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 330.0 * t)
        + 0.05 * np.sin(2.0 * np.pi * 660.0 * t)
    ) * env
    return sig.astype(np.float32), sr


def _build_manual_candidate(
    hw: HardwareInfo,
    backend_override: str,
    device_override: str,
    compute_type_override: str,
) -> BackendCandidate:
    """Bangun kandidat sesuai flag manual user dengan validasi ketersediaan."""
    b = backend_override.lower()
    d = device_override
    ct = compute_type_override

    if b == "auto":
        if d.upper() == "CUDA":
            b = "faster-whisper"
        elif d.upper() == "GPU":
            b = "openvino" if hw.intel_ov_gpus else "faster-whisper"
        else:
            ranked = get_ranked_candidates(hw)
            if d.upper() == "CPU":
                cpu_cands = [c for c in ranked if c.device.upper() == "CPU"]
                if cpu_cands:
                    base = cpu_cands[0]
                    if ct != "auto":
                        return BackendCandidate(
                            backend=base.backend,
                            device=base.device,
                            compute_type=ct,
                            label=f"{base.backend} ({base.device} {ct})",
                            priority=1,
                        )
                    return base
            if ranked:
                base = ranked[0]
                if ct != "auto":
                    return BackendCandidate(
                        backend=base.backend,
                        device=base.device,
                        compute_type=ct,
                        label=f"{base.backend} ({base.device} {ct})",
                        priority=1,
                    )
                return base

    if b == "faster-whisper":
        if not hw.fw_available:
            print("[WARN] faster-whisper tidak terpasang; fallback ke openvino CPU.")
            return BackendCandidate("openvino", "CPU", "INT8", "openvino (CPU INT8)", 1)
        dev_norm = "cuda" if d.upper() in ("AUTO", "CUDA", "GPU") and hw.cuda_available else "cpu"
        if d.upper() == "CUDA" and not hw.cuda_available:
            print("[WARN] CUDA tidak tersedia; fallback faster-whisper ke CPU int8.")
            dev_norm = "cpu"
        if ct == "auto":
            ct_norm = "float16" if dev_norm == "cuda" and "float16" in hw.cuda_compute_types else (
                "int8_float16" if dev_norm == "cuda" and "int8_float16" in hw.cuda_compute_types else "int8"
            )
        else:
            ct_norm = ct
        return BackendCandidate(
            backend="faster-whisper",
            device=dev_norm,
            compute_type=ct_norm,
            label=f"faster-whisper ({dev_norm.upper()} {ct_norm})",
            priority=1,
        )

    # OpenVINO manual
    dev_ov = d.upper() if d.upper() in ("GPU", "CPU") else ("GPU" if hw.intel_ov_gpus else "CPU")
    if dev_ov == "GPU" and not hw.intel_ov_gpus and hw.skipped_ov_gpus:
        print(
            "[WARN] OpenVINO GPU pada kartu non-Intel umumnya lebih lambat dari CPU/CUDA, "
            "tetapi tetap dijalankan sesuai permintaan manual."
        )
    ct_ov = "INT8" if ct == "auto" else ct
    return BackendCandidate(
        backend="openvino",
        device=dev_ov,
        compute_type=ct_ov,
        label=f"openvino ({dev_ov} {ct_ov})",
        priority=1,
    )


def select_optimal_profile(
    backend_override: str = "auto",
    device_override: str = "AUTO",
    compute_type_override: str = "auto",
    force_benchmark: bool = False,
    model_dir: Optional[str | Path] = None,
    initial_prompt: Optional[str] = None,
    profile_path: Path = DEFAULT_PROFILE_PATH,
) -> tuple[HardwareInfo, SelectedProfile]:
    """
    Pilih profil backend optimal untuk perangkat saat ini.
    - Jika mode `auto` dan cache cocok -> langsung load dari `.stt_profile.json`.
    - Jika belum ada cache atau `--benchmark` -> benchmark kandidat yang tersedia
      (dan auto-download model untuk kandidat #1 jika belum ada), lalu simpan profil terbaik.
    """
    from backends import create_backend, is_model_downloaded

    hw = detect_hardware()

    is_manual = (
        backend_override.lower() != "auto"
        or device_override.upper() != "AUTO"
        or compute_type_override.lower() != "auto"
    )
    if is_manual:
        cand = _build_manual_candidate(
            hw, backend_override, device_override, compute_type_override
        )
        cached = load_cached_profile(hw.fingerprint, profile_path)
        if cached and cached.candidate.key == cand.key:
            tuning = cached.tuning
        else:
            default_rtf = 0.15 if cand.device == "cuda" else (0.5 if cand.device == "GPU" else 1.2)
            tuning = derive_streaming_tuning(default_rtf)
        return hw, SelectedProfile(
            fingerprint=hw.fingerprint,
            candidate=cand,
            tuning=tuning,
            benchmarks=[],
            source="manual",
        )

    if not force_benchmark:
        cached = load_cached_profile(hw.fingerprint, profile_path)
        if cached is not None:
            ranked_keys = {c.key for c in get_ranked_candidates(hw)}
            if cached.candidate.key in ranked_keys and is_model_downloaded(
                cached.candidate.backend, Path(model_dir) if model_dir else None
            ):
                return hw, cached

    ranked = get_ranked_candidates(hw)
    if not ranked:
        raise RuntimeError(
            "Tidak ada runtime STT yang tersedia (faster-whisper maupun openvino gagal dimuat)."
        )

    # Pastikan minimal model kandidat #1 tersedia; kandidat lain diikutkan jika modelnya sudah ada.
    top_cand = ranked[0]
    runnable: list[BackendCandidate] = []
    for cand in ranked:
        custom_dir = Path(model_dir) if (model_dir and cand.backend == top_cand.backend) else None
        if cand.key == top_cand.key or is_model_downloaded(cand.backend, custom_dir):
            runnable.append(cand)

    print(f"\n[OPT] Menjalankan auto-benchmark pada {len(runnable)} konfigurasi...")
    calib_audio, calib_sr = generate_calibration_audio()
    t_warm = np.linspace(0, 0.8, int(0.8 * calib_sr), endpoint=False, dtype=np.float32)
    warmup_audio = (0.05 * np.sin(2.0 * np.pi * 220.0 * t_warm)).astype(np.float32)

    benchmarks: list[BenchmarkEntry] = []
    best_cand: Optional[BackendCandidate] = None
    best_entry: Optional[BenchmarkEntry] = None

    for cand in runnable:
        print(f"  -> Menguji {cand.label} ...", flush=True)
        backend_inst = None
        try:
            t_load0 = time.perf_counter()
            custom_dir = Path(model_dir) if (model_dir and cand.backend == top_cand.backend) else None
            backend_inst = create_backend(
                cand,
                initial_prompt=initial_prompt,
                model_dir=custom_dir,
                auto_download=True,
                quiet=True,
            )
            # Warmup run agar kompilasi JIT / CUDA kernel selesai sebelum timed run
            backend_inst.transcribe_array(
                warmup_audio, sample_rate=calib_sr, do_trim=False, beam_size=1, is_partial=True
            )
            load_s = time.perf_counter() - t_load0

            _, dur_s, infer_s = backend_inst.transcribe_array(
                calib_audio, sample_rate=calib_sr, do_trim=False, beam_size=1, is_partial=False
            )
            rtf = infer_s / dur_s if dur_s > 0 else 999.0
            entry = BenchmarkEntry(
                candidate_key=cand.key,
                label=cand.label,
                load_s=round(load_s, 3),
                infer_s=round(infer_s, 3),
                rtf=round(rtf, 4),
                ok=True,
            )
            benchmarks.append(entry)
            print(
                f"     [OK] load+warmup: {load_s:.2f}s | infer: {infer_s:.2f}s | RTF: {rtf:.2f}x"
            )
            if best_entry is None or entry.rtf < best_entry.rtf:
                best_entry = entry
                best_cand = cand
        except Exception as exc:
            err_msg = str(exc).splitlines()[0][:180]
            benchmarks.append(
                BenchmarkEntry(
                    candidate_key=cand.key,
                    label=cand.label,
                    load_s=0.0,
                    infer_s=0.0,
                    rtf=999.0,
                    ok=False,
                    error=err_msg,
                )
            )
            print(f"     [FAIL] {err_msg}")
        finally:
            if backend_inst is not None:
                try:
                    backend_inst.close()
                except Exception:
                    pass
                del backend_inst
            gc.collect()

    if best_cand is None or best_entry is None:
        print("[WARN] Semua benchmark gagal; fallback ke kandidat heuristik #1.")
        selected = SelectedProfile(
            fingerprint=hw.fingerprint,
            candidate=top_cand,
            tuning=derive_streaming_tuning(None),
            benchmarks=benchmarks,
            source="heuristic",
        )
        return hw, selected

    tuning = derive_streaming_tuning(best_entry.rtf)
    selected = SelectedProfile(
        fingerprint=hw.fingerprint,
        candidate=best_cand,
        tuning=tuning,
        benchmarks=benchmarks,
        source="benchmark",
    )
    save_cached_profile(selected, profile_path)
    print(
        f"[OPT] Pemenang: {best_cand.label} (RTF: {best_entry.rtf:.2f}x) "
        f"| Disimpan ke {profile_path.name}\n"
    )
    return hw, selected


def print_hardware_report(
    hw: HardwareInfo, profile: Optional[SelectedProfile] = None
) -> None:
    """Cetak ringkasan deteksi hardware dan profil optimal ke terminal."""
    print("\n=== DETEKSI HARDWARE & OPTIMASI ===")
    print(f"CPU          : {hw.cpu_name} ({hw.cpu_cores} threads)")
    if hw.nvidia_gpus:
        for g in hw.nvidia_gpus:
            vram_gb = g["vram_mb"] / 1024.0 if g.get("vram_mb") else 0.0
            vram_str = f" ({vram_gb:.1f} GB VRAM)" if vram_gb > 0 else ""
            print(f"NVIDIA GPU   : {g['name']}{vram_str} | CUDA ready: {hw.cuda_available}")
    else:
        print("NVIDIA GPU   : Tidak terdeteksi")

    if hw.intel_ov_gpus:
        print(f"Intel iGPU   : {', '.join(hw.intel_ov_gpus)} (OpenVINO GPU ready)")
    else:
        print("Intel iGPU   : Tidak terdeteksi")

    for gpu_name, reason in hw.skipped_ov_gpus:
        print(f"Skip OV GPU  : {gpu_name} -> {reason}")

    if hw.cuda_hint:
        print(f"[HINT]       : {hw.cuda_hint}")

    print(
        f"Runtime      : faster-whisper={hw.fw_available} | openvino={hw.ov_available} | fp={hw.fingerprint}"
    )

    if profile is not None:
        print(
            f"Profil Aktif : {profile.candidate.label} [sumber: {profile.source}]"
        )
        print(
            f"Live Tuning  : partial_interval={profile.tuning.partial_interval:.2f}s | "
            f"partial_beam={profile.tuning.partial_beam_size} | final_beam={profile.tuning.final_beam_size}"
        )
        if profile.benchmarks:
            print("Hasil Benchmark:")
            for b in profile.benchmarks:
                if b.ok:
                    mark = "*" if b.candidate_key == profile.candidate.key else " "
                    print(
                        f"  {mark} {b.label:<34} | load {b.load_s:>5.2f}s | "
                        f"infer {b.infer_s:>5.2f}s | RTF {b.rtf:>5.2f}x"
                    )
                else:
                    print(f"    {b.label:<34} | FAIL: {b.error}")
    print("=" * 36)
