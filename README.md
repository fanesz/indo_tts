# Indonesian STT (Bahasa Gaul Ready) — Cross-Device Auto-Optimized + Live Streaming

Project Speech-to-Text (STT) lokal untuk **Bahasa Indonesia** (termasuk bahasa gaul, kasual, dan *code-switching* Indo–Inggris) yang otomatis menyesuaikan runtime terbaik di setiap perangkat:
- **PC/Laptop NVIDIA GPU (mis. RTX 3060):** Otomatis memilih **`faster-whisper` (CTranslate2 CUDA `float16`/`int8_float16`)** untuk memanfaatkan Tensor Cores.
- **Laptop Intel Iris Xe / Arc iGPU (mis. Core i7-1255U):** Otomatis memilih **OpenVINO GenAI `GPU` (INT8)**.
- **CPU Fallback:** Otomatis memilih backend INT8 tercepat sesuai hasil auto-benchmark lokal.

## Fitur Utama
- **Auto-Detect & Auto-Benchmark:** Pada pemakaian pertama (atau via `--benchmark`), sistem mendeteksi hardware, menyaring kombinasi non-optimal (misalnya menolak OpenVINO `GPU` di kartu NVIDIA), menguji kandidat backend tersedia, lalu menyimpan pemenang dan tuning live-streaming ke `.stt_profile.json`.
- **Live Real-Time Streaming (`--live`):** Memakai **Silero VAD v6 ONNX** (frame 32 ms + *pre-roll* 300 ms), pemrosesan audio *producer-consumer*, transkripsi parsial berkala dengan **LocalAgreement** agar teks muncul kata-per-kata secara stabil tanpa berkedip.
- **Bahasa Gaul Ready:** Dilengkapi `initial_prompt` khusus gaya obrolan santai Indonesia agar kata seperti *gue, lu, gak, banget, sih, deh, dong* tidak dipaksa berubah ke EYD kaku.

## Cara Setup

### 1. Buat & Aktifkan Virtual Environment (Python 3.12 64-bit)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
- **Untuk Laptop Intel (Iris Xe / CPU tanpa NVIDIA GPU):**
  ```powershell
  pip install -r requirements.txt
  ```
- **Untuk PC/Laptop dengan NVIDIA GPU (RTX/GTX):**
  ```powershell
  pip install -r requirements.txt -r requirements-cuda.txt
  ```

### 3. Download Model Otomatis
```powershell
# Otomatis download model terbaik sesuai hardware perangkat ini:
python download_model.py

# Opsional: download kedua model (faster-whisper & OpenVINO) sekaligus:
python download_model.py --backend all
```

### 4. Auto-Benchmark & Cek Hardware
```powershell
python stt.py --benchmark --show-hardware
```

## Cara Pakai

### Mode Live Real-Time Streaming (Rekomendasi)
```powershell
python stt.py --live
```
Mulai bicara saja — Silero VAD otomatis mendeteksi suara Anda, menampilkan kata-kata sementara secara *live* di terminal, lalu mengunci hasil akhir tiap kalimat begitu Anda jeda sejenak.

### Mode File Audio (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`)
```powershell
python stt.py --file path\ke\audio.wav
```

### Mode Mikrofon Push-to-Talk
```powershell
python stt.py --mic
```

### Opsi Tambahan
```powershell
# Lihat daftar mikrofon
python stt.py --list-mics

# Pilih mikrofon spesifik dan atur sensitivitas jeda (ms)
python stt.py --live --mic-device 1 --silence-ms 550

# Paksa backend/device tertentu secara manual
python stt.py --live --backend faster-whisper --device CUDA
python stt.py --live --backend openvino --device GPU
python stt.py --live --device CPU
```
