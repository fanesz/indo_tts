# Plan: Near Real-Time Indonesian STT Processing

Dokumen ini merinci rencana pengembangan project **Indonesian STT (Bahasa Gaul Ready)** dari mode *Push-to-Talk* saat ini menuju **Near Real-Time Streaming (< 0.5–1 detik latensi)** yang tetap ringan di laptop **Intel Core i7-1255U + Intel Iris Xe**.

---

## Analisis Bottleneck Saat Ini
1. **Manual Trigger (Push-to-Talk):** User harus menekan `Enter` untuk mulai dan berhenti rekam, sehingga transkrip baru diproses setelah seluruh kalimat selesai.
2. **Fixed 30-Second Window di Whisper:** `whisper-large-v3-turbo` selalu memproses encoder sepanjang 30 detik penuh meski audio hanya 2 detik (~3–4 detik per inferensi di Intel Iris Xe).
3. **Single-Threaded Blocking:** Proses rekam dan proses inferensi belum dipisah ke *thread* terpisah.

---

## Roadmap Implementasi

### Fase 1 — Continuous Mic Streaming + Silero VAD (Python)
**Target:** Hilangkan tombol `Enter` dan proses transkrip otomatis per kalimat secara asinkron.

- **Arsitektur Producer–Consumer:**
  - **Thread 1 (Audio Producer):** Menangkap audio kontinu 16 kHz mono dalam blok kecil (32 ms / 512 samples) via `sounddevice.InputStream`.
  - **VAD Engine (Silero VAD ONNX, ~2 MB):** Berjalan ultra-ringan di CPU (<1% CPU) untuk mendeteksi awal bicara (*speech start*) dan jeda akhir kalimat (*silence threshold* ~400–600 ms).
  - **Pre-roll Ring Buffer:** Menyimpan ~300 ms audio sebelum VAD aktif agar suku kata awal tidak terpotong.
  - **Thread 2 (STT Worker):** Menerima segmen kalimat dari `queue.Queue` dan langsung mentranskrip di latar belakang sementara user tetap bisa lanjut berbicara.
- **Output:** Mode baru `python stt.py --stream`.

---

### Fase 2 — Pangkas Latensi Inferensi ke < 0.5–1 Detik
**Target:** Menghilangkan penalti padding 30 detik agar kalimat pendek (1–4 detik) muncul hampir instan.

Lakukan benchmark lokal (menggunakan sampel kalimat bahasa gaul & *code-switching* Indo–Inggris yang sama) pada 3 kandidat runtime/model:

1. **`whisper.cpp` (Backend Vulkan untuk Intel Iris Xe) + Dynamic `audio_ctx`:**
   - Menyesuaikan `audio_ctx` secara dinamis sesuai durasi segmen audio (bukan fixed 1500 / 30 detik).
   - Target percepatan: **3–5× lebih cepat** untuk kalimat pendek sambil tetap memakai `whisper-large-v3-turbo` (`Q5_K_M` / `Q4_K_M`).
2. **`Qwen3-ASR-0.6B` (OpenVINO INT8 / ONNX INT8):**
   - Arsitektur modern yang **tidak memaksa padding 30 detik** (komputasi proporsional dengan panjang suara asli).
   - Kuat untuk Bahasa Indonesia kasual/gaul dan mendukung *prompt* / *hotwords*.
3. **`cahya/whisper-small-id` (INT8 via OpenVINO / `faster-whisper`):**
   - Encoder jauh lebih kecil (~244M param), sangat ringan di i7-1255U, cocok untuk latensi < 0.5 detik jika akurasi bahasa gaul mencukupi.

**Kriteria Pemenang:**
- Latensi per kalimat pendek (2–4 detik): **< 1.0 detik** (ideal **< 0.5 detik**).
- Akurasi kata gaul (*gue, lu, gak, banget, sih, deh, dong*) & *code-switching* tetap terjaga.
- Penggunaan CPU & RAM tetap adem untuk pemakaian jangka panjang.

---

### Fase 3 — Live Partial Transcript (Streaming Kata-per-Kata)
**Target:** Teks mulai muncul *saat user masih berbicara*, bukan hanya setelah berhenti.

- **Opsi A — Sliding Window + LocalAgreement:**
  - Kirim potongan audio berjalan setiap 0.8–1.0 detik; tampilkan kata yang sudah stabil di terminal secara *in-place*.
- **Opsi B — Hybrid 2-Tahap (*Fast Preview* + *Accurate Final*):**
  - *Preview cepat* menggunakan model kecil (`whisper-small-id` / `Qwen3-ASR-0.6B`) saat sedang bicara.
  - *Finalisasi akurat* menggunakan `whisper-large-v3-turbo` setelah VAD mendeteksi akhir kalimat.

---

### Fase 4 (Opsional) — Porting ke Native Rust
**Target:** Distribusi aplikasi desktop/CLI *single binary* tanpa ketergantungan Python/`.venv`.

> Catatan: Porting ke Rust dilakukan **setelah** model dan strategi streaming terbaik terpilih di Fase 1–3, karena bottleneck utama ada di komputasi model (C++/GPU), bukan di bahasa pemrograman.

- **Stack Rust yang Direncanakan:**
  - `cpal` — Low-latency cross-platform microphone capture
  - `ort` (ONNX Runtime) — Silero VAD &/atau model ONNX
  - `whisper-rs` (fitur `vulkan`) — Akselerasi Intel Iris Xe GPU via `whisper.cpp` + dynamic `audio_ctx`
  - `tokio` / `crossbeam-channel` — Pipeline audio streaming lock-free

---

## Ringkasan Prioritas Eksekusi
1. Implementasi **Fase 1 (Silero VAD + Async Worker)** di Python.
2. Jalankan **Fase 2 (Benchmark `whisper.cpp` dynamic `audio_ctx` vs `Qwen3-ASR-0.6B` vs `whisper-small-id`)**.
3. Pilih engine tercepat + terakurat, lalu lanjut ke **Fase 3 (Partial Streaming)** dan opsional **Fase 4 (Rust)**.
