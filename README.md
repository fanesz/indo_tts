# Indonesian STT (Bahasa Gaul Ready) — OpenVINO Whisper Large-v3-Turbo (INT8)

Project Speech-to-Text (STT) lokal untuk **Bahasa Indonesia** (termasuk bahasa gaul, kasual, dan *code-switching* Indo–Inggris) yang dioptimalkan untuk laptop **Intel Core i7-1255U + Intel Iris Xe**.

## Keunggulan Setup Ini
- **Model:** `OpenVINO/whisper-large-v3-turbo-int8-ov` (~850 MB, kuantisasi INT8)
- **Akselerasi:** Otomatis memanfaatkan **Intel Iris Xe (`GPU`)** via OpenVINO GenAI (fallback ke `CPU` jika driver GPU belum mendukung).
- **Bahasa Gaul Ready:** Dilengkapi `initial_prompt` khusus gaya obrolan santai Indonesia agar kata seperti *gue, lu, gak, banget, sih, deh, dong* tidak dipaksa berubah ke EYD kaku.

## Cara Setup
```powershell
# 1. Buat & aktifkan virtual environment
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download model (~850 MB - 1 GB)
python download_model.py
```

## Cara Pakai

### Mode Mikrofon (Push-to-Talk)
```powershell
python stt.py --mic
```
Tekan `Enter` untuk mulai bicara, tekan `Enter` lagi untuk berhenti dan langsung melihat hasil transkripnya.

### Mode File Audio (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`)
```powershell
python stt.py --file path\ke\audio.wav
```

### Opsi Tambahan
```powershell
# Paksa jalan di CPU (jika ingin bandingkan dengan Iris Xe GPU)
python stt.py --mic --device CPU

# Paksa jalan di Intel Iris Xe GPU
python stt.py --mic --device GPU

# Pakai custom prompt sendiri
python stt.py --file audio.wav --prompt "Obrolan gaming valorant bahasa Indonesia..."
```

## Catatan Driver Intel Iris Xe
Jika `device="GPU"` tidak terdeteksi oleh OpenVINO, pastikan **Intel Graphics Driver** di Windows sudah versi terbaru (bisa update lewat **Intel Driver & Support Assistant**).
