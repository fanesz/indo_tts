# indo-stt

Package **Speech-to-Text (STT) Bahasa Indonesia** (support bahasa gaul & *code-switching* Indo–Inggris) dengan **auto-optimize hardware** dan **global shared cache**.

Cukup install & download model **1 kali per perangkat**, lalu bisa langsung dipakai dari terminal maupun dari project lain (**Tauri + Rust + ReactJS**, Electron, Node.js, web, atau Python) tanpa menduplikasi model ber-GB.

---

## 1. Prerequisites

- **OS:** Windows 10/11 (64-bit) / Linux / macOS
- **Python:** **3.11 atau 3.12 (64-bit)**
- **`uv`:** [astral.sh/uv](https://docs.astral.sh/uv/) (direkomendasikan untuk install global yang bersih)
- **Driver GPU (sesuai perangkat):**
  - **PC/Laptop NVIDIA GPU (RTX/GTX):** NVIDIA Driver terbaru
  - **Laptop Intel Iris Xe / Arc:** Intel Graphics Driver terbaru
- *(Opsional)* **FFmpeg** jika ingin transkrip file `.m4a` / `.opus` (Voice Note WA):
  ```powershell
  winget install Gyan.FFmpeg
  ```

---

## 2. Instalasi Global & Setup Model (Sekali per Device)

### A. Install Package Global (`indo-stt`)
- **Untuk PC/Laptop dengan NVIDIA GPU (mis. RTX 3060):**
  ```powershell
  uv tool install --python 3.12 ".[cuda]"
  ```
- **Untuk Laptop Intel Iris Xe / CPU (tanpa NVIDIA GPU):**
  ```powershell
  uv tool install --python 3.12 .
  ```

### B. Download Model & Kalibrasi Otomatis
```powershell
# 1. Download model terbaik sesuai hardware perangkat ini:
indo-stt download

# 2. Jalankan auto-benchmark & simpan profil tercepat:
indo-stt hardware --benchmark

# 3. Cek lokasi global shared cache:
indo-stt paths
```
Semua model dan hasil kalibrasi disimpan terpusat di:
- **Windows:** `%LOCALAPPDATA%\indo-stt\`
- **Linux / macOS:** `~/.cache/indo-stt/`

*(Bisa di-override lewat environment variable `INDO_STT_HOME`.)*

---

## 3. Pemakaian Langsung via CLI

```powershell
# Live real-time streaming (kata-per-kata otomatis via Silero VAD):
indo-stt live

# Live dengan mikrofon tertentu:
indo-stt mics
indo-stt live --mic-device 1

# Transkrip file audio:
indo-stt file path\ke\audio.wav

# Mode Push-to-Talk:
indo-stt mic
```

---

## 4. Cara Pakai di Project Lain (Tauri, ReactJS, Web, Python)

### Opsi 1 — Tauri (Rust + ReactJS) via Subprocess `indo-stt live --json` *(Paling Simpel)*
`indo-stt live --json` mengeluarkan event **JSON Lines** ke `stdout`:
```json
{"type": "ready", "backend": "faster-whisper (CUDA int8_float16)", "vad": "Silero VAD ONNX", "partial_interval": 0.35}
{"type": "speech_start"}
{"type": "partial", "confirmed": "halo semuanya", "tentative": "ini tes", "text": "halo semuanya ini tes", "infer_s": 0.24}
{"type": "final", "text": "Halo semuanya, ini tes.", "duration": 2.15, "infer_s": 0.28}
```

**Di Rust (`src-tauri/src/lib.rs`):**
```rust
use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use tauri::{AppHandle, Emitter};

#[tauri::command]
fn start_stt(app: AppHandle) -> Result<(), String> {
    std::thread::spawn(move || {
        let mut child = Command::new("indo-stt")
            .args(["live", "--json"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("gagal menjalankan indo-stt");

        if let Some(stdout) = child.stdout.take() {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                let _ = app.emit("stt-event", line);
            }
        }
    });
    Ok(())
}
```

**Di ReactJS:**
```jsx
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

// Saat komponen mount:
await listen("stt-event", (event) => {
  const data = JSON.parse(event.payload);
  if (data.type === "partial") console.log("Live:", data.text);
  if (data.type === "final") console.log("Final:", data.text);
});
await invoke("start_stt");
```

---

### Opsi 2 — Local WebSocket Server (`indo-stt serve`)
Cocok jika beberapa aplikasi (Tauri, browser, Electron) ingin berbagi **1 model** di VRAM/RAM:
```powershell
indo-stt serve --host 127.0.0.1 --port 8765
```

**Langsung dari ReactJS / JavaScript (tanpa perlu kode Rust tambahan):**
```js
const ws = new WebSocket("ws://127.0.0.1:8765");
ws.onmessage = (ev) => {
  const data = JSON.parse(ev.data);
  if (data.type === "partial") console.log("Live:", data.text);
  if (data.type === "final") console.log("Final:", data.text);
};
```

---

### Opsi 3 — Dari Project Python Lain
```python
from indo_stt import IndoSTT

stt = IndoSTT()
text, duration, infer_s = stt.transcribe_file("audio.wav")
print(text)
stt.close()
```
