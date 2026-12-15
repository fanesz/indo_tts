"""
Local WebSocket Server (`indo-stt serve`) agar beberapa aplikasi (Tauri, ReactJS,
browser, Electron, dll.) dapat langsung berlangganan transkrip live secara real-time
tanpa me-load ulang model.
"""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Optional

import websockets

from indo_stt.backends import BaseSTTBackend
from indo_stt.hardware_optimizer import StreamingTuning
from indo_stt.live_stt import LiveSTTProcessor


def run_websocket_server(
    backend: BaseSTTBackend,
    tuning: StreamingTuning,
    base_prompt: Optional[str],
    host: str = "127.0.0.1",
    port: int = 8765,
    vad_threshold: float = 0.45,
    silence_ms: int = 550,
    mic_device: Optional[int | str] = None,
    partial_interval: float = 0.0,
) -> None:
    """Jalankan WebSocket server lokal yang men-stream event STT live ke semua client."""

    async def _serve() -> None:
        loop = asyncio.get_running_loop()
        clients: set = set()
        last_ready_event: dict = {
            "type": "ready",
            "backend": backend.candidate.label,
            "partial_interval": round(
                partial_interval if partial_interval > 0 else tuning.partial_interval, 3
            ),
        }

        async def broadcast(payload: dict) -> None:
            if payload.get("type") == "ready":
                last_ready_event.update(payload)
            if not clients:
                return
            msg = json.dumps(payload, ensure_ascii=False)
            await asyncio.gather(
                *(c.send(msg) for c in list(clients)),
                return_exceptions=True,
            )

        def on_event(event: dict) -> None:
            asyncio.run_coroutine_threadsafe(broadcast(event), loop)

        async def handler(ws) -> None:
            clients.add(ws)
            try:
                await ws.send(json.dumps(last_ready_event, ensure_ascii=False))
                async for raw in ws:
                    try:
                        req = json.loads(raw)
                        cmd = req.get("cmd")
                    except Exception:
                        cmd = None
                    if cmd == "ping":
                        await ws.send(json.dumps({"type": "pong"}))
                    elif cmd == "status":
                        await ws.send(json.dumps(last_ready_event, ensure_ascii=False))
            finally:
                clients.discard(ws)

        stop_mic = threading.Event()
        processor = LiveSTTProcessor(
            backend=backend,
            tuning=tuning,
            base_prompt=base_prompt,
            vad_threshold=vad_threshold,
            silence_ms=silence_ms,
            mic_device=mic_device,
            partial_interval_override=partial_interval,
            on_event=on_event,
        )
        mic_thread = threading.Thread(
            target=processor.run_mic_live,
            kwargs={"external_stop": stop_mic},
            daemon=True,
        )

        async with websockets.serve(handler, host, port):
            print(f"[SERVE] WebSocket STT aktif di ws://{host}:{port}")
            print(f"[SERVE] Backend: {backend.candidate.label} | Tekan Ctrl+C untuk berhenti.")
            mic_thread.start()
            try:
                await asyncio.Future()
            except (KeyboardInterrupt, asyncio.CancelledError):
                pass
            finally:
                stop_mic.set()
                mic_thread.join(timeout=10.0)

    try:
        asyncio.run(_serve())
    except KeyboardInterrupt:
        print("\n[SERVE] Server dihentikan.")
