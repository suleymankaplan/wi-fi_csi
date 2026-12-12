"""
Wi-Fi CSI Canlı Varlık, Hareket ve Solunum Algılama Sunucusu (FastAPI + WebSocket)

Kullanım örnekleri:
  1) Gerçek ESP32 ile (Windows):
     python server.py --mode serial --port COM3

  2) Gerçek ESP32 ile (Raspberry Pi 5 - otomatik port):
     python server.py --mode serial --port auto --host 0.0.0.0 --http-port 8000

  3) Kayıtlı gerçek CSV verileriyle canlı tekrar testi (ESP32 olmadan):
     python server.py --mode replay

  4) Tüm özellikleri (nefes + hareket + düşme) sentetik sinyalle test:
     python server.py --mode sim
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Set

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from csi_core.engine import CSISensingEngine, EngineConfig
from csi_core.notifier import PiGPIOController, TelegramNotifier
from csi_core.sources import BaseCSISource, ReplayCSISource, SerialCSISource, SyntheticDemoSource
from csi_core.storage import EventStore


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")


class CalibrateRequest(BaseModel):
    duration: float = 10.0
    countdown: float = 5.0


class ScenarioRequest(BaseModel):
    scenario: str


class SecurityModeRequest(BaseModel):
    armed: bool


class TelegramConfigRequest(BaseModel):
    bot_token: str
    chat_id: str


class AppRuntime:
    """Arka planda CSI akışını okuyan ve bağlı tüm WebSocket istemcilerine yayınlayan çalışma zamanı."""

    def __init__(self, source: BaseCSISource, engine: CSISensingEngine) -> None:
        self.source = source
        self.engine = engine
        self.store = EventStore(os.path.join(BASE_DIR, "csi_events.db"))
        self.telegram = TelegramNotifier()
        self.gpio = PiGPIOController()

        self.security_armed: bool = False
        self.alarm_active: bool = False
        self.latest_snapshot: Optional[Dict[str, Any]] = None

        self._clients: Set[WebSocket] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_reader, daemon=True, name="csi-reader")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.source.close()
        self.gpio.close()

    def _run_reader(self) -> None:
        for vec, ts, rssi in self.source.stream():
            if self._stop_event.is_set():
                break

            snap = self.engine.process_packet(vec, timestamp=ts, rssi=rssi)
            if snap is None:
                continue

            state = snap["state"]
            event = snap.get("event")

            # Alarm & GPIO mantığı
            is_motion = state in ("hafif_hareket", "yogun_hareket")
            is_fall = state == "dusme_uyarisi"
            self.alarm_active = is_fall or (self.security_armed and (is_motion or state == "sabit_varlik"))
            self.gpio.set_outputs(alarm_on=self.alarm_active, light_on=snap["energy"]["lights_on"])

            snap["mode"] = self.source.source_name
            snap["scenario"] = self.source.get_scenario()
            snap["security"] = {
                "armed": self.security_armed,
                "alarm_active": self.alarm_active,
                "telegram_configured": self.telegram.configured,
                "gpio_available": self.gpio.available,
            }

            # Önemli olayları SQLite'a kaydet ve gerekirse Telegram gönder
            if event in ("state_change", "calibration_complete", "calibration_failed"):
                if state not in ("kalibrasyon", "geri_sayim"):
                    logged = self.store.log_event(
                        state=state,
                        state_label=snap["state_label"],
                        motion_score=snap["motion_score"],
                        profile_diff=snap["profile_diff"],
                        breathing_bpm=None,
                        note=snap.get("note"),
                        timestamp=ts,
                    )
                    snap["logged_event"] = logged

                if is_fall:
                    self.telegram.send_async(
                        f"🚨 <b>ACİL DURUM: Olası Düşme / Ani Darbe!</b>\n"
                        f"Hareket Skoru: {snap['motion_score']}\n"
                        f"Profil Farkı: {snap['profile_diff']}",
                        force=True,
                    )
                elif self.security_armed and event == "state_change" and state in ("sabit_varlik", "hafif_hareket", "yogun_hareket"):
                    self.telegram.send_async(
                        f"🔔 <b>Wi-Fi CSI Güvenlik Uyarısı</b>\n"
                        f"Durum: <b>{snap['state_label']}</b>\n"
                        f"Hareket: {snap['motion_score']} | Profil Farkı: {snap['profile_diff']}"
                    )

            self.latest_snapshot = snap
            if self._loop and self._clients:
                asyncio.run_coroutine_threadsafe(self._broadcast(snap), self._loop)

    async def _broadcast(self, payload: Dict[str, Any]) -> None:
        if not self._clients:
            return
        message = json.dumps(payload, ensure_ascii=False)
        dead: List[WebSocket] = []
        for ws in list(self._clients):
            try:
                await ws.send_text(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)

    def register(self, ws: WebSocket) -> None:
        self._clients.add(ws)

    def unregister(self, ws: WebSocket) -> None:
        self._clients.discard(ws)


runtime: Optional[AppRuntime] = None


def create_app(rt: AppRuntime) -> FastAPI:
    global runtime
    runtime = rt

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        loop = asyncio.get_running_loop()
        rt.start(loop)
        yield
        rt.stop()

    app = FastAPI(title="Wi-Fi CSI Varlık, Hareket ve Solunum Algılama", lifespan=lifespan)

    if os.path.isdir(STATIC_DIR):
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    async def index():
        return FileResponse(os.path.join(STATIC_DIR, "index.html"))

    @app.get("/api/status")
    async def get_status():
        return JSONResponse(
            {
                "mode": rt.source.source_name,
                "scenario": rt.source.get_scenario(),
                "security_armed": rt.security_armed,
                "telegram_configured": rt.telegram.configured,
                "gpio_available": rt.gpio.available,
                "snapshot": rt.latest_snapshot,
            }
        )

    @app.post("/api/calibrate")
    async def calibrate(req: CalibrateRequest):
        dur = max(3.0, min(30.0, req.duration))
        cd = max(0.0, min(15.0, req.countdown))
        rt.engine.start_calibration(duration=dur, countdown=cd)
        return {"ok": True, "duration": dur, "countdown": cd}

    @app.post("/api/clear-fall")
    async def clear_fall():
        rt.engine.clear_fall_alert()
        return {"ok": True}

    @app.post("/api/security")
    async def set_security(req: SecurityModeRequest):
        rt.security_armed = req.armed
        return {"ok": True, "armed": rt.security_armed}

    @app.post("/api/scenario")
    async def set_scenario(req: ScenarioRequest):
        ok = rt.source.set_scenario(req.scenario)
        if not ok:
            return JSONResponse({"ok": False, "error": "Bu modda senaryo değiştirilemez veya geçersiz senaryo."}, status_code=400)
        return {"ok": True, "scenario": rt.source.get_scenario()}

    @app.post("/api/telegram")
    async def configure_telegram(req: TelegramConfigRequest):
        rt.telegram.configure(req.bot_token, req.chat_id)
        sent = rt.telegram.send_async("✅ <b>Wi-Fi CSI Sistemi</b> Telegram bağlantısı doğrulandı!", force=True)
        return {"ok": True, "configured": rt.telegram.configured, "test_sent": sent}

    @app.get("/api/events")
    async def list_events(limit: int = 50):
        return {"events": rt.store.get_recent(limit=min(200, max(1, limit)))}

    @app.delete("/api/events")
    async def clear_events():
        rt.store.clear()
        return {"ok": True}

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket):
        await ws.accept()
        rt.register(ws)
        try:
            if rt.latest_snapshot is not None:
                await ws.send_text(json.dumps(rt.latest_snapshot, ensure_ascii=False))
            while True:
                # İstemciden ping/keepalive bekle
                await ws.receive_text()
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            rt.unregister(ws)

    return app


def build_source(args: argparse.Namespace) -> BaseCSISource:
    if args.mode == "serial":
        return SerialCSISource(port=args.port, baud_rate=args.baud)
    if args.mode == "replay":
        return ReplayCSISource(data_dir=os.path.join(BASE_DIR, "veriler"), rate_hz=args.rate)
    return SyntheticDemoSource(rate_hz=args.rate, breathing_bpm=args.bpm)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wi-Fi CSI Canlı Web Paneli ve Algılama Sunucusu")
    parser.add_argument(
        "--mode",
        choices=["serial", "replay", "sim"],
        default="sim",
        help="Veri kaynağı: 'serial' (ESP32), 'replay' (veriler/*.csv), 'sim' (sentetik demo)",
    )
    parser.add_argument("--port", default="auto", help="Seri port (ör. COM3, /dev/esp32_csi veya auto)")
    parser.add_argument("--baud", type=int, default=921600, help="Seri port baud hızı")
    parser.add_argument("--rate", type=float, default=80.0, help="Replay/Sim paket hızı (Hz)")
    parser.add_argument("--bpm", type=float, default=16.0, help="Sim modunda hedeflenen nefes hızı (BPM)")
    parser.add_argument("--cal-sec", type=float, default=10.0, help="Varsayılan kalibrasyon süresi (sn)")
    parser.add_argument("--energy-timeout", type=float, default=15.0, help="Enerji tasarrufu boş kalma süresi (sn)")
    parser.add_argument("--host", default="0.0.0.0", help="HTTP sunucu adresi")
    parser.add_argument("--http-port", type=int, default=8000, help="HTTP sunucu portu")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Önceki calibration_profile.json dosyasını yoksay ve temiz başla",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cal_file = os.path.join(BASE_DIR, "calibration_profile.json")
    if args.fresh and os.path.isfile(cal_file):
        os.remove(cal_file)

    cfg = EngineConfig(
        calibration_seconds=args.cal_sec,
        energy_empty_timeout_sec=args.energy_timeout,
        calibration_file=cal_file,
    )
    engine = CSISensingEngine(cfg)
    source = build_source(args)
    rt = AppRuntime(source=source, engine=engine)
    app = create_app(rt)

    print(f"\n=== Wi-Fi CSI Algılama Sunucusu ===")
    print(f"  Mod   : {args.mode}")
    if args.mode == "serial":
        print(f"  Port  : {args.port} @ {args.baud} baud")
    print(f"  Panel : http://localhost:{args.http_port}")
    print(f"===================================\n")

    uvicorn.run(app, host=args.host, port=args.http_port, log_level="warning")


if __name__ == "__main__":
    main()
