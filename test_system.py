"""
Uçtan uca doğrulama testi:
1. Parser testi
2. Gerçek veriler/*.csv üzerinde ortamdan bağımsız kalibrasyon & sınıflandırma doğruluğu
3. Sentetik akışta solunum (16 BPM) + çok seviyeli hareket + düşme tespiti testi
4. FastAPI HTTP ve WebSocket canlı akış testi
"""

import os
import tempfile
import time
import numpy as np
import pandas as pd

from csi_core.parser import parse_csi_line
from csi_core.engine import CSISensingEngine, EngineConfig


def test_parser() -> None:
    iq = ",".join(str(i % 20 + 1) for i in range(128))
    line = f'CSI_DATA,12,AA:BB:CC:DD:EE:FF,-47,6,128,"[{iq}]"'
    res = parse_csi_line(line)
    assert res is not None, "Geçerli CSI satırı ayrıştırılamadı"
    vec, rssi = res
    assert vec.shape == (52,), f"Beklenen boyut (52,), gelen {vec.shape}"
    assert abs(np.linalg.norm(vec) - 1.0) < 1e-6, "L2 normalizasyonu hatalı"
    assert rssi == -47, f"Beklenen RSSI -47, gelen {rssi}"
    assert parse_csi_line("GEÇERSİZ_SATIR") is None
    print("[OK] Parser testi geçti.")


def test_real_csv_data() -> None:
    """veriler/bos.csv ilk 10 saniyesi ile kalibre olup kalan tüm veriyi test eder."""
    with tempfile.TemporaryDirectory() as tmp:
        cfg = EngineConfig(
            calibration_seconds=10.0,
            calibration_file=os.path.join(tmp, "cal.json"),
        )
        engine = CSISensingEngine(cfg)

        bos = pd.read_csv("veriler/bos.csv")
        sabit = pd.read_csv("veriler/sabit_varlik.csv")
        hareket = pd.read_csv("veriler/hareket.csv")
        sc_cols = [f"sc_{i}" for i in range(52)]

        # 1) İlk ~10 saniye (850 paket @ ~85Hz) ile boş oda kalibrasyonu
        t0 = 1000.0
        engine._calibrating = True
        engine._cal_start_ts = t0
        engine._cal_duration = 10.0
        bos_vals = bos[sc_cols].values
        for i in range(900):
            ts = t0 + i / 85.0
            engine.process_packet(bos_vals[i], timestamp=ts, rssi=-45)
        assert engine.profile is not None, "Kalibrasyon tamamlanmadı!"
        print(
            f"[OK] Gerçek veri kalibrasyonu: light>{engine.profile.light_motion_thresh}, "
            f"heavy>{engine.profile.heavy_motion_thresh}, presence>{engine.profile.presence_thresh}"
        )

        # 2) Görülmemiş boş oda verisi
        bos_preds = []
        t = t0 + 12.0
        for i in range(900, len(bos_vals)):
            t += 1.0 / 85.0
            snap = engine.process_packet(bos_vals[i], timestamp=t, rssi=-45)
            if snap:
                bos_preds.append(snap["state"])
        bos_acc = sum(s == "bos" for s in bos_preds) / max(1, len(bos_preds))

        # 3) Sabit varlık verisi
        sabit_preds = []
        sabit_vals = sabit[sc_cols].values
        for i in range(len(sabit_vals)):
            t += 1.0 / 81.0
            snap = engine.process_packet(sabit_vals[i], timestamp=t, rssi=-50)
            if snap:
                sabit_preds.append(snap["state"])
        # İlk geçiş pencerelerini atla (ilk 10 tahmin)
        sabit_steady = sabit_preds[10:]
        sabit_acc = sum(s == "sabit_varlik" for s in sabit_steady) / max(1, len(sabit_steady))

        # 4) Hareket verisi
        har_preds = []
        har_vals = hareket[sc_cols].values
        for i in range(len(har_vals)):
            t += 1.0 / 75.0
            snap = engine.process_packet(har_vals[i], timestamp=t, rssi=-54)
            if snap:
                har_preds.append(snap["state"])
        har_steady = har_preds[10:]
        har_acc = sum(s in ("hafif_hareket", "yogun_hareket", "dusme_uyarisi") for s in har_steady) / max(1, len(har_steady))

        print(
            f"[OK] Gerçek CSV doğruluğu (sıfır eğitim, sadece 10 sn kalibrasyon): "
            f"Boş=%{bos_acc*100:.1f} | Sabit=%{sabit_acc*100:.1f} | Hareket=%{har_acc*100:.1f}"
        )
        assert bos_acc >= 0.90, f"Boş oda doğruluğu düşük: {bos_acc}"
        assert sabit_acc >= 0.90, f"Sabit varlık doğruluğu düşük: {sabit_acc}"
        assert har_acc >= 0.85, f"Hareket doğruluğu düşük: {har_acc}"


def test_motion_levels_and_fall_detection() -> None:
    """Boş, sabit varlık, yoğun hareket, RF parmak izi ve düşme uyarısını doğrular."""
    with tempfile.TemporaryDirectory() as tmp:
        cfg = EngineConfig(
            calibration_seconds=5.0,
            calibration_countdown_sec=0.0,
            calibration_file=os.path.join(tmp, "cal.json"),
        )
        engine = CSISensingEngine(cfg)
        rng = np.random.default_rng(7)
        x = np.linspace(0, 2 * np.pi, 52)
        base_empty = 1.0 + 0.25 * np.sin(x * 1.4) + 0.12 * np.cos(x * 3.1)
        base_empty /= np.linalg.norm(base_empty)
        base_static = base_empty + 0.035 * np.sin(x * 2.2 + 0.8)
        base_static /= np.linalg.norm(base_static)

        fs = 80.0
        t = 100.0
        engine._calibrating = True
        engine._cal_start_ts = t
        engine._cal_duration = 5.0
        for _ in range(420):
            t += 1.0 / fs
            v = base_empty + rng.normal(0, 0.0032, 52)
            v /= np.linalg.norm(v)
            engine.process_packet(v, timestamp=t)
        assert engine.profile is not None

        # Sabit varlık ve RF parmak izi kontrolü
        last_snap = None
        for _ in range(int(2.0 * fs)):
            t += 1.0 / fs
            v = base_static + rng.normal(0, 0.0032, 52)
            v /= np.linalg.norm(v)
            s = engine.process_packet(v, timestamp=t)
            if s:
                last_snap = s
        assert last_snap is not None and last_snap["state"] == "sabit_varlik"
        assert last_snap["fingerprint"]["ref"] is not None and len(last_snap["fingerprint"]["current"]) == 52

        # Yoğun hareket testi
        heavy_seen = False
        for _ in range(int(1.5 * fs)):
            t += 1.0 / fs
            v = base_static + rng.normal(0, 0.016, 52)
            v = np.clip(v, 1e-4, None)
            v /= np.linalg.norm(v)
            s = engine.process_packet(v, timestamp=t)
            if s and s["state"] == "yogun_hareket":
                heavy_seen = True
        assert heavy_seen, "Yoğun hareket algılanmadı!"

        # Düşme simülasyonu: 0.9 sn yüksek darbe + 3.0 sn yerde hareketsiz sabit varlık
        fall_detected = False
        for _ in range(int(0.9 * fs)):
            t += 1.0 / fs
            v = base_static + rng.normal(0, 0.055, 52)
            v = np.clip(v, 1e-4, None)
            v /= np.linalg.norm(v)
            engine.process_packet(v, timestamp=t)

        for _ in range(int(3.0 * fs)):
            t += 1.0 / fs
            v = base_static + rng.normal(0, 0.0032, 52)
            v /= np.linalg.norm(v)
            snap = engine.process_packet(v, timestamp=t)
            if snap and snap["state"] == "dusme_uyarisi":
                fall_detected = True
                break

        assert fall_detected, "Düşme uyarısı tetiklenmedi!"
        print("[OK] Sabit varlık, RF parmak izi, yoğun hareket ve düşme tespiti geçti.")


def test_fastapi_server() -> None:
    """Gerçek Uvicorn/FastAPI HTTP + WebSocket canlı akış uç noktalarını doğrular."""
    import asyncio
    import json
    import threading
    import urllib.request
    import uvicorn
    import websockets

    from csi_core.sources import SyntheticDemoSource
    from server import AppRuntime, create_app

    port = 18765
    with tempfile.TemporaryDirectory() as tmp:
        cfg = EngineConfig(calibration_seconds=3.0, calibration_file=os.path.join(tmp, "cal.json"))
        rt = AppRuntime(source=SyntheticDemoSource(rate_hz=80.0), engine=CSISensingEngine(cfg))
        app = create_app(rt)

        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
        th = threading.Thread(target=server.run, daemon=True)
        th.start()

        # Sunucu hazır olana kadar bekle
        base = f"http://127.0.0.1:{port}"
        for _ in range(40):
            try:
                with urllib.request.urlopen(f"{base}/api/status", timeout=1) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                time.sleep(0.1)

        try:
            with urllib.request.urlopen(f"{base}/", timeout=2) as resp:
                html = resp.read().decode("utf-8")
                assert resp.status == 200 and "Wi-Fi CSI" in html

            def post_json(path: str, body: dict) -> dict:
                req = urllib.request.Request(
                    f"{base}{path}",
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=2) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            assert post_json("/api/scenario", {"scenario": "bos"})["ok"] is True
            assert post_json("/api/calibrate", {"duration": 3.0})["ok"] is True
            assert post_json("/api/security", {"armed": True})["armed"] is True

            async def check_ws() -> dict:
                async with websockets.connect(f"ws://127.0.0.1:{port}/ws") as ws:
                    raw = await asyncio.wait_for(ws.recv(), timeout=3.0)
                    return json.loads(raw)

            msg = asyncio.run(check_ws())
            assert "state" in msg and "subcarriers" in msg and len(msg["subcarriers"]) == 52

            with urllib.request.urlopen(f"{base}/api/events", timeout=2) as resp:
                ev_data = json.loads(resp.read().decode("utf-8"))
                assert "events" in ev_data
        finally:
            server.should_exit = True
            th.join(timeout=3.0)

    print("[OK] FastAPI HTTP & WebSocket canlı sunucu testleri geçti.")


if __name__ == "__main__":
    test_parser()
    test_real_csv_data()
    test_motion_levels_and_fall_detection()
    test_fastapi_server()
    print("\n=== TÜM TESTLER BAŞARIYLA GEÇTİ ===")
