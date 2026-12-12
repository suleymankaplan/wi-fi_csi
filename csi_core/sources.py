"""
CSI veri kaynakları:
1. SerialCSISource: Gerçek ESP32 RX (otomatik yeniden bağlanmalı, Windows & Raspberry Pi uyumlu)
2. ReplayCSISource: Kaydedilmiş gerçek veriler/ CSV dosyalarını canlı gibi oynatır
3. SyntheticDemoSource: Gerçekçi 52 alt taşıyıcı + 16 BPM solunum + hareket/düşme simülatörü
"""

from __future__ import annotations

import os
import time
from typing import Dict, Iterator, Optional, Tuple

import numpy as np
import pandas as pd

from .parser import parse_csi_line


class BaseCSISource:
    source_name: str = "base"

    def set_scenario(self, scenario: str) -> bool:
        return False

    def get_scenario(self) -> Optional[str]:
        return None

    def stream(self) -> Iterator[Tuple[np.ndarray, float, Optional[int]]]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class SerialCSISource(BaseCSISource):
    """ESP32 RX USB Seri Port okuyucu (kopmalarda otomatik yeniden bağlanır)."""

    source_name = "serial"

    def __init__(self, port: str = "COM3", baud_rate: int = 921600) -> None:
        self.port = port
        self.baud_rate = baud_rate
        self._ser = None
        self._stopped = False

    def _resolve_port(self) -> str:
        if self.port != "auto":
            return self.port
        import serial.tools.list_ports

        # Öncelik: Pi 5 udev kuralı
        if os.path.exists("/dev/esp32_csi"):
            return "/dev/esp32_csi"
        ports = list(serial.tools.list_ports.comports())
        for p in ports:
            desc = (p.description or "").lower()
            if any(k in desc for k in ("cp210", "ch340", "ftdi", "usb", "uart", "esp")):
                return p.device
        return ports[0].device if ports else self.port

    def stream(self) -> Iterator[Tuple[np.ndarray, float, Optional[int]]]:
        import serial

        while not self._stopped:
            target_port = self._resolve_port()
            try:
                self._ser = serial.Serial(target_port, self.baud_rate, timeout=0.1)
                self._ser.reset_input_buffer()
                print(f"[Serial] {target_port} ({self.baud_rate} baud) bağlandı.")
                while not self._stopped:
                    raw = self._ser.readline().decode("utf-8", errors="ignore").strip()
                    if not raw:
                        continue
                    parsed = parse_csi_line(raw)
                    if parsed is not None:
                        vec, rssi = parsed
                        yield vec, time.time(), rssi
            except Exception as exc:
                print(f"[Serial] Bağlantı hatası ({target_port}): {exc}. 2 sn sonra tekrar denenecek...")
                self._close_serial()
                time.sleep(2.0)

    def _close_serial(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None

    def close(self) -> None:
        self._stopped = True
        self._close_serial()


class ReplayCSISource(BaseCSISource):
    """
    veriler/ klasöründeki gerçek ESP32 kayıtlarını (bos.csv, sabit_varlik.csv, hareket.csv)
    gerçek zamanlı akış hızında (~80 Hz) oynatır. Web panelinden senaryo anlık değiştirilebilir.
    """

    source_name = "replay"

    def __init__(self, data_dir: str = "veriler", rate_hz: float = 80.0) -> None:
        self.data_dir = data_dir
        self.rate_hz = rate_hz
        self._datasets: Dict[str, np.ndarray] = {}
        self._scenario = "bos"
        self._idx = 0
        self._stopped = False
        self._load_csvs()

    def _load_csvs(self) -> None:
        for name in ("bos", "sabit_varlik", "hareket"):
            path = os.path.join(self.data_dir, f"{name}.csv")
            if os.path.isfile(path):
                df = pd.read_csv(path)
                sc_cols = [c for c in df.columns if c.startswith("sc_")]
                if len(sc_cols) == 52:
                    self._datasets[name] = df[sc_cols].values.astype(np.float64)
        if not self._datasets:
            raise FileNotFoundError(f"'{self.data_dir}' içinde geçerli 52 alt taşıyıcılı CSV bulunamadı.")
        if self._scenario not in self._datasets:
            self._scenario = next(iter(self._datasets.keys()))

    def set_scenario(self, scenario: str) -> bool:
        mapping = {
            "bos": "bos",
            "sabit_varlik": "sabit_varlik",
            "hafif_hareket": "hareket",
            "yogun_hareket": "hareket",
            "hareket": "hareket",
        }
        target = mapping.get(scenario)
        if target and target in self._datasets:
            self._scenario = target
            self._idx = 0
            return True
        return False

    def get_scenario(self) -> Optional[str]:
        return self._scenario

    def stream(self) -> Iterator[Tuple[np.ndarray, float, Optional[int]]]:
        period = 1.0 / self.rate_hz
        while not self._stopped:
            t0 = time.perf_counter()
            data = self._datasets[self._scenario]
            vec = data[self._idx % len(data)]
            self._idx += 1
            yield vec, time.time(), -48
            sleep_for = period - (time.perf_counter() - t0)
            if sleep_for > 0:
                time.sleep(sleep_for)

    def close(self) -> None:
        self._stopped = True


class SyntheticDemoSource(BaseCSISource):
    """
    Donanım bağlı değilken tüm özellikleri (kalibrasyon, sabit varlık + 16 BPM nefes dalgası,
    hafif hareket, yoğun hareket, ani düşme) gerçekçi şekilde test etmek için sentetik CSI üretici.
    """

    source_name = "sim"

    def __init__(self, rate_hz: float = 80.0, breathing_bpm: float = 16.0) -> None:
        self.rate_hz = rate_hz
        self.breathing_bpm = breathing_bpm
        self._scenario = "bos"
        self._fall_start_ts: Optional[float] = None
        self._stopped = False

        rng = np.random.default_rng(42)
        x = np.linspace(0, 2 * np.pi, 52)
        base = 1.0 + 0.25 * np.sin(x * 1.4) + 0.12 * np.cos(x * 3.1) + rng.normal(0, 0.03, 52)
        self._base_empty = base / np.linalg.norm(base)

        # İnsan vücudunun sabitken oluşturduğu kanal bozulması (multipath gölgeleme)
        body_perturbation = 0.035 * np.sin(x * 2.2 + 0.8) - 0.025 * np.cos(x * 4.0)
        static = self._base_empty + body_perturbation
        self._base_static = static / np.linalg.norm(static)

        # Solunuma en hassas alt taşıyıcı ağırlıkları
        self._breath_weights = np.abs(np.sin(x * 1.7 + 0.4))
        self._rng = np.random.default_rng()

    def set_scenario(self, scenario: str) -> bool:
        allowed = {"bos", "sabit_varlik", "hafif_hareket", "yogun_hareket", "dusme"}
        if scenario not in allowed:
            return False
        self._scenario = scenario
        if scenario == "dusme":
            self._fall_start_ts = time.time()
        else:
            self._fall_start_ts = None
        return True

    def get_scenario(self) -> Optional[str]:
        return self._scenario

    def stream(self) -> Iterator[Tuple[np.ndarray, float, Optional[int]]]:
        period = 1.0 / self.rate_hz
        t_start = time.time()
        breath_freq = self.breathing_bpm / 60.0

        while not self._stopped:
            t0 = time.perf_counter()
            now = time.time()
            t = now - t_start
            sc = self._scenario

            if sc == "bos":
                vec = self._base_empty + self._rng.normal(0, 0.0035, 52)
                rssi = -46
            elif sc == "sabit_varlik":
                # 16 BPM gerçekçi göğüs kafesi solunum salınımı
                breath_wave = 0.0045 * np.sin(2.0 * np.pi * breath_freq * t) * self._breath_weights
                vec = self._base_static + breath_wave + self._rng.normal(0, 0.0036, 52)
                rssi = -51
            elif sc == "hafif_hareket":
                sway = 0.011 * np.sin(2.0 * np.pi * 1.3 * t) * self._breath_weights
                vec = self._base_static + sway + self._rng.normal(0, 0.0068, 52)
                rssi = -53
            elif sc == "yogun_hareket":
                walk = 0.028 * np.sin(2.0 * np.pi * 2.4 * t + np.linspace(0, 2, 52))
                vec = self._base_static + walk + self._rng.normal(0, 0.016, 52)
                rssi = -57
            elif sc == "dusme":
                # İlk 0.9 sn çok yüksek darbe/düşme, ardından yerde hareketsiz sabit varlık
                dt_fall = now - (self._fall_start_ts or now)
                if dt_fall < 0.9:
                    vec = self._base_static + self._rng.normal(0, 0.036, 52)
                    rssi = -62
                else:
                    breath_wave = 0.0040 * np.sin(2.0 * np.pi * breath_freq * t) * self._breath_weights
                    vec = self._base_static + breath_wave + self._rng.normal(0, 0.0035, 52)
                    rssi = -54
            else:
                vec = self._base_empty + self._rng.normal(0, 0.0035, 52)
                rssi = -46

            vec = np.clip(vec, 1e-4, None)
            vec = vec / np.linalg.norm(vec)
            yield vec, now, rssi

            sleep_for = period - (time.perf_counter() - t0)
            if sleep_for > 0:
                time.sleep(sleep_for)

    def close(self) -> None:
        self._stopped = True
