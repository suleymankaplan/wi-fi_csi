"""
Ortamdan bağımsız (Zero-Shot / Çıkış Geri Sayımlı + 10 sn Kalibrasyonlu) Wi-Fi CSI Algılama Motoru.

Özellikler:
- 5 sn odadan çıkış geri sayımı + 10 sn boş oda kalibrasyonu (temiz referans garantisi)
- Ölü/sıfır alt taşıyıcıları otomatik dışlama + en hassas 20 alt taşıyıcı ile yüksek hareket duyarlılığı
- Hampel (Medyan + MAD) aykırı değer (spike) temizleme
- Yalnızca oda boşken yavaş ortam kayması (drift) adaptasyonu
- 5 kademeli durum sınıflandırma:
  bos | sabit_varlik | hafif_hareket | yogun_hareket | dusme_uyarisi
- Canlı RF Parmak İzi karşılaştırması (Boş Oda Referansı vs Anlık 52 Alt Taşıyıcı)
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Deque, Dict, List, Optional

import numpy as np


STATE_LABELS_TR = {
    "kalibre_edilmedi": "KALİBRASYON BEKLENİYOR",
    "geri_sayim": "ODADAN ÇIKIN...",
    "kalibrasyon": "KALİBRE EDİLİYOR...",
    "bos": "ODA BOŞ",
    "sabit_varlik": "SABİT VARLIK",
    "hafif_hareket": "HAFİF HAREKET",
    "yogun_hareket": "YOĞUN HAREKET",
    "dusme_uyarisi": "OLASI DÜŞME / ANİ DARBE!",
}


@dataclass
class EngineConfig:
    window_size: int = 30                  # Daha hızlı tepki (~0.3 sn @ 90Hz)
    predict_every: int = 6                 # Saniyede ~15 güncelleme
    vote_window: int = 4                   # Hızlı ama kararlı oylama
    hampel_window: int = 7                 # Anlık RF sıçrama temizleme
    hampel_sigma: float = 3.5              # MAD çarpanı
    top_k_subcarriers: int = 20            # En duyarlı K alt taşıyıcı ile hareket skoru
    calibration_countdown_sec: float = 5.0 # Kalibrasyon öncesi odadan çıkış süresi
    calibration_seconds: float = 10.0      # Boş oda ölçüm süresi
    min_calibration_packets: int = 80      # Geçerli kalibrasyon için minimum paket
    drift_alpha: float = 0.005             # Yalnızca BOŞ durumda referans güncelleme katsayısı
    fall_hold_seconds: float = 6.0         # Düşme uyarısının ekranda aktif kalma süresi
    energy_empty_timeout_sec: float = 15.0 # Enerji tasarrufu için boş kalma eşiği
    calibration_file: str = "calibration_profile.json"


@dataclass
class CalibrationProfile:
    ref_profile: List[float]
    active_mask: List[bool]
    motion_baseline_mean: float
    motion_baseline_std: float
    motion_baseline_p95: float
    profile_diff_mean: float
    profile_diff_std: float
    profile_diff_p95: float
    light_motion_thresh: float
    heavy_motion_thresh: float
    fall_spike_thresh: float
    presence_thresh: float
    sample_rate_hz: float
    calibrated_at: float = field(default_factory=time.time)
    packet_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CalibrationProfile":
        if "active_mask" not in data:
            ref = data.get("ref_profile", [])
            data["active_mask"] = [v > 0.015 for v in ref] if len(ref) == 52 else [True] * 52
        return cls(**data)


class CSISensingEngine:
    """Ortamdan bağımsız canlı Wi-Fi CSI algılama motoru."""

    def __init__(self, config: Optional[EngineConfig] = None) -> None:
        self.cfg = config or EngineConfig()

        # Tamponlar
        self._raw_hampel_buf: Deque[np.ndarray] = deque(maxlen=self.cfg.hampel_window)
        self._csi_window: Deque[np.ndarray] = deque(maxlen=self.cfg.window_size)
        self._pred_history: Deque[str] = deque(maxlen=self.cfg.vote_window)
        self._timestamps: Deque[float] = deque(maxlen=200)

        # Kalibrasyon durumu (önce geri sayım -> sonra ölçüm)
        self._countdown_active: bool = False
        self._countdown_end_ts: float = 0.0
        self._calibrating: bool = False
        self._cal_start_ts: float = 0.0
        self._cal_duration: float = self.cfg.calibration_seconds
        self._cal_packets: List[np.ndarray] = []
        self._cal_timestamps: List[float] = []
        self.profile: Optional[CalibrationProfile] = None
        self._ref_vec: Optional[np.ndarray] = None
        self._active_mask: np.ndarray = np.ones(52, dtype=bool)

        # Durum & Düşme tespiti makinesi
        self._packet_count: int = 0
        self._current_state: str = "kalibre_edilmedi"
        self._state_since: float = time.time()
        self._last_rssi: Optional[int] = None
        self._last_motion_score: float = 0.0
        self._last_profile_diff: float = 0.0
        self._last_current_profile: Optional[np.ndarray] = None
        self._smooth_motion: Optional[float] = None
        self._smooth_diff: Optional[float] = None
        self._last_packet_rate: float = 0.0

        # Düşme tespiti (ani yüksek darbe -> ardından hareketsizlik)
        self._impact_ts: Optional[float] = None
        self._impact_start_ts: Optional[float] = None
        self._impact_peak: float = 0.0
        self._still_after_impact_count: int = 0
        self._fall_alert_until: float = 0.0

        # Akıllı enerji tasarrufu durumu
        self._empty_since: Optional[float] = None
        self._energy_lights_on: bool = False

        # Önceden kaydedilmiş kalibrasyon varsa yükle
        self.load_calibration()

    # ------------------------------------------------------------------
    # Kalibrasyon Yönetimi
    # ------------------------------------------------------------------
    def start_calibration(self, duration: Optional[float] = None, countdown: Optional[float] = None) -> None:
        """
        Yeni ortam için boş oda kalibrasyonunu başlatır.
        Varsayılan olarak önce 5 sn odadan çıkış geri sayımı yapar, ardından ölçer.
        """
        now = time.time()
        self._cal_duration = float(duration if duration is not None else self.cfg.calibration_seconds)
        cd = float(countdown if countdown is not None else self.cfg.calibration_countdown_sec)

        self._cal_packets.clear()
        self._cal_timestamps.clear()
        self._raw_hampel_buf.clear()
        self._csi_window.clear()
        self._pred_history.clear()
        self._impact_ts = None
        self._impact_start_ts = None
        self._fall_alert_until = 0.0
        self._smooth_motion = None
        self._smooth_diff = None

        if cd > 0.1:
            self._countdown_active = True
            self._countdown_end_ts = now + cd
            self._calibrating = False
            self._set_state("geri_sayim", now)
        else:
            self._countdown_active = False
            self._calibrating = True
            self._cal_start_ts = now
            self._set_state("kalibrasyon", now)

    def clear_fall_alert(self) -> None:
        """Düşme uyarısını manuel olarak sıfırlar."""
        self._fall_alert_until = 0.0
        self._impact_ts = None
        self._impact_start_ts = None
        self._still_after_impact_count = 0

    def save_calibration(self) -> None:
        if self.profile is None:
            return
        try:
            with open(self.cfg.calibration_file, "w", encoding="utf-8") as f:
                json.dump(self.profile.to_dict(), f, indent=2)
        except OSError:
            pass

    def load_calibration(self) -> bool:
        if not os.path.isfile(self.cfg.calibration_file):
            return False
        try:
            with open(self.cfg.calibration_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            prof = CalibrationProfile.from_dict(data)
            if len(prof.ref_profile) != 52:
                return False
            self.profile = prof
            self._ref_vec = np.array(prof.ref_profile, dtype=np.float64)
            self._active_mask = np.array(prof.active_mask, dtype=bool)
            if int(np.sum(self._active_mask)) < 10:
                self._active_mask = np.ones(52, dtype=bool)
            self._set_state("bos", time.time())
            return True
        except Exception:
            return False

    def _compute_motion_score(self, win: np.ndarray, active_mask: np.ndarray) -> float:
        """
        Ölü/sıfır alt taşıyıcıları dışlar ve en yüksek değişim gösteren
        top-K alt taşıyıcının standart sapma ortalamasını hesaplar.
        Bu sayede hızlı el/kol hareketi ve uzaktaki yürüyüş çok daha net yakalanır.
        """
        stds = np.std(win[:, active_mask], axis=0)
        k = min(self.cfg.top_k_subcarriers, stds.size)
        if k <= 0:
            return 0.0
        top_stds = np.partition(stds, -k)[-k:]
        return float(np.mean(top_stds)) * 1000.0

    def _compute_profile_diff(self, current_profile: np.ndarray, ref_vec: np.ndarray, active_mask: np.ndarray) -> float:
        diff = current_profile[active_mask] - ref_vec[active_mask]
        return float(np.linalg.norm(diff)) * 100.0

    def _finish_calibration(self, now: float) -> Dict[str, Any]:
        self._calibrating = False
        n = len(self._cal_packets)
        if n < self.cfg.min_calibration_packets:
            self._set_state("kalibre_edilmedi", now)
            return self._build_snapshot(
                now,
                vec=self._cal_packets[-1] if n > 0 else np.zeros(52),
                event="calibration_failed",
                note=f"Yetersiz paket ({n}/{self.cfg.min_calibration_packets}). ESP32 bağlantısını kontrol edin.",
            )

        mat = np.array(self._cal_packets, dtype=np.float64)
        ref_vec = np.median(mat, axis=0)

        # Sıfır/ölü koruma alt taşıyıcılarını otomatik tespit edip dışla
        active_mask = ref_vec > 0.015
        if int(np.sum(active_mask)) < 15:
            active_mask = np.ones(52, dtype=bool)

        win_size = min(self.cfg.window_size, max(10, n // 3))
        step = max(1, win_size // 4)
        m_scores: List[float] = []
        p_diffs: List[float] = []

        for i in range(0, n - win_size + 1, step):
            w = mat[i : i + win_size]
            m_scores.append(self._compute_motion_score(w, active_mask))
            p_diffs.append(self._compute_profile_diff(np.mean(w, axis=0), ref_vec, active_mask))

        m_arr = np.array(m_scores, dtype=np.float64)
        p_arr = np.array(p_diffs, dtype=np.float64)

        m_mean = float(np.mean(m_arr))
        m_std = float(np.std(m_arr))
        m_p95 = float(np.percentile(m_arr, 95))

        p_mean = float(np.mean(p_arr))
        p_std = float(np.std(p_arr))
        p_p95 = float(np.percentile(p_arr, 95))

        # Duyarlı ama kararlı dinamik eşikler (Top-20 aktif alt taşıyıcı ölçeğine göre)
        light_motion_thresh = max(m_p95 * 1.35, m_mean + 4.0 * m_std, m_mean + 2.0)
        heavy_motion_thresh = max(light_motion_thresh * 2.15, m_mean + 10.0 * m_std, light_motion_thresh + 9.0)
        fall_spike_thresh = max(heavy_motion_thresh * 1.60, heavy_motion_thresh + 12.0)
        presence_thresh = max(p_p95 * 2.4, p_mean + 5.5 * p_std, p_mean + 2.5)

        dt = (self._cal_timestamps[-1] - self._cal_timestamps[0]) if len(self._cal_timestamps) > 1 else 1.0
        hz = n / dt if dt > 0 else 50.0

        self.profile = CalibrationProfile(
            ref_profile=[round(float(x), 6) for x in ref_vec],
            active_mask=[bool(b) for b in active_mask],
            motion_baseline_mean=round(m_mean, 3),
            motion_baseline_std=round(m_std, 3),
            motion_baseline_p95=round(m_p95, 3),
            profile_diff_mean=round(p_mean, 3),
            profile_diff_std=round(p_std, 3),
            profile_diff_p95=round(p_p95, 3),
            light_motion_thresh=round(light_motion_thresh, 2),
            heavy_motion_thresh=round(heavy_motion_thresh, 2),
            fall_spike_thresh=round(fall_spike_thresh, 2),
            presence_thresh=round(presence_thresh, 2),
            sample_rate_hz=round(hz, 1),
            calibrated_at=now,
            packet_count=n,
        )
        self._ref_vec = ref_vec.copy()
        self._active_mask = active_mask.copy()
        self.save_calibration()
        self._set_state("bos", now)
        self._empty_since = now

        return self._build_snapshot(
            now,
            vec=mat[-1],
            event="calibration_complete",
            note=f"Kalibrasyon tamamlandı ({n} paket, {int(np.sum(active_mask))}/52 aktif kanal, {hz:.1f} Hz).",
        )

    # ------------------------------------------------------------------
    # Sinyal İşleme Yardımcıları
    # ------------------------------------------------------------------
    def _hampel_filter(self, vec: np.ndarray) -> np.ndarray:
        """Anlık RF sıçrama/iğne gürültülerini (outlier) medyan+MAD ile temizler."""
        self._raw_hampel_buf.append(vec)
        if len(self._raw_hampel_buf) < 5:
            return vec

        hist = np.array(self._raw_hampel_buf, dtype=np.float64)
        med = np.median(hist, axis=0)
        mad = np.median(np.abs(hist - med), axis=0)
        sigma = 1.4826 * mad + 1e-6
        outlier_mask = np.abs(vec - med) > (self.cfg.hampel_sigma * sigma)
        if np.any(outlier_mask):
            cleaned = vec.copy()
            cleaned[outlier_mask] = med[outlier_mask]
            return cleaned
        return vec

    def _estimate_sample_rate(self) -> float:
        if len(self._timestamps) < 5:
            return self.profile.sample_rate_hz if self.profile else 60.0
        dt = self._timestamps[-1] - self._timestamps[0]
        if dt <= 0.05:
            return self._last_packet_rate or 60.0
        hz = (len(self._timestamps) - 1) / dt
        self._last_packet_rate = hz
        return hz

    def _set_state(self, new_state: str, now: float) -> bool:
        if new_state != self._current_state:
            self._current_state = new_state
            self._state_since = now
            return True
        return False

    # ------------------------------------------------------------------
    # Ana Paket Besleme Akışı
    # ------------------------------------------------------------------
    def process_packet(
        self,
        vec: np.ndarray,
        timestamp: Optional[float] = None,
        rssi: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        now = float(timestamp if timestamp is not None else time.time())
        self._timestamps.append(now)
        self._last_rssi = rssi
        self._packet_count += 1

        clean_vec = self._hampel_filter(vec)
        self._estimate_sample_rate()

        # 1) Odadan çıkış geri sayımı aktifse bekle
        if self._countdown_active:
            remaining = self._countdown_end_ts - now
            if remaining <= 0:
                self._countdown_active = False
                self._calibrating = True
                self._cal_start_ts = now
                self._cal_packets.clear()
                self._cal_timestamps.clear()
                self._set_state("kalibrasyon", now)
            elif self._packet_count % self.cfg.predict_every == 0:
                return self._build_snapshot(now, vec=clean_vec, countdown_remaining=remaining)
            return None

        # 2) Boş oda kalibrasyonu aktifse paketleri topla
        if self._calibrating:
            self._cal_packets.append(clean_vec)
            self._cal_timestamps.append(now)
            elapsed = now - self._cal_start_ts
            if elapsed >= self._cal_duration:
                return self._finish_calibration(now)
            if self._packet_count % self.cfg.predict_every == 0:
                progress = min(99.0, (elapsed / max(0.1, self._cal_duration)) * 100.0)
                return self._build_snapshot(now, vec=clean_vec, calibration_progress=progress)
            return None

        # 3) Henüz kalibre edilmediyse sadece canlı ısı haritası gönder
        if self.profile is None or self._ref_vec is None:
            if self._packet_count % self.cfg.predict_every == 0:
                return self._build_snapshot(now, vec=clean_vec)
            return None

        # 4) Kayan pencere güncellemesi
        self._csi_window.append(clean_vec)
        if len(self._csi_window) < self.cfg.window_size:
            return None

        if self._packet_count % self.cfg.predict_every != 0:
            return None

        win = np.array(self._csi_window, dtype=np.float64)
        raw_motion = self._compute_motion_score(win, self._active_mask)
        current_profile = np.mean(win, axis=0)
        raw_diff = self._compute_profile_diff(current_profile, self._ref_vec, self._active_mask)
        self._last_current_profile = current_profile

        # Hızlı tepkili EMA yumuşatma (0.50: hızlı el sallama ve yoğun hareketi bastırmaz)
        if self._smooth_motion is None:
            self._smooth_motion = raw_motion
            self._smooth_diff = raw_diff
        else:
            self._smooth_motion = 0.50 * raw_motion + 0.50 * self._smooth_motion
            self._smooth_diff = 0.35 * raw_diff + 0.65 * self._smooth_diff

        motion_score = self._smooth_motion
        profile_diff = self._smooth_diff

        self._last_motion_score = motion_score
        self._last_profile_diff = profile_diff

        prof = self.profile

        # 5) Histerezisli çok seviyeli sınıflandırma
        in_heavy = self._current_state == "yogun_hareket"
        in_light = self._current_state in ("hafif_hareket", "yogun_hareket")
        in_presence = self._current_state != "bos"

        heavy_th = prof.heavy_motion_thresh * (0.82 if in_heavy else 1.0)
        light_th = prof.light_motion_thresh * (0.82 if in_light else 1.0)
        pres_th = prof.presence_thresh * (0.80 if in_presence else 1.0)

        if motion_score > heavy_th or raw_motion > prof.heavy_motion_thresh * 1.15:
            raw_pred = "yogun_hareket"
        elif motion_score > light_th:
            raw_pred = "hafif_hareket"
        elif profile_diff > pres_th:
            raw_pred = "sabit_varlik"
        else:
            raw_pred = "bos"

        # 6) Ani Darbe / Olası Düşme Tespiti:
        # Kısa süreli (<3.0 sn) keskin darbe (> fall_spike_thresh) + ardından hareketsizlik (sabit_varlik)
        if raw_motion > prof.fall_spike_thresh:
            if self._impact_start_ts is None:
                self._impact_start_ts = now
            if (now - self._impact_start_ts) <= 3.0:
                self._impact_ts = now
                self._impact_peak = max(self._impact_peak, raw_motion)
                self._still_after_impact_count = 0
            else:
                self._impact_ts = None
        else:
            if self._impact_start_ts is not None and raw_motion < prof.light_motion_thresh:
                self._impact_start_ts = None
            if self._impact_ts is not None:
                dt_impact = now - self._impact_ts
                if dt_impact > 5.0:
                    self._impact_ts = None
                    self._impact_peak = 0.0
                    self._still_after_impact_count = 0
                elif dt_impact >= 0.8 and raw_pred in ("sabit_varlik", "bos") and raw_motion < prof.light_motion_thresh * 1.1:
                    self._still_after_impact_count += 1
                    if self._still_after_impact_count >= 5:
                        self._fall_alert_until = now + self.cfg.fall_hold_seconds
                        self._impact_ts = None
                        self._impact_start_ts = None
                        self._impact_peak = 0.0
                        self._still_after_impact_count = 0

        # Deterministik çoğunluk oylaması
        self._pred_history.append(raw_pred)
        counts: Dict[str, int] = {}
        for p in self._pred_history:
            counts[p] = counts.get(p, 0) + 1
        max_cnt = max(counts.values())
        if counts.get(self._current_state, 0) == max_cnt:
            voted_state = self._current_state
        else:
            voted_state = raw_pred if counts.get(raw_pred, 0) == max_cnt else max(counts, key=lambda k: counts[k])

        if now < self._fall_alert_until:
            final_state = "dusme_uyarisi"
        else:
            if voted_state != self._current_state and (now - self._state_since) < 0.35:
                final_state = self._current_state
            else:
                final_state = voted_state

        # 7) Yalnızca oda kesin olarak BOŞ iken yavaş drift adaptasyonu
        if (
            final_state == "bos"
            and motion_score < prof.light_motion_thresh * 0.85
            and profile_diff < prof.presence_thresh * 0.70
        ):
            alpha = self.cfg.drift_alpha
            self._ref_vec = (1.0 - alpha) * self._ref_vec + alpha * current_profile

        # 8) Akıllı Enerji Tasarrufu mantığı
        if final_state == "bos":
            if self._empty_since is None:
                self._empty_since = now
            elif (now - self._empty_since) >= self.cfg.energy_empty_timeout_sec:
                self._energy_lights_on = False
        else:
            self._empty_since = None
            self._energy_lights_on = True

        state_changed = self._set_state(final_state, now)
        event = "state_change" if state_changed else None
        return self._build_snapshot(now, vec=clean_vec, event=event)

    def _build_snapshot(
        self,
        now: float,
        vec: np.ndarray,
        calibration_progress: Optional[float] = None,
        countdown_remaining: Optional[float] = None,
        event: Optional[str] = None,
        note: Optional[str] = None,
    ) -> Dict[str, Any]:
        prof = self.profile
        empty_elapsed = (now - self._empty_since) if self._empty_since is not None else 0.0
        energy_countdown = (
            max(0.0, self.cfg.energy_empty_timeout_sec - empty_elapsed)
            if (self._energy_lights_on and self._empty_since is not None)
            else 0.0
        )

        # 0-100% arası normalize hareket şiddeti göstergesi
        intensity_pct = 0.0
        if prof is not None and prof.heavy_motion_thresh > prof.motion_baseline_mean:
            span = max(1.0, prof.fall_spike_thresh - prof.motion_baseline_mean)
            intensity_pct = max(0.0, min(100.0, ((self._last_motion_score - prof.motion_baseline_mean) / span) * 100.0))

        return {
            "timestamp": round(now, 3),
            "state": self._current_state,
            "state_label": STATE_LABELS_TR.get(self._current_state, self._current_state),
            "state_duration_sec": round(now - self._state_since, 1),
            "motion_score": round(self._last_motion_score, 2),
            "profile_diff": round(self._last_profile_diff, 2),
            "intensity_pct": round(intensity_pct, 1),
            "rssi": self._last_rssi,
            "sample_rate_hz": round(self._estimate_sample_rate(), 1),
            "subcarriers": [round(float(x), 4) for x in vec],
            "fingerprint": {
                "ref": [round(float(x), 4) for x in self._ref_vec] if self._ref_vec is not None else None,
                "current": (
                    [round(float(x), 4) for x in self._last_current_profile]
                    if self._last_current_profile is not None
                    else [round(float(x), 4) for x in vec]
                ),
            },
            "thresholds": (
                {
                    "light_motion": prof.light_motion_thresh,
                    "heavy_motion": prof.heavy_motion_thresh,
                    "fall_spike": prof.fall_spike_thresh,
                    "presence": prof.presence_thresh,
                }
                if prof
                else None
            ),
            "calibration": {
                "is_calibrated": prof is not None,
                "countdown_active": self._countdown_active,
                "countdown_remaining": round(countdown_remaining, 1) if countdown_remaining is not None else 0.0,
                "in_progress": self._calibrating,
                "progress_pct": round(calibration_progress, 1) if calibration_progress is not None else (100.0 if prof else 0.0),
                "packet_count": prof.packet_count if prof else len(self._cal_packets),
                "active_subcarriers": int(np.sum(self._active_mask)),
            },
            "energy": {
                "lights_on": self._energy_lights_on,
                "empty_countdown_sec": round(energy_countdown, 1),
                "timeout_sec": self.cfg.energy_empty_timeout_sec,
            },
            "event": event,
            "note": note,
        }
