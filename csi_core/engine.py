"""
Ortamdan bağımsız (Zero-Shot / 10 sn Kalibrasyonlu) Wi-Fi CSI Algılama Motoru.

Özellikler:
- Hampel (Medyan + MAD) aykırı değer (spike) temizleme
- 10 saniyelik boş oda kalibrasyonu ile otomatik dinamik eşik hesaplama
- Yalnızca oda boşken yavaş ortam kayması (drift) adaptasyonu
- 5 kademeli durum sınıflandırma:
  bos | sabit_varlik | hafif_hareket | yogun_hareket | dusme_uyarisi
- Sabit varlık sırasında 0.15-0.50 Hz bant geçiren filtre + FFT ile solunum (BPM) tahmini
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, detrend, filtfilt


STATE_LABELS_TR = {
    "kalibre_edilmedi": "KALİBRASYON BEKLENİYOR",
    "kalibrasyon": "KALİBRE EDİLİYOR...",
    "bos": "ODA BOŞ",
    "sabit_varlik": "SABİT VARLIK",
    "hafif_hareket": "HAFİF HAREKET",
    "yogun_hareket": "YOĞUN HAREKET",
    "dusme_uyarisi": "OLASI DÜŞME / ANİ DARBE!",
}


@dataclass
class EngineConfig:
    window_size: int = 40                 # Hareket & profil pencere boyutu (~0.5 sn @ 80Hz)
    predict_every: int = 8                # Kaç pakette bir tahmin üretilsin (~10 Hz güncelleme)
    vote_window: int = 5                  # Çoğunluk oylaması penceresi
    hampel_window: int = 9                # Aykırı değer temizleme penceresi
    hampel_sigma: float = 3.5             # MAD çarpanı
    calibration_seconds: float = 10.0     # Kampüste tek tık kalibrasyon süresi
    min_calibration_packets: int = 80     # Geçerli kalibrasyon için minimum paket
    drift_alpha: float = 0.004            # Yalnızca BOŞ durumda referans güncelleme katsayısı
    breathing_window_sec: float = 12.0    # Solunum FFT penceresi (saniye)
    breathing_min_sec: float = 7.0        # Solunum tahmini için minimum sakin süre
    fall_hold_seconds: float = 6.0        # Düşme uyarısının ekranda aktif kalma süresi
    energy_empty_timeout_sec: float = 15.0  # Enerji tasarrufu için boş kalma eşiği
    calibration_file: str = "calibration_profile.json"


@dataclass
class CalibrationProfile:
    ref_profile: List[float]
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

        # Solunum analizi için uzun tampon (en fazla 15 sn @ ~100Hz = 1500 paket)
        self._breath_buf: Deque[np.ndarray] = deque(maxlen=1500)
        self._breath_ts: Deque[float] = deque(maxlen=1500)
        self._last_breath_calc: float = 0.0
        self._breathing_bpm: Optional[float] = None
        self._breathing_confidence: float = 0.0
        self._breathing_wave: List[float] = []

        # Kalibrasyon durumu
        self._calibrating: bool = False
        self._cal_start_ts: float = 0.0
        self._cal_duration: float = self.cfg.calibration_seconds
        self._cal_packets: List[np.ndarray] = []
        self._cal_timestamps: List[float] = []
        self.profile: Optional[CalibrationProfile] = None
        self._ref_vec: Optional[np.ndarray] = None

        # Durum & Düşme tespiti makinesi
        self._packet_count: int = 0
        self._current_state: str = "kalibre_edilmedi"
        self._state_since: float = time.time()
        self._last_rssi: Optional[int] = None
        self._last_motion_score: float = 0.0
        self._last_profile_diff: float = 0.0
        self._last_packet_rate: float = 0.0

        # Düşme tespiti (ani yüksek darbe -> ardından hareketsizlik + varlık)
        self._impact_ts: Optional[float] = None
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
    def start_calibration(self, duration: Optional[float] = None) -> None:
        """Yeni ortam için boş oda kalibrasyonunu başlatır."""
        self._calibrating = True
        self._cal_start_ts = time.time()
        self._cal_duration = float(duration if duration is not None else self.cfg.calibration_seconds)
        self._cal_packets.clear()
        self._cal_timestamps.clear()
        self._raw_hampel_buf.clear()
        self._csi_window.clear()
        self._pred_history.clear()
        self._breath_buf.clear()
        self._breath_ts.clear()
        self._impact_ts = None
        self._fall_alert_until = 0.0
        self._set_state("kalibrasyon", self._cal_start_ts)

    def clear_fall_alert(self) -> None:
        """Düşme uyarısını manuel olarak sıfırlar."""
        self._fall_alert_until = 0.0
        self._impact_ts = None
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
            self._set_state("bos", time.time())
            return True
        except Exception:
            return False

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
        # Aykırı paketlerden etkilenmemek için medyan tabanlı referans profil
        ref_vec = np.median(mat, axis=0)

        # Kalibrasyon sırasında kayan pencere ile taban hareket & profil farkı dağılımını ölç
        win_size = min(self.cfg.window_size, max(10, n // 3))
        step = max(1, win_size // 4)
        m_scores: List[float] = []
        p_diffs: List[float] = []

        for i in range(0, n - win_size + 1, step):
            w = mat[i : i + win_size]
            m_scores.append(float(np.mean(np.std(w, axis=0))) * 1000.0)
            p_diffs.append(float(np.linalg.norm(np.mean(w, axis=0) - ref_vec)) * 100.0)

        m_arr = np.array(m_scores, dtype=np.float64)
        p_arr = np.array(p_diffs, dtype=np.float64)

        m_mean = float(np.mean(m_arr))
        m_std = float(np.std(m_arr))
        m_p95 = float(np.percentile(m_arr, 95))

        p_mean = float(np.mean(p_arr))
        p_std = float(np.std(p_arr))
        p_p95 = float(np.percentile(p_arr, 95))

        # Ortamın kendi gürültü tabanına göre dinamik eşikler (Kampüs / Ev bağımsız!)
        light_motion_thresh = max(m_p95 * 1.35, m_mean + 4.0 * m_std, m_mean + 1.2)
        heavy_motion_thresh = max(light_motion_thresh * 2.0, m_mean + 9.0 * m_std, light_motion_thresh + 3.5)
        fall_spike_thresh = max(heavy_motion_thresh * 1.85, heavy_motion_thresh + 7.5)
        presence_thresh = max(p_p95 * 2.2, p_mean + 5.0 * p_std, p_mean + 1.8)

        dt = (self._cal_timestamps[-1] - self._cal_timestamps[0]) if len(self._cal_timestamps) > 1 else 1.0
        hz = n / dt if dt > 0 else 50.0

        self.profile = CalibrationProfile(
            ref_profile=[round(float(x), 6) for x in ref_vec],
            motion_baseline_mean=round(m_mean, 3),
            motion_baseline_std=round(m_std, 3),
            motion_baseline_p95=round(m_p95, 3),
            profile_diff_mean=round(p_mean, 3),
            profile_diff_std=round(p_std, 3),
            profile_diff_p95=round(p_p95, 3),
            light_motion_thresh=round(light_motion_thresh, 3),
            heavy_motion_thresh=round(heavy_motion_thresh, 3),
            fall_spike_thresh=round(fall_spike_thresh, 3),
            presence_thresh=round(presence_thresh, 3),
            sample_rate_hz=round(hz, 1),
            calibrated_at=now,
            packet_count=n,
        )
        self._ref_vec = ref_vec.copy()
        self.save_calibration()
        self._set_state("bos", now)
        self._empty_since = now

        return self._build_snapshot(
            now,
            vec=mat[-1],
            event="calibration_complete",
            note=f"Kalibrasyon tamamlandı ({n} paket, {hz:.1f} Hz). Dinamik eşikler güncellendi.",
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

    def _estimate_breathing(self, now: float, fs: float) -> None:
        """
        Sabit varlık sırasında 0.15-0.50 Hz (9-30 BPM) solunum bandında
        baskın frekansı ve nefes dalga formunu tahmin eder.
        """
        if now - self._last_breath_calc < 0.5:
            return
        self._last_breath_calc = now

        if len(self._breath_ts) < 60 or fs < 10.0:
            self._breathing_bpm = None
            self._breathing_confidence = 0.0
            self._breathing_wave = []
            return

        duration = self._breath_ts[-1] - self._breath_ts[0]
        if duration < self.cfg.breathing_min_sec:
            self._breathing_bpm = None
            self._breathing_confidence = 0.0
            return

        # Son breathing_window_sec saniyeyi seç
        cutoff = self._breath_ts[-1] - self.cfg.breathing_window_sec
        ts_arr = np.array(self._breath_ts, dtype=np.float64)
        start_idx = int(np.searchsorted(ts_arr, cutoff))
        mat = np.array(list(self._breath_buf)[start_idx:], dtype=np.float64)
        ts_seg = ts_arr[start_idx:]

        if len(mat) < 60 or (ts_seg[-1] - ts_seg[0]) < self.cfg.breathing_min_sec:
            return

        # Düzgün örnekleme (uniform resampling) - ESP32 paket jitter'ını düzeltir
        target_fs = 20.0
        n_uniform = int((ts_seg[-1] - ts_seg[0]) * target_fs)
        if n_uniform < 100:
            return
        t_uniform = np.linspace(ts_seg[0], ts_seg[-1], n_uniform)

        # En belirgin değişime sahip üst 12 alt taşıyıcıyı seç
        sc_stds = np.std(mat, axis=0)
        top_k = np.argsort(sc_stds)[-12:]
        sub_mat = np.column_stack([np.interp(t_uniform, ts_seg, mat[:, idx]) for idx in top_k])

        # Detrend + 4. derece Butterworth bant geçiren filtre (0.15 - 0.50 Hz = 9 - 30 BPM)
        sub_mat = detrend(sub_mat, axis=0)
        nyq = 0.5 * target_fs
        low = 0.15 / nyq
        high = 0.50 / nyq
        b, a = butter(3, [low, high], btype="band")
        try:
            filtered = filtfilt(b, a, sub_mat, axis=0)
        except ValueError:
            return

        # PCA birinci bileşeni ile tüm alt taşıyıcıların ortak solunum dalgasını çıkar
        try:
            u, s, _ = np.linalg.svd(filtered, full_matrices=False)
            breath_signal = u[:, 0] * s[0]
        except np.linalg.LinAlgError:
            breath_signal = np.mean(filtered, axis=1)

        # Hanning penceresi + sıfır dolgulu FFT (yüksek frekans çözünürlüğü)
        win = np.hanning(len(breath_signal))
        n_fft = max(1024, 1 << (len(breath_signal) - 1).bit_length() + 2)
        spectrum = np.abs(np.fft.rfft(breath_signal * win, n=n_fft)) ** 2
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / target_fs)

        band_mask = (freqs >= 0.15) & (freqs <= 0.50)
        band_freqs = freqs[band_mask]
        band_power = spectrum[band_mask]

        if band_power.size == 0 or float(np.sum(band_power)) <= 1e-12:
            self._breathing_bpm = None
            self._breathing_confidence = 0.0
            return

        peak_idx = int(np.argmax(band_power))
        peak_freq = float(band_freqs[peak_idx])
        peak_power = float(band_power[peak_idx])

        # Ana tepe lobunu (±0.05 Hz) hariç tutarak gerçek taban gürültüsünü (SNR dB) ölç
        noise_mask = np.abs(band_freqs - peak_freq) > 0.05
        if np.any(noise_mask):
            noise_floor = float(np.median(band_power[noise_mask])) + 1e-12
        else:
            noise_floor = float(np.mean(band_power)) + 1e-12

        snr_db = 10.0 * float(np.log10((peak_power + 1e-12) / noise_floor))

        # Normalize edilmiş son 100 örnek (canlı grafik çizimi için)
        wave_tail = breath_signal[-100:]
        w_max = float(np.max(np.abs(wave_tail))) + 1e-9
        self._breathing_wave = [round(float(v / w_max), 3) for v in wave_tail]

        # 5 dB altı gürültü, 15+ dB güçlü solunum kilidi
        confidence = float(min(100.0, max(0.0, (snr_db - 4.5) * 8.5)))
        self._breathing_confidence = round(confidence, 1)
        if confidence >= 25.0:
            self._breathing_bpm = round(peak_freq * 60.0, 1)
        else:
            self._breathing_bpm = None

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
        """
        Tek bir normalize 52-alt-taşıyıcılı CSI paketini işler.
        Her `predict_every` pakette veya önemli bir olayda snapshot sözlüğü döndürür.
        """
        now = float(timestamp if timestamp is not None else time.time())
        self._timestamps.append(now)
        self._last_rssi = rssi
        self._packet_count += 1

        # 1) Hampel filtresi ile anlık RF sıçramalarını bastır
        clean_vec = self._hampel_filter(vec)
        fs = self._estimate_sample_rate()

        # 2) Kalibrasyon modu aktifse paketleri topla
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

        # 3) Henüz kalibre edilmediyse sadece canlı akış/spektrum gönder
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
        motion_score = float(np.mean(np.std(win, axis=0))) * 1000.0
        current_profile = np.mean(win, axis=0)
        profile_diff = float(np.linalg.norm(current_profile - self._ref_vec)) * 100.0

        self._last_motion_score = motion_score
        self._last_profile_diff = profile_diff

        prof = self.profile

        # 5) Ham pencere sınıflandırması (Histerezisli çok seviyeli)
        if motion_score > prof.heavy_motion_thresh:
            raw_pred = "yogun_hareket"
        elif motion_score > prof.light_motion_thresh:
            raw_pred = "hafif_hareket"
        elif profile_diff > prof.presence_thresh:
            raw_pred = "sabit_varlik"
        else:
            raw_pred = "bos"

        # 6) Ani Darbe / Olası Düşme tespiti (Yüksek sıçrama -> ani hareketsizlik + varlık)
        if motion_score > prof.fall_spike_thresh:
            self._impact_ts = now
            self._impact_peak = max(self._impact_peak, motion_score)
            self._still_after_impact_count = 0
        elif self._impact_ts is not None:
            dt_impact = now - self._impact_ts
            if dt_impact > 5.0:
                self._impact_ts = None
                self._impact_peak = 0.0
                self._still_after_impact_count = 0
            elif dt_impact >= 0.8 and raw_pred == "sabit_varlik":
                self._still_after_impact_count += 1
                if self._still_after_impact_count >= 4:
                    self._fall_alert_until = now + self.cfg.fall_hold_seconds
                    self._impact_ts = None
                    self._impact_peak = 0.0
                    self._still_after_impact_count = 0

        self._pred_history.append(raw_pred)
        voted_state = max(set(self._pred_history), key=list(self._pred_history).count)

        if now < self._fall_alert_until:
            final_state = "dusme_uyarisi"
        else:
            final_state = voted_state

        # 7) KRİTİK DÜZELTME: Yalnızca oda kesin olarak BOŞ iken yavaş drift adaptasyonu yap!
        if (
            final_state == "bos"
            and motion_score < prof.light_motion_thresh * 0.85
            and profile_diff < prof.presence_thresh * 0.70
        ):
            alpha = self.cfg.drift_alpha
            self._ref_vec = (1.0 - alpha) * self._ref_vec + alpha * current_profile

        # 8) Sabit varlıkta solunum analizi tamponunu besle; hareket/boşta sıfırla
        if final_state == "sabit_varlik":
            # Her predict_every yerine tüm temiz vektörü tutmak için son predict_every paketi ekle
            recent = list(self._csi_window)[-self.cfg.predict_every :]
            step_dt = 1.0 / max(10.0, fs)
            for idx, v in enumerate(recent):
                self._breath_buf.append(v)
                self._breath_ts.append(now - (len(recent) - 1 - idx) * step_dt)
            self._estimate_breathing(now, fs)
        else:
            if len(self._breath_buf) > 0:
                self._breath_buf.clear()
                self._breath_ts.clear()
            self._breathing_bpm = None
            self._breathing_confidence = 0.0
            self._breathing_wave = []

        # 9) Akıllı Enerji Tasarrufu mantığı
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

        return {
            "timestamp": round(now, 3),
            "state": self._current_state,
            "state_label": STATE_LABELS_TR.get(self._current_state, self._current_state),
            "state_duration_sec": round(now - self._state_since, 1),
            "motion_score": round(self._last_motion_score, 2),
            "profile_diff": round(self._last_profile_diff, 2),
            "rssi": self._last_rssi,
            "sample_rate_hz": round(self._estimate_sample_rate(), 1),
            "subcarriers": [round(float(x), 4) for x in vec],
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
                "in_progress": self._calibrating,
                "progress_pct": round(calibration_progress, 1) if calibration_progress is not None else (100.0 if prof else 0.0),
                "packet_count": prof.packet_count if prof else len(self._cal_packets),
            },
            "breathing": {
                "bpm": self._breathing_bpm,
                "confidence": self._breathing_confidence,
                "waveform": self._breathing_wave,
                "active": self._current_state == "sabit_varlik",
            },
            "energy": {
                "lights_on": self._energy_lights_on,
                "empty_countdown_sec": round(energy_countdown, 1),
                "timeout_sec": self.cfg.energy_empty_timeout_sec,
            },
            "event": event,
            "note": note,
        }
