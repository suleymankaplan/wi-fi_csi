"""ESP32 CSI seri port verisi ayrıştırıcı (ortak modül)."""

from typing import Optional, Tuple
import numpy as np

ACTIVE_SUBCARRIER_COUNT = 52


def parse_csi_line(line: str) -> Optional[Tuple[np.ndarray, Optional[int]]]:
    """
    ESP32 'CSI_DATA,...,"[i0,q0,...]"' satırını ayrıştırır.

    Returns:
        (normalized_amplitude_52, rssi) veya geçersiz satır ise None.
    """
    if not line or not line.startswith("CSI_DATA"):
        return None

    start = line.find('"[')
    end = line.find(']"')
    if start == -1 or end == -1 or end <= start + 2:
        return None

    # RSSI bilgisini yakalamaya çalış (ESP-IDF formatında genelde 3. sütundur)
    rssi: Optional[int] = None
    header_parts = line[:start].split(",")
    if len(header_parts) >= 4:
        try:
            rssi = int(header_parts[3].strip())
        except ValueError:
            rssi = None

    try:
        raw = np.fromstring(line[start + 2 : end], sep=",", dtype=np.float64)
    except ValueError:
        return None

    if raw.size < 128:
        return None

    imag = raw[0:128:2]
    real = raw[1:128:2]
    amp = np.sqrt(imag * imag + real * real)

    # ESP32 HT20: 64 alt taşıyıcının aktif olan 52'si (DC ve koruma bantları hariç)
    active = np.concatenate([amp[6:32], amp[33:59]])
    norm = float(np.linalg.norm(active))
    if norm <= 1e-9 or not np.isfinite(norm):
        return None

    return active / norm, rssi


def parse_normalized_csi(line: str) -> Optional[np.ndarray]:
    """Geriye dönük uyumluluk için yalnızca 52'lik normalize genlik vektörünü döndürür."""
    parsed = parse_csi_line(line)
    if parsed is None:
        return None
    return parsed[0]
