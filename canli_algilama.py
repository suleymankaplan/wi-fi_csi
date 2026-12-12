import joblib
import serial
import numpy as np
from collections import deque

# --- AYARLAR ---
PORT = "COM3"           # Kendi COM portunla değiştir
BAUD_RATE = 921600
WINDOW = 40
PREDICT_EVERY = 10
VOTE_WINDOW = 5
HAREKET_ESIGI = 5.5     # Sabitken skor 4.5-5.0 civarındaysa bunu 6.0 yapabilirsin

model = joblib.load("csi_sabit_model.pkl")
csi_buffer = deque(maxlen=WINDOW)
pred_history = deque(maxlen=VOTE_WINDOW)

def parse_normalized_csi(line: str):
    if not line.startswith("CSI_DATA"):
        return None
    start = line.find('"[')
    end = line.find(']"')
    if start == -1 or end == -1:
        return None
    try:
        raw = list(map(int, line[start + 2 : end].split(",")))
    except ValueError:
        return None
    if len(raw) < 128:
        return None

    imag = np.array(raw[0::2], dtype=float)
    real = np.array(raw[1::2], dtype=float)
    amp = np.sqrt(imag**2 + real**2)
    active = np.concatenate([amp[6:32], amp[33:59]])

    norm = np.linalg.norm(active)
    if norm == 0:
        return None
    return active / norm

ser = serial.Serial(PORT, BAUD_RATE, timeout=0.1)
ser.reset_input_buffer()
print(f"{PORT} üzerinden 2 aşamalı canlı algılama başladı. Durdurmak için Ctrl+C.\n")

packet_count = 0

try:
    while True:
        raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
        vec = parse_normalized_csi(raw_line)
        if vec is None:
            continue

        csi_buffer.append(vec)
        packet_count += 1

        if len(csi_buffer) == WINDOW and packet_count % PREDICT_EVERY == 0:
            win = np.array(csi_buffer)

            # 1. AŞAMA: Hareket Skoru Kontrolü
            hareket_skoru = float(np.mean(np.std(win, axis=0))) * 1000.0

            if hareket_skoru > HAREKET_ESIGI:
                pred = "hareket"
                confidence = min(99.9, (hareket_skoru / HAREKET_ESIGI) * 70.0)
            else:
                # 2. AŞAMA: Sabit ise Boş mu, Sabit Varlık mı?
                features = np.mean(win, axis=0).reshape(1, -1)
                pred = model.predict(features)[0]
                confidence = float(np.max(model.predict_proba(features)[0])) * 100.0

            pred_history.append(pred)
            final_state = max(set(pred_history), key=pred_history.count)

            if final_state == "bos":
                status = "[        ODA BOŞ        ]"
            elif final_state == "sabit_varlik":
                status = "[  SABİT VARLIK ALGILANDI  ]"
            else:
                status = "[!!! HAREKET ALGILANDI !!!]"

            print(
                f"\r{status:<30} | Skor: {hareket_skoru:5.2f} | Güven: %{confidence:5.1f}",
                end="",
                flush=True,
            )

except KeyboardInterrupt:
    print("\n\nSistem durduruldu.")
finally:
    ser.close()