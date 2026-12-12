import time
import serial
import numpy as np
from collections import deque

# --- AYARLAR ---
PORT = "COM3"           # Kendi COM portunla değiştir
BAUD_RATE = 921600
WINDOW = 40
PREDICT_EVERY = 10
VOTE_WINDOW = 5

HAREKET_ESIGI = 5.5     # Hareket skoru bunun üstündeyse -> HAREKET
SABIT_ESIGI = 4.0       # Profil farkı bunun üstündeyse -> SABİT VARLIK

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

# --- 1. AŞAMA: BOŞ ODA KALİBRASYONU ---
print("Boş oda kalibrasyonu 5 saniye içinde başlayacak. Lütfen ortamdan uzaklaş...")
for i in range(5, 0, -1):
    print(f"  {i}...")
    time.sleep(1)

print(">>> KALİBRASYON BAŞLADI (5 sn boş oda okunuyor) <<<")
ser.reset_input_buffer()
cal_data = []
cal_start = time.time()

while time.time() - cal_start < 5.0:
    raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
    vec = parse_normalized_csi(raw_line)
    if vec is not None:
        cal_data.append(vec)

if len(cal_data) < 50:
    print("Hata: Kalibrasyon için yeterli veri alınamadı!")
    ser.close()
    exit()

# Boş odanın ortalama RF parmak izi
referans_profil = np.mean(np.array(cal_data), axis=0)
print(f">>> KALİBRASYON TAMAMLANDI ({len(cal_data)} paket). Canlı izleme başlıyor...\n")

# --- 2. AŞAMA: CANLI ALGILAMA ---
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

            # 1) Hareket Skoru (Zaman içi dalgalanma)
            hareket_skoru = float(np.mean(np.std(win, axis=0))) * 1000.0

            # 2) Sabit Varlık Skoru (Boş oda profilinden Öklid uzaklığı)
            anlik_profil = np.mean(win, axis=0)
            profil_farki = float(np.linalg.norm(anlik_profil - referans_profil)) * 100.0

            if hareket_skoru > HAREKET_ESIGI:
                pred = "hareket"
            elif profil_farki > SABIT_ESIGI:
                pred = "sabit_varlik"
            else:
                pred = "bos"

            pred_history.append(pred)
            final_state = max(set(pred_history), key=pred_history.count)

            if final_state == "bos":
                status = "[        ODA BOŞ        ]"
                # Yalnızca oda kesin olarak boşken referans profili ortam kaymasına (drift) göre yavaşça güncelle
                referans_profil = 0.995 * referans_profil + 0.005 * anlik_profil
            elif final_state == "sabit_varlik":
                status = "[  SABİT VARLIK ALGILANDI  ]"
            else:
                status = "[!!! HAREKET ALGILANDI !!!]"

            print(
                f"\r{status:<30} | Hareket: {hareket_skoru:5.2f} | Profil Farkı: {profil_farki:5.2f}",
                end="",
                flush=True,
            )

except KeyboardInterrupt:
    print("\n\nSistem durduruldu.")
finally:
    ser.close()