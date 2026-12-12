import serial
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from collections import deque

# --- AYARLAR ---
PORT = "COM3"        # Kendi COM portunla değiştir
BAUD_RATE = 921600
WINDOW_SIZE = 200    # Grafikte görünecek zaman penceresi
STD_WINDOW = 40      # Hareket hesaplama penceresi (paket sayısı)
SMOOTH_N = 10        # Kırmızı çizgiyi yumuşatma (Moving Average)

# Her paketten sabit 52 aktif alt taşıyıcı alacağız
csi_matrix = deque(maxlen=STD_WINDOW)
score_raw = deque([0.0] * SMOOTH_N, maxlen=SMOOTH_N)
score_smooth = deque([0.0] * WINDOW_SIZE, maxlen=WINDOW_SIZE)
subcarrier_plot = deque([0.0] * WINDOW_SIZE, maxlen=WINDOW_SIZE)

ser = serial.Serial(PORT, BAUD_RATE, timeout=0.1)
print(f"{PORT} dinleniyor... Önce 5 saniye sabit dur, sonra elini ESP32'nin önünden geçir.")

def parse_normalized_csi(line: str):
    """Ham CSI verisinden AGC gürültüsü temizlenmiş (normalize) genlik vektörü döndürür."""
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

    # ESP32'de 64 alt taşıyıcının sadece aktif olan 52'sini seç (0 olan boş kanalları at)
    # 6..31 ve 33..58 arası aktif OFDM alt taşıyıcılarıdır
    active = np.concatenate([amp[6:32], amp[33:59]])

    norm = np.linalg.norm(active)
    if norm == 0:
        return None

    # L2 Normalizasyonu: AGC kazanç sıçramalarını tamamen yok eder
    return active / norm

# Grafik kurulumu
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
fig.suptitle("AGC Temizlenmiş Wi-Fi CSI Hareket Algılama Testi")

line_sub, = ax1.plot(subcarrier_plot, color="#1f77b4", lw=1.5)
ax1.set_ylabel("Örnek Alt Taşıyıcı (Norm)")
ax1.grid(True, alpha=0.3)

line_score, = ax2.plot(score_smooth, color="#d62728", lw=2.0)
ax2.set_ylabel("Temiz Hareket Skoru")
ax2.set_xlabel("Zaman (Paket)")
ax2.grid(True, alpha=0.3)

def update(_frame):
    updated = False
    while ser.in_waiting:
        raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
        vec = parse_normalized_csi(raw_line)
        if vec is not None:
            csi_matrix.append(vec)
            # Üst grafikte tek bir temiz alt taşıyıcıyı (15. kanal) izle
            subcarrier_plot.append(float(vec[15]))

            if len(csi_matrix) == STD_WINDOW:
                mat = np.array(csi_matrix)  # (40, 52) matrisi
                # Her alt taşıyıcının zaman içindeki standart sapmasının ortalaması
                movement = float(np.mean(np.std(mat, axis=0))) * 1000.0
                score_raw.append(movement)
                # Moving average ile anlık iğne gürültülerini yumuşat
                score_smooth.append(float(np.mean(score_raw)))
            updated = True

    if updated:
        line_sub.set_ydata(subcarrier_plot)
        ax1.relim()
        ax1.autoscale_view()

        line_score.set_ydata(score_smooth)
        ax2.set_ylim(0, max(10.0, max(score_smooth) * 1.25))

    return line_sub, line_score

ani = FuncAnimation(fig, update, interval=50, blit=False, cache_frame_data=False)

try:
    plt.tight_layout()
    plt.show()
finally:
    ser.close()
    print("Seri port kapatıldı.")