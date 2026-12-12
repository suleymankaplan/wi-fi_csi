import os
import csv
import time
import serial
import numpy as np

# --- AYARLAR ---
PORT = "COM3"        # Kendi COM portunla değiştir
BAUD_RATE = 921600
DATA_DIR = "veriler"

os.makedirs(DATA_DIR, exist_ok=True)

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
    active = np.concatenate([amp[6:32], amp[33:59]])  # 52 aktif alt taşıyıcı

    norm = np.linalg.norm(active)
    if norm == 0:
        return None
    return active / norm

def main():
    label = input("Etiket adı girin (ör. bos, hareket, sabit_varlik): ").strip().lower()
    duration = int(input("Kaç saniye kayıt alınsın? (ör. 30): ").strip())

    print(f"\n'{label}' kaydı 5 saniye içinde başlayacak. Pozisyonunu al...")
    for i in range(5, 0, -1):
        print(f"  {i}...")
        time.sleep(1)

    filepath = os.path.join(DATA_DIR, f"{label}.csv")
    file_exists = os.path.isfile(filepath)

    ser = serial.Serial(PORT, BAUD_RATE, timeout=0.1)
    ser.reset_input_buffer()  # Eski birikmiş paketleri temizle

    print(f">>> KAYIT BAŞLADI ({duration} sn) <<<")
    start_time = time.time()
    count = 0

    with open(filepath, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            header = ["timestamp", "label"] + [f"sc_{i}" for i in range(52)]
            writer.writerow(header)

        try:
            while time.time() - start_time < duration:
                raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
                vec = parse_normalized_csi(raw_line)
                if vec is not None:
                    row = [round(time.time(), 4), label] + [round(float(x), 6) for x in vec]
                    writer.writerow(row)
                    count += 1
        finally:
            ser.close()

    print(f">>> KAYIT BİTTİ! Toplam {count} paket '{filepath}' dosyasına kaydedildi.")

if __name__ == "__main__":
    main()