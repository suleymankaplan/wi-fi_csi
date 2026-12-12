import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

DATA_DIR = "veriler"
WINDOW = 40  # 40 paketlik pencere (~0.5 saniye)
STEP = 20    # %50 örtüşme (overlap)

files = glob.glob(os.path.join(DATA_DIR, "*.csv"))
if not files:
    print("Hata: 'veriler' klasöründe CSV dosyası bulunamadı!")
    exit()

results = {}

print("=== VERİ SETİ KALİTE RAPORU ===\n")
for f in files:
    df = pd.read_csv(f)
    label = os.path.basename(f).replace(".csv", "")
    sc_cols = [c for c in df.columns if c.startswith("sc_")]

    # 1. Temel kontroller
    total_rows = len(df)
    nan_count = df[sc_cols].isna().sum().sum()
    duration = df["timestamp"].iloc[-1] - df["timestamp"].iloc[0] if total_rows > 1 else 0
    hz = total_rows / duration if duration > 0 else 0

    # 2. Kayan pencere ile hareket skoru (std) çıkarımı
    data = df[sc_cols].values
    scores = []
    for i in range(0, len(data) - WINDOW, STEP):
        win = data[i : i + WINDOW]
        score = float(np.mean(np.std(win, axis=0))) * 1000.0
        scores.append(score)

    results[label] = scores
    print(f"[{label.upper()}]")
    print(f"  Satır sayısı   : {total_rows} ({duration:.1f} sn -> ~{hz:.1f} paket/sn)")
    print(f"  Bozuk (NaN)    : {nan_count}")
    print(f"  Pencere sayısı : {len(scores)}")
    print(f"  Skor Ortalaması: {np.mean(scores):.2f} (Min: {np.min(scores):.2f}, Maks: {np.max(scores):.2f})\n")

# 3. Görsel ayrıştırılabilirlik grafiği
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
fig.suptitle("Veri Seti Ayrıştırılabilirlik Analizi")

for label, scores in results.items():
    ax1.hist(scores, bins=25, alpha=0.6, label=label)
ax1.set_title("Hareket Skoru Dağılımı (Histogram)")
ax1.set_xlabel("Pencere Hareket Skoru (Std x1000)")
ax1.set_ylabel("Pencere Sayısı")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.boxplot(results.values(), tick_labels=results.keys())
ax2.set_title("Sınıfların Kutu Grafiği (Boxplot)")
ax2.set_ylabel("Pencere Hareket Skoru")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()