import pandas as pd
import matplotlib.pyplot as plt

bos = pd.read_csv("veriler/bos.csv")
sabit = pd.read_csv("veriler/sabit_varlik.csv")

sc_cols = [f"sc_{i}" for i in range(52)]

plt.figure(figsize=(10, 4.5))
plt.plot(bos[sc_cols].mean().values, label="Boş Oda (Ortalama Profil)", lw=2)
plt.plot(sabit[sc_cols].mean().values, label="Sabit Varlık (Ortalama Profil)", lw=2)
plt.title("Boş Oda vs Sabit Varlık — 52 Alt Taşıyıcı RF Parmak İzi")
plt.xlabel("Alt Taşıyıcı İndeksi (0 - 51)")
plt.ylabel("Normalize Genlik")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()