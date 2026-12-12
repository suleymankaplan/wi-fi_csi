import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

DATA_DIR = "veriler"
WINDOW = 40
STEP = 20

X_train_list, X_test_list, y_train_list, y_test_list = [], [], [], []

# Sadece 'bos' ve 'sabit_varlik' dosyalarını eğit
# Örtüşen pencereler arası veri sızıntısını (data leakage) önlemek için zamansal (blok) bölme yapılır
for label in ["bos", "sabit_varlik"]:
    filepath = os.path.join(DATA_DIR, f"{label}.csv")
    df = pd.read_csv(filepath)
    sc_cols = [c for c in df.columns if c.startswith("sc_")]
    data = df[sc_cols].values

    split_idx = int(len(data) * 0.8)
    train_data = data[:split_idx]
    test_data = data[split_idx + WINDOW :]  # Train ve test arası tampon bırak

    for i in range(0, len(train_data) - WINDOW, STEP):
        win = train_data[i : i + WINDOW]
        X_train_list.append(np.mean(win, axis=0))
        y_train_list.append(label)

    for i in range(0, len(test_data) - WINDOW, STEP):
        win = test_data[i : i + WINDOW]
        X_test_list.append(np.mean(win, axis=0))
        y_test_list.append(label)

X_train = np.array(X_train_list)
y_train = np.array(y_train_list)
X_test = np.array(X_test_list)
y_test = np.array(y_test_list)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"=== SABİT VARLIK MODELİ (BOŞ vs SABİT) ===")
print(f"Doğruluk: %{accuracy_score(y_test, y_pred) * 100:.2f}\n")
print(classification_report(y_test, y_pred))

joblib.dump(model, "csi_sabit_model.pkl")
print("Model 'csi_sabit_model.pkl' olarak kaydedildi.")