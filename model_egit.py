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

X, y = [], []

# Sadece 'bos' ve 'sabit_varlik' dosyalarını eğit
for label in ["bos", "sabit_varlik"]:
    filepath = os.path.join(DATA_DIR, f"{label}.csv")
    df = pd.read_csv(filepath)
    sc_cols = [c for c in df.columns if c.startswith("sc_")]
    data = df[sc_cols].values

    for i in range(0, len(data) - WINDOW, STEP):
        win = data[i : i + WINDOW]
        # 52 alt taşıyıcının pencere ortalaması (RF parmak izi)
        X.append(np.mean(win, axis=0))
        y.append(label)

X = np.array(X)
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"=== SABİT VARLIK MODELİ (BOŞ vs SABİT) ===")
print(f"Doğruluk: %{accuracy_score(y_test, y_pred) * 100:.2f}\n")
print(classification_report(y_test, y_pred))

joblib.dump(model, "csi_sabit_model.pkl")
print("Model 'csi_sabit_model.pkl' olarak kaydedildi.")