# 📡 Wi-Fi CSI — Ortamdan Bağımsız Varlık, Hareket ve Solunum Algılama Sistemi

**2× ESP32 (ESP-NOW) + Raspberry Pi 5 (4GB)** kullanarak kamerasız, temassız ve ortamdan bağımsız (10 saniyelik tek tık kalibrasyonlu) **varlık, çok seviyeli hareket, olası düşme ve solunum (BPM) algılama sistemi**.

---

## Sistem Mimarisi

```text
[ESP32 #1: TX]  ~~~ 2.4 GHz ESP-NOW (Sabit Kanal 6, ~80 Hz) ~~~>  [ESP32 #2: RX]
                                                                         │
                                                              USB Serial (921600 baud)
                                                                         ▼
                                                           [Raspberry Pi 5 (4GB) / PC]
                                                           • csi_core: Hampel + Dinamik Kalibrasyon + FFT Solunum
                                                           • server.py: FastAPI + WebSocket Canlı Panel
                                                           • SQLite Olay Geçmişi + Telegram + Pi GPIO
```

## Temel Özellikler

1. **Kampüs / Yeni Ortamdan Bağımsız Dinamik Kalibrasyon:** Tek tıkla 10 saniyede boş oda RF parmak izini ve arka plan gürültüsünü ölçerek tüm eşik değerlerini otomatik hesaplar.
2. **Kampüs Wi-Fi'ından Bağımsız Link:** 2× ESP32 kendi aralarında doğrudan ESP-NOW kullanır; eduroam veya modem gerekmez.
3. **5 Kademeli Algılama:** `Oda Boş` → `Sabit Varlık` → `Hafif Hareket` → `Yoğun Hareket` → `Olası Düşme / Ani Darbe`.
4. **Temassız Solunum (BPM) Analizi:** Sabit varlık sırasında 0.15–0.50 Hz Butterworth bant geçiren filtre + PCA + FFT ile canlı solunum dalgası ve BPM tahmini.
5. **Canlı Web Paneli (Çevrimdışı Çalışır):** 52 alt taşıyıcı CSI ısı haritası (spectrogram), canlı grafikler, olay geçmişi (SQLite), akıllı enerji tasarrufu simülasyonu/GPIO çıkışı ve Telegram güvenlik alarmı.

---

## Hızlı Başlangıç (PC / Windows)

```bash
pip install -r requirements.txt
```

### 1. Donanım olmadan tüm özellikleri test etme (Sentetik Demo)
```bash
python server.py --mode sim --fresh
```
Tarayıcıdan **http://localhost:8000** adresini açın.

### 2. Kayıtlı gerçek ESP32 CSV verileriyle test etme (Replay)
```bash
python server.py --mode replay --fresh
```

### 3. Gerçek ESP32 RX ile canlı çalıştırma
```bash
python server.py --mode serial --port COM3 --fresh
```

---

## ESP32 Kurulumu

1. **ESP32 #1 (Verici):** `firmware/esp32_tx/esp32_tx.ino` dosyasını yükleyin. Seri monitörden (115200 baud) yazdırılan **TX MAC adresini** not alın.
2. **ESP32 #2 (Alıcı):** `firmware/esp32_rx/esp32_rx.ino` içinde kampüs sunumu için `FILTER_BY_MAC` değerini `true` yapıp `TX_MAC` dizisine 1. adımdaki MAC adresini yazın ve yükleyin.
3. ESP32 #2'yi USB ile Raspberry Pi 5'e (veya PC'ye) bağlayın; ESP32 #1'i powerbank veya adaptörle 2–4 metre uzağa yerleştirin.

---

## Raspberry Pi 5 (7/24) Kurulumu

```bash
git clone https://github.com/suleymankaplan/wi-fi_csi.git
cd wi-fi_csi
chmod +x deploy/pi5/install_pi5.sh
./deploy/pi5/install_pi5.sh
```

Kurulum tamamlandığında Pi 5 açılışta otomatik başlar ve yerel ağdan `http://<PI_IP>:8000` adresinden erişilebilir.

- **GPIO Pinleri (Opsiyonel):**
  - `BCM 17`: Güvenlik / Düşme Alarmı LED veya Buzzer
  - `BCM 27`: Akıllı Enerji Tasarrufu Aydınlatma LED veya Röle
