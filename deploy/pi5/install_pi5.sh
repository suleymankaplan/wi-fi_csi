#!/usr/bin/env bash
# Raspberry Pi 5 (64-bit Raspberry Pi OS) Otomatik Kurulum Scripti
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
CURRENT_USER="$(whoami)"

echo "=== Wi-Fi CSI Raspberry Pi 5 Kurulumu ==="
echo "Proje dizini : $PROJECT_DIR"
echo "Kullanıcı    : $CURRENT_USER"

sudo apt-get update
sudo apt-get install -y python3-venv python3-pip python3-lgpio python3-gpiozero

# Seri port erişimi için kullanıcıyı dialout grubuna ekle
sudo usermod -aG dialout "$CURRENT_USER"

# Sabit /dev/esp32_csi udev kuralını yükle
sudo cp "$PROJECT_DIR/deploy/pi5/99-esp32-csi.rules" /etc/udev/rules.d/
sudo udevadm control --reload-rules
sudo udevadm trigger

# Sanal ortam oluştur (Pi GPIO sistem paketlerini görebilmesi için --system-site-packages)
cd "$PROJECT_DIR"
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

# Systemd servisini mevcut kullanıcı ve dizine göre kur
SERVICE_TMP="/tmp/wifi-csi.service"
sed -e "s|User=pi|User=$CURRENT_USER|g" \
    -e "s|/home/pi/wi-fi_csi|$PROJECT_DIR|g" \
    "$PROJECT_DIR/deploy/pi5/wifi-csi.service" > "$SERVICE_TMP"

sudo cp "$SERVICE_TMP" /etc/systemd/system/wifi-csi.service
rm -f "$SERVICE_TMP"

sudo systemctl daemon-reload
sudo systemctl enable wifi-csi.service
sudo systemctl restart wifi-csi.service

IP_ADDR="$(hostname -I | awk '{print $1}')"
echo ""
echo "=== KURULUM TAMAMLANDI ==="
echo "Canlı Web Paneli : http://${IP_ADDR:-localhost}:8000"
echo "Servis durumu    : sudo systemctl status wifi-csi.service"
echo "Canlı loglar     : journalctl -u wifi-csi.service -f"
echo "NOT: dialout grubu değişikliği için bir kez çıkış-giriş veya reboot önerilir."
