/*
 * Wi-Fi CSI Verici (ESP32 #1 - TX)
 * ------------------------------------------------------------------
 * Kampüs veya ev Wi-Fi ağına ihtiyaç duymadan, sabit Wi-Fi kanalında
 * ESP-NOW üzerinden sabit hızda (varsayılan ~80 Hz) paket yayınlar.
 *
 * Kurulum (Arduino IDE):
 *  - Kart: ESP32 Dev Module
 *  - Yükledikten sonra Seri Monitörü (115200 baud) açıp bu kartın MAC
 *    adresini not alın ve isterseniz esp32_rx.ino içine yazın.
 */

#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>

// --- AYARLAR ---
#define WIFI_CHANNEL     6      // Kampüste daha boşsa 1, 6 veya 11 seçin (RX ile aynı olmalı!)
#define PACKET_RATE_HZ   80     // Saniyede gönderilecek paket sayısı (50 - 100 Hz önerilir)
#define TX_POWER_QUARTER 78     // 78 * 0.25 dBm = 19.5 dBm (sabit maksimum güç)

static uint8_t BROADCAST_ADDR[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

typedef struct __attribute__((packed)) {
  uint32_t magic;
  uint32_t seq;
  uint32_t uptime_ms;
} csi_ping_t;

static csi_ping_t pkt = {0x43534931, 0, 0};
static const uint32_t INTERVAL_US = 1000000UL / PACKET_RATE_HZ;
static uint32_t last_send_us = 0;

void setup() {
  Serial.begin(115200);
  delay(500);

  WiFi.mode(WIFI_STA);
  WiFi.disconnect(false, true);

  // Sabit kanal ve 20 MHz (HT20) bant genişliği
  esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20);
  esp_wifi_set_channel(WIFI_CHANNEL, WIFI_SECOND_CHAN_NONE);
  esp_wifi_set_max_tx_power(TX_POWER_QUARTER);
  esp_wifi_set_ps(WIFI_PS_NONE);  // Güç tasarrufunu kapat (sabit zamanlama için)

  if (esp_now_init() != ESP_OK) {
    Serial.println("[HATA] ESP-NOW başlatılamadı! Yeniden başlatılıyor...");
    delay(2000);
    ESP.restart();
  }

  esp_now_peer_info_t peerInfo = {};
  memcpy(peerInfo.peer_addr, BROADCAST_ADDR, 6);
  peerInfo.channel = WIFI_CHANNEL;
  peerInfo.encrypt = false;

  if (esp_now_add_peer(&peerInfo) != ESP_OK) {
    Serial.println("[HATA] Broadcast peer eklenemedi!");
  }

  Serial.println("\n=== ESP32 CSI TX (VERİCİ) HAZIR ===");
  Serial.print("TX MAC Adresi : ");
  Serial.println(WiFi.macAddress());
  Serial.printf("Wi-Fi Kanalı  : %d (HT20)\n", WIFI_CHANNEL);
  Serial.printf("Paket Hızı    : %d Hz\n", PACKET_RATE_HZ);
  Serial.println("===================================\n");
}

void loop() {
  uint32_t now = micros();
  if ((uint32_t)(now - last_send_us) >= INTERVAL_US) {
    last_send_us = now;
    pkt.seq++;
    pkt.uptime_ms = millis();
    esp_now_send(BROADCAST_ADDR, reinterpret_cast<const uint8_t*>(&pkt), sizeof(pkt));
  }
}
