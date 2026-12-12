/*
 * Wi-Fi CSI Alıcı (ESP32 #2 - RX)
 * ------------------------------------------------------------------
 * ESP32 #1 (TX) tarafından sabit kanalda gönderilen ESP-NOW paketlerinin
 * CSI (Channel State Information) verisini yakalar ve 921600 baud USB
 * Seri Port üzerinden Raspberry Pi 5'e (veya PC'ye) aktarır.
 *
 * Çıktı formatı, csi_core/parser.py ve mevcut Python scriptleriyle %100 uyumludur:
 *   CSI_DATA,<seq>,<tx_mac>,<rssi>,<channel>,<len>,"[i0,q0,i1,q1,...]"
 *
 * ÖNEMLİ (Kampüs Sunumu İçin):
 *   Kampüste diğer Wi-Fi cihazlarından gelen paketlerin karışmaması için
 *   FILTER_BY_MAC değerini 'true' yapıp TX_MAC dizisine TX kartınızın
 *   MAC adresini mutlaka yazın!
 */

#include <WiFi.h>
#include <esp_wifi.h>

// --- AYARLAR ---
#define WIFI_CHANNEL     6         // TX ile AYNI kanal olmalı!
#define SERIAL_BAUD      921600

// Kampüs gibi yoğun Wi-Fi ortamlarında mutlaka true yapın ve TX MAC adresini girin:
#define FILTER_BY_MAC    false
static const uint8_t TX_MAC[6] = {0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF};

static volatile uint32_t csi_seq = 0;

// Promiscuous callback (CSI'ın promiscuous modda tetiklenmesi için gerekli)
static void promiscuous_rx_cb(void *buf, wifi_promiscuous_pkt_type_t type) {
  (void)buf;
  (void)type;
}

// CSI geri çağrısı: Her alınan Wi-Fi paketinde ham I/Q alt taşıyıcılarını yazar
static void wifi_csi_rx_cb(void *ctx, wifi_csi_info_t *info) {
  (void)ctx;
  if (!info || !info->buf || info->len < 128) {
    return;
  }

  // İsteğe bağlı (kampüste şiddetle önerilen) TX MAC filtresi
  if (FILTER_BY_MAC) {
    if (memcmp(info->mac, TX_MAC, 6) != 0) {
      return;
    }
  }

  uint32_t seq = ++csi_seq;
  int rssi = info->rx_ctrl.rssi;
  int ch = info->rx_ctrl.channel;
  int len = info->len;
  const int8_t *buf = info->buf;

  // Tek seferde hızlı seri çıktı oluştur (921600 baud @ ~80 Hz için güvenli)
  static char line_buf[1024];
  int pos = snprintf(
      line_buf,
      sizeof(line_buf),
      "CSI_DATA,%lu,%02X:%02X:%02X:%02X:%02X:%02X,%d,%d,%d,\"[",
      (unsigned long)seq,
      info->mac[0], info->mac[1], info->mac[2], info->mac[3], info->mac[4], info->mac[5],
      rssi, ch, len);

  int count = len > 128 ? 128 : len;
  for (int i = 0; i < count && pos < (int)sizeof(line_buf) - 10; i++) {
    pos += snprintf(line_buf + pos, sizeof(line_buf) - pos, (i == 0) ? "%d" : ",%d", (int)buf[i]);
  }
  if (pos < (int)sizeof(line_buf) - 4) {
    line_buf[pos++] = ']';
    line_buf[pos++] = '"';
    line_buf[pos++] = '\n';
    line_buf[pos] = '\0';
    Serial.write(reinterpret_cast<const uint8_t*>(line_buf), pos);
  }
}

void setup() {
  Serial.begin(SERIAL_BAUD);
  delay(500);

  WiFi.mode(WIFI_STA);
  WiFi.disconnect(false, true);

  esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20);
  esp_wifi_set_channel(WIFI_CHANNEL, WIFI_SECOND_CHAN_NONE);
  esp_wifi_set_ps(WIFI_PS_NONE);

  // Promiscuous modu açarak ESP-NOW broadcast paketlerini dinle
  esp_wifi_set_promiscuous(true);
  esp_wifi_set_promiscuous_rx_cb(&promiscuous_rx_cb);

  wifi_csi_config_t csi_cfg = {};
  csi_cfg.lltf_en = true;
  csi_cfg.htltf_en = true;
  csi_cfg.stbc_htltf2_en = true;
  csi_cfg.ltf_merge_en = true;
  csi_cfg.channel_filter_en = true;
  csi_cfg.manu_scale = false;
  csi_cfg.shift = false;

  ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_cfg));
  ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(&wifi_csi_rx_cb, nullptr));
  ESP_ERROR_CHECK(esp_wifi_set_csi(true));

  Serial.printf("# ESP32 CSI RX HAZIR | Kanal: %d | MAC Filtre: %s\n",
                WIFI_CHANNEL, FILTER_BY_MAC ? "ACIK" : "KAPALI");
}

void loop() {
  delay(1000);
}
