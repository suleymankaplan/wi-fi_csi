"""
Bildirim ve Donanım Çıkış Katmanı:
- Telegram Bot bildirimi (ek kütüphane gerektirmez, urllib kullanır)
- Raspberry Pi 5 opsiyonel GPIO LED / Buzzer / Röle desteği (Windows'ta sessizce pasifleşir)
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.parse
import urllib.request
from typing import Optional


class TelegramNotifier:
    """Güvenlik alarmı ve düşme uyarıları için arka planda çalışan Telegram bildirici."""

    def __init__(
        self,
        bot_token: Optional[str] = None,
        chat_id: Optional[str] = None,
        cooldown_sec: float = 10.0,
    ) -> None:
        self.bot_token = (bot_token or os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()
        self.chat_id = (chat_id or os.getenv("TELEGRAM_CHAT_ID", "")).strip()
        self.cooldown_sec = cooldown_sec
        self._last_sent_ts: float = 0.0

    @property
    def configured(self) -> bool:
        return bool(self.bot_token and self.chat_id)

    def configure(self, bot_token: str, chat_id: str) -> None:
        self.bot_token = bot_token.strip()
        self.chat_id = chat_id.strip()

    def send_async(self, text: str, force: bool = False) -> bool:
        if not self.configured:
            return False
        now = time.time()
        if not force and (now - self._last_sent_ts) < self.cooldown_sec:
            return False
        self._last_sent_ts = now

        def _worker() -> None:
            url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
            payload = urllib.parse.urlencode(
                {"chat_id": self.chat_id, "text": text, "parse_mode": "HTML"}
            ).encode("utf-8")
            try:
                req = urllib.request.Request(url, data=payload, method="POST")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    resp.read()
            except Exception as exc:
                print(f"[Telegram] Gönderim hatası: {exc}")

        threading.Thread(target=_worker, daemon=True).start()
        return True


class PiGPIOController:
    """
    Raspberry Pi 5 GPIO çıkışı (varsa gpiozero kullanır, yoksa zarifçe devre dışı kalır).
    - alarm_pin (varsayılan BCM 17): Güvenlik alarmı veya düşme uyarısı LED/Buzzer
    - light_pin (varsayılan BCM 27): Akıllı enerji tasarrufu aydınlatma LED/Röle
    """

    def __init__(self, alarm_pin: int = 17, light_pin: int = 27) -> None:
        self.available = False
        self._alarm = None
        self._light = None
        try:
            from gpiozero import OutputDevice  # type: ignore

            self._alarm = OutputDevice(alarm_pin, active_high=True, initial_value=False)
            self._light = OutputDevice(light_pin, active_high=True, initial_value=False)
            self.available = True
            print(f"[GPIO] Pi 5 GPIO aktif (Alarm=BCM{alarm_pin}, Aydınlatma=BCM{light_pin})")
        except Exception:
            self.available = False

    def set_outputs(self, alarm_on: bool, light_on: bool) -> None:
        if not self.available:
            return
        try:
            if self._alarm is not None:
                self._alarm.on() if alarm_on else self._alarm.off()
            if self._light is not None:
                self._light.on() if light_on else self._light.off()
        except Exception:
            pass

    def close(self) -> None:
        if not self.available:
            return
        for dev in (self._alarm, self._light):
            try:
                if dev is not None:
                    dev.off()
                    dev.close()
            except Exception:
                pass
