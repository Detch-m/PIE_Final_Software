#!/usr/bin/env python3
"""
Sends audio to the ESP32's I2S speaker (esp32_mic_stream.ino, port 5007).

The ESP32 plays raw 16-bit mono PCM at its SAMPLE_RATE (16000 Hz). This class
resamples whatever the TTS produces (e.g. 24 kHz float32) to that rate and
sends it in 20 ms UDP packets, paced in real time so the ESP32's buffer
never overflows.
"""
from scipy.signal import butter, sosfilt
from scipy.ndimage import minimum_filter1d, uniform_filter1d
import socket
import time
from math import gcd
from typing import Optional

import numpy as np
from scipy.signal import resample_poly

ESP_SPEAKER_PORT = 5007


class Esp32Speaker:
    TAIL_SECONDS = 0.1  # silence appended so the ESP32's pre-buffer always flushes

    def __init__(self, ip: Optional[str] = None, port: int = ESP_SPEAKER_PORT,
                 esp_rate: int = 16000, chunk_ms: int = 20, lead_ms: int = 150,
                 target_peak: float =0.67, target_rms: float = 0.25):
        self.ip = ip
        self.port = port
        self.esp_rate = esp_rate        # must equal SAMPLE_RATE in the .ino
        self.chunk = int(esp_rate * chunk_ms / 1000)
        self.lead = lead_ms / 1000      # how far ahead of real time we may send
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.next_t = 0.0
        self.target_peak = target_peak
        self.target_rms = target_rms
        
    def _loud_clean(self, a, target_rms=0.15, ceiling=0.90, max_gain=8.0,
        hp_hz=80, hp_order=2):
        sr = self.esp_rate
        a = np.nan_to_num(a).astype(np.float32)
        if len(a) == 0:
            return a

        # 1. high-pass filter (cut rumble the speaker can't reproduce)
        if hp_hz:
            sos = butter(hp_order, hp_hz, "highpass", fs=sr, output="sos")
            a = sosfilt(sos, a).astype(np.float32)

        # 2. RMS over speech only (ignore pauses), then apply capped gain
        peak = float(np.max(np.abs(a)))
        if peak < 1e-4:
            return a
        active = a[np.abs(a) > 0.05 * peak]
        rms = float(np.sqrt(np.mean(active ** 2)))
        gain = min(target_rms / rms, max_gain)
        a = a * gain

        # 3. soft clip
        return (np.tanh(a / ceiling) * ceiling).astype(np.float32)
    def _to_pcm(self, audio, src_rate):
        a = np.asarray(audio)
        if a.ndim > 1:
            a = a.mean(axis=1)
        if a.dtype.kind in "iu":
            a = a.astype(np.float32) / np.iinfo(a.dtype).max
        a = a.astype(np.float32)
        if src_rate != self.esp_rate and len(a):
            g = gcd(int(src_rate), self.esp_rate)
            a = resample_poly(a, self.esp_rate // g, int(src_rate) // g).astype(np.float32)
        
        if len(a):
            a =a
                # --- loudness boost with soft limiting ---
        # if len(a):
        #     peak = float(np.max(np.abs(a)))
        #     if peak > 1e-4:
        #         a = a / peak                     # peak = 1.0
        #     gain = 20.0                           # try 2.0 to 5.0
        #     a = np.tanh(a * gain) / np.tanh(gain)
                # --- loudness: target RMS, then soft limit ---
        # if len(a):
        #     rms = float(np.sqrt(np.mean(a ** 2)))
        #     if rms > 1e-5:
        #         a = a * (self.target_rms / rms)       # bring average level up
        #     a = np.tanh(a * 1.5) / np.tanh(1.5)       # soft limiter, stays within +/-1
        a = np.concatenate([a, np.zeros(int(self.TAIL_SECONDS * self.esp_rate), np.float32)])
        return (np.clip(a, -1.0, 1.0) * 32767).astype("<i2")

    def play(self, audio, src_rate: int):
        """Send `audio` (mono float32 -1..1 or int16). Returns when it has all been
        sent; call wait() to block until it has also finished playing."""
        if not self.ip:
            raise RuntimeError("ESP32 speaker IP is not known yet")
        pcm = self._to_pcm(audio, src_rate)
        now = time.monotonic()
        if self.next_t < now:
            self.next_t = now           # idle gap: restart pacing
        for i in range(0, len(pcm), self.chunk):
            part = pcm[i:i + self.chunk]
            delay = self.next_t - self.lead - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self.sock.sendto(part.tobytes(), (self.ip, self.port))
            self.next_t += len(part) / self.esp_rate

    def wait(self):
        """Block until everything sent so far has been played."""
        delay = self.next_t - time.monotonic()
        if delay > 0:
            time.sleep(delay)
