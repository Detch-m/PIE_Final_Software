#!/usr/bin/env python3
"""
Laptop side of the ESP32 + INMP441 UDP microphone.

Receives audio from esp32_mic_stream.ino, plays it through the laptop's
speakers in real time, and optionally saves it to a WAV file.

Install once:
    pip install sounddevice numpy
    (Linux only, also: sudo apt install libportaudio2)

Run:
    python esp32_mic_receiver.py                    # listen live
    python esp32_mic_receiver.py --save take1.wav   # listen + record
    python esp32_mic_receiver.py --no-play --save take1.wav   # record only
    python esp32_mic_receiver.py --list-devices     # pick a different speaker
    python esp32_mic_receiver.py --device Speakers  # laptop speakers (far less delay than Bluetooth)
    python esp32_mic_receiver.py --esp-ip 192.168.1.42   # if broadcasts are blocked

Ctrl+C to stop.

Delay: the status line shows the estimated mic-to-speaker delay. Bluetooth
headphones add roughly 150-250 ms on top that it can't see; for the lowest
delay use the laptop speakers or wired headphones.
"""

import argparse
import socket
import struct
import sys
import threading
import time
import wave
from collections import deque

import numpy as np

PC_PORT = 5005
ESP_PORT = 5006
BEACON = b"ESP32MIC"
AUDIO_MAGIC = b"AUD0"
HEADER = struct.Struct("<4sIHH")  # magic, seq, sample_rate, num_samples
HELLO_INTERVAL = 1.0


def fade(x, up):
    """Fade the start of x in (up=True) or the end of x out, in place."""
    k = min(len(x), JitterBuffer.FADE)
    if up:
        x[:k] = x[:k] * np.linspace(0.0, 1.0, k)
    elif k:
        x[-k:] = x[-k:] * np.linspace(1.0, 0.0, k)
    return x


class JitterBuffer:
    """Sits between the network and the sound card, holding as little audio
    (= delay) as the WiFi timing allows.

    Playback starts once `min_ms` of spare audio is queued. When packets
    arrive late the queue runs dry: playback fades out, waits for `min_ms`
    again and carries on, and the late audio that then arrives stays queued
    as extra cushion. Once the queue hasn't dropped below `min_ms` spare for
    `memory_s` seconds, the cushion that wasn't needed is cut back out, a few
    ms at a time with a short crossfade. So the delay only grows while the
    network is misbehaving, and the slow drift between the ESP32's and the
    laptop's clocks gets absorbed too. The queue never holds more than `max_ms`.
    """

    STEP_S = 0.5      # how often to look for unneeded cushion
    MAX_CUT_MS = 20   # most audio cut out per step
    FADE = 32         # samples of fade / crossfade (2 ms at 16 kHz)

    def __init__(self, sample_rate, min_ms, max_ms, memory_s=5.0):
        self.per_ms = sample_rate / 1000
        self.min_ms = min_ms
        self.max_n = int(max_ms * self.per_ms)
        self.buf = bytearray()
        self.lock = threading.Lock()
        self.playing = False
        self.underruns = 0
        self.cut_ms = 0.0
        # Lowest spare audio (ms) seen in each step, plus cut_ms at the time,
        # so entries stay comparable after later cuts
        self.lows = deque(maxlen=int(memory_s / self.STEP_S))
        self.step_low = float("inf")
        self.step_end = 0.0

    def push(self, data):
        with self.lock:
            self.buf += data
            excess = len(self.buf) // 2 - self.max_n
            if excess > 0:
                self._cut(excess)

    def pull(self, nbytes):
        with self.lock:
            need = nbytes // 2
            have = len(self.buf) // 2
            if not self.playing:
                if have < need + self.min_ms * self.per_ms:
                    return bytes(nbytes)
                self.playing = True
                return fade(self._take(need), up=True).tobytes()

            self.step_low = min(self.step_low, (have - need) / self.per_ms)
            if have < need:
                # Ran dry: fade out what's left, then silence until refilled
                out = np.zeros(need, np.int16)
                out[:have] = fade(self._take(have), up=False)
                self.playing = False
                self.underruns += 1
                return out.tobytes()

            out = bytes(self.buf[:nbytes])
            del self.buf[:nbytes]
            now = time.monotonic()
            if now >= self.step_end:
                self._trim(now)
            return out

    def _take(self, n):
        out = np.frombuffer(self.buf[:2 * n], np.int16).copy()
        del self.buf[:2 * n]
        return out

    def _trim(self, now):
        self.lows.append(self.step_low + self.cut_ms)
        self.step_low = float("inf")
        self.step_end = now + self.STEP_S
        unneeded_ms = min(self.lows) - self.cut_ms - self.min_ms
        if len(self.lows) >= 4 and unneeded_ms > 2:
            self._cut(int(min(unneeded_ms, self.MAX_CUT_MS) * self.per_ms))

    def _cut(self, n):
        """Drop n samples from the front of the queue, crossfading over the join."""
        f = self.FADE
        if len(self.buf) < 2 * (n + f):
            return
        x = np.frombuffer(self.buf[:2 * (n + f)], np.int16).astype(np.float32)
        w = np.linspace(0.0, 1.0, f, dtype=np.float32)
        self.buf[:2 * (n + f)] = (x[:f] * (1 - w) + x[n:] * w).astype(np.int16).tobytes()
        self.cut_ms += n / self.per_ms

    def level_ms(self):
        with self.lock:
            return len(self.buf) / 2 / self.per_ms


def pick_output(sd, device, exclusive):
    """On Windows, default to WASAPI: ~26 ms output delay vs ~90 ms for the
    MME device sounddevice picks by default."""
    apis = sd.query_hostapis()
    if device is None and sys.platform == "win32":
        for api in apis:
            if api["name"] == "Windows WASAPI" and api["default_output_device"] >= 0:
                device = api["default_output_device"]
    elif isinstance(device, str) and sys.platform == "win32" and "wasapi" not in device.lower():
        # A name like "Speakers" matches the same device under every Windows
        # audio API; use the WASAPI one
        try:
            sd.query_devices(device + " WASAPI", "output")
            device += " WASAPI"
        except ValueError:
            pass
    info = sd.query_devices(device, "output")
    api_name = apis[info["hostapi"]]["name"]
    extra = None
    if api_name == "Windows WASAPI":
        # auto_convert lets Windows resample our 16 kHz to the device's rate
        extra = sd.WasapiSettings(exclusive=exclusive, auto_convert=not exclusive)
    elif exclusive:
        print(f"--exclusive only works with WASAPI devices; {info['name']} is {api_name}")
    return device, info, api_name, extra


def make_socket():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
    # (On Windows, a HELLO sent while the ESP32 is rebooting can make the next
    # recvfrom raise ConnectionResetError; the main loop just ignores it.)
    sock.bind(("", PC_PORT))
    sock.settimeout(0.5)
    return sock


def main():
    ap = argparse.ArgumentParser(description="Play/record audio streamed from an ESP32 + INMP441.")
    ap.add_argument("--save", metavar="FILE.wav", help="also record to this WAV file")
    ap.add_argument("--no-play", action="store_true", help="don't play audio, just record")
    ap.add_argument("--esp-ip", help="ESP32's IP, if automatic discovery doesn't work")
    ap.add_argument("--device", help="output device name or number (see --list-devices)")
    ap.add_argument("--list-devices", action="store_true", help="list audio devices and exit")
    ap.add_argument("--buffer-ms", type=int, default=10,
                    help="spare audio kept queued for WiFi hiccups (default 10). The queue also "
                         "grows by itself while packets arrive late, and shrinks back after")
    ap.add_argument("--max-buffer-ms", type=int, default=250,
                    help="never queue more than this (default 250). Set it low (e.g. 40) to keep "
                         "the delay down at the cost of dropouts when the WiFi hiccups")
    ap.add_argument("--exclusive", action="store_true",
                    help="Windows WASAPI exclusive mode: ~14 ms less delay, but no other app can "
                         "play sound on that device while this runs")
    ap.add_argument("--volume", type=float, default=1.0, help="playback volume multiplier (default 1.0)")
    args = ap.parse_args()

    sd = None
    if not args.no_play or args.list_devices:
        try:
            import sounddevice as sd
        except (ImportError, OSError) as e:
            sys.exit(f"Could not load sounddevice ({e}).\n"
                     "Install with: pip install sounddevice   (Linux also: sudo apt install libportaudio2)")
    if args.list_devices:
        print(sd.query_devices())
        return
    if args.no_play and not args.save:
        sys.exit("--no-play without --save would do nothing. Add --save FILE.wav")

    device = args.device
    if device is not None and device.isdigit():
        device = int(device)
    if not args.no_play:
        device, dev_info, api_name, extra = pick_output(sd, device, args.exclusive)

    sock = make_socket()
    print(f"Listening on UDP port {PC_PORT}. Waiting for the ESP32...")
    if args.esp_ip:
        print(f"Sending HELLO directly to {args.esp_ip}:{ESP_PORT}")

    esp_addr = (args.esp_ip, ESP_PORT) if args.esp_ip else None
    last_hello = 0.0

    jb = None
    stream = None
    out_ms = 0.0
    wav = None
    sample_rate = None
    pkt_ms = 0.0
    expected_seq = None

    stats = {"pkts": 0, "lost": 0, "peak": 0}
    last_stat = time.monotonic()
    last_audio = None

    def callback(outdata, frames, time_info, status):
        outdata[:] = jb.pull(len(outdata))

    try:
        while True:
            now = time.monotonic()

            # Keep the ESP32 streaming to us
            if esp_addr and now - last_hello >= HELLO_INTERVAL:
                try:
                    sock.sendto(b"HELLO", esp_addr)
                except OSError:
                    pass
                last_hello = now

            try:
                data, addr = sock.recvfrom(4096)
            except socket.timeout:
                data = None
            except ConnectionResetError:
                continue

            if data:
                if data.startswith(BEACON):
                    if esp_addr is None or esp_addr[0] != addr[0]:
                        print(f"Found ESP32 at {addr[0]}")
                    esp_addr = (addr[0], ESP_PORT)
                    last_hello = 0.0  # reply immediately

                elif len(data) >= HEADER.size and data.startswith(AUDIO_MAGIC):
                    _, seq, rate, n = HEADER.unpack_from(data)
                    payload = data[HEADER.size:HEADER.size + n * 2]
                    if len(payload) != n * 2 or n == 0:
                        continue
                    if esp_addr is None:
                        esp_addr = (addr[0], ESP_PORT)
                    last_audio = now

                    # First packet (or ESP32 changed sample rate): set up output
                    if rate != sample_rate:
                        if stream is not None:
                            stream.stop()
                            stream.close()
                            stream = None
                        if wav is not None and sample_rate is not None:
                            print("Sample rate changed mid-recording; WAV file closed.")
                            wav.close()
                            wav = None
                            args.save = None
                        sample_rate = rate
                        pkt_ms = 1000 * n / rate
                        print(f"Receiving {rate} Hz, 16-bit mono, {n} samples/packet ({pkt_ms:.0f} ms)")
                        if not args.no_play:
                            jb = JitterBuffer(rate, args.buffer_ms, args.max_buffer_ms)
                            stream = sd.RawOutputStream(
                                samplerate=rate, channels=1, dtype="int16",
                                blocksize=0, latency="low", device=device,
                                extra_settings=extra, callback=callback)
                            stream.start()
                            out_ms = stream.latency * 1000
                            print(f"Playing on {dev_info['name']} ({api_name}), "
                                  f"{out_ms:.0f} ms output delay")
                            if "bluetooth" in dev_info["name"].lower():
                                print("Bluetooth adds roughly 150-250 ms more delay than shown. For "
                                      "less, use the laptop speakers (--device Speakers) or wired headphones.")
                        if args.save and wav is None:
                            wav = wave.open(args.save, "wb")
                            wav.setnchannels(1)
                            wav.setsampwidth(2)
                            wav.setframerate(rate)
                            print(f"Recording to {args.save}")
                        expected_seq = None

                    # Packet-loss handling: fill short gaps (up to 1 s) with
                    # silence so timing stays right; resync on big jumps
                    # (ESP32 reboot).
                    pkts_per_s = rate / n
                    if expected_seq is not None:
                        gap = seq - expected_seq
                        if gap < 0:
                            if -gap < 2 * pkts_per_s:
                                continue          # late/duplicate packet, skip
                            expected_seq = seq    # ESP32 restarted
                        elif 0 < gap <= pkts_per_s:
                            stats["lost"] += gap
                            silence = bytes(gap * n * 2)
                            if jb:
                                jb.push(silence)
                            if wav:
                                wav.writeframes(silence)
                        elif gap > pkts_per_s:
                            stats["lost"] += gap
                    expected_seq = seq + 1

                    samples = np.frombuffer(payload, dtype="<i2")
                    stats["peak"] = max(stats["peak"], int(np.abs(samples.astype(np.int32)).max()))
                    if args.volume != 1.0:
                        samples = np.clip(samples * args.volume, -32768, 32767).astype("<i2")
                        payload = samples.tobytes()
                    if jb:
                        jb.push(payload)
                    if wav:
                        wav.writeframes(payload)
                    stats["pkts"] += 1

            # Status line once a second
            if now - last_stat >= 1.0 and sample_rate:
                if last_audio and now - last_audio > 2.0:
                    line = "No audio for a while - is the ESP32 still running?"
                else:
                    peak = stats["peak"]
                    db = 20 * np.log10(peak / 32768) if peak else -99
                    bar = "#" * max(0, int((db + 60) / 3))
                    line = (f"level {db:6.1f} dBFS {bar:<20} | {stats['pkts']:3d} pkt/s "
                            f"| lost {stats['lost']:3d}")
                    if jb:
                        buf_ms = jb.level_ms()
                        line += (f" | buffer {buf_ms:3.0f} ms | delay ~{pkt_ms + buf_ms + out_ms:3.0f} ms "
                                 f"| underruns {jb.underruns}")
                print("\r" + line.ljust(118), end="", flush=True)
                stats = {"pkts": 0, "lost": 0, "peak": 0}
                last_stat = now

    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        if stream is not None:
            stream.stop()
            stream.close()
        if wav is not None:
            wav.close()
            print(f"Saved {args.save}")
        sock.close()


if __name__ == "__main__":
    main()
