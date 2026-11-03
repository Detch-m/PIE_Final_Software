#!/usr/bin/env python3
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the ESP32 mic input (omnivoice.cli.esp32_mic): utterance
detection on synthetic audio, and the UDP protocol against a fake ESP32."""

import socket
import time

import numpy as np

from omnivoice.cli.esp32_mic import HEADER, Esp32Mic, UtteranceDetector

RATE = 16000


def _noise(seconds, db, rng):
    return (rng.standard_normal(int(seconds * RATE)) * 10 ** (db / 20)).astype(np.float32)


def _harmonics(seconds, db, f0, top_hz, wobble_hz=0.0):
    """Harmonics of f0 up to top_hz with a 1/k spectrum, at db RMS, with an
    optional slow +-6 dB level wobble."""
    t = np.arange(int(seconds * RATE)) / RATE
    x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, int(top_hz / f0) + 1))
    if wobble_hz:
        x = x * 10 ** (6 * np.sin(2 * np.pi * wobble_hz * t) / 20)
    return (x / np.sqrt(np.mean(x**2)) * 10 ** (db / 20)).astype(np.float32)


def _tone(seconds, db):
    """Voice-like: a 150 Hz buzz with harmonics through the speech band."""
    return _harmonics(seconds, db, 150, 4000)


def _run(detector, audio, chunk=64):
    for i in range(0, len(audio), chunk):
        detector.feed(audio[i : i + chunk])


def test_detects_each_utterance():
    rng = np.random.default_rng(0)
    got = []
    det = UtteranceDetector(RATE, lambda wav, t: got.append(len(wav) / RATE))
    room = lambda s: _noise(s, -60, rng)  # noqa: E731
    audio = np.concatenate([
        room(2.0), room(1.5) + _tone(1.5, -25), room(1.5),
        room(0.8) + _tone(0.8, -25), room(1.5),
    ])
    _run(det, audio)
    assert len(got) == 2
    # pre-roll (0.3 s) + speech + a little tail
    assert 1.6 < got[0] < 2.2 and 0.9 < got[1] < 1.5


def test_ignores_loud_low_hum():
    """Like the INMP441 next to a busy laptop: fan harmonics of 88 Hz and
    60 Hz mains hum at about -30 dBFS, wobbling +-6 dB."""
    rng = np.random.default_rng(2)
    got = []
    det = UtteranceDetector(RATE, lambda wav, t: got.append(wav))
    hum = (_harmonics(20.0, -31, 87.9, 800, wobble_hz=0.7)
           + _harmonics(20.0, -40, 60.0, 300) + _noise(20.0, -60, rng))
    _run(det, hum)
    assert got == []
    # and speech on top of it still gets through
    _run(det, np.concatenate([hum[:RATE] + _tone(1.0, -30), hum[RATE : 3 * RATE]]))
    assert len(got) == 1


def test_ignores_clicks_and_muted_audio():
    rng = np.random.default_rng(1)
    got = []
    det = UtteranceDetector(RATE, lambda wav, t: got.append(wav))
    _run(det, _noise(2.0, -60, rng))
    _run(det, np.concatenate([_tone(0.1, -20), _noise(1.5, -60, rng)]))  # a click
    det.muted = True
    _run(det, np.concatenate([_tone(1.5, -20), _noise(1.5, -60, rng)]))  # our own playback
    det.muted = False
    _run(det, _noise(1.5, -60, rng))
    assert got == []


def test_protocol_with_fake_esp32():
    """Beacon -> HELLO -> audio packets, with one lost packet filled in."""
    esp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    esp.bind(("127.0.0.1", 0))
    esp.settimeout(3)
    chunks = []
    mic = Esp32Mic(lambda x, rate: chunks.append((len(x), rate)), port=0,
                   esp_port=esp.getsockname()[1])
    mic.start()
    pc = ("127.0.0.1", mic.sock.getsockname()[1])
    esp.sendto(b"ESP32MIC", pc)
    assert esp.recvfrom(16)[0] == b"HELLO"
    samples = np.arange(64, dtype="<i2").tobytes()
    for seq in (0, 1, 3):  # seq 2 is lost
        esp.sendto(HEADER.pack(b"AUD0", seq, RATE, 64) + samples, pc)
    deadline = time.monotonic() + 3
    while len(chunks) < 4 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert chunks == [(64, RATE)] * 4
    assert mic.status()["lost"] == 1 and mic.status()["streaming"]
    esp.close()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
