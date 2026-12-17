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
"""
ESP32 + INMP441 WiFi microphone input, for fast_speedup's hands-free mode.

Speaks the protocol of esp32_mic_stream.ino (PIE final project):

1. The ESP32 broadcasts an "ESP32MIC" beacon to UDP port 5005 once a second.
2. We reply "HELLO" to its port 5006, and keep doing so once a second.
3. It streams "AUD0" packets back to us: a header (magic, sequence number,
   sample rate, sample count) and 16-bit mono PCM, 64 samples (4 ms) each.
   If the HELLOs stop for 5 s it goes back to beaconing.

Esp32Mic receives the stream; UtteranceDetector cuts it into utterances by
loudness against a running estimate of the room's noise level.
"""

import logging
import socket
import struct
import threading
import time
from collections import deque
from typing import Callable, Optional
import torch
import torch.nn.functional as F
import torchaudio

from speechbrain.inference.speaker import EncoderClassifier
from scipy.signal import resample_poly
from math import gcd

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

PC_PORT = 5005  # we listen here for beacons + audio
ESP_PORT = 5006  # the ESP32 listens here for HELLO
BEACON = b"ESP32MIC"
AUDIO_MAGIC = b"AUD0"
HEADER = struct.Struct("<4sIHH")  # magic, seq, sample_rate, num_samples
HELLO_INTERVAL = 1.0

# --- Utterance detection (tune here) ------------------------------------------
# Levels are measured in this band only: speech is strong here, while fan and
# mains hum and desk rumble (most of what the INMP441 hears in a quiet room)
# are not. The audio passed on is not filtered.
DETECT_BAND_HZ = (1000, 4000)
BLOCK_SECONDS = 0.032  # analysis block
START_MARGIN_DB = 12.0  # a block this far above the room level starts an utterance
KEEP_MARGIN_DB = 6.0  # blocks this far above it keep the utterance going
MIN_SPEECH_SECONDS = 1  # ignore shorter bursts (taps, clicks)
HANGOVER_SECONDS = 0.2  # this much quiet ends an utterance
PREROLL_SECONDS = 0.3  # audio kept from just before an utterance starts
TAIL_SECONDS = 0.2  # quiet kept after it ends
MAX_UTTERANCE_SECONDS = 30.0  # cut off long utterances (longer speech -> bigger GPU buffers)
FLOOR_SECONDS = 8.0  # room level = 20th percentile of this much recent non-speech
FLOOR_WARMUP_SECONDS = 3.0  # listen this long before detecting anything

log = logging.getLogger(__name__)


class Esp32Mic(threading.Thread):
    """Receives the ESP32's audio stream and passes it on as float32 blocks.

    on_audio(samples, sample_rate) is called from this thread for every
    packet, with lost packets (up to 1 s) filled with silence so timing
    stays right.
    """

    def __init__(
        self,
        on_audio: Callable[[np.ndarray, int], None],
        esp_ip: Optional[str] = None,
        port: int = PC_PORT,
        esp_port: int = ESP_PORT,
    ):
        super().__init__(daemon=True, name="esp32-mic")
        self.on_audio = on_audio
        self.esp_port = esp_port
        self.esp_addr = (esp_ip, esp_port) if esp_ip else None
        self.sample_rate = None
        self.last_audio = None
        self.packets = 0
        self.lost = 0
        self.error = None
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            # Windows: fail loudly instead of sharing the port with another
            # receiver (e.g. esp32_mic_receiver.py) that would steal packets
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        try:
            self.sock.bind(("", port))
        except OSError as e:
            self.error = (
                f"UDP port {port} is already in use ({e}). Close esp32_mic_receiver.py"
                " or any other program listening for the ESP32."
            )
            log.error(self.error)
        self.sock.settimeout(0.5)

    def status(self) -> dict:
        age = None if self.last_audio is None else time.monotonic() - self.last_audio
        return {
            "error": self.error,
            "esp": self.esp_addr[0] if self.esp_addr else None,
            "streaming": age is not None and age < 2.0,
            "sample_rate": self.sample_rate,
            "packets": self.packets,
            "lost": self.lost,
        }

    def run(self):
        if self.error:
            return
        last_hello = 0.0
        expected = None
        while True:
            now = time.monotonic()
            if self.esp_addr and now - last_hello >= HELLO_INTERVAL:
                try:
                    self.sock.sendto(b"HELLO", self.esp_addr)
                except OSError:
                    pass
                last_hello = now
            try:
                data, addr = self.sock.recvfrom(4096)
            except socket.timeout:
                continue
            except ConnectionResetError:
                # Windows reports an earlier HELLO's ICMP "port unreachable"
                # (ESP32 rebooting) here; harmless
                continue

            if data.startswith(BEACON):
                if self.esp_addr is None or self.esp_addr[0] != addr[0]:
                    log.info(f"Found the ESP32 mic at {addr[0]}")
                self.esp_addr = (addr[0], self.esp_port)
                last_hello = 0.0  # reply right away
                continue
            if len(data) < HEADER.size or not data.startswith(AUDIO_MAGIC):
                continue
            _, seq, rate, n = HEADER.unpack_from(data)
            payload = data[HEADER.size : HEADER.size + 2 * n]
            if n == 0 or len(payload) != 2 * n:
                continue
            if self.esp_addr is None:
                self.esp_addr = (addr[0], self.esp_port)
            if rate != self.sample_rate:
                log.info(f"ESP32 mic streaming {rate} Hz, {n} samples/packet")
                self.sample_rate = rate
                expected = None

            # Fill short gaps (lost packets) with silence; skip late
            # duplicates; resync on big jumps (ESP32 restarted)
            per_second = rate / n
            if expected is not None:
                gap = seq - expected
                if gap < 0 and -gap < 2 * per_second:
                    continue
                if 0 < gap <= per_second:
                    self.lost += gap
                    self.on_audio(np.zeros(gap * n, np.float32), rate)
                elif gap > per_second:
                    self.lost += gap
            expected = seq + 1

            self.last_audio = now
            self.packets += 1
            samples = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
            self.on_audio(samples, rate)


class SpeakerRecognizer:
    """Identifies speakers using SpeechBrain ECAPA-TDNN embeddings."""

    TARGET_RATE = 16000

    def __init__(self, enrollment_files, threshold=0.25):
        self.threshold = threshold

        #self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = "cpu"   # the GPU is busy with OmniVoice's CUDA graphs
        
        self.classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": self.device}
        )

        self.enrolled_speakers = {}

        # Enroll each known speaker
        for name, audio_path in enrollment_files.items():
            embedding = self.get_embedding_from_file(audio_path)
            self.enrolled_speakers[name] = embedding

    def preprocess(self, samples, sample_rate):
        """Convert microphone audio into 16 kHz mono audio."""

        samples = np.asarray(samples, dtype=np.float32)

        if samples.ndim > 1:
            samples = samples.mean(axis=0)

        # Resample to the model's expected 16 kHz
        if sample_rate != self.TARGET_RATE:
            divisor = gcd(sample_rate, self.TARGET_RATE)
            samples = resample_poly(
                samples,
                self.TARGET_RATE // divisor,
                sample_rate // divisor
            ).astype(np.float32)

        return torch.from_numpy(samples).unsqueeze(0).to(self.device)

    def get_embedding(self, samples, sample_rate):
        """Generate a normalized speaker embedding."""

        signal = self.preprocess(samples, sample_rate)

        with torch.inference_mode():
            embedding = self.classifier.encode_batch(signal)

            # Shape: [1, 1, 192] -> [192]
            embedding = embedding.squeeze()

            embedding = F.normalize(embedding, p=2, dim=0)

        return embedding

    def get_embedding_from_file(self, audio_path):
        signal, sample_rate = torchaudio.load(audio_path)

        # Convert stereo to mono
        if signal.shape[0] > 1:
            signal = signal.mean(dim=0, keepdim=True)

        return self.get_embedding(
            signal.squeeze(0).cpu().numpy(),
            sample_rate
        )

    def identify(self, samples, sample_rate):
        """Identify the speaker in a microphone utterance."""

        test_embedding = self.get_embedding(samples, sample_rate)

        best_match = None
        highest_score = -1.0
        scores = {}

        for name, enrolled_embedding in self.enrolled_speakers.items():

            score = torch.dot(
                test_embedding,
                enrolled_embedding
            ).item()

            scores[name] = score

            if score > highest_score:
                highest_score = score
                best_match = name

        if highest_score >= self.threshold:
            return best_match, highest_score, scores

        return "Unknown", highest_score, scores

class UtteranceDetector:
    """Cuts a continuous mic stream into utterances by loudness.

    feed() takes samples in any chunk size. Each block of BLOCK_SECONDS is
    compared, in DETECT_BAND_HZ, with the room level (a low percentile of
    recent non-speech blocks, so it follows the room as it changes): a loud
    block starts an utterance, HANGOVER_SECONDS of quiet ends it, and
    on_utterance(samples, ended_at) gets the audio with a little pre-roll.
    While muted (e.g. our own speech is playing), audio is dropped.
    """

    def __init__(self, rate: int, on_utterance: Callable[[np.ndarray, float], None],is_target=None):
        self.rate = rate
        self.on_utterance = on_utterance
        self.block = int(round(rate * BLOCK_SECONDS))
        self.muted = False
        self.level_db = -120.0  # last block, in the detection band
        self.floor_db = None
        self.last_over_room_db = None  # how far the last utterance rose above the room
        low, high = DETECT_BAND_HZ
        self._band = butter(4, (low, min(high, 0.45 * rate)), btype="bandpass", fs=rate,
                            output="sos")
        self._band_zi = sosfilt_zi(self._band) * 0.0
        self._pending = np.zeros(0, np.float32)
        self._floor_hist = deque(maxlen=self._blocks(FLOOR_SECONDS))
        self._preroll = deque(maxlen=self._blocks(PREROLL_SECONDS))
        self._segment = None
        self.is_target = is_target          # callable(np.ndarray) -> bool
        self._next_check = 0
        self._miss = 0
        self._last_target_end = 0           # block index where Luke was last heard
        

    def _blocks(self, seconds):
        return max(1, int(round(seconds / BLOCK_SECONDS)))

    @property
    def speaking_seconds(self) -> Optional[float]:
        """Length of the utterance in progress, or None."""
        seg = self._segment
        return None if seg is None else len(seg["blocks"]) * BLOCK_SECONDS

    def feed(self, x: np.ndarray):
        self._pending = np.concatenate([self._pending, x])
        while len(self._pending) >= self.block:
            b, self._pending = self._pending[: self.block], self._pending[self.block :]
            self._process(b)

    def _process(self, b):
        band, self._band_zi = sosfilt(self._band, b, zi=self._band_zi)
        db = float(20 * np.log10(np.sqrt(np.mean(band * band)) + 1e-10))
        self.level_db = db
        self._dbg = getattr(self, "_dbg", 0) + 1
        if self._dbg % 31 == 0:                      # about once per second
            log.info("level %.1f dBFS | floor %s | warmup %d/%d", db, self.floor_db,
                     len(self._floor_hist), self._blocks(FLOOR_WARMUP_SECONDS))
        if self.muted:
            self._segment = None
            self._preroll.clear()
            return

        seg = self._segment
        
        if seg is None:
            self._preroll.append(b)
            if db > -150:                      # ignore exact-silence blocks (muted / lost packets)
                self._floor_hist.append(db)
            if len(self._floor_hist) < self._blocks(FLOOR_WARMUP_SECONDS):
                return
            self.floor_db = max(float(np.percentile(self._floor_hist, 20)), -100.0)
            if db > self.floor_db + START_MARGIN_DB:
                ...                            # (rest unchanged)
                self._segment = {"blocks": list(self._preroll), "levels": [db], "quiet": 0}
                self._preroll.clear()
                self._next_check = self._blocks(0.9)   # first check after 0.9 s
                self._miss = 0
                self._last_target_end = 0
            return

        seg["blocks"].append(b)
        n = len(seg["blocks"])

        # ask the speaker check every ~0.3 s whether the latest 0.9 s is the target
        if self.is_target is not None and n >= self._next_check:
            self._next_check = n + self._blocks(0.3)
            tail = np.concatenate(seg["blocks"][-self._blocks(0.9):])
            if self.is_target(tail):
                self._miss = 0
                self._last_target_end = n
            else:
                self._miss += 1
            if self._miss >= 3:                      # ~1 s of non-target audio
                self._segment = None
                if self._last_target_end > 0 and \
                        len(seg["levels"]) >= self._blocks(MIN_SPEECH_SECONDS):
                    self.last_over_room_db = float(np.percentile(seg["levels"], 90)) - self.floor_db
                    self.on_utterance(
                        np.concatenate(seg["blocks"][:self._last_target_end]),
                        time.monotonic())
                return                               # never heard the target: drop the clip

        if db > self.floor_db + KEEP_MARGIN_DB:
            seg["levels"].append(db)
            seg["quiet"] = 0
        else:
            seg["quiet"] += 1
        too_long = len(seg["blocks"]) >= self._blocks(MAX_UTTERANCE_SECONDS)
        if seg["quiet"] >= self._blocks(HANGOVER_SECONDS) or too_long:
            self._segment = None
            if len(seg["levels"]) >= self._blocks(MIN_SPEECH_SECONDS):
                self.last_over_room_db = float(np.percentile(seg["levels"], 90)) - self.floor_db
                keep = len(seg["blocks"]) - max(0, seg["quiet"] - self._blocks(TAIL_SECONDS))
                self.on_utterance(np.concatenate(seg["blocks"][:keep]), time.monotonic())