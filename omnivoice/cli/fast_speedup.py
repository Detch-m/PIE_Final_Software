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
fast_speedup: Gradio demo for trying OmniVoice's pure-PyTorch fast path.

One preloaded voice, three tabs:

- Conversation: speak lines one at a time (or run a whole script) with
  per-line timing, cold/warm status and the whole conversation as one clip.
- Speed Test: the same line on the stock path (original and reduced steps)
  and on the fast path, side by side.
- Engine: recorded CUDA-graph lengths, VRAM, prewarm / reset.
- Translate (with --translate): push-to-talk speech -> Whisper -> NLLB-200
  -> speech in the cloned voice, Thai -> English, English -> Thai or
  English -> English (no NLLB: the voice repeats what you said), with
  per-stage timing. With --esp32 it also runs hands-free from the ESP32
  WiFi mic, speaking each translation on the laptop's speakers.

Usage:
    python -m omnivoice.cli.fast_speedup --ref-audio ref.wav \
        --ref-text-file ref.txt --language Thai --num-step 16 \
        [--translate [--translate-directions en-en th-en]
                     [--translate-direction en-th]]
"""

import argparse
import atexit
import gc
import html
import json
import logging
import math
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from collections import OrderedDict
from contextlib import contextmanager
from typing import Optional

import gradio as gr
import numpy as np
import torch

from omnivoice import OmniVoice, OmniVoiceGenerationConfig
from omnivoice.cli.demo import (
    _ALL_LANGUAGES,
    _file_digest,
    _language_choice,
    _read_ref_text,
)
from omnivoice.models.omnivoice_fast import apply_fast, prewarm
from omnivoice.utils.common import get_best_device

_GAP_SECONDS = 0.35  # silence between lines in the whole-conversation clip
_PROMPT_CACHE_SIZE = 8
_LOG_HEADERS = ["#", "Line", "Speech (s)", "Time (s)", "× real time", "Path"]

# Translate tab directions: Whisper language code, NLLB-200 source/target
# codes, and the spoken (source) and output (TTS) language names. When the
# source and target are the same, NLLB is skipped.
_TR_DIRECTIONS = {
    "th-en": dict(asr="th", src="tha_Thai", tgt="eng_Latn", said="Thai", tts="English"),
    "en-th": dict(asr="en", src="eng_Latn", tgt="tha_Thai", said="English", tts="Thai"),
    "en-en": dict(asr="en", src="eng_Latn", tgt="eng_Latn", said="English", tts="English"),
}
_TR_MT_MODEL = "facebook/nllb-200-distilled-600M"
_TR_LLM_REPO = "typhoon-ai/typhoon-translate1.5-4b-gguf"
_TR_LLM_FILE = "typhoon-translate1.5-4b-q4_k_m.gguf"
_TR_LLM_PORT = 8091
_TR_ASR_MODEL = "large-v3-turbo"
_TR_AUTO_PAIR = ("th-en", "en-th")
_TR_AUTO_THAI_MIN = 0.02
_TR_MAX_CHARS_PER_SECOND = 25  # more transcript than this per second of audio is a hallucination
_TR_LOG_HEADERS = ["#", "You said", "Translation", "Recognize", "Translate", "Voice", "Total", "Path"]
# English sample sentences for prewarming the translate tab's output lengths
_EN_PREWARM = [
    "Good evening, and welcome to the news.",
    "The government announced new measures to help farmers affected by the drought.",
    "Heavy rain is expected in the north this weekend, so please follow the official warnings.",
    "Thank you for watching, and see you again tomorrow.",
]

_EXAMPLE_LINES = [
    "สวัสดีค่ะ คุณผู้ชมทุกท่าน",
    "วันนี้เรามีข่าวสำคัญมาแจ้งให้ทราบค่ะ",
    "กรมอุตุนิยมวิทยาคาดว่าจะมีฝนตกหนักในหลายพื้นที่ช่วงสุดสัปดาห์นี้",
    "ขอให้ประชาชนติดตามประกาศเตือนภัยอย่างใกล้ชิด",
    "แล้วพบกันใหม่ในช่วงข่าวถัดไปค่ะ",
]
# used instead when the default language is English
_EXAMPLE_LINES_EN = [
    "Hi Detch, it's me again.",
    "I think my voice sounds a little different today.",
    "We should grab lunch near the lab after class.",
    "Can you send me the slides before the meeting tomorrow?",
    "Okay, talk to you later!",
]

_CSS = """
.gradio-container {max-width: 100% !important; font-size: 16px !important;}
.gradio-container h1 {font-size: 1.5em !important;}
.gradio-container .prose {font-size: 1.1em !important;}
.compact-audio audio {height: 60px !important;}
.compact-audio .waveform {min-height: 80px !important;}
.fs-stats {display: flex; flex-wrap: wrap; gap: 10px;}
.fs-tile {flex: 1 1 92px; padding: 10px 12px; border-radius: 10px;
  border: 1px solid var(--border-color-primary);
  background: var(--block-background-fill);}
.fs-val {font-size: 1.35em; font-weight: 600; color: var(--body-text-color);
  font-variant-numeric: tabular-nums;}
.fs-lbl {font-size: 0.85em; color: var(--body-text-color-subdued);}
.fs-cold .fs-val {color: #d97706;}
.fs-warm .fs-val {color: #16a34a;}
.fs-table {width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums;}
.fs-table th, .fs-table td {padding: 6px 10px; text-align: left;
  border-bottom: 1px solid var(--border-color-primary);}
.fs-table th {color: var(--body-text-color-subdued); font-weight: 500;}
.fs-best td {font-weight: 600;}
"""


# ---------------------------------------------------------------------------
# Engine: the model, its stock and fast paths, and a voice-prompt cache
# ---------------------------------------------------------------------------


class Engine:
    def __init__(self, model: OmniVoice, prewarm_texts=None):
        self.model = model
        self.prewarm_texts = prewarm_texts
        # Requests from different tabs may arrive together; the fast path's
        # CUDA graphs share static buffers, so generation is serialized.
        self.lock = threading.Lock()
        self._stock = (model._generate_iterative, model._generate_chunked)
        apply_fast(model)
        self._fast = (model._generate_iterative, model._generate_chunked)
        self._prompts: "OrderedDict[tuple, object]" = OrderedDict()

    @property
    def frame_rate(self):
        return self.model.audio_tokenizer.config.frame_rate

    def _prompt(self, ref_audio, ref_text):
        key = (_file_digest(ref_audio), ref_text or None)
        if key not in self._prompts:
            self._prompts[key] = self.model.create_voice_clone_prompt(
                ref_audio=ref_audio, ref_text=ref_text or None
            )
            while len(self._prompts) > _PROMPT_CACHE_SIZE:
                self._prompts.popitem(last=False)
        self._prompts.move_to_end(key)
        return self._prompts[key]

    @contextmanager
    def _path(self, fast: bool):
        m = self.model
        m._generate_iterative, m._generate_chunked = self._fast if fast else self._stock
        try:
            yield
        finally:
            m._generate_iterative, m._generate_chunked = self._fast

    def synthesize(self, text, ref_audio, ref_text, language, num_step, guidance,
                   speed=1.0, fast=True):
        """Returns (audio (T,), generation seconds, recorded_new_length).

        Encoding a new voice is done first and is not part of the timing.
        """
        cfg = OmniVoiceGenerationConfig(
            num_step=int(num_step), guidance_scale=float(guidance)
        )
        kw = dict(text=text, language=_gen_language(language), generation_config=cfg)
        if speed and float(speed) != 1.0:
            kw["speed"] = float(speed)
        with self.lock:
            kw["voice_clone_prompt"] = self._prompt(ref_audio, ref_text)
            with self._path(fast):
                before = set(self.model._fast_graph_cache)
                t0 = time.perf_counter()
                audio = self.model.generate(**kw)[0]  # numpy: already synced
                seconds = time.perf_counter() - t0
                recorded = bool(set(self.model._fast_graph_cache) - before)
        return audio, seconds, recorded

    def prewarm(self, seconds, ref_audio, ref_text, language, guidance, texts=None):
        cfg = OmniVoiceGenerationConfig(guidance_scale=float(guidance))
        with self.lock:
            prompt = self._prompt(ref_audio, ref_text)
            t0 = time.perf_counter()
            n = prewarm(
                self.model, prompt, _gen_language(language), float(seconds),
                texts=texts or self.prewarm_texts, generation_config=cfg,
            )
        return n, time.perf_counter() - t0

    def reset(self):
        with self.lock:
            self.model._fast_graph_cache.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def _gen_language(language):
    return None if not language or language == "Auto" else language


def _fp16_safetensors_checkpoint(name_or_path: str) -> str:
    """Path to an fp16 safetensors copy of a seq2seq checkpoint.

    NLLB's hub checkpoint is an fp32 pytorch_model.bin: loading it peaks at
    ~5.6 GB of host memory and keeps ~3 GB committed afterwards (on Windows
    GPU memory counts against the same commit limit). An fp16 safetensors
    copy loads memory-mapped for ~1.2 GB, so convert once and cache it under
    ~/.cache/omnivoice. Checkpoints that already have safetensors are used
    as they are.
    """
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    from omnivoice.models.omnivoice import _resolve_model_path

    path = _resolve_model_path(name_or_path)
    if any(f.endswith(".safetensors") for f in os.listdir(path)):
        return path
    cache = os.path.join(
        os.path.expanduser("~"), ".cache", "omnivoice",
        name_or_path.strip("/\\").replace("/", "--").replace("\\", "--") + "-fp16",
    )
    if not os.path.exists(os.path.join(cache, "model.safetensors")):
        logging.info(f"Converting {name_or_path} to fp16 safetensors in {cache} (one time) ...")
        tmp = cache + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        m = AutoModelForSeq2SeqLM.from_pretrained(path, dtype=torch.float16)
        m.save_pretrained(tmp)
        AutoTokenizer.from_pretrained(path).save_pretrained(tmp)
        del m
        gc.collect()
        shutil.rmtree(cache, ignore_errors=True)
        os.replace(tmp, cache)
    return cache


def _to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    from scipy.signal import resample_poly

    wav = np.asarray(wav, dtype=np.float32)
    if sr == 16000:
        return wav
    g = math.gcd(int(sr), 16000)
    return resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)


def _llm_prompt(text: str, d: dict, rules: str) -> str:
    head = f"Translate the following {d['said']} text into {d['tts']}"
    rules = [r.strip() for r in (rules or "").splitlines() if r.strip()]
    if not rules:
        return f"{head}, and return only the translated text.\nSource Text:\n{text}"
    listed = "\n".join(f"{i}. {r}" for i, r in enumerate(rules, 1))
    return (f"{head}, strictly following the rules below and return only the translated"
            f" text.\nRules:\n{listed}\nSource Text:\n{text}")


class LlmServer:
    def __init__(self, url=None, llama_server=None, gguf=None, model="typhoon-translate",
                 port=_TR_LLM_PORT):
        self.model = model
        self.proc = None
        if url:
            self.url = url.rstrip("/")
            return
        if not llama_server:
            raise RuntimeError("llama-server not found: pass --llama-server or --mt nllb")
        if not gguf:
            from huggingface_hub import hf_hub_download

            gguf = hf_hub_download(_TR_LLM_REPO, _TR_LLM_FILE)
        log_path = os.path.join(tempfile.gettempdir(), "omnivoice_llama_server.log")
        self._log = open(log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [llama_server, "-m", gguf, "-ngl", "99", "-c", "1024", "-np", "1", "-fa", "on",
             "--cache-ram", "0", "--host", "127.0.0.1", "--port", str(port), "--no-webui"],
            stdout=self._log, stderr=subprocess.STDOUT,
        )
        atexit.register(self.close)
        self.url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 180
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited; see {log_path}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            if time.monotonic() > deadline:
                self.close()
                raise RuntimeError(f"llama-server did not start; see {log_path}")
            time.sleep(0.5)

    def chat(self, prompt: str, max_tokens: int = 512) -> str:
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                "temperature": 0, "max_tokens": max_tokens}
        req = urllib.request.Request(self.url + "/v1/chat/completions",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            out = json.load(r)["choices"][0]["message"]["content"]
        return out.split("</think>")[-1].strip()

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()


class _ThaiOrEnglish:
    def __init__(self, model):
        self._model = model
        self.lang = None

    def __getattr__(self, name):
        return getattr(self._model, name)

    def detect_language(self, encoder_output):
        out = []
        for res in self._model.detect_language(encoder_output):
            p = dict(res)
            th, en = p.get("<|th|>", 0.0), p.get("<|en|>", 0.0)
            lang = "th" if th >= _TR_AUTO_THAI_MIN * ((th + en) or 1.0) else "en"
            out.append([(f"<|{lang}|>", 1.0)])
        self.lang = out[0][0][0][2:-2]
        return out


class Translator:
    """Speech in the source language -> source text (Whisper) -> target text
    (NLLB-200), per a _TR_DIRECTIONS key. Runs on the model's device and
    shares the engine's lock."""

    def __init__(self, engine: Engine, mt: str = "llm", asr: str = "fast",
                 mt_model: str = _TR_MT_MODEL, asr_model: str = _TR_ASR_MODEL,
                 asr_compute_type: str = "int8_float16", llm_url=None, llama_server=None,
                 llm_gguf=None, llm_model="typhoon-translate", rules: str = ""):
        self.engine = engine
        self.mt_kind, self.asr_kind, self.rules = mt, asr, rules
        model = engine.model
        if model.device.type == "cuda":
            torch.cuda.empty_cache()
        # Translate models load before any CUDA graphs are recorded, NLLB
        # first, so their one-time loading peaks land while the least memory
        # is in use (Windows' commit limit, not VRAM, is what runs out).
        if mt == "nllb":
            self._load_nllb(mt_model)
        if asr == "fast":
            from faster_whisper import WhisperModel

            cuda = model.device.type == "cuda"
            self.whisper = WhisperModel(
                asr_model, device="cuda" if cuda else "cpu",
                device_index=model.device.index or 0,
                compute_type=asr_compute_type if cuda else "int8",
            )
        elif model._asr_pipe is None:
            model.load_asr_model()
        if mt == "llm":
            try:
                self.llm = LlmServer(llm_url, llama_server, llm_gguf, llm_model)
            except Exception as e:
                logging.warning(f"LLM translator unavailable ({e}); using {mt_model}")
                self.mt_kind = "nllb"
                self._load_nllb(mt_model)

    def _load_nllb(self, mt_model):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        path = _fp16_safetensors_checkpoint(mt_model)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.mt = (
            AutoModelForSeq2SeqLM.from_pretrained(path, dtype=torch.float16)
            .to(self.engine.model.device)
            .eval()
        )

    def _transcribe(self, wav: np.ndarray, sr: int, language: str, auto: bool = False):
        if self.asr_kind == "fast":
            kw = dict(task="transcribe", beam_size=1, temperature=0.0,
                      condition_on_previous_text=False, without_timestamps=True)
            if not auto:
                segments, _ = self.whisper.transcribe(_to_16k(wav, sr), language=language, **kw)
                return "".join(s.text for s in segments).strip(), language
            model = self.whisper.model
            self.whisper.model = guess = _ThaiOrEnglish(model)
            try:
                segments, _ = self.whisper.transcribe(_to_16k(wav, sr), language="th",
                                                      multilingual=True, **kw)
                return "".join(s.text for s in segments).strip(), guess.lang or language
            finally:
                self.whisper.model = model
        return self.engine.model._asr_pipe(
            {"array": wav, "sampling_rate": sr},
            generate_kwargs={"language": language, "task": "transcribe"},
        )["text"].strip(), language

    @torch.inference_mode()
    def __call__(self, wav: np.ndarray, sr: int, direction: str, rules: Optional[str] = None,
                 auto: bool = False):
        """Returns (source text, translated text, recognize s, translate s, direction)."""
        auto = auto and self.asr_kind == "fast" and direction in _TR_AUTO_PAIR
        d = _TR_DIRECTIONS[direction]
        with self.engine.lock:
            t0 = time.perf_counter()
            source, lang = self._transcribe(wav, sr, d["asr"], auto)
            if auto:
                direction = "th-en" if lang == "th" else "en-th"
            t1 = time.perf_counter()
            if len(source) > _TR_MAX_CHARS_PER_SECOND * len(wav) / sr + 20:
                # Whisper on noise can loop ("คิดว่าคิดว่า…" x100); far more text
                # than the audio could hold means nothing real was said, and
                # speaking it would record a huge CUDA graph
                logging.info("translate: skipped a %d-char transcript of %.1fs of audio",
                             len(source), len(wav) / sr)
                source = ""
            target = self.translate_text(source, direction, rules)
            t2 = time.perf_counter()
        return source, target, t1 - t0, t2 - t1, direction

    @torch.inference_mode()
    def translate_text(self, text: str, direction: str, rules: Optional[str] = None) -> str:
        """NLLB-200 text translation (the caller holds the engine's lock).
        Same-language directions return the text as it is."""
        d = _TR_DIRECTIONS[direction]
        if not text or d["src"] == d["tgt"]:
            return text
        if self.mt_kind == "llm":
            return self.llm.chat(_llm_prompt(text, d, self.rules if rules is None else rules))
        self.tokenizer.src_lang = d["src"]  # sets the source language token
        inputs = self.tokenizer(text, return_tensors="pt").to(self.mt.device)
        out = self.mt.generate(
            **inputs,
            forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(d["tgt"]),
            num_beams=1,
            max_length=256,
        )
        return self.tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()


class HandsFree:
    """ESP32 WiFi mic -> utterances -> translate -> laptop speakers, running
    in the background (--esp32). The page only shows its status and turns.

    Translations are queued and spoken one at a time. By default the mic is
    ignored while one plays (plus a short tail), so the speakers don't feed
    back into the next turn; with headphones that can be turned off.
    """

    _PLAYBACK_TAIL_SECONDS = 0.3
    _MAX_QUEUED = 2

    def __init__(self, engine: Engine, translator: Translator, config: dict,
                 esp_ip: Optional[str] = None, speaker=None, esp_speaker=None,
                 speaker_recognizer=None, only_speaker=None):
        from omnivoice.cli.esp32_mic import Esp32Mic

        # esp_speaker: an Esp32Speaker -> play on the ESP32's I2S speaker;
        # None -> play on this laptop's speakers with sounddevice
        self.speaker_recognizer = speaker_recognizer
        self.only_speaker = only_speaker
        self.esp_speaker = esp_speaker
        self.sd = None
        if esp_speaker is None:
            import sounddevice as sd

            self.sd = sd
        self.speaker = speaker
        self.engine = engine
        self.translator = translator
        # direction, ref_audio, ref_text, num_step, guidance, speed
        self.config = dict(config)
        self.enabled = True
        self.mute_while_playing = True
        self.playing = False
        self.state = "listening"
        self.turns = []  # appended by the worker; the page picks up new ones
        self.detector = None
        self._jobs = queue.Queue(maxsize=self._MAX_QUEUED)
        self.mic = Esp32Mic(self._on_audio, esp_ip=esp_ip)
        self.mic.start()
        threading.Thread(target=self._work, daemon=True, name="hands-free").start()

    def configure(self, **config):
        self.config.update({k: v for k, v in config.items() if v not in (None, "")})

    def set_enabled(self, on: bool):
        self.enabled = bool(on)
        if not self.enabled:
            while not self._jobs.empty():
                self._jobs.get_nowait()
            self.state = "off"
        elif self.state == "off":
            self.state = "listening"

    def _on_audio(self, samples, rate):
        from omnivoice.cli.esp32_mic import UtteranceDetector

        if self.detector is None or self.detector.rate != rate:
            self.detector = UtteranceDetector(rate, self._on_utterance)
        self.detector.muted = (self.playing and self.mute_while_playing) or not self.enabled
        self.detector.feed(samples)

    def _on_utterance(self, wav, ended_at):
        try:
            self._jobs.put_nowait((wav, self.detector.rate, ended_at))
        except queue.Full:
            logging.info("hands-free: busy, dropped a %.1fs utterance",
                         len(wav) / self.detector.rate)

    def _work(self):
        while True:
            wav, rate, ended_at = self._jobs.get()
            if not self.enabled:
                continue
            cfg = dict(self.config)
            try:
                who, score = None, None
                if self.speaker_recognizer is not None:
                    who, score, scores = self.speaker_recognizer.identify(wav, rate)
                    logging.info("speaker: %s (%.2f) %s", who, score,
                                 {k: round(v, 2) for k, v in scores.items()})
                    if self.only_speaker and who != self.only_speaker:
                        continue
                self.state = "translating"

                source, target, t_asr, t_mt, direction = self.translator(
                    wav, rate, cfg["direction"], cfg.get("rules"), cfg.get("auto", False)
                )
                d = _TR_DIRECTIONS[direction]
                if not target:
                    continue
                audio, t_tts, recorded = self.engine.synthesize(
                    target, cfg["ref_audio"], cfg["ref_text"], d["tts"],
                    cfg["num_step"], cfg["guidance"], cfg["speed"],
                )
                turn = {
                    "source": source, "target": target, "asr": t_asr, "mt": t_mt,
                    "tts": t_tts, "total": time.monotonic() - ended_at, "recorded": recorded,
                }
                self.turns.append(turn)
                logging.info(
                    "hands-free %s: %.1fs heard, %.0f dB over the room | recognize %.2fs +"
                    " translate %.2fs + voice %.2fs = %.2fs after you stopped | %s -> %s",
                    direction, len(wav) / rate, self.detector.last_over_room_db or 0,
                    t_asr, t_mt, t_tts, turn["total"], source, target,
                )
                if not self.enabled:
                    continue
                self.state = "playing"
                self.playing = True
                self._play(audio, self.engine.model.sampling_rate)
                time.sleep(self._PLAYBACK_TAIL_SECONDS)
            except Exception as e:
                logging.exception("hands-free turn failed")
                self.state = f"error: {type(e).__name__}: {e}"
                time.sleep(1.0)
            finally:
                self.playing = False
                if self.state in ("translating", "playing"):
                    self.state = "listening" if self.enabled else "off"

    def _play(self, audio, rate):
        if self.esp_speaker is None:
            self.sd.play(audio, rate, device=self.speaker)
            self.sd.wait()
            return
        # The speaker lives on the same ESP32 as the mic, so use the address
        # the mic stream was found at, unless one was given explicitly
        if not self.esp_speaker.ip and self.mic.esp_addr:
            self.esp_speaker.ip = self.mic.esp_addr[0]
        self.esp_speaker.play(audio, rate)
        self.esp_speaker.wait()

    def status_md(self) -> str:
        m = self.mic.status()
        if m["error"]:
            return f"**ESP32 mic:** {html.escape(m['error'])}"
        if not m["streaming"]:
            where = f" (last seen at {m['esp']})" if m["esp"] else ""
            return (
                f"**ESP32 mic:** not streaming{where}. Waiting for its beacon on UDP"
                f" {self.mic.sock.getsockname()[1]}: is it powered on and on the same WiFi"
                " as this laptop? If the network blocks broadcasts, restart with"
                " `--esp32-ip <its IP>` (it prints the IP on its serial monitor)."
            )
        total = m["packets"] + m["lost"]
        lost = 100 * m["lost"] / total if total else 0.0
        det = self.detector
        level = ""
        if det is not None:
            room = f" · room {det.floor_db:.0f} dBFS" if det.floor_db is not None else ""
            level = f" · level {det.level_db:.0f} dBFS{room}"
        state = self.state
        if state == "listening" and det is not None:
            if det.floor_db is None:
                state = "measuring the room level…"
            elif det.speaking_seconds is not None:
                state = f"hearing you ({det.speaking_seconds:.1f} s)"
        return (
            f"**ESP32 mic:** streaming from {m['esp']} · {m['sample_rate']} Hz"
            f" · lost {lost:.1f}%{level} · **{html.escape(state)}**"
        )


def _mono_float(audio):
    """Gradio numpy audio (int or float, mono or (T, C)) -> float32 mono."""
    sr, wav = audio
    wav = np.asarray(wav)
    if np.issubdtype(wav.dtype, np.integer):
        wav = wav.astype(np.float32) / np.iinfo(wav.dtype).max
    wav = wav.astype(np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return sr, wav


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------


def _to_int16(audio):
    return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)


def _tile(value, label, cls=""):
    return (
        f'<div class="fs-tile {cls}"><div class="fs-val">{value}</div>'
        f'<div class="fs-lbl">{label}</div></div>'
    )


def _stats_html(entry=None, steps=None):
    if entry is None:
        return (
            '<div class="fs-stats">'
            + _tile("—", "generation time")
            + _tile("—", "speech")
            + _tile("—", "faster than real time")
            + _tile("—", "per step")
            + _tile("—", "cold / warm")
            + "</div>"
        )
    seconds, speech = entry["seconds"], entry["speech"]
    if entry["recorded"]:
        path = _tile("Cold", "recorded a new length (one-time)", "fs-cold")
    else:
        path = _tile("Warm", "replayed a recorded length", "fs-warm")
    return (
        '<div class="fs-stats">'
        + _tile(f"{seconds:.2f} s", "generation time")
        + _tile(f"{speech:.2f} s", "speech")
        + _tile(f"{speech / max(seconds, 1e-9):.1f}×", "faster than real time")
        + _tile(f"≈{seconds / steps * 1000:.0f} ms", f"per step × {steps}")
        + path
        + "</div>"
    )


def _log_rows(history):
    rows = []
    for i, h in enumerate(history, 1):
        text = h["text"] if len(h["text"]) <= 60 else h["text"][:57] + "…"
        rows.append(
            [
                i,
                text,
                f"{h['speech']:.2f}",
                f"{h['seconds']:.2f}",
                f"{h['speech'] / max(h['seconds'], 1e-9):.1f}×",
                "cold (recorded)" if h["recorded"] else "warm",
            ]
        )
    return rows


def _summary(history):
    if not history:
        return "*No lines yet. Type one above, or run the script.*"
    speech = sum(h["speech"] for h in history)
    seconds = sum(h["seconds"] for h in history)
    cold = sum(h["recorded"] for h in history)
    warm = [h["seconds"] for h in history if not h["recorded"]]
    warm_txt = f" · warm lines average **{np.mean(warm):.2f} s**" if warm else ""
    return (
        f"**{len(history)} lines** · {speech:.1f} s of speech generated in "
        f"{seconds:.2f} s · **{speech / max(seconds, 1e-9):.1f}× real time** overall"
        f" · {cold} cold / {len(history) - cold} warm{warm_txt}"
    )


def _conversation_audio(history, sr):
    if not history:
        return None
    gap = np.zeros(int(_GAP_SECONDS * sr), dtype=np.float32)
    parts = []
    for i, h in enumerate(history):
        if i:
            parts.append(gap)
        parts.append(h["audio"])
    return sr, _to_int16(np.concatenate(parts))


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------


def build_app(
    engine: Engine,
    ref_audio: Optional[str] = None,
    ref_text: Optional[str] = None,
    language: str = "Auto",
    num_step: int = 16,
    translator: Optional[Translator] = None,
    translate_direction: str = "th-en",
    hands_free: Optional[HandsFree] = None,
    translate_directions=("th-en", "en-th"),
    translate_auto: bool = False,
) -> gr.Blocks:
    model = engine.model
    sr = model.sampling_rate
    examples = _EXAMPLE_LINES_EN if language == "English" else _EXAMPLE_LINES
    device = (
        torch.cuda.get_device_name(model.device)
        if model.device.type == "cuda"
        else str(model.device)
    )

    def _check(text, ref_aud):
        if not text or not text.strip():
            raise gr.Error("Type something to say first.")
        if not ref_aud:
            raise gr.Error("Add a reference voice under Voice & Settings.")

    def _make_entry(text, audio, seconds, recorded):
        return {
            "text": text,
            "audio": audio,
            "speech": len(audio) / sr,
            "seconds": seconds,
            "recorded": recorded,
        }

    # -- Conversation --------------------------------------------------------

    def speak(text, history, ref_aud, ref_txt, lang, steps, guidance, speed):
        _check(text, ref_aud)
        text = text.strip()
        try:
            audio, seconds, recorded = engine.synthesize(
                text, ref_aud, ref_txt, lang, steps, guidance, speed
            )
        except Exception as e:
            raise gr.Error(f"{type(e).__name__}: {e}")
        entry = _make_entry(text, audio, seconds, recorded)
        history = history + [entry]
        logging.info(
            "speak: %.2fs speech in %.2fs (%s)",
            entry["speech"], seconds, "cold" if recorded else "warm",
        )
        return (
            "",
            (sr, _to_int16(audio)),
            _stats_html(entry, int(steps)),
            _log_rows(history),
            _summary(history),
            _conversation_audio(history, sr),
            history,
        )

    def run_script(script, history, ref_aud, ref_txt, lang, steps, guidance, speed):
        lines = [line.strip() for line in (script or "").splitlines() if line.strip()]
        if not lines:
            raise gr.Error("The script is empty: one line per utterance.")
        _check(lines[0], ref_aud)
        entry = None
        for line in lines:
            try:
                audio, seconds, recorded = engine.synthesize(
                    line, ref_aud, ref_txt, lang, steps, guidance, speed
                )
            except Exception as e:
                raise gr.Error(f"{type(e).__name__}: {e}")
            entry = _make_entry(line, audio, seconds, recorded)
            history = history + [entry]
            # live log updates; audio is assembled once at the end so
            # autoplay does not cut lines off mid-run
            yield (
                gr.update(),
                _stats_html(entry, int(steps)),
                _log_rows(history),
                _summary(history),
                gr.update(),
                history,
            )
        yield (
            (sr, _to_int16(entry["audio"])),
            _stats_html(entry, int(steps)),
            _log_rows(history),
            _summary(history),
            _conversation_audio(history, sr),
            history,
        )

    def clear_conversation():
        return [], None, _stats_html(), [], _summary([]), None

    # -- Speed test ----------------------------------------------------------

    def compare(text, ref_aud, ref_txt, lang, orig_steps, steps, guidance):
        _check(text, ref_aud)
        runs = [
            (f"Stock · {int(orig_steps)} steps (original)", int(orig_steps), False),
            (f"Stock · {int(steps)} steps", int(steps), False),
            (f"Fast · {int(steps)} steps", int(steps), True),
        ]
        results = []
        for label, n, fast in runs:
            try:
                audio, seconds, recorded = engine.synthesize(
                    text.strip(), ref_aud, ref_txt, lang, n, guidance, fast=fast
                )
            except Exception as e:
                raise gr.Error(f"{type(e).__name__}: {e}")
            results.append((label, audio, seconds, recorded, fast))

        base = results[0][2]
        best = min(r[2] for r in results)
        rows = []
        for label, audio, seconds, recorded, fast in results:
            speech = len(audio) / sr
            note = ""
            if fast:
                note = " (cold: recorded this length; run again for warm)" if recorded else " (warm)"
            rows.append(
                f'<tr class="{"fs-best" if seconds == best else ""}">'
                f"<td>{html.escape(label)}{note}</td><td>{seconds:.2f} s</td>"
                f"<td>{speech:.2f} s</td><td>{speech / max(seconds, 1e-9):.1f}×</td>"
                f"<td>{base / max(seconds, 1e-9):.1f}×</td></tr>"
            )
        table = (
            '<table class="fs-table"><tr><th>Path</th><th>Generation</th>'
            "<th>Speech</th><th>× real time</th><th>Speedup vs original</th></tr>"
            + "".join(rows)
            + "</table>"
        )
        return [(sr, _to_int16(r[1])) for r in results] + [table]

    # -- Translate -----------------------------------------------------------

    def _tr_stats(turn=None):
        if turn is None:
            vals = [("—", "recognize (Whisper)"), ("—", "translate (NLLB)"),
                    ("—", "voice (OmniVoice)"), ("—", "total after you stopped")]
            return '<div class="fs-stats">' + "".join(_tile(v, l) for v, l in vals) + "</div>"
        path = (
            _tile("Cold", "voice recorded a new length", "fs-cold")
            if turn["recorded"]
            else _tile("Warm", "voice replayed a length", "fs-warm")
        )
        return (
            '<div class="fs-stats">'
            + _tile(f"{turn['asr']:.2f} s", "recognize (Whisper)")
            + _tile(f"{turn['mt']:.2f} s", "translate (NLLB)")
            + _tile(f"{turn['tts']:.2f} s", "voice (OmniVoice)")
            + _tile(f"{turn['total']:.2f} s", "total after you stopped")
            + path
            + "</div>"
        )

    def _tr_rows(turns):
        return [
            [i, t["source"], t["target"], f"{t['asr']:.2f}", f"{t['mt']:.2f}",
             f"{t['tts']:.2f}", f"{t['total']:.2f}", "cold" if t["recorded"] else "warm"]
            for i, t in enumerate(turns, 1)
        ]

    def _tr_summary(turns):
        if not turns:
            return "*No turns yet. Record a sentence.*"
        mean = lambda k: np.mean([t[k] for t in turns])
        warm = [t["total"] for t in turns if not t["recorded"]]
        warm_txt = f" (warm turns {np.mean(warm):.2f} s)" if warm else ""
        return (
            f"**{len(turns)} turns** · average **{mean('total'):.2f} s** after you stop"
            f"{warm_txt} = recognize {mean('asr'):.2f} + translate {mean('mt'):.2f}"
            f" + voice {mean('tts'):.2f}"
        )

    def translate_turn(rec, turns, direction, ref_aud, ref_txt, n_steps, guid, spd, rules=None,
                       auto=False):
        if rec is None:
            raise gr.Error("No recording arrived. Record a sentence, then press stop.")
        if not ref_aud:
            raise gr.Error("Add a reference voice under Voice & Settings.")
        t0 = time.perf_counter()
        sr_in, wav = _mono_float(rec)
        if len(wav) < 0.3 * sr_in:
            raise gr.Error("That recording is too short. Hold record while you speak.")
        try:
            source, target, t_asr, t_mt, direction = translator(wav, sr_in, direction, rules,
                                                                bool(auto))
            if not target:
                raise gr.Error("Didn't catch any speech. Try again a bit closer to the mic.")
            audio, t_tts, recorded = engine.synthesize(
                target, ref_aud, ref_txt, _TR_DIRECTIONS[direction]["tts"], n_steps, guid, spd
            )
        except gr.Error:
            raise
        except Exception as e:
            raise gr.Error(f"{type(e).__name__}: {e}")
        turn = {
            "source": source, "target": target, "asr": t_asr, "mt": t_mt,
            "tts": t_tts, "total": time.perf_counter() - t0, "recorded": recorded,
        }
        turns = turns + [turn]
        logging.info(
            "translate %s: recognize %.2fs + translate %.2fs + voice %.2fs = %.2fs | %s -> %s",
            direction, t_asr, t_mt, t_tts, turn["total"], source, target,
        )
        return (
            (sr, _to_int16(audio)),
            source,
            target,
            _tr_stats(turn),
            _tr_rows(turns),
            _tr_summary(turns),
            turns,
        )

    def _tr_labels(direction):
        """Labels for (mic, you-said box, translation box, output audio)."""
        d = _TR_DIRECTIONS[direction]
        return (f"Speak {d['said']}", f"You said ({d['said']})", d["tts"],
                f"{d['tts']}, in the reference voice")

    def set_direction(direction):
        return tuple(gr.update(label=label) for label in _tr_labels(direction))

    # -- Hands-free (ESP32 mic, only with --esp32) ----------------------------

    def hf_toggle(on):
        hands_free.set_enabled(on)
        return hands_free.status_md()

    def hf_set_mute(on):
        hands_free.mute_while_playing = bool(on)

    def hf_configure(direction, ref_aud_, ref_txt_, n_steps, guid, spd, rules=None, auto=None):
        hands_free.configure(
            direction=direction, ref_audio=ref_aud_, ref_text=ref_txt_,
            num_step=int(n_steps), guidance=float(guid), speed=float(spd),
        )
        if rules is not None:
            hands_free.config["rules"] = rules
        if auto is not None:
            hands_free.config["auto"] = bool(auto)

    def hf_tick(turns_, seen):
        """Status line, plus any turns the background worker added since."""
        new = hands_free.turns[seen:]
        if not new:
            return (hands_free.status_md(),) + (gr.update(),) * 6 + (seen,)
        turns_ = turns_ + new
        last = new[-1]
        return (
            hands_free.status_md(), last["source"], last["target"], _tr_stats(last),
            _tr_rows(turns_), _tr_summary(turns_), turns_, seen + len(new),
        )

    # -- Engine --------------------------------------------------------------

    def engine_status(message=""):
        cache = model._fast_graph_cache
        keys = sorted(cache, key=lambda k: (k[2], k[1], k[0]))
        lines = [
            f"**GPU:** {device} · **attention:** {model._fast_attn_backend}"
            f" · **CUDA graphs:** {'on' if model._fast_enable_cuda_graph else 'off'}",
        ]
        if torch.cuda.is_available():
            lines.append(
                f"**VRAM:** {torch.cuda.memory_allocated() / 1e9:.2f} GB in use,"
                f" {torch.cuda.memory_reserved() / 1e9:.2f} GB reserved"
            )
        lines.append(
            f"**Recorded lengths:** {len(keys)} (kept up to {model._fast_max_graphs})"
        )
        if message:
            lines.append(message)
        rows = "".join(
            f"<tr><td>≤ {u / engine.frame_rate:.2f} s</td><td>{c}</td><td>{b}</td>"
            f"<td>{scoring[0]:g}</td></tr>"
            for b, c, u, scoring in keys
        )
        table = (
            '<table class="fs-table"><tr><th>Speech up to</th><th>Prompt slot (tokens)</th>'
            f"<th>Lines per pass</th><th>Guidance</th></tr>{rows}</table>"
            if keys
            else "<p><em>Nothing recorded yet: the next line of each new length will be cold.</em></p>"
        )
        return "\n\n".join(lines), table

    def do_prewarm(seconds, ref_aud, ref_txt, lang, guidance):
        if not ref_aud:
            raise gr.Error("Add a reference voice under Voice & Settings.")
        n, dt = engine.prewarm(seconds, ref_aud, ref_txt, lang, guidance)
        return engine_status(f"Prewarm recorded **{n}** new lengths in {dt:.1f} s.")

    def do_reset():
        engine.reset()
        return engine_status("All recordings cleared: every length is cold again.")

    # =====================================================================
    # Layout
    # =====================================================================
    theme = gr.themes.Soft(font=["Inter", "Arial", "sans-serif"])
    with gr.Blocks(theme=theme, css=_CSS, title="OmniVoice Fast Speedup") as app:
        gr.Markdown(
            """
# OmniVoice Fast Speedup

Voice cloning on OmniVoice's **pure-PyTorch fast path**: packed CFG batch,
fused kernels and CUDA graphs, at reduced decoding steps.

- **Conversation**: speak lines one at a time, or run a whole script, with per-line timing
- **Speed Test**: the same line on the stock path and the fast path, side by side
- **Engine**: recorded lengths, VRAM, prewarm and reset

Built with [OmniVoice](https://github.com/k2-fsa/OmniVoice)
by Xiaomi AI Lab Next-gen Kaldi team.
"""
        )
        gr.Markdown(
            f"<span style='font-size:0.9em;color:#888;'>{html.escape(device)} · "
            f"{html.escape(language)} · {num_step} steps · the first line of each new "
            "length is a one-time ~0.4 s slower (cold); repeats are warm.</span>"
        )

        with gr.Accordion("Voice & Settings", open=False):
            with gr.Row():
                with gr.Column(scale=1):
                    ref_aud = gr.Audio(
                        value=ref_audio,
                        label="Reference Voice",
                        type="filepath",
                        elem_classes="compact-audio",
                    )
                    ref_txt = gr.Textbox(
                        value=ref_text,
                        label="Reference Transcript",
                        lines=2,
                        placeholder="Transcript of the reference audio. Leave empty"
                        " to auto-transcribe with Whisper (loaded on first use).",
                    )
                with gr.Column(scale=1):
                    lang = gr.Dropdown(
                        label="Language",
                        choices=_ALL_LANGUAGES,
                        value=language,
                        allow_custom_value=False,
                    )
                    steps = gr.Slider(
                        4, 64, value=num_step, step=1, label="Decoding Steps",
                        info="Lower = faster. Changing it does not re-record lengths.",
                    )
                    guidance = gr.Slider(
                        0.0, 4.0, value=2.0, step=0.1, label="Guidance Scale (CFG)",
                        info="Default 2.0. Each new value records its own lengths.",
                    )
                    speed = gr.Slider(
                        0.5, 1.5, value=1.0, step=0.05, label="Speed",
                        info="1.0 = normal. Changes the output length.",
                    )

        history = gr.State([])
        turns = gr.State([])

        with gr.Tabs(selected="translate" if translator else None):
            # ==============================================================
            # Translate (only with --translate)
            # ==============================================================
            if translator is not None:
                mic_label, source_label, target_label, out_label = _tr_labels(
                    translate_direction
                )
                with gr.TabItem("Translate", id="translate"):
                    gr.Markdown(
                        "**Push-to-talk:** pick a direction, click the mic, say a sentence,"
                        " then click stop. It transcribes (Whisper), translates (NLLB-200;"
                        " skipped when both languages match) and speaks the result in the"
                        " reference voice. Timing starts when you stop."
                    )
                    tr_dir = gr.Radio(
                        choices=[
                            (f"{_TR_DIRECTIONS[key]['said']} → {_TR_DIRECTIONS[key]['tts']}", key)
                            for key in translate_directions
                        ],
                        value=translate_direction,
                        label="Direction",
                    )
                    tr_auto = gr.Checkbox(
                        value=translate_auto,
                        label="Auto-detect Thai / English",
                        visible=translator.asr_kind == "fast"
                        and all(k in translate_directions for k in _TR_AUTO_PAIR),
                    )
                    tr_rules = gr.Textbox(
                        value=translator.rules,
                        lines=2,
                        label="Translation rules",
                        visible=translator.mt_kind == "llm",
                    )
                    if hands_free is not None:
                        with gr.Group():
                            hf_on = gr.Checkbox(
                                value=hands_free.enabled,
                                label="Hands-free: listen to the ESP32 mic, translate each"
                                " sentence and play it on this laptop's speakers",
                                info="A sentence ends after ~0.2 s of quiet.",
                            )
                            hf_mute = gr.Checkbox(
                                value=hands_free.mute_while_playing,
                                label="Ignore the mic while a translation plays",
                                info="Stops the speakers feeding back into the mic. With"
                                " headphones, turn it off to keep talking while it speaks.",
                            )
                            hf_status = gr.Markdown(hands_free.status_md())
                    with gr.Row():
                        with gr.Column(scale=1):
                            mic = gr.Audio(
                                sources=["microphone", "upload"],
                                type="numpy",
                                label=mic_label,
                            )
                            again_btn = gr.Button("Run this recording again")
                            tr_source = gr.Textbox(label=source_label, interactive=False)
                            tr_target = gr.Textbox(label=target_label, interactive=False)
                        with gr.Column(scale=1):
                            tr_audio = gr.Audio(
                                label=out_label,
                                type="numpy",
                                autoplay=True,
                                interactive=False,
                            )
                            tr_stats = gr.HTML(_tr_stats())
                            tr_summary = gr.Markdown(_tr_summary([]))
                    tr_log = gr.Dataframe(
                        headers=_TR_LOG_HEADERS,
                        value=[],
                        label="Turns",
                        interactive=False,
                        wrap=True,
                    )
                    tr_inputs = [mic, turns, tr_dir, ref_aud, ref_txt, steps, guidance, speed,
                                 tr_rules, tr_auto]
                    tr_outputs = [tr_audio, tr_source, tr_target, tr_stats, tr_log,
                                  tr_summary, turns]
                    mic.stop_recording(translate_turn, tr_inputs, tr_outputs)
                    mic.upload(translate_turn, tr_inputs, tr_outputs)
                    again_btn.click(translate_turn, tr_inputs, tr_outputs)
                    tr_dir.change(set_direction, tr_dir, [mic, tr_source, tr_target, tr_audio])
                    if hands_free is not None:
                        hf_on.change(hf_toggle, hf_on, hf_status, show_progress="hidden")
                        hf_mute.change(hf_set_mute, hf_mute, None, show_progress="hidden")
                        # a reloaded page shows the live settings, not the startup ones
                        app.load(lambda: (hands_free.enabled, hands_free.mute_while_playing),
                                 None, [hf_on, hf_mute])
                        hf_settings = [tr_dir, ref_aud, ref_txt, steps, guidance, speed,
                                       tr_rules, tr_auto]
                        for comp in hf_settings:
                            comp.change(hf_configure, hf_settings, None, show_progress="hidden")
                        hf_seen = gr.State(0)
                        gr.Timer(0.5).tick(
                            hf_tick,
                            [turns, hf_seen],
                            [hf_status, tr_source, tr_target, tr_stats, tr_log, tr_summary,
                             turns, hf_seen],
                            show_progress="hidden",
                        )

            # ==============================================================
            # Conversation
            # ==============================================================
            with gr.TabItem("Conversation"):
                with gr.Row():
                    with gr.Column(scale=1):
                        line = gr.Textbox(
                            label="Next line",
                            lines=2,
                            max_lines=6,
                            autofocus=True,
                            placeholder="Type a line and press Speak (or Enter)…",
                        )
                        with gr.Row():
                            speak_btn = gr.Button("Speak", variant="primary", scale=3)
                            clear_btn = gr.Button("Clear", scale=1)
                        gr.Examples(examples=[[t] for t in examples], inputs=[line])
                        with gr.Accordion("Run a whole script", open=False):
                            script = gr.Textbox(
                                value="\n".join(examples),
                                label="Script (one line per utterance)",
                                lines=6,
                            )
                            script_btn = gr.Button("Run script", variant="secondary")
                    with gr.Column(scale=1):
                        latest = gr.Audio(
                            label="Latest line",
                            type="numpy",
                            autoplay=True,
                            interactive=False,
                        )
                        stats = gr.HTML(_stats_html())
                        summary = gr.Markdown(_summary([]))
                log = gr.Dataframe(
                    headers=_LOG_HEADERS,
                    value=[],
                    label="Session log",
                    interactive=False,
                    wrap=True,
                )
                conversation = gr.Audio(
                    label="Whole conversation", type="numpy", interactive=False
                )

                settings = [ref_aud, ref_txt, lang, steps, guidance, speed]
                speak_outputs = [line, latest, stats, log, summary, conversation, history]
                speak_btn.click(speak, [line, history] + settings, speak_outputs)
                line.submit(speak, [line, history] + settings, speak_outputs)
                script_btn.click(
                    run_script,
                    [script, history] + settings,
                    [latest, stats, log, summary, conversation, history],
                )
                clear_btn.click(
                    clear_conversation,
                    None,
                    [history, latest, stats, log, summary, conversation],
                )

            # ==============================================================
            # Speed test
            # ==============================================================
            with gr.TabItem("Speed Test"):
                gr.Markdown(
                    "Runs one line three ways with the same voice: the stock code at"
                    " the original step count, the stock code at the reduced step"
                    " count, and the fast path. The first two take a few seconds."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        cmp_text = gr.Textbox(
                            value=examples[2], label="Line to test", lines=2
                        )
                        orig_steps = gr.Slider(
                            4, 64, value=32, step=1, label="Original steps (stock)"
                        )
                        cmp_btn = gr.Button("Run speed test", variant="primary")
                    with gr.Column(scale=1):
                        cmp_table = gr.HTML()
                with gr.Row():
                    cmp_audio = [
                        gr.Audio(label=label, type="numpy", interactive=False)
                        for label in ("Stock · original steps", "Stock · reduced steps", "Fast")
                    ]
                cmp_btn.click(
                    compare,
                    [cmp_text, ref_aud, ref_txt, lang, orig_steps, steps, guidance],
                    cmp_audio + [cmp_table],
                )

            # ==============================================================
            # Engine
            # ==============================================================
            with gr.TabItem("Engine"):
                gr.Markdown(
                    "Each recorded length is a captured CUDA graph that replays every"
                    " later line of a similar length. Recordings live as long as this"
                    " app runs; idle time does not expire them."
                )
                status_md = gr.Markdown()
                status_table = gr.HTML()
                with gr.Row():
                    prewarm_secs = gr.Slider(
                        2, 20, value=10, step=1, label="Prewarm lengths up to (seconds of speech)"
                    )
                with gr.Row():
                    prewarm_btn = gr.Button("Prewarm", variant="primary")
                    refresh_btn = gr.Button("Refresh")
                    reset_btn = gr.Button("Reset (make every length cold)", variant="stop")
                prewarm_btn.click(
                    do_prewarm,
                    [prewarm_secs, ref_aud, ref_txt, lang, guidance],
                    [status_md, status_table],
                )
                refresh_btn.click(engine_status, None, [status_md, status_table])
                reset_btn.click(do_reset, None, [status_md, status_table])
                app.load(engine_status, None, [status_md, status_table])

    return app


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fast_speedup",
        description="Gradio demo for OmniVoice's pure-PyTorch fast decoding path.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--model", default="k2-fsa/OmniVoice", help="Checkpoint path or HF repo id.")
    parser.add_argument("--device", default=None, help="Device. Auto-detected if not specified.")
    parser.add_argument("--ip", default="127.0.0.1", help="Server IP (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8010, help="Server port (default: 8010).")
    parser.add_argument("--share", action="store_true", default=False, help="Create public link.")
    parser.add_argument("--inbrowser", action="store_true", default=False,
                        help="Open the app in the default browser once it is up.")
    parser.add_argument("--ref-audio", default=None, help="Default reference voice.")
    parser.add_argument("--ref-text", default=None, help="Transcript of --ref-audio.")
    parser.add_argument("--ref-text-file", default=None,
                        help="Read the transcript from a UTF-8 file (overrides --ref-text).")
    parser.add_argument("--language", default=None, help="Default language, e.g. Thai or th.")
    parser.add_argument("--num-step", type=int, default=16, help="Default decoding steps (default: 16).")
    parser.add_argument("--prewarm-seconds", type=float, default=0.0,
                        help="Record lengths up to this many seconds at startup (default 0: off).")
    parser.add_argument("--prewarm-text-file", default=None,
                        help="Sample texts (one per line) for the prewarm length sweep.")
    parser.add_argument("--translate", action="store_true", default=False,
                        help="Add the push-to-talk Thai <-> English tab (loads Whisper"
                        f" and {_TR_MT_MODEL}).")
    parser.add_argument("--mt", choices=["llm", "nllb"], default="llm")
    parser.add_argument("--llama-server", default=shutil.which("llama-server"))
    parser.add_argument("--llm-gguf", default=None)
    parser.add_argument("--llm-url", default=None)
    parser.add_argument("--llm-model", default="typhoon-translate")
    parser.add_argument("--translate-rules", default="")
    parser.add_argument("--translate-rules-file", default=None)
    parser.add_argument("--asr", choices=["fast", "hf"], default="fast")
    parser.add_argument("--asr-model", default=_TR_ASR_MODEL)
    parser.add_argument("--asr-compute-type", default="int8_float16")
    parser.add_argument("--translate-auto", action="store_true", default=False)
    parser.add_argument("--panel-port", type=int, default=None)
    parser.add_argument("--translate-directions", nargs="+", choices=list(_TR_DIRECTIONS),
                        default=["th-en", "en-th"],
                        help="With --translate: the directions the tab offers, in order"
                        " (default: th-en en-th).")
    parser.add_argument("--translate-direction", choices=list(_TR_DIRECTIONS), default=None,
                        help="With --translate: the direction selected at startup"
                        " (default: the first of --translate-directions). It can be"
                        " switched in the tab.")
    parser.add_argument("--esp32", action="store_true", default=False,
                        help="With --translate and --ref-audio: hands-free mode with the ESP32"
                        " WiFi mic (esp32_mic_stream.ino). Listens on UDP 5005, translates"
                        " each sentence and plays it on the laptop's speakers.")
    parser.add_argument("--esp32-ip", default=None,
                        help="With --esp32: the ESP32's IP, if the network blocks its"
                        " discovery broadcasts.")
    parser.add_argument("--speaker-device", default=None,
                        help="With --esp32: output device name or number for hands-free"
                        " playback (default: the system default).")
    parser.add_argument("--esp32-speaker", action="store_true", default=False,
                        help="With --esp32: play translations on the ESP32's I2S speaker"
                        " (esp32_mic_stream.ino, UDP 5007) instead of this laptop's speakers.")
    parser.add_argument("--esp32-speaker-ip", default=None,
                        help="With --esp32-speaker: the ESP32's IP (default: the address its"
                        " mic stream comes from).")
    parser.add_argument("--esp32-speaker-rate", type=int, default=16000,
                        help="With --esp32-speaker: the ESP32's SAMPLE_RATE (default 16000).")
    parser.add_argument("--prewarm-english-seconds", type=float, default=None,
                        help="With --translate: record English output lengths up to this"
                        " many seconds at startup (default: same as --prewarm-seconds).")
    parser.add_argument("--enroll", nargs="+", default=None, metavar="NAME=FILE",
                    help="With --esp32: enrolled speakers, e.g. Luke=luke_enroll.wav")
    parser.add_argument("--only-speaker", default=None,
                        help="With --enroll: translate only this enrolled speaker.")
    parser.add_argument("--speaker-threshold", type=float, default=0.45)
    return parser


def main(argv=None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.esp32 and not (args.translate and args.ref_audio):
        parser.error("--esp32 needs --translate and --ref-audio")
    if args.translate_direction is None:
        args.translate_direction = args.translate_directions[0]
    elif args.translate_direction not in args.translate_directions:
        parser.error("--translate-direction must be one of --translate-directions")
    device = args.device or get_best_device()

    logging.info(f"Loading model from {args.model}, device={device} ...")
    model = OmniVoice.from_pretrained(args.model, device_map=device, dtype=torch.float16)

    prewarm_texts = None
    if args.prewarm_text_file:
        with open(args.prewarm_text_file, encoding="utf-8") as f:
            prewarm_texts = [line.strip() for line in f if line.strip()]
    engine = Engine(model, prewarm_texts=prewarm_texts)

    # before the warmup and prewarm record CUDA graphs (see Translator)
    translator = None
    if args.translate:
        t0 = time.perf_counter()
        rules = args.translate_rules
        if args.translate_rules_file:
            with open(args.translate_rules_file, encoding="utf-8") as f:
                rules = f.read().strip()
        translator = Translator(
            engine, mt=args.mt, asr=args.asr, asr_model=args.asr_model,
            asr_compute_type=args.asr_compute_type, llm_url=args.llm_url,
            llama_server=args.llama_server, llm_gguf=args.llm_gguf,
            llm_model=args.llm_model, rules=rules,
        )
        logging.info(f"Translate models loaded in {time.perf_counter() - t0:.1f}s")

    ref_text = _read_ref_text(args)
    language = _language_choice(args.language)
    if args.ref_audio:
        # encode the default voice and pay one-time CUDA/cuBLAS init now
        t0 = time.perf_counter()
        engine.synthesize(
            (ref_text or "Hello.")[:8], args.ref_audio, ref_text, language,
            args.num_step, 2.0,
        )
        logging.info(f"Voice encoded + warmup: {time.perf_counter() - t0:.1f}s")
        if args.prewarm_seconds > 0:
            n, dt = engine.prewarm(
                args.prewarm_seconds, args.ref_audio, ref_text, language, 2.0
            )
            logging.info(f"Prewarmed {n} lengths in {dt:.1f}s")

    if translator is not None:
        t0 = time.perf_counter()
        if args.ref_audio:
            # first Whisper/NLLB/English-voice calls pay one-time init: run
            # the reference speech through a direction that hears its
            # language, then NLLB once for each direction that translates
            from omnivoice.utils.audio import load_audio

            dirs = args.translate_directions
            warm = next((k for k in dirs if _TR_DIRECTIONS[k]["said"] == language), dirs[0])
            source, target, _, _, _ = translator(
                load_audio(args.ref_audio, 16000)[0], 16000, warm
            )
            with engine.lock:
                for k in dirs:
                    translator.translate_text(source or "Hello.", k)
            if _TR_DIRECTIONS[warm]["tts"] != language:
                engine.synthesize(target or "Hello.", args.ref_audio, ref_text,
                                  _TR_DIRECTIONS[warm]["tts"], args.num_step, 2.0)
            logging.info(f"Translate warmup ({warm}): {source!r} -> {target!r}")
            en_seconds = args.prewarm_english_seconds
            if en_seconds is None:
                en_seconds = args.prewarm_seconds
            if en_seconds > 0:
                n, dt = engine.prewarm(en_seconds, args.ref_audio, ref_text,
                                       "English", 2.0, texts=_EN_PREWARM)
                logging.info(f"Prewarmed {n} English lengths in {dt:.1f}s")
        logging.info(f"Translate tab ready in {time.perf_counter() - t0:.1f}s")

    hands_free = None
    if args.esp32:
        speaker = args.speaker_device
        if speaker is not None and speaker.isdigit():
            speaker = int(speaker)
        esp_speaker = None
        if args.esp32_speaker:
            from omnivoice.cli.esp32_speaker import Esp32Speaker

            esp_speaker = Esp32Speaker(ip=args.esp32_speaker_ip or args.esp32_ip,
                                       esp_rate=args.esp32_speaker_rate)
        recognizer = None
        if args.enroll:
            from omnivoice.cli.esp32_mic import SpeakerRecognizer
            files = dict(item.split("=", 1) for item in args.enroll)
            recognizer = SpeakerRecognizer(files, threshold=args.speaker_threshold)
        hands_free = HandsFree(
            engine, translator,
            dict(direction=args.translate_direction, ref_audio=args.ref_audio,
                 ref_text=ref_text, num_step=args.num_step, guidance=2.0, speed=1.0,
                 auto=args.translate_auto),
            esp_ip=args.esp32_ip, speaker=speaker, esp_speaker=esp_speaker,
            speaker_recognizer=recognizer, only_speaker=args.only_speaker,
        )
        logging.info("Hands-free: listening for the ESP32 mic on UDP 5005")

    if args.panel_port and translator is not None:
        from omnivoice.cli.panel import start_panel

        start_panel(engine, translator, hands_free, _TR_DIRECTIONS, args.panel_port,
                    ref_audio=args.ref_audio, ref_text=ref_text, num_step=args.num_step)

    app = build_app(
        engine,
        ref_audio=args.ref_audio,
        ref_text=ref_text,
        language=language,
        num_step=args.num_step,
        translator=translator,
        translate_direction=args.translate_direction,
        hands_free=hands_free,
        translate_directions=args.translate_directions,
        translate_auto=args.translate_auto,
    )
    app.queue().launch(
        server_name=args.ip,
        server_port=args.port,
        share=args.share,
        inbrowser=args.inbrowser,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())