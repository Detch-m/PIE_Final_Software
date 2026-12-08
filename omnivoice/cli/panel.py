"""Control panel for the translator mask: a small web page (panel_static/) and a JSON API, served on its
own port next to the Gradio app and using the same engine, translator and hands-free objects.

  1  calibrate the wearer's voice (speaker filter for hands-free, and "My voice" for the voice clone)
  2  input / output language (or auto) and the voice the translation is spoken in
  3  voice speed, pause length, translation rules (skill.md), protected words, keep context

Start it with fast_speedup.py --translate --panel-port 8020, then open http://127.0.0.1:8020
"""

import base64
import io
import logging
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import soundfile as sf

STATIC = Path(__file__).with_name("panel_static")
LANGS = {"th": "ไทย", "en": "English"}
VOICES = [
    ("detch", "Detch", "Detch_Thai.mp3", "omnivoice/Transcript_Detch.md"),
    ("claire", "Claire", "ClaireVoice.mp3", "omnivoice/Transcript_Claire.md"),
]
ENROLL_DIR = Path("enroll")
SKILL_FILE = Path("skill.md")
CONTEXT_TURNS = 2


def _wav_b64(audio, rate):
    buf = io.BytesIO()
    sf.write(buf, np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1, 1), rate,
             format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()


def _read_wav(data):
    wav, sr = sf.read(io.BytesIO(data), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav, sr


class Panel:
    def __init__(self, engine, translator, hands_free, directions, ref_audio=None, ref_text=None,
                 num_step=16):
        self.engine = engine
        self.translator = translator
        self.hands_free = hands_free
        self.directions = directions
        self.lock = threading.Lock()
        self.voices = {}
        for key, name, audio, text in VOICES:
            if Path(audio).exists() and Path(text).exists():
                self.voices[key] = dict(name=name, audio=audio,
                                        text=Path(text).read_text(encoding="utf-8").strip())
        if ref_audio and not any(v["audio"] == ref_audio for v in self.voices.values()):
            self.voices["start"] = dict(name=Path(ref_audio).stem, audio=ref_audio, text=ref_text or "")
        mine = ENROLL_DIR / "wearer.wav"
        if mine.exists() and (ENROLL_DIR / "wearer.txt").exists():
            self.voices["mine"] = dict(name="My voice", audio=str(mine),
                                       text=(ENROLL_DIR / "wearer.txt").read_text(encoding="utf-8").strip())
        first = next((k for k, v in self.voices.items() if v["audio"] == ref_audio), None)
        self.settings = dict(
            input="th", output="en", voice=first or next(iter(self.voices), None), speed=1.0,
            pause=0.2, steps=int(num_step), keep_context=False,
            rules=SKILL_FILE.read_text(encoding="utf-8") if SKILL_FILE.exists() else "",
            vocab="",
        )
        self.calibrated = mine.exists()
        self.filter_on = False
        self.context = deque(maxlen=CONTEXT_TURNS)
        self.turns = deque(maxlen=20)
        from concurrent.futures import ThreadPoolExecutor

        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="panel")
        self.pool.submit(self._warm, ref_audio)
        if hands_free is not None:
            hands_free.translator = self._HandsFreeTranslator(self)
            self._sync_hands_free()

    def _warm(self, ref_audio):
        try:
            from omnivoice.utils.audio import load_audio

            t0 = time.perf_counter()
            wav = load_audio(ref_audio, 16000)[0] if ref_audio else np.zeros(32000, np.float32)
            self.translator(wav, 16000, "th-en", "", False)
            self.translator(wav, 16000, "th-en", "", True)
            audio, text = self._voice()
            self.engine.synthesize("Hello.", audio, text, "English", self.settings["steps"], 2.0)
            logging.info(f"panel: warmed up in {time.perf_counter() - t0:.1f}s")
        except Exception:
            logging.exception("panel: warm-up failed")

    class _HandsFreeTranslator:
        def __init__(self, panel):
            self.panel = panel

        def __call__(self, wav, rate, direction, rules=None, auto=False):
            p = self.panel
            out = p.translator(wav, rate, p._direction(), p._rules(), p.settings["input"] == "auto")
            p._remember(out)
            if out[1]:
                p.turns.append(dict(source=out[0], target=out[1], total=0, path="hands-free"))
            return out

    def _direction(self):
        s = self.settings
        if s["input"] == "auto":
            return "th-en"
        key = f"{s['input']}-{s['output']}"
        return key if key in self.directions else "th-en"

    def _rules(self):
        s = self.settings
        lines = [l.strip() for l in (s["rules"] or "").splitlines() if l.strip() and not l.startswith("#")]
        for w in (s["vocab"] or "").splitlines():
            if "=" in w:
                a, b = (x.strip() for x in w.split("=", 1))
                if a and b:
                    lines.append(f'Translate "{a}" as "{b}".')
            elif w.strip():
                lines.append(f'Keep "{w.strip()}" exactly as it is; do not translate it.')
        if s["keep_context"] and self.context:
            said = " | ".join(f'"{src}" -> "{tgt}"' for src, tgt in self.context)
            lines.append("Earlier in this conversation: " + said + ". Use this only to keep names,"
                         " pronouns and tone consistent; translate only the Source Text.")
        return "\n".join(lines)

    def _remember(self, out):
        source, target, t_asr, t_mt, direction = out
        if source and target:
            self.context.append((source, target))

    def _voice(self):
        v = self.voices.get(self.settings["voice"]) or next(iter(self.voices.values()))
        return v["audio"], v["text"]

    def _sync_hands_free(self):
        hf = self.hands_free
        if hf is None:
            return
        from omnivoice.cli import esp32_mic

        esp32_mic.HANGOVER_SECONDS = float(self.settings["pause"])
        audio, text = self._voice()
        hf.configure(direction=self._direction(), ref_audio=audio, ref_text=text,
                     num_step=self.settings["steps"], speed=float(self.settings["speed"]))

    def _encode_voice_soon(self, key):
        v = self.voices.get(key)
        if not v:
            return

        def run():
            t0 = time.perf_counter()
            tts = self.directions[self._direction()]["tts"]
            self.engine.synthesize("Hello, nice to meet you." if tts == "English" else "สวัสดี ยินดีที่ได้รู้จัก",
                                   v["audio"], v["text"], tts, self.settings["steps"], 2.0)
            logging.info(f"panel: voice {v['name']} ready in {time.perf_counter() - t0:.2f}s")

        self.pool.submit(run)

    def update(self, new):
        if new.get("voice") and new["voice"] != self.settings["voice"]:
            self._encode_voice_soon(new["voice"])
        with self.lock:
            s = self.settings
            for k in ("input", "output", "voice", "rules", "vocab"):
                if k in new and new[k] is not None:
                    s[k] = str(new[k])
            if "speed" in new:
                s["speed"] = min(1.5, max(0.8, float(new["speed"])))
            if "pause" in new:
                s["pause"] = min(1.0, max(0.1, float(new["pause"])))
            if "keep_context" in new:
                s["keep_context"] = bool(new["keep_context"])
                if not s["keep_context"]:
                    self.context.clear()
            if s["input"] in LANGS and s["output"] == s["input"]:
                s["output"] = "en" if s["input"] == "th" else "th"
            if "rules" in new:
                SKILL_FILE.write_text(s["rules"], encoding="utf-8")
            self._sync_hands_free()
        return self.state()

    def state(self):
        hf = self.hands_free
        turns = list(self.turns)
        return dict(
            settings=self.settings,
            languages=LANGS,
            voices=[dict(id=k, name=v["name"]) for k, v in self.voices.items()],
            calibrated=self.calibrated,
            speaker_filter=self.filter_on,
            hands_free=None if hf is None else dict(enabled=hf.enabled, state=hf.state,
                                                    mic=hf.mic.status()),
            turns=[dict(source=t["source"], target=t["target"], total=round(t.get("total", 0), 2),
                        path=t.get("path", "panel")) for t in turns[-8:]],
        )

    def translate(self, data):
        wav, sr = _read_wav(data)
        if len(wav) < 0.3 * sr:
            return dict(error="That recording is too short. Hold the button while you speak.")
        t0 = time.perf_counter()
        with self.lock:
            direction, rules = self._direction(), self._rules()
            auto = self.settings["input"] == "auto"
            audio_ref, text_ref = self._voice()
            steps, speed = self.settings["steps"], self.settings["speed"]
        out = self.translator(wav, sr, direction, rules, auto)
        source, target, t_asr, t_mt, used = out
        if not target:
            return dict(error="Didn't catch any speech. Try again a bit closer to the mic.", source=source)
        self._remember(out)
        audio, t_tts, _ = self.engine.synthesize(target, audio_ref, text_ref, self.directions[used]["tts"],
                                                 steps, 2.0, speed)
        turn = dict(source=source, target=target, asr=t_asr, mt=t_mt, tts=t_tts,
                    total=time.perf_counter() - t0, path="panel")
        self.turns.append(turn)
        d = self.directions[used]
        return dict(source=source, target=target, direction=used, said=d["said"], tts=d["tts"],
                    times=dict(recognize=round(t_asr, 2), translate=round(t_mt, 2), voice=round(t_tts, 2),
                               total=round(turn["total"], 2)),
                    audio=_wav_b64(audio, self.engine.model.sampling_rate))

    def calibrate(self, data):
        from scipy.signal import resample_poly

        wav, sr = _read_wav(data)
        if len(wav) < 2.0 * sr:
            return dict(error="Please record at least 2 seconds.")
        if sr != 16000:
            from math import gcd

            g = gcd(int(sr), 16000)
            wav = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)
        ENROLL_DIR.mkdir(exist_ok=True)
        path = ENROLL_DIR / "wearer.wav"
        sf.write(path, wav, 16000, subtype="PCM_16")
        with self.engine.lock:
            text, lang = self.translator._transcribe(wav, 16000, "th", True)
        (ENROLL_DIR / "wearer.txt").write_text(text, encoding="utf-8")
        with self.lock:
            self.voices["mine"] = dict(name="My voice", audio=str(path), text=text)
            self.calibrated = True
        self._encode_voice_soon("mine")
        note = ""
        if self.hands_free is not None:
            try:
                from omnivoice.cli.esp32_mic import SpeakerRecognizer

                rec = SpeakerRecognizer({"wearer": str(path)}, threshold=0.45)
                self.hands_free.speaker_recognizer = rec
                self.hands_free.only_speaker = "wearer"
                self.filter_on = True
            except Exception as e:
                logging.exception("panel: speaker filter unavailable")
                note = f"Speaker filter unavailable ({type(e).__name__}: {e})."
        return dict(ok=True, heard=text, language=LANGS.get(lang, lang), note=note, state=self.state())

    def set_hands_free(self, on):
        if self.hands_free is not None:
            self.hands_free.set_enabled(bool(on))
        return self.state()


def start_panel(engine, translator, hands_free, directions, port, host="127.0.0.1", ref_audio=None,
                ref_text=None, num_step=16):
    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.responses import FileResponse, JSONResponse

    panel = Panel(engine, translator, hands_free, directions, ref_audio, ref_text, num_step)
    app = FastAPI()

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/static/{name}")
    def static(name: str):
        path = (STATIC / name).resolve()
        if path.parent != STATIC.resolve() or not path.exists():
            return JSONResponse({"error": "not found"}, status_code=404)
        return FileResponse(path)

    @app.get("/api/state")
    def state():
        return panel.state()

    @app.post("/api/settings")
    async def settings(request: Request):
        return panel.update(await request.json())

    @app.post("/api/translate")
    async def translate(request: Request):
        data = await request.body()
        try:
            return await _run(panel.translate, data)
        except Exception as e:
            logging.exception("panel translate failed")
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)

    @app.post("/api/calibrate")
    async def calibrate(request: Request):
        data = await request.body()
        try:
            return await _run(panel.calibrate, data)
        except Exception as e:
            logging.exception("panel calibrate failed")
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)

    @app.post("/api/hands_free")
    async def hands_free_switch(request: Request):
        return panel.set_hands_free((await request.json()).get("enabled"))

    async def _run(fn, *args):
        import asyncio

        return await asyncio.wrap_future(panel.pool.submit(fn, *args))

    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True, name="panel").start()
    logging.info(f"Panel: http://{host}:{port}")
    return panel
