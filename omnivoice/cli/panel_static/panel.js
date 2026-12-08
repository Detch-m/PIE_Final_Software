const $ = (id) => document.getElementById(id);
let S = null;
let busy = false;

async function api(path, body, isAudio) {
  const opt = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": isAudio ? "audio/wav" : "application/json" },
    body: isAudio ? body : JSON.stringify(body),
  };
  const r = await fetch(path, opt);
  return r.json();
}

// ---- recording: 16-bit PCM WAV made in the browser (no ffmpeg needed on the laptop) ----
let rec = null;

async function startRec(onLevel) {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
  });
  let ctx;
  try { ctx = new AudioContext({ sampleRate: 16000 }); } catch (e) { ctx = new AudioContext(); }
  const src = ctx.createMediaStreamSource(stream);
  const proc = ctx.createScriptProcessor(4096, 1, 1);
  const chunks = [];
  proc.onaudioprocess = (e) => {
    const x = new Float32Array(e.inputBuffer.getChannelData(0));
    chunks.push(x);
    if (onLevel) {
      let s = 0;
      for (const v of x) s += v * v;
      onLevel(Math.min(1, Math.sqrt(s / x.length) * 8));
    }
  };
  src.connect(proc);
  proc.connect(ctx.destination);
  rec = { stream, ctx, src, proc, chunks };
}

function stopRec() {
  if (!rec) return null;
  const { stream, ctx, src, proc, chunks } = rec;
  rec = null;
  src.disconnect(); proc.disconnect();
  stream.getTracks().forEach((t) => t.stop());
  const rate = ctx.sampleRate;
  ctx.close();
  let n = 0;
  for (const c of chunks) n += c.length;
  const pcm = new Float32Array(n);
  let o = 0;
  for (const c of chunks) { pcm.set(c, o); o += c.length; }
  return wav(pcm, rate);
}

function wav(pcm, rate) {
  const buf = new ArrayBuffer(44 + pcm.length * 2);
  const v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, "RIFF"); v.setUint32(4, 36 + pcm.length * 2, true); str(8, "WAVE"); str(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true);
  v.setUint16(34, 16, true); str(36, "data"); v.setUint32(40, pcm.length * 2, true);
  for (let i = 0; i < pcm.length; i++) {
    const s = Math.max(-1, Math.min(1, pcm[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}

// ---- rendering ----
function setStatus(text, kind) {
  const el = $("status");
  el.textContent = text;
  el.className = "status" + (kind ? " " + kind : "");
}

function render(st) {
  S = st;
  const s = st.settings;
  for (const b of $("input").children) b.classList.toggle("on", b.dataset.v === s.input);
  for (const b of $("output").children) {
    b.classList.toggle("on", s.input !== "auto" && b.dataset.v === s.output);
    b.disabled = s.input === "auto" || b.dataset.v === s.input;
  }
  $("voices").innerHTML = "";
  st.voices.forEach((v, i) => {
    const b = document.createElement("button");
    b.innerHTML = `<small>V${i + 1}</small>${v.name}`;
    b.classList.toggle("on", v.id === s.voice);
    b.onclick = () => save({ voice: v.id });
    $("voices").appendChild(b);
  });
  $("speed").value = s.speed; $("speedOut").textContent = Number(s.speed).toFixed(2) + "×";
  $("pause").value = s.pause; $("pauseOut").textContent = Number(s.pause).toFixed(2) + " s";
  if (document.activeElement !== $("rules")) $("rules").value = s.rules;
  if (document.activeElement !== $("vocab")) $("vocab").value = s.vocab;
  $("ctx").checked = s.keep_context;
  $("filterNote").textContent = st.speaker_filter
    ? "Hands-free translates only your calibrated voice."
    : (st.calibrated ? "Your voice is saved as “My voice”." : "");
  const hf = st.hands_free;
  $("hfWrap").hidden = !hf;
  if (hf) $("hf").checked = hf.enabled;
  if (!busy && !rec) {
    if (hf && hf.enabled) {
      const live = hf.mic && hf.mic.streaming;
      const kind = hf.state === "listening" ? "ok" : (hf.state.startsWith("error") ? "rec" : "busy");
      setStatus(live ? "Hands-free: " + hf.state : "Hands-free: waiting for the ESP32 mic", live ? kind : "busy");
    } else {
      setStatus("Ready", "ok");
    }
  }
  $("log").innerHTML = "";
  st.turns.slice().reverse().forEach((t) => {
    const li = document.createElement("li");
    li.innerHTML = `<div class="src"></div><div class="tgt"></div><div class="meta"></div>`;
    li.querySelector(".src").textContent = t.source;
    li.querySelector(".tgt").textContent = t.target;
    li.querySelector(".meta").textContent = t.path + (t.total ? ` · ${t.total.toFixed(2)} s` : "");
    $("log").appendChild(li);
  });
}

async function save(change) { render(await api("/api/settings", change)); }

// ---- step 2: language and voice ----
$("input").onclick = (e) => { if (e.target.dataset.v) save({ input: e.target.dataset.v }); };
$("output").onclick = (e) => { if (e.target.dataset.v && !e.target.disabled) save({ output: e.target.dataset.v }); };
$("swap").onclick = () => {
  const s = S.settings;
  if (s.input === "auto") return;
  save({ input: s.output, output: s.input });
};

// ---- step 3: settings ----
$("speed").oninput = () => { $("speedOut").textContent = Number($("speed").value).toFixed(2) + "×"; };
$("speed").onchange = () => save({ speed: Number($("speed").value) });
$("pause").oninput = () => { $("pauseOut").textContent = Number($("pause").value).toFixed(2) + " s"; };
$("pause").onchange = () => save({ pause: Number($("pause").value) });
$("rules").onchange = () => save({ rules: $("rules").value });
$("vocab").onchange = () => save({ vocab: $("vocab").value });
$("ctx").onchange = () => save({ keep_context: $("ctx").checked });
$("hf").onchange = async () => render(await api("/api/hands_free", { enabled: $("hf").checked }));

// ---- push to talk ----
async function pttDown() {
  if (busy || rec) return;
  try {
    await startRec();
    $("ptt").classList.add("rec"); $("pttLabel").textContent = "Listening…";
    setStatus("Recording", "rec");
  } catch (e) {
    setStatus("Microphone blocked: " + e.message, "rec");
  }
}

async function pttUp() {
  if (!rec) return;
  const blob = stopRec();
  busy = true;
  $("ptt").classList.remove("rec"); $("ptt").classList.add("busy");
  $("pttLabel").textContent = "Translating…"; setStatus("Translating", "busy");
  try {
    const r = await api("/api/translate", blob, true);
    if (r.error) {
      setStatus(r.error, "rec");
    } else {
      $("result").hidden = false;
      $("saidLabel").textContent = "You said (" + r.said + ")";
      $("heardLabel").textContent = "Translation (" + r.tts + ")";
      $("said").textContent = r.source; $("heard").textContent = r.target;
      const t = r.times;
      $("times").textContent = `recognize ${t.recognize} s · translate ${t.translate} s · voice ${t.voice} s · total ${t.total} s`;
      new Audio(r.audio).play();
      setStatus("Done", "ok");
    }
  } catch (e) {
    setStatus("Error: " + e.message, "rec");
  }
  busy = false;
  $("ptt").classList.remove("busy"); $("pttLabel").textContent = "Hold to talk";
  render(await api("/api/state"));
}

$("ptt").addEventListener("pointerdown", (e) => { e.preventDefault(); pttDown(); });
$("ptt").addEventListener("pointerup", pttUp);
$("ptt").addEventListener("pointerleave", pttUp);
let spaceDown = false;
document.addEventListener("keydown", (e) => {
  if (e.code === "Space" && !spaceDown && !["TEXTAREA", "INPUT"].includes(document.activeElement.tagName)) {
    e.preventDefault(); spaceDown = true; pttDown();
  }
});
document.addEventListener("keyup", (e) => {
  if (e.code === "Space" && spaceDown) { e.preventDefault(); spaceDown = false; pttUp(); }
});

// ---- step 1: calibration ----
function showCalib() { $("calib").hidden = false; $("calibMsg").textContent = ""; $("meterBar").style.width = "0"; }
$("recal").onclick = showCalib;
$("calibSkip").onclick = () => {
  if (rec) stopRec();
  try { localStorage.setItem("calibSkipped", "1"); } catch (e) {}
  $("calib").hidden = true;
};
$("calibGo").onclick = async () => {
  const go = $("calibGo");
  go.disabled = true;
  try {
    await startRec((lvl) => { $("meterBar").style.width = Math.round(lvl * 100) + "%"; });
  } catch (e) {
    $("calibMsg").textContent = "Microphone blocked: " + e.message; go.disabled = false; return;
  }
  for (let s = 6; s > 0; s--) {
    $("calibMsg").textContent = `Recording… ${s} s`;
    await new Promise((r) => setTimeout(r, 1000));
  }
  const blob = stopRec();
  $("meterBar").style.width = "0";
  $("calibMsg").textContent = "Saving your voice…";
  try {
    const r = await api("/api/calibrate", blob, true);
    if (r.error) {
      $("calibMsg").textContent = r.error;
    } else {
      $("calibMsg").textContent = `Heard (${r.language}): ${r.heard}` + (r.note ? " " + r.note : "");
      render(r.state);
      setTimeout(() => { $("calib").hidden = true; }, 2500);
    }
  } catch (e) {
    $("calibMsg").textContent = "Error: " + e.message;
  }
  go.disabled = false;
};

// ---- start ----
(async () => {
  const st = await api("/api/state");
  render(st);
  let skipped = false;
  try { skipped = localStorage.getItem("calibSkipped") === "1"; } catch (e) {}
  if (!st.calibrated && !skipped) showCalib();
  setInterval(async () => {
    if (busy || rec) return;
    try { render(await api("/api/state")); } catch (e) { setStatus("Lost connection to the laptop app", "rec"); }
  }, 1000);
})();
