"""Build the online test for human observers (same scenes as the models, questions in Spanish).

Writes a folder ready for GitHub Pages:
    <out>/index.html   the whole study (images embedded, no external resources)
    <out>/config.js    ENDPOINT = URL of the Google Apps Script web app that stores the answers
                       (see human_study/apps_script.gs); edit only this file to change it

Answers are sent to the endpoint at every pause and at the end, kept as a backup in the
participant's browser, and offered as a CSV download if sending fails. Every row has the
columns produced by run_vlm.py (model = "human", p_yes = 0/1), so analyze.py and risk.py
can process human and model data together.

Usage:
    python src/build_human_study.py --sets data/scenes data/fine_512 --variants 4 --out human_study
"""

import argparse
import base64
import json
import os
import random

import pandas as pd

COLOR_ES = {"red": "rojo", "blue": "azul", "green": "verde", "orange": "naranja",
            "purple": "morado", "yellow": "amarillo"}
SHAPE_ES = {"circle": "círculo", "square": "cuadrado", "triangle": "triángulo"}  # all masculine
QUESTIONS_EN = {
    ("horizontal", "positive"): "From the viewer's point of view, is the {t} to the right of the {r}? Answer with yes or no.",
    ("horizontal", "negative"): "From the viewer's point of view, is the {t} to the left of the {r}? Answer with yes or no.",
    ("vertical", "positive"): "From the viewer's point of view, is the {t} above the {r}? Answer with yes or no.",
    ("vertical", "negative"): "From the viewer's point of view, is the {t} below the {r}? Answer with yes or no.",
}
QUESTIONS_ES = {
    ("horizontal", "positive"): "¿El {t} está a la <b>derecha</b> del {r}?",
    ("horizontal", "negative"): "¿El {t} está a la <b>izquierda</b> del {r}?",
    ("vertical", "positive"): "¿El {t} está <b>arriba</b> del {r}?",
    ("vertical", "negative"): "¿El {t} está <b>abajo</b> del {r}?",
}


def es(obj):
    color, shape = obj.split()
    return f"{SHAPE_ES[shape]} {COLOR_ES[color]}"


def gt(d, qtype):
    if abs(d) < 1e-9:
        return "ambiguous"
    pos = d > 0
    return ("yes" if pos else "no") if qtype == "positive" else ("no" if pos else "yes")


def make_trials(scene_dir, n_variants, rng):
    scenes = pd.read_csv(os.path.join(scene_dir, "scenes.csv"))
    sset = os.path.basename(os.path.normpath(scene_dir))
    trials = []
    for axis, ga in scenes.groupby("axis"):
        for v in sorted(ga.variant.unique())[:n_variants]:
            gv = ga[ga.variant == v].sort_values("d")
            # balance question types within each sweep: alternate, random start
            start = rng.choice(["positive", "negative"])
            other = "negative" if start == "positive" else "positive"
            for i, row in enumerate(gv.to_dict("records")):
                qtype = start if i % 2 == 0 else other
                with open(os.path.join(scene_dir, row["path"]), "rb") as f:
                    img = base64.b64encode(f.read()).decode()
                trials.append({
                    "scene_set": sset, "image_size": int(row.get("image_size", 512)),
                    "scene_id": row["scene_id"], "axis": axis, "variant": int(v), "d": float(row["d"]),
                    "ambiguous": bool(row["ambiguous"]), "overlap": bool(row["overlap"]), "qtype": qtype,
                    "question": QUESTIONS_EN[(axis, qtype)].format(t=row["target"], r=row["reference"]),
                    "q_es": QUESTIONS_ES[(axis, qtype)].format(t=es(row["target"]), r=es(row["reference"])),
                    "gt": gt(row["d"], qtype), "img": img,
                })
    return trials


HTML = r"""<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Estudio de percepción espacial</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<script src="config.js"></script>
<style>
:root{--bg1:#eef2fb;--bg2:#f7f3fb;--card:#ffffff;--ink:#172033;--muted:#667085;--line:#e4e7ef;
 --accent:#4f46e5;--accent2:#7c3aed;--soft:#f3f4fb;--yes:#15803d;--yes-bg:#ecfdf3;--no:#c2410c;--no-bg:#fff4ed;
 --warn-bg:#fff8e6;--warn:#8a5a00}
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;color:var(--ink);font:16px/1.6 Inter,system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif;
 background:radial-gradient(1200px 600px at 15% -10%,#dfe6ff 0,transparent 60%),radial-gradient(900px 500px at 110% 110%,#efe2ff 0,transparent 55%),linear-gradient(180deg,var(--bg1),var(--bg2));
 background-attachment:fixed}
.page{min-height:100%;display:flex;align-items:center;justify-content:center;padding:32px 16px}
.card{width:100%;max-width:620px;background:var(--card);border-radius:22px;padding:44px 44px 38px;text-align:center;
 box-shadow:0 1px 2px rgba(16,24,40,.04),0 18px 48px -12px rgba(40,40,90,.18)}
.mark{width:64px;height:64px;margin:0 auto 18px;border-radius:18px;background:linear-gradient(135deg,var(--accent),var(--accent2));display:flex;align-items:center;justify-content:center}
h1{font-size:28px;line-height:1.25;margin:0 0 10px;letter-spacing:-.02em}
h2{font-size:22px;margin:0 0 12px;letter-spacing:-.01em}
p{margin:0 0 14px}.lead{color:var(--muted);font-size:17px;max-width:500px;margin:0 auto 24px}
.dots{display:flex;justify-content:center;gap:8px;margin:0 0 26px}.dots i{width:8px;height:8px;border-radius:50%;background:var(--line)}.dots i.on{background:var(--accent);width:24px;border-radius:4px}
.pills{display:flex;justify-content:center;gap:10px;flex-wrap:wrap;margin:0 0 28px}
.pill{background:var(--soft);border-radius:999px;padding:8px 16px;font-size:14px;color:var(--ink)}.pill b{font-weight:600}
.btn{display:inline-flex;align-items:center;gap:10px;font:inherit;font-weight:600;font-size:16px;padding:13px 30px;border-radius:999px;border:0;cursor:pointer;color:#fff;
 background:linear-gradient(135deg,var(--accent),var(--accent2));box-shadow:0 8px 20px -8px rgba(79,70,229,.6);transition:transform .1s,box-shadow .2s}
.btn:hover{transform:translateY(-1px);box-shadow:0 12px 24px -8px rgba(79,70,229,.7)}
.btn[disabled]{opacity:.35;cursor:not-allowed;transform:none;box-shadow:none}
.btn.ghost{background:transparent;color:var(--accent);box-shadow:inset 0 0 0 1.5px var(--accent)}
.actions{display:flex;justify-content:center;gap:12px;flex-wrap:wrap;margin-top:8px}
.text{text-align:left;max-width:500px;margin:0 auto 20px;color:#344054}
.consent{display:flex;gap:12px;align-items:flex-start;text-align:left;max-width:500px;margin:0 auto 26px;background:var(--soft);border-radius:14px;padding:14px 16px;cursor:pointer}
.consent input{margin-top:3px;width:19px;height:19px;accent-color:var(--accent)}
.mail{color:var(--accent);font-weight:600;text-decoration:none}
.example{margin:0 auto 18px;width:200px;height:200px;border-radius:14px;overflow:hidden;box-shadow:0 6px 18px -8px rgba(16,24,40,.3)}
.example img{width:100%;height:100%;display:block}
.exq{font-size:19px;margin:0 0 18px}
.keys{display:flex;justify-content:center;gap:14px;margin:0 0 22px}
.key{display:flex;align-items:center;gap:10px;border-radius:14px;padding:10px 18px;font-weight:600}
.key.y{background:var(--yes-bg);color:var(--yes)}.key.n{background:var(--no-bg);color:var(--no)}
kbd{display:inline-flex;align-items:center;justify-content:center;min-width:30px;height:30px;padding:0 8px;border-radius:8px;background:#fff;
 border:1px solid currentColor;border-bottom-width:3px;font:700 15px/1 ui-monospace,SFMono-Regular,Menlo,monospace}
.tips{list-style:none;padding:0;margin:0 auto 26px;max-width:480px;text-align:left}
.tips li{position:relative;padding:7px 0 7px 30px;color:#344054;border-bottom:1px solid var(--line)}.tips li:last-child{border:0}
.tips li:before{content:"";position:absolute;left:4px;top:15px;width:10px;height:10px;border-radius:50%;background:linear-gradient(135deg,var(--accent),var(--accent2))}
.warn{background:var(--warn-bg);color:var(--warn);border-radius:12px;padding:12px 16px;margin:0 auto 22px;max-width:500px;font-size:15px}
/* task */
#task{display:none;width:100%;max-width:620px}
.progress{height:6px;background:rgba(255,255,255,.7);border-radius:3px;overflow:hidden;margin:0 0 10px}
.progress i{display:block;height:100%;width:0;background:linear-gradient(90deg,var(--accent),var(--accent2));transition:width .25s}
.meta{display:flex;justify-content:space-between;font-size:13px;color:var(--muted);margin:0 2px 14px;font-weight:500}
.stage{padding:28px 28px 24px}
.frame{width:512px;max-width:100%;aspect-ratio:1/1;margin:0 auto;border-radius:12px;overflow:hidden;position:relative;background:#f4f5f7;box-shadow:inset 0 0 0 1px var(--line)}
.frame img{width:100%;height:100%;display:block}
.fix{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-size:30px;color:#a3aab8;font-weight:300}
.q{font-size:21px;margin:20px 0 18px;min-height:34px}
.answers{display:flex;justify-content:center;gap:16px}
.ans{display:inline-flex;align-items:center;justify-content:center;gap:12px;font:inherit;font-size:18px;font-weight:700;min-width:168px;padding:13px 20px;border-radius:14px;cursor:pointer;border:0;transition:transform .08s}
.ans.y{background:var(--yes-bg);color:var(--yes);box-shadow:inset 0 0 0 2px #bbe5c8}.ans.n{background:var(--no-bg);color:var(--no);box-shadow:inset 0 0 0 2px #fcd2b8}
.ans:hover{filter:brightness(.97)}.ans.hit{transform:scale(.96)}
.fb{height:26px;margin-top:14px;font-weight:600}.fb.ok{color:var(--yes)}.fb.bad{color:var(--no)}
/* pause & end */
.ring{width:120px;height:120px;margin:0 auto 18px;position:relative}
.ring svg{transform:rotate(-90deg)}.ring b{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-size:24px}
.status{font-size:14px;color:var(--muted);margin:6px 0 18px;min-height:20px}
.check{width:76px;height:76px;margin:0 auto 18px;border-radius:50%;background:var(--yes-bg);display:flex;align-items:center;justify-content:center}
@media (max-width:600px){.card{padding:30px 20px 26px;border-radius:18px}h1{font-size:24px}.stage{padding:16px}.ans{min-width:0;flex:1}.keys{flex-direction:column;align-items:center}}
</style></head><body><div class="page">

<div class="card screen" id="s-welcome">
 <div class="mark"><svg width="34" height="34" viewBox="0 0 34 34"><circle cx="11" cy="11" r="7" fill="#fff"/><rect x="17" y="17" width="12" height="12" rx="2" fill="#fff" opacity=".75"/></svg></div>
 <div class="dots"><i class="on"></i><i></i><i></i></div>
 <h1>Estudio de percepción espacial</h1>
 <p class="lead">Verás imágenes con dos figuras de colores y responderás si una está a la derecha, izquierda, arriba o abajo de la otra. Tus respuestas se compararán con las de sistemas de inteligencia artificial que analizan imágenes.</p>
 <div class="pills"><span class="pill"><b>~15 min</b></span><span class="pill"><b>__N__</b> imágenes</span><span class="pill"><b>Anónimo</b></span></div>
 <div class="warn" id="mobile-warn" style="display:none">Por favor, realiza el estudio <b>en un computador</b> con la ventana maximizada: el tamaño de las imágenes es parte del experimento.</div>
 <div class="actions"><button class="btn" onclick="go('s-consent')">Comenzar →</button></div>
</div>

<div class="card screen" id="s-consent" style="display:none">
 <div class="dots"><i></i><i class="on"></i><i></i></div>
 <h2>Antes de empezar</h2>
 <div class="text">
  <p>Tu participación es voluntaria y puedes salir en cualquier momento cerrando la página.</p>
  <p>No se recoge tu nombre, correo ni ningún dato que te identifique: solo tus respuestas y el tiempo que tardas en cada una. Los resultados se usarán con fines académicos y se publicarán solo de forma agregada.</p>
  <p>Si tienes preguntas, puedes escribir a <a class="mail" href="mailto:__CONTACT__">__CONTACT__</a>.</p>
 </div>
 <label class="consent"><input type="checkbox" id="consent" onchange="document.getElementById('b-consent').disabled=!this.checked">
  <span>Tengo 18 años o más, leí la información anterior y acepto participar.</span></label>
 <div class="actions"><button class="btn" id="b-consent" disabled onclick="go('s-instr')">Continuar →</button></div>
</div>

<div class="card screen" id="s-instr" style="display:none">
 <div class="dots"><i></i><i></i><i class="on"></i></div>
 <h2>Cómo responder</h2>
 <div class="example"><img id="ex-img" alt="Ejemplo"></div>
 <p class="exq" id="ex-q"></p>
 <div class="keys"><div class="key y"><kbd>F</kbd> Sí</div><div class="key n"><kbd>J</kbd> No</div></div>
 <ul class="tips">
  <li>Responde según lo que ves <b>en la pantalla</b>, desde tu punto de vista.</li>
  <li>Compara la posición de los <b>centros</b> de las figuras.</li>
  <li>Algunas son muy fáciles y otras muy difíciles. Si dudas, elige lo que te parezca más probable.</li>
  <li>No hay límite de tiempo: responde con tu primera impresión.</li>
  <li>Primero harás <b>__NP__ ensayos de práctica</b> en los que verás si acertaste.</li>
 </ul>
 <div class="actions"><button class="btn" onclick="startPractice()">Empezar práctica →</button></div>
</div>

<div id="task">
 <div class="progress"><i id="fill"></i></div>
 <div class="meta"><span id="phase"></span><span id="count"></span></div>
 <div class="card stage">
  <div class="frame"><img id="im" alt=""><div class="fix" id="fix">+</div></div>
  <div class="q" id="q"></div>
  <div class="answers">
   <button class="ans y" id="b-yes" onclick="answer('yes')"><kbd>F</kbd> Sí</button>
   <button class="ans n" id="b-no" onclick="answer('no')"><kbd>J</kbd> No</button>
  </div>
  <div class="fb" id="fb"></div>
 </div>
</div>

<div class="card screen" id="s-mid" style="display:none">
 <h2 id="mid-title">¡Práctica terminada!</h2>
 <p class="lead" id="mid-text"></p>
 <div class="keys"><div class="key y"><kbd>F</kbd> Sí</div><div class="key n"><kbd>J</kbd> No</div></div>
 <div class="actions"><button class="btn" id="b-mid">Empezar el estudio →</button></div>
</div>

<div class="card screen" id="s-pause" style="display:none">
 <div class="ring"><svg width="120" height="120"><circle cx="60" cy="60" r="52" fill="none" stroke="#eceef5" stroke-width="10"/>
  <circle id="ring-arc" cx="60" cy="60" r="52" fill="none" stroke="url(#g)" stroke-width="10" stroke-linecap="round" stroke-dasharray="326.7" stroke-dashoffset="326.7"/>
  <defs><linearGradient id="g"><stop offset="0" stop-color="#4f46e5"/><stop offset="1" stop-color="#7c3aed"/></linearGradient></defs></svg><b id="ring-pct"></b></div>
 <h2>Pausa</h2>
 <p class="lead" id="pause-text"></p>
 <p class="status" id="pause-status"></p>
 <div class="actions"><button class="btn" onclick="resume()">Continuar →</button></div>
</div>

<div class="card screen" id="s-end" style="display:none">
 <div class="check"><svg width="38" height="38" viewBox="0 0 24 24" fill="none" stroke="#15803d" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg></div>
 <h1>¡Muchas gracias!</h1>
 <p class="lead">Terminaste el estudio. Tu participación es de gran ayuda.</p>
 <p class="status" id="end-status">Guardando tus respuestas…</p>
 <div class="actions" id="end-actions"></div>
</div>

</div>
<script>
const TRIALS = __TRIALS__;
const PRACTICE = __PRACTICE__;
const BREAK_EVERY = __BREAK__;
const CONTACT = "__CONTACT__";
const ENDPOINT = (window.STUDY_CONFIG && window.STUDY_CONFIG.ENDPOINT) || "__ENDPOINT__";
const SESSION = Math.random().toString(36).slice(2, 10);
let order = [], i = 0, mode = "practice", t0 = 0, locked = true, practiceOk = 0, practiceRound = 1;
let data = [], sent = 0, meta = {};
const $ = id => document.getElementById(id);

(function init() {
  const small = window.innerWidth < 760 || window.innerHeight < 640 || /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent);
  if (small) $("mobile-warn").style.display = "block";
  const ex = PRACTICE[0];
  $("ex-img").src = "data:image/png;base64," + ex.img; $("ex-q").innerHTML = ex.q_es;
})();

function go(id) {
  for (const s of document.querySelectorAll(".screen")) s.style.display = "none";
  $("task").style.display = id === "task" ? "block" : "none";
  if (id !== "task") $(id).style.display = "block";
  window.scrollTo(0, 0);
}
function shuffle(a) { for (let k = a.length - 1; k > 0; k--) { const j = Math.floor(Math.random() * (k + 1)); [a[k], a[j]] = [a[j], a[k]]; } return a; }

function startPractice() {
  // only technical display information is stored, nothing personal
  meta = { participant: "anon-" + SESSION, session_id: SESSION,
    viewport: `${window.innerWidth}x${window.innerHeight}`, dpr: window.devicePixelRatio || 1,
    displayed_px: 0, started_at: new Date().toISOString() };
  mode = "practice"; order = PRACTICE.map((_, k) => k); i = 0; practiceOk = 0; go("task"); next();
}
function startMain() { mode = "main"; order = shuffle(TRIALS.map((_, k) => k)); i = 0; go("task"); next(); }
function list() { return mode === "practice" ? PRACTICE : TRIALS; }
function current() { return list()[order[i]]; }

function next() {
  const L = list();
  if (i >= L.length) { return mode === "practice" ? endPractice() : finish(); }
  if (mode === "main" && i > 0 && i % BREAK_EVERY === 0 && !next.paused) { next.paused = true; return pause(); }
  next.paused = false;
  const t = current();
  $("phase").textContent = mode === "practice" ? "Práctica" : "Estudio";
  $("count").textContent = `${i + 1} / ${L.length}`;
  $("fill").style.width = (100 * i / L.length) + "%";
  $("fb").textContent = ""; $("fb").className = "fb";
  $("im").style.visibility = "hidden"; $("fix").style.display = "flex"; $("q").innerHTML = "&nbsp;";
  locked = true;
  setTimeout(() => {
    $("im").onload = () => {
      $("fix").style.display = "none"; $("im").style.visibility = "visible"; $("q").innerHTML = t.q_es;
      meta.displayed_px = Math.round($("im").getBoundingClientRect().width);
      t0 = performance.now(); locked = false;
    };
    $("im").src = "data:image/png;base64," + t.img;
  }, 350);
}

function flash(a) { const b = $(a === "yes" ? "b-yes" : "b-no"); b.classList.add("hit"); setTimeout(() => b.classList.remove("hit"), 120); }

function answer(a) {
  if (locked) return; locked = true; flash(a);
  const t = current(), rt = Math.round(performance.now() - t0);
  if (mode === "practice") {
    const ok = a === t.gt; practiceOk += ok ? 1 : 0;
    $("fb").textContent = ok ? "✓ Correcto" : "✗ Incorrecto"; $("fb").className = "fb " + (ok ? "ok" : "bad");
    i++; setTimeout(next, 800); return;
  }
  data.push({ model: "human", ...meta, scene_set: t.scene_set, image_size: t.image_size, scene_id: t.scene_id,
    axis: t.axis, variant: t.variant, d: t.d, ambiguous: t.ambiguous, overlap: t.overlap, condition: "image",
    qtype: t.qtype, question: t.question, question_es: t.q_es.replace(/<\/?b>/g, ""), gt: t.gt,
    p_yes: a === "yes" ? 1 : 0, logit_margin: "", answer: a, top_token: "", mass_yes_no: 1,
    rt_ms: rt, trial_index: i + 1 });
  try { localStorage.setItem("spatial_study_" + SESSION, JSON.stringify(data)); } catch (e) {}
  i++; next();
}

function endPractice() {
  if (practiceOk < PRACTICE.length - 1 && practiceRound < 2) {
    practiceRound++;
    $("mid-title").textContent = "Repasemos una vez más";
    $("mid-text").textContent = `Acertaste ${practiceOk} de ${PRACTICE.length}. Recuerda: compara los centros de las figuras, tal como las ves en la pantalla.`;
    $("b-mid").textContent = "Repetir práctica →";
    $("b-mid").onclick = () => { order = shuffle(PRACTICE.map((_, k) => k)); i = 0; practiceOk = 0; go("task"); next(); };
  } else {
    $("mid-title").textContent = "¡Práctica terminada!";
    $("mid-text").textContent = `Acertaste ${practiceOk} de ${PRACTICE.length}. Ahora empieza el estudio: ya no verás si acertaste y habrá una pausa corta cada ${BREAK_EVERY} imágenes.`;
    $("b-mid").textContent = "Empezar el estudio →"; $("b-mid").onclick = startMain;
  }
  go("s-mid");
}

function pause() {
  const frac = i / TRIALS.length;
  $("ring-arc").setAttribute("stroke-dashoffset", (326.7 * (1 - frac)).toFixed(1));
  $("ring-pct").textContent = Math.round(frac * 100) + "%";
  $("pause-text").textContent = `Llevas ${i} de ${TRIALS.length} imágenes. Descansa la vista unos segundos y continúa cuando quieras.`;
  $("pause-status").textContent = "";
  go("s-pause"); send().then(ok => { $("pause-status").textContent = ok ? "Respuestas guardadas ✓" : ""; });
}
function resume() { go("task"); next(); }

async function send() {
  if (!ENDPOINT || sent >= data.length) return sent >= data.length && !!ENDPOINT;
  const chunk = data.slice(sent), cols = Object.keys(chunk[0]);
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const r = await fetch(ENDPOINT, { method: "POST", body: JSON.stringify({ columns: cols, rows: chunk }) });
      const j = await r.json();
      if (j.ok) { sent += chunk.length; return true; }
    } catch (e) { await new Promise(res => setTimeout(res, 1500 * (attempt + 1))); }
  }
  return false;
}

function toCSV(rows) {
  const cols = Object.keys(rows[0]);
  const esc = v => { v = String(v); return /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; };
  return [cols.join(",")].concat(rows.map(r => cols.map(c => esc(r[c])).join(","))).join("\n");
}
function download() {
  const b = new Blob([toCSV(data)], { type: "text/csv" }), a = document.createElement("a");
  a.href = URL.createObjectURL(b); a.download = "respuestas_" + SESSION + ".csv";
  document.body.appendChild(a); a.click(); a.remove();
}

async function finish() {
  $("fill").style.width = "100%"; go("s-end");
  const ok = await send();
  if (ok) {
    $("end-status").innerHTML = "Tus respuestas se guardaron correctamente ✓<br>Ya puedes cerrar esta página.";
    try { localStorage.removeItem("spatial_study_" + SESSION); } catch (e) {}
  } else {
    $("end-status").innerHTML = `No pudimos enviar tus respuestas automáticamente.<br>Descarga el archivo y envíalo a <a class="mail" href="mailto:${CONTACT}">${CONTACT}</a>.`;
    const b = document.createElement("button"); b.className = "btn"; b.textContent = "Descargar mis respuestas"; b.onclick = download;
    const r = document.createElement("button"); r.className = "btn ghost"; r.textContent = "Intentar de nuevo";
    r.onclick = async () => { $("end-status").textContent = "Enviando…"; if (await send()) { $("end-status").textContent = "¡Listo! Tus respuestas se guardaron ✓"; $("end-actions").innerHTML = ""; } else $("end-status").textContent = "Sigue sin funcionar: descarga el archivo, por favor."; };
    $("end-actions").append(b, r);
  }
}

document.addEventListener("keydown", e => {
  if ($("task").style.display !== "block" || e.repeat) return;
  if (e.key === "f" || e.key === "F") answer("yes");
  if (e.key === "j" || e.key === "J") answer("no");
});
window.addEventListener("beforeunload", e => { if (mode === "main" && $("task").style.display === "block") { e.preventDefault(); e.returnValue = ""; } });
</script></body></html>
"""


APPS_SCRIPT = r"""// Google Apps Script: stores the answers of the online study in this spreadsheet.
// Extensions > Apps Script, paste this file, then Deploy > New deployment > Web app,
// Execute as: Me, Who has access: Anyone. Copy the web-app URL into config.js.
const SHEET = "respuestas";

function doPost(e) {
  const lock = LockService.getScriptLock();
  lock.waitLock(30000);
  try {
    const data = JSON.parse(e.postData.contents);
    const ss = SpreadsheetApp.getActiveSpreadsheet();
    const sh = ss.getSheetByName(SHEET) || ss.insertSheet(SHEET);
    if (sh.getLastRow() === 0) sh.appendRow(data.columns);
    const header = sh.getRange(1, 1, 1, sh.getLastColumn()).getValues()[0];
    const rows = data.rows.map(r => header.map(c => (r[c] === undefined || r[c] === null) ? "" : r[c]));
    if (rows.length) sh.getRange(sh.getLastRow() + 1, 1, rows.length, header.length).setValues(rows);
    return out({ ok: true, n: rows.length });
  } catch (err) {
    return out({ ok: false, error: String(err) });
  } finally {
    lock.releaseLock();
  }
}

function doGet() { return out({ ok: true, msg: "endpoint activo" }); }

function out(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["data/scenes", "data/fine_512"])
    ap.add_argument("--variants", type=int, default=4, help="visual variants per axis and set")
    ap.add_argument("--out", default="human_study")
    ap.add_argument("--endpoint", default="", help="Apps Script web-app URL (can be set later in config.js)")
    ap.add_argument("--contact", default="m.sarasti@utp.edu.co")
    ap.add_argument("--break-every", type=int, default=83)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    trials = []
    for s in args.sets:
        trials += make_trials(s, args.variants, rng)
    # practice: far, easy displacements of variants not used in the main block
    easy = [t for t in make_trials(args.sets[0], 12, rng) if abs(t["d"]) >= 0.3 and t["variant"] >= args.variants]
    by_kind = {}
    for t in easy:
        by_kind.setdefault((t["axis"], t["gt"]), []).append(t)
    practice = [rng.choice(v) for _, v in sorted(by_kind.items())]  # one per axis x yes/no
    rng.shuffle(practice)

    os.makedirs(args.out, exist_ok=True)
    html = (HTML.replace("__TRIALS__", json.dumps(trials, ensure_ascii=False))
                .replace("__PRACTICE__", json.dumps(practice, ensure_ascii=False))
                .replace("__N__", str(len(trials))).replace("__NP__", str(len(practice)))
                .replace("__BREAK__", str(args.break_every)).replace("__CONTACT__", args.contact)
                .replace("__ENDPOINT__", args.endpoint))
    with open(os.path.join(args.out, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    with open(os.path.join(args.out, "config.js"), "w", encoding="utf-8") as f:
        f.write("// URL of the Google Apps Script web app that stores the answers\n"
                f'window.STUDY_CONFIG = {{ ENDPOINT: "{args.endpoint}" }};\n')
    with open(os.path.join(args.out, "apps_script.gs"), "w", encoding="utf-8") as f:
        f.write(APPS_SCRIPT)
    print(f"Wrote {args.out}/ (index.html {os.path.getsize(os.path.join(args.out, 'index.html')) / 1e6:.1f} MB, "
          f"{len(trials)} trials + {len(practice)} practice), config.js, apps_script.gs")


if __name__ == "__main__":
    main()
