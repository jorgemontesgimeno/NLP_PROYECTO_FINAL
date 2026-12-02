/* =========================================================================
   SupportAI — página de pruebas del sistema (JavaScript sin dependencias)
   Flujo: frase del cliente -> clasificación (mejor modelo del notebook 2)
          -> top 3 tickets más parecidos -> respuesta del LLM mediante RAG.
   Todos los resultados vienen de /api/analyze, que ejecuta el pipeline real.
   Diseño para ordenador: entrada fija a la izquierda, resultados a la derecha.
   ========================================================================= */
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fixed = (v, d = 2) => (v === null || v === undefined ? "—" : Number(v).toFixed(d));

const ICONS = {
  play: '<circle cx="12" cy="12" r="9"/><path d="M10 8.5l5.5 3.5-5.5 3.5z"/>',
  alert: '<path d="M12 3l10 18H2z"/><path d="M12 10v5"/><circle cx="12" cy="18" r=".8"/>',
  check: '<circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.7 2.7L16 10"/>',
  user: '<circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/>',
  chev: '<path d="M9 6l6 6-6 6"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v6"/><circle cx="12" cy="7.5" r=".8"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  cpu: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
};
const icon = (name) => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${ICONS[name] || ""}</svg>`;

const EXAMPLES = [
  "where is my order? it has not arrived yet",
  "I want to cancel my order",
  "how much does standard shipping cost?",
  "I received a damaged product, what should I do?",
  "¿Cuánto tarda el reembolso de una devolución?",
  "Quiero saber dónde está mi pedido",
];

let status = null;
let lastResult = null;

async function api(path, opts = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `Error ${res.status}`);
  return data;
}

/* ------------------------------------------------------------- estado */
async function refreshStatus() {
  try { status = await api("/api/status"); } catch (_) { status = null; }
  const pill = $("#statusPill");
  if (!status) { pill.className = "pill err"; pill.innerHTML = `<span class="dot err"></span>Servidor no disponible`; return status; }
  if (status.state === "ready") { pill.className = "pill ok"; pill.innerHTML = `<span class="dot ok"></span>Sistema operativo`; }
  else if (status.state === "error") { pill.className = "pill err"; pill.innerHTML = `<span class="dot err"></span>Error de carga`; }
  else { pill.className = "pill warn"; pill.innerHTML = `<span class="dot warn"></span>${esc(status.progress || "Cargando modelos…")}`; }
  return status;
}

/* -------------------------------------------------------------- página */
function render() {
  const s = status || {};
  const m = s.model;
  const ready = s.state === "ready";
  const tm = m?.test_metrics;
  $("#view").innerHTML = `
    <div class="desk">
      <aside class="input-col">
        <div class="card msg-card">
          <div class="eyebrow">Mensaje del cliente</div>
          <label class="field mt-s">Escribe una frase como si fueras un cliente de la tienda
            <textarea id="msg" maxlength="2000" placeholder="Ej.: where is my order? it has not arrived yet">${esc(lastResult?.message || "")}</textarea></label>
          <button class="btn primary mt" id="analyzeBtn" ${ready ? "" : "disabled"}>${icon("play")}Analizar</button>
          <div class="xs faint mt-s" style="text-align:center">o pulsa <span class="kbd">Ctrl</span> + <span class="kbd">Enter</span></div>
          ${!ready ? `<div class="notice mt">${icon("info")}<div>${s.state === "error" ? `Error al cargar los modelos: ${esc(s.error)}` : `Cargando modelos (${esc(s.progress || "")}). El botón se activará automáticamente.`}</div></div>` : ""}
          ${ready && !s.gemini_key_configured ? `<div class="notice mt">${icon("alert")}<div>No se ha encontrado <span class="mono">GEMINI_API_KEY</span> en <span class="mono">.env</span>: la respuesta RAG no podrá generarse.</div></div>` : ""}
        </div>
        <div class="card">
          <div class="section-label">Frases de ejemplo</div>
          <div class="examples">${EXAMPLES.map((e) => `<button class="chip" data-ex="${esc(e)}">${esc(e)}</button>`).join("")}</div>
        </div>
        <div class="card model-card">
          <div class="section-label">Clasificador</div>
          <div class="m-name">${m ? esc(m.label) : "Cargando…"}</div>
          <div class="m-reason" title="${esc(m?.reason || "")}">El modelo con mayor puntuación en los notebooks (Macro-F1 en el conjunto de test)</div>
          ${tm ? `<div class="stats">
            <div class="stat"><b>${(tm.macro_f1 * 100).toFixed(2)}%</b><span>Macro-F1 test</span></div>
            <div class="stat"><b>${(tm.accuracy * 100).toFixed(2)}%</b><span>Accuracy test</span></div>
            <div class="stat"><b>${s.n_tickets ? s.n_tickets.toLocaleString("es-ES") : "—"}</b><span>tickets indexados</span></div>
          </div>` : ""}
        </div>
      </aside>
      <section class="results-col" id="results">${lastResult ? "" : placeholder()}</section>
    </div>`;

  $$("[data-ex]").forEach((b) => b.addEventListener("click", () => { $("#msg").value = b.dataset.ex; $("#msg").focus(); }));
  $("#analyzeBtn").addEventListener("click", analyze);
  $("#msg").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) analyze(); });
  if (lastResult) renderResult(lastResult);
}

function placeholder() {
  const steps = [["Clasificación", "Categoría, intención y departamento"], ["Top 3 tickets", "Los más parecidos del histórico"], ["Respuesta LLM", "Generada con RAG y Gemini"]];
  return `<div class="card placeholder"><div>
    <div style="font-size:16px;color:var(--text-2);font-weight:600">Escribe una frase y pulsa «Analizar»</div>
    <div class="small">Los resultados del sistema aparecerán aquí</div>
    <div class="steps">${steps.map(([t, d], i) => `<div class="step"><span class="badge-num">${i + 1}</span><b>${t}</b><span>${d}</span></div>`).join("")}</div>
  </div></div>`;
}

async function analyze() {
  const message = $("#msg").value.trim();
  if (!message) { $("#msg").focus(); return; }
  const btn = $("#analyzeBtn");
  btn.disabled = true; btn.innerHTML = `<span class="spinner"></span>Analizando…`;
  const sk = () => `<div class="card"><div class="skeleton" style="width:40%"></div><div class="skeleton"></div><div class="skeleton" style="width:80%"></div><div class="skeleton" style="width:60%"></div></div>`;
  $("#results").innerHTML = `<div class="results-top">${sk()}${sk()}</div><div class="results-rag">${sk()}${sk()}</div>`;
  try {
    lastResult = await api("/api/analyze", { method: "POST", body: JSON.stringify({ message }) });
    renderResult(lastResult);
  } catch (e) {
    $("#results").innerHTML = `<div class="card"><div class="notice">${icon("alert")}<div>${esc(e.message)}</div></div></div>`;
  } finally {
    btn.disabled = false; btn.innerHTML = `${icon("play")}Analizar`;
  }
}

/* ----------------------------------------------------------- resultados */
function simRow(v) {
  const w = Math.max(0, Math.min(1, v)) * 100;
  return `<div class="sim-row"><div class="simbar"><i style="width:${w}%"></i></div><span class="sim-val">${fixed(v, 3)}</span></div>`;
}

/** Renderizado mínimo y seguro de la respuesta del LLM (negritas, listas, código y citas [fuente]). */
function renderAnswer(text) {
  const inline = (s) => esc(s)
    .replace(/\*\*(.+?)\*\*/g, "<b>$1</b>")
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\[([\w\-. ,]+\.(?:txt|pdf|docx))\]/g, '<span class="src">$1</span>');
  const out = []; let list = null;
  String(text || "").split("\n").forEach((line) => {
    const m = line.match(/^\s*(?:[-*•]|\d+\.)\s+(.*)$/);
    if (m) { (list = list || []).push(`<li>${inline(m[1])}</li>`); return; }
    if (list) { out.push(`<ul>${list.join("")}</ul>`); list = null; }
    if (line.trim()) out.push(`<p>${inline(line)}</p>`);
  });
  if (list) out.push(`<ul>${list.join("")}</ul>`);
  return out.join("");
}

function renderResult(d) {
  const p = d.prediction;
  const rag = d.rag;
  const conf = p.confidence;
  $("#results").innerHTML = `
    <div class="results-top">
      <div class="card result-card">
        <div class="card-head"><span class="badge-num">1</span><h3>Clasificación</h3><div class="right"><span class="pill">${icon("clock")} ${fixed(d.elapsed_s, 2)} s en total</span></div></div>
        <div class="card-body">
        <div class="quote">“${esc(d.message)}”</div>
        <div class="mt"><div class="section-label">Categoría</div><div class="category-big">${esc(p.category || "Sin mapear")}</div></div>
        <dl class="kv">
          <dt>Intención</dt><dd><span class="pill mono">${esc(p.intent)}</span></dd>
          <dt>Departamento</dt><dd>${esc(p.department || "Sin mapear")}</dd>
          <dt>Confianza</dt><dd>${conf === null || conf === undefined ? '<span class="faint">No disponible</span>' : `${(conf * 100).toFixed(1)} %${simRow(conf)}`}</dd>
          <dt>Modelo</dt><dd>${esc(d.model)}</dd>
        </dl>
        ${/[^\x00-\x7F]/.test(d.message) ? `<div class="notice mt">${icon("info")}<div>El clasificador se entrenó con el dataset Bitext, que está <b>en inglés</b>; con frases en español puede equivocarse. La búsqueda de tickets y el RAG usan embeddings multilingües.</div></div>` : ""}
        </div>
      </div>

      <div class="card result-card" style="animation-delay:.08s">
        <div class="card-head"><span class="badge-num">2</span><h3>Top 3 tickets más parecidos</h3><span class="sub">similitud del coseno · embeddings MiniLM</span></div>
        <div class="card-body">
        ${(d.similar_tickets || []).map((t, i) => `
          <div class="ticket"><div class="t-rank">#${i + 1}</div><div>
            <div class="t-text">${esc(t.text)}</div>
            <div class="row mt-s"><span class="pill mono">${esc(t.intent)}</span><span class="pill">${esc(t.category)}</span></div>
            ${simRow(t.similarity)}
          </div></div>`).join("") || `<div class="empty">Sin resultados.</div>`}
        </div>
      </div>
    </div>

    <div class="results-rag">
      <div class="card result-card" style="animation-delay:.16s">
        <div class="card-head"><span class="badge-num">3</span><h3>Respuesta del LLM (RAG)</h3><div class="right"><span class="pill violet">${esc(status?.gemini_model || "Gemini")}</span></div></div>
        <div class="card-body">
        ${!rag ? `<div class="empty">RAG no disponible.</div>` : `
          ${d.rag_error ? `<div class="notice">${icon("alert")}<div>La llamada a Gemini ha fallado. Se muestra el mensaje devuelto por <span class="mono">generate_answer()</span>.</div></div>` : ""}
          <div class="answer mt-s">${renderAnswer(rag.answer)}</div>
          <div class="escalation ${rag.escalate ? "yes" : "no"}">${icon(rag.escalate ? "user" : "check")}<div><b>${rag.escalate ? "Se recomienda derivar a un agente humano" : "Resuelto automáticamente"}</b>
            <div class="xs" style="opacity:.8">${rag.escalate ? "La documentación no contiene información suficiente o hubo un error." : "La respuesta se apoya en la documentación recuperada."}</div></div></div>
          <div class="mt"><div class="section-label">Fuentes</div><div class="row">${(rag.sources || []).map((s) => `<span class="pill mono">${esc(s)}</span>`).join("") || '<span class="faint small">Ninguna</span>'}</div></div>`}
        </div>
      </div>
      <div class="card result-card" style="animation-delay:.22s">
        <div class="card-head"><h3>Fragmentos usados por el RAG</h3><span class="sub">top 4 · similitud ≥ 0,30</span></div>
        <div class="card-body">
        ${(d.retrieved_chunks || []).map((c, i) => `
          <details class="chunk" ${i === 0 ? "open" : ""}><summary><span class="caret">${icon("chev")}</span><span class="pill mono">${esc(c.source)}</span>
            <div class="simbar"><i style="width:${Math.max(0, Math.min(1, c.similarity)) * 100}%"></i></div><span class="sim-val">${fixed(c.similarity, 3)}</span></summary>
            <div class="c-body">${esc(c.text)}</div></details>`).join("") || `<div class="empty">Ningún fragmento supera el umbral de similitud: el sistema deriva a un agente sin llamar al LLM.</div>`}
        </div>
      </div>
    </div>`;
}

/* ----------------------------------------------------------------- inicio */
async function boot() {
  await refreshStatus();
  render();
  if (!status || status.state === "loading" || status.state === "idle") {
    const t = setInterval(async () => {
      await refreshStatus();
      if (status && status.state !== "loading" && status.state !== "idle") { clearInterval(t); render(); }
    }, 1500);
  }
}
document.addEventListener("DOMContentLoaded", boot);
