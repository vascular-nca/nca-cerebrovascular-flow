// Project-page viewer: plays a precomputed NCA rollout (tools/export_web.py) as a shaded point cloud. The geometry and the first chunk
// of frames load first so playback can start; the remaining chunks and the whole-brain context stream in behind it.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

const $ = (id) => document.getElementById(id);
const canvas = $("c3d"), box = $("canvas-box");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(30, 1, 1, 5000);
let controls = null;

const PALETTE = {
  dark: { bg: 0x000000, art: [0.93, 0.25, 0.30], vein: [0.30, 0.60, 1.00], ghost: [0.55, 0.55, 0.58], ghostAlpha: 0.12 },
  light: { bg: 0xffffff, art: [0.698, 0.094, 0.169], vein: [0.129, 0.400, 0.675], ghost: [0.70, 0.70, 0.70], ghostAlpha: 0.16 },
};
const uniforms = {
  uMix: { value: 0 }, uSize: { value: 1.4 }, uScale: { value: 500 }, uStep: { value: 0.5 }, uLit: { value: 0.08 },
  uShowArt: { value: 1 }, uShowVein: { value: 1 }, uMode: { value: 0 }, uGhostAlpha: { value: 0.28 },
  uArt: { value: new THREE.Vector3() }, uVein: { value: new THREE.Vector3() }, uGhost: { value: new THREE.Vector3() },
};
const vert = `
  attribute float a0; attribute float a1; attribute float lab;
  uniform float uMix, uSize, uScale, uStep, uLit, uShowArt, uShowVein, uMode;
  varying float vW; varying float vLab; varying float vKeep;
  void main() {
    float w = mix(a0, a1, uMix);
    bool lit = w > uLit && ((lab < 1.5 && uShowArt > 0.5) || (lab > 1.5 && uShowVein > 0.5));
    vKeep = (uMode < 0.5) ? (lit ? 1.0 : 0.0) : (lit ? 0.0 : 1.0);
    vW = w; vLab = lab;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    gl_PointSize = vKeep > 0.5 ? max(uSize * uStep * uScale / -mv.z, 1.0) : 0.0;
  }`;
const frag = `
  uniform vec3 uArt, uVein, uGhost; uniform float uMode, uGhostAlpha;
  varying float vW; varying float vLab; varying float vKeep;
  void main() {
    if (vKeep < 0.5) discard;
    vec2 p = gl_PointCoord * 2.0 - 1.0; float r2 = dot(p, p);
    if (r2 > 1.0) discard;
    vec3 n = vec3(p.x, -p.y, sqrt(1.0 - r2));
    vec3 L = normalize(vec3(0.35, 0.55, 0.75));
    float diff = max(dot(n, L), 0.0), spec = pow(max(dot(reflect(-L, n), vec3(0.0, 0.0, 1.0)), 0.0), 20.0);
    vec3 base; float alpha = 1.0;
    if (uMode < 0.5) { float ww = 0.6 + 0.4 * clamp(vW, 0.0, 1.0); base = mix(uGhost, vLab < 1.5 ? uArt : uVein, ww); }
    else { base = uGhost; alpha = uGhostAlpha; }
    vec3 c = base * (0.25 + 0.8 * diff) + 0.25 * spec;
    gl_FragColor = vec4(c, alpha);
  }`;
const litMat = new THREE.ShaderMaterial({ uniforms, vertexShader: vert, fragmentShader: frag });
const ghostUniforms = { ...uniforms, uMode: { value: 1 } };
const ghostMat = new THREE.ShaderMaterial({ uniforms: ghostUniforms, vertexShader: vert, fragmentShader: frag, transparent: true, depthWrite: false });

let P = null;           // current patient: {meta, atten, loaded (frames decoded), geom, lit, ghost, ctx, t}
let playing = false, speed = 0.5, lastTs = null, hold = 0, loadToken = 0;

// ---- theme ----
function applyTheme(name) {
  const pal = PALETTE[name] || PALETTE.dark;
  document.documentElement.dataset.theme = name;
  renderer.setClearColor(pal.bg, 1);
  uniforms.uArt.value.set(...pal.art); uniforms.uVein.value.set(...pal.vein); uniforms.uGhost.value.set(...pal.ghost);
  uniforms.uGhostAlpha.value = pal.ghostAlpha;
  $("theme").textContent = name === "dark" ? "Light theme" : "Dark theme";
  try { localStorage.setItem("theme", name); } catch (e) { /* storage blocked: keep the choice for this visit only */ }
}

// ---- data ----
async function fetchBytes(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  const buf = new Uint8Array(await r.arrayBuffer());
  if (buf[0] !== 0x1f || buf[1] !== 0x8b) return buf;                 // already decompressed by the server's Content-Encoding
  if (typeof DecompressionStream === "undefined") throw new Error("this browser cannot decompress the data (needs DecompressionStream)");
  const stream = new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

function int16Of(bytes) { return new Int16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2); }

function decodeChunk(chunk, d) {
  const nr = P.meta.n_reached, out = P.atten, s0 = chunk.first * nr;
  out.set(d.subarray(0, nr), s0);
  for (let k = 1; k < chunk.frames; k++) {
    const b = s0 + k * nr, src = k * nr;
    for (let i = 0; i < nr; i++) out[b + i] = out[b - nr + i] + d[src + i];   // Uint8Array stores mod 256, undoing the export's differences
  }
  P.loaded = chunk.first + chunk.frames;
}

function positions(ijk, m) {
  const pos = new Float32Array(m * 3), o = P.meta.origin, c = P.meta.center, s = P.meta.step;
  for (let i = 0; i < m; i++) for (let k = 0; k < 3; k++) pos[3 * i + k] = o[k] + ijk[3 * i + k] * s - c[k];
  return pos;
}

function setStatus() {
  const T = P.meta.frames, parts = [];
  if (P.loaded < T) parts.push(`frames ${Math.round(100 * P.loaded / T)}%`);
  if (P.meta.n_context && !P.ctx) parts.push("whole brain");
  $("loadstate").textContent = parts.length ? "Loading " + parts.join(", ") + "..." : "";
}

async function loadPatient(entry) {
  const tok = ++loadToken;
  $("loading").hidden = false; $("loading").textContent = "Loading " + entry.title + "...";
  playing = false; $("play").textContent = "Play";
  const base = entry.path.replace(/\/$/, "") + "/";
  const meta = await (await fetch(base + "meta.json")).json();
  const [pb, lb, c0] = await Promise.all([fetchBytes(base + "points.bin"), fetchBytes(base + "label.bin"), fetchBytes(base + meta.chunks[0].file)]);
  if (tok !== loadToken) return;
  if (P) { scene.remove(P.lit, P.ghost); P.geom.dispose(); if (P.ctx) { scene.remove(P.ctx); P.ctx.geometry.dispose(); } }
  P = { meta, atten: new Uint8Array(meta.frames * meta.n_reached), loaded: 0, f0: -1, f1: -1, t: 0, ctx: null };
  decodeChunk(meta.chunks[0], c0);
  const n = meta.n, nr = meta.n_reached;
  const lab = new Float32Array(n); for (let i = 0; i < nr; i++) lab[i] = lb[i];
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(positions(int16Of(pb), n), 3));
  g.setAttribute("lab", new THREE.BufferAttribute(lab, 1));
  g.setAttribute("a0", new THREE.BufferAttribute(new Float32Array(n), 1));
  g.setAttribute("a1", new THREE.BufferAttribute(new Float32Array(n), 1));
  g.computeBoundingSphere();
  P.geom = g; P.lit = new THREE.Points(g, litMat); P.ghost = new THREE.Points(g, ghostMat);
  P.ghost.renderOrder = 1;
  scene.add(P.lit, P.ghost);
  showGhosts();
  uniforms.uStep.value = meta.step;
  $("dsa-panel").hidden = !meta.dsa;
  const tEnd = meta.time_s[meta.time_s.length - 1];
  $("pinfo").textContent = `${meta.title}: ${meta.dataset}. ${meta.n_artery.toLocaleString()} artery` +
    (meta.n_vein ? ` and ${meta.n_vein.toLocaleString()} vein` : "") + ` voxels reached (0.5 mm), ${tEnd.toFixed(2)} s of flow.` +
    (meta.dataset.startsWith("TAIR") ? " TAIR frames are placed 0.5 s apart on the model clock, as in training." : "");
  $("show-ctx").disabled = !meta.n_context;
  setView("lat");
  setTime(0);
  $("loading").hidden = true;
  setStatus();
  // the rest streams in order; playback waits at the last decoded frame if it catches up
  for (const ch of meta.chunks.slice(1)) {
    const d = await fetchBytes(base + ch.file);
    if (tok !== loadToken) return;
    decodeChunk(ch, d); setStatus();
  }
  if (meta.n_context) {
    const cb = await fetchBytes(base + "context.bin");
    if (tok !== loadToken) return;
    const m = meta.n_context, cg = new THREE.BufferGeometry();
    cg.setAttribute("position", new THREE.BufferAttribute(positions(int16Of(cb), m), 3));
    for (const k of ["lab", "a0", "a1"]) cg.setAttribute(k, new THREE.BufferAttribute(new Float32Array(m), 1));
    P.ctx = new THREE.Points(cg, ghostMat); P.ctx.renderOrder = 1;
    scene.add(P.ctx); showGhosts(); setStatus();
  }
}

function showGhosts() {
  if (!P) return;
  const side = $("show-ghost").checked, whole = $("show-ctx").checked;
  P.ghost.visible = side || whole;
  if (P.ctx) P.ctx.visible = whole;
}

function setFrameData(attr, f) {
  const nr = P.meta.n_reached, a = attr.array, src = P.atten.subarray(f * nr, (f + 1) * nr);
  for (let i = 0; i < nr; i++) a[i] = src[i] / 255;
  attr.needsUpdate = true;
}

function tMax() { const ts = P.meta.time_s; return ts[Math.max(P.loaded, 1) - 1]; }

function setTime(t) {
  const ts = P.meta.time_s, T = ts.length, end = ts[T - 1];
  t = Math.max(0, Math.min(t, tMax())); P.t = t;
  let hi = ts.findIndex((x) => x >= t); if (hi < 0) hi = T - 1;
  const lo = Math.max(hi - 1, 0);
  const m = hi === lo ? 1 : (t <= ts[0] ? t / ts[0] : (t - ts[lo]) / (ts[hi] - ts[lo]));
  const f0 = t <= ts[0] ? -1 : lo, f1 = hi;
  if (f0 !== P.f0) { if (f0 < 0) { P.geom.attributes.a0.array.fill(0); P.geom.attributes.a0.needsUpdate = true; } else setFrameData(P.geom.attributes.a0, f0); P.f0 = f0; }
  if (f1 !== P.f1) { setFrameData(P.geom.attributes.a1, f1); P.f1 = f1; }
  uniforms.uMix.value = Math.max(0, Math.min(1, m));
  $("time").value = Math.round(t / end * 1000);
  $("tlabel").textContent = t.toFixed(2) + " s";
  if (P.meta.dsa) {
    const dt = P.meta.dsa.times_s; let j = 0;
    for (let k = 0; k < dt.length; k++) if (dt[k] <= t + 1e-6) j = k;
    const base = currentEntry.path.replace(/\/$/, "") + "/", jj = String(j).padStart(2, "0");
    for (const v of ["lat", "pa"]) { $("dsa-" + v).src = `${base}dsa_${v}_${jj}.png`; $("model-" + v).src = `${base}model_${v}_${jj}.png`; }
    $("dsa-frame").textContent = `DSA frame ${j} of ${dt.length - 1} (t = ${dt[j].toFixed(2)} s; frame 0 is the last pre-contrast frame)`;
  }
}

function setView(name) {
  const v = P.meta.views[name], r = P.geom.boundingSphere.radius;
  const dir = new THREE.Vector3(...v.toward_viewer), up = new THREE.Vector3(...v.up);
  camera.up.copy(up);
  camera.position.copy(dir.multiplyScalar(r / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * 1.05));
  camera.lookAt(0, 0, 0);
  if (controls) controls.dispose();
  controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true; controls.target.set(0, 0, 0); controls.update();
}

function resize() {
  const w = box.clientWidth, h = box.clientHeight;
  renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
  uniforms.uScale.value = h * renderer.getPixelRatio() / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
}

function loop(ts) {
  requestAnimationFrame(loop);
  if (P && playing && lastTs !== null) {
    const dt = (ts - lastTs) / 1000, end = P.meta.time_s[P.meta.time_s.length - 1];
    if (P.t >= end) { hold += dt; if (hold > 1.2) { hold = 0; setTime(0); } }
    else if (P.t < tMax()) setTime(P.t + dt * speed);                // else: wait for the next chunk
  }
  lastTs = ts;
  if (controls) controls.update();
  renderer.render(scene, camera);
}

let entries = [], currentEntry = null;
async function init() {
  let theme = "dark";
  try { theme = localStorage.getItem("theme") || "dark"; } catch (e) { /* storage blocked */ }
  applyTheme(theme);
  $("theme").onclick = () => applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  entries = await (await fetch("data/index.json")).json();
  const sel = $("patient"), groups = {};
  for (const [i, e] of entries.entries()) {
    if (!groups[e.group]) { groups[e.group] = document.createElement("optgroup"); groups[e.group].label = e.group; sel.appendChild(groups[e.group]); }
    const o = document.createElement("option"); o.value = i; o.textContent = e.title; groups[e.group].appendChild(o);
  }
  sel.onchange = () => { currentEntry = entries[+sel.value]; loadPatient(currentEntry).catch(showError); };
  $("play").onclick = () => { if (!P) return; playing = !playing; $("play").textContent = playing ? "Pause" : "Play";
    if (playing && P.t >= P.meta.time_s[P.meta.time_s.length - 1]) setTime(0); };
  $("time").oninput = (e) => { if (P) setTime(+e.target.value / 1000 * P.meta.time_s[P.meta.time_s.length - 1]); };
  $("speed").onchange = (e) => { speed = +e.target.value; };
  document.querySelectorAll("[data-view]").forEach((b) => (b.onclick = () => P && setView(b.dataset.view)));
  $("show-art").onchange = (e) => (uniforms.uShowArt.value = e.target.checked ? 1 : 0);
  $("show-vein").onchange = (e) => (uniforms.uShowVein.value = e.target.checked ? 1 : 0);
  $("show-ghost").onchange = showGhosts;
  $("show-ctx").onchange = showGhosts;
  $("psize").oninput = (e) => (uniforms.uSize.value = +e.target.value);
  new ResizeObserver(resize).observe(box); resize();
  requestAnimationFrame(loop);
  currentEntry = entries[0]; await loadPatient(currentEntry);
}
function showError(err) { $("loading").hidden = false; $("loading").textContent = "Could not load the viewer data: " + err.message; console.error(err); }
init().catch(showError);
