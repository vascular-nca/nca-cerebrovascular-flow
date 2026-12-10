// Project-page viewer: plays a precomputed NCA rollout (tools/export_web.py) as a shaded point cloud.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

const $ = (id) => document.getElementById(id);
const canvas = $("c3d"), box = $("canvas-box");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setClearColor(0xffffff, 1);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(30, 1, 1, 5000);
let controls = null;

const ART = [0.698, 0.094, 0.169], VEIN = [0.129, 0.400, 0.675], GHOST = [0.70, 0.70, 0.70];
const uniforms = {
  uMix: { value: 0 }, uSize: { value: 1.4 }, uScale: { value: 500 }, uStep: { value: 0.5 }, uLit: { value: 0.08 },
  uShowArt: { value: 1 }, uShowVein: { value: 1 }, uMode: { value: 0 },
  uArt: { value: new THREE.Vector3(...ART) }, uVein: { value: new THREE.Vector3(...VEIN) }, uGhost: { value: new THREE.Vector3(...GHOST) },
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
  uniform vec3 uArt, uVein, uGhost; uniform float uMode;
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
    else { base = uGhost; alpha = 0.22; }
    vec3 c = base * (0.25 + 0.8 * diff) + 0.25 * spec;
    gl_FragColor = vec4(c, alpha);
  }`;
const litMat = new THREE.ShaderMaterial({ uniforms, vertexShader: vert, fragmentShader: frag });
const ghostUniforms = { ...uniforms, uMode: { value: 1 } };
const ghostMat = new THREE.ShaderMaterial({ uniforms: ghostUniforms, vertexShader: vert, fragmentShader: frag, transparent: true, depthWrite: false });

let P = null;           // current patient: {meta, atten, geom, frame, t}
let playing = false, speed = 0.5, lastTs = null, hold = 0;

async function pngBytes(url, nbytes) {
  const blob = await (await fetch(url)).blob();
  const img = await createImageBitmap(blob, { premultiplyAlpha: "none", colorSpaceConversion: "none" });
  const c = document.createElement("canvas"); c.width = img.width; c.height = img.height;
  const ctx = c.getContext("2d", { willReadFrequently: true }); ctx.drawImage(img, 0, 0);
  const px = ctx.getImageData(0, 0, img.width, img.height).data, out = new Uint8Array(nbytes);
  for (let i = 0, j = 0; j < nbytes; i += 4) { out[j++] = px[i]; if (j < nbytes) out[j++] = px[i + 1]; if (j < nbytes) out[j++] = px[i + 2]; }
  return out;
}

async function loadPatient(entry) {
  $("loading").hidden = false; $("loading").textContent = "Loading " + entry.title + "...";
  playing = false; $("play").textContent = "Play";
  const base = entry.path.replace(/\/$/, "") + "/";
  const meta = await (await fetch(base + "meta.json")).json();
  const [pb, lb, ab] = await Promise.all([pngBytes(base + "points.png", meta.n * 6), pngBytes(base + "label.png", meta.n_reached),
                                          pngBytes(base + "atten.png", meta.frames * meta.n_reached)]);
  const ijk = new Int16Array(pb.buffer), n = meta.n, nr = meta.n_reached, s = meta.step;
  const pos = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) pos[3 * i + k] = meta.origin[k] + ijk[3 * i + k] * s - meta.center[k];
  const lab = new Float32Array(n); for (let i = 0; i < nr; i++) lab[i] = lb[i];
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("lab", new THREE.BufferAttribute(lab, 1));
  g.setAttribute("a0", new THREE.BufferAttribute(new Float32Array(n), 1));
  g.setAttribute("a1", new THREE.BufferAttribute(new Float32Array(n), 1));
  g.computeBoundingSphere();
  if (P) { scene.remove(P.lit, P.ghost); P.geom.dispose(); }
  P = { meta, atten: ab, geom: g, lit: new THREE.Points(g, litMat), ghost: new THREE.Points(g, ghostMat), f0: -1, f1: -1, t: 0 };
  P.ghost.renderOrder = 1;
  P.ghost.visible = $("show-ghost").checked;
  scene.add(P.lit, P.ghost);
  uniforms.uStep.value = s;
  $("dsa-panel").hidden = !meta.dsa;
  const tEnd = meta.time_s[meta.time_s.length - 1];
  $("pinfo").textContent = `${meta.title}: ${meta.dataset}. ${meta.n_artery.toLocaleString()} artery` +
    (meta.n_vein ? ` and ${meta.n_vein.toLocaleString()} vein` : "") + ` voxels reached (0.5 mm), ${tEnd.toFixed(2)} s of flow.` +
    (meta.dsa ? " TAIR frames are placed 0.5 s apart on the model clock, as in training." : "");
  setView("lat");
  setTime(0);
  $("loading").hidden = true;
}

function setFrameData(attr, f) {
  const nr = P.meta.n_reached, a = attr.array, src = P.atten.subarray(f * nr, (f + 1) * nr);
  for (let i = 0; i < nr; i++) a[i] = src[i] / 255;
  attr.needsUpdate = true;
}

function setTime(t) {
  const ts = P.meta.time_s, T = ts.length;
  t = Math.max(0, Math.min(t, ts[T - 1])); P.t = t;
  let hi = ts.findIndex((x) => x >= t); if (hi < 0) hi = T - 1;
  const lo = Math.max(hi - 1, 0);
  const m = hi === lo ? 1 : (t <= ts[0] ? t / ts[0] : (t - ts[lo]) / (ts[hi] - ts[lo]));
  const f0 = t <= ts[0] ? -1 : lo, f1 = hi;
  if (f0 !== P.f0) { if (f0 < 0) { P.geom.attributes.a0.array.fill(0); P.geom.attributes.a0.needsUpdate = true; } else setFrameData(P.geom.attributes.a0, f0); P.f0 = f0; }
  if (f1 !== P.f1) { setFrameData(P.geom.attributes.a1, f1); P.f1 = f1; }
  uniforms.uMix.value = Math.max(0, Math.min(1, m));
  $("time").value = Math.round(t / ts[T - 1] * 1000);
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
    else setTime(P.t + dt * speed);
  }
  lastTs = ts;
  if (controls) controls.update();
  renderer.render(scene, camera);
}

let entries = [], currentEntry = null;
async function init() {
  entries = await (await fetch("data/index.json")).json();
  const sel = $("patient"), groups = {};
  for (const [i, e] of entries.entries()) {
    if (!groups[e.group]) { groups[e.group] = document.createElement("optgroup"); groups[e.group].label = e.group; sel.appendChild(groups[e.group]); }
    const o = document.createElement("option"); o.value = i; o.textContent = e.title; groups[e.group].appendChild(o);
  }
  sel.onchange = () => { currentEntry = entries[+sel.value]; loadPatient(currentEntry); };
  $("play").onclick = () => { if (!P) return; playing = !playing; $("play").textContent = playing ? "Pause" : "Play";
    if (playing && P.t >= P.meta.time_s[P.meta.time_s.length - 1]) setTime(0); };
  $("time").oninput = (e) => { if (P) setTime(+e.target.value / 1000 * P.meta.time_s[P.meta.time_s.length - 1]); };
  $("speed").onchange = (e) => { speed = +e.target.value; };
  document.querySelectorAll("[data-view]").forEach((b) => (b.onclick = () => P && setView(b.dataset.view)));
  $("show-art").onchange = (e) => (uniforms.uShowArt.value = e.target.checked ? 1 : 0);
  $("show-vein").onchange = (e) => (uniforms.uShowVein.value = e.target.checked ? 1 : 0);
  $("show-ghost").onchange = (e) => (P.ghost.visible = e.target.checked);
  $("psize").oninput = (e) => (uniforms.uSize.value = +e.target.value);
  new ResizeObserver(resize).observe(box); resize();
  requestAnimationFrame(loop);
  currentEntry = entries[0]; await loadPatient(currentEntry);
}
init().catch((err) => { $("loading").textContent = "Could not load the viewer data: " + err; console.error(err); });
