/* sili-vertical · Moissanite Labs
 * Every figure on this page is computed here, from first principles, at load time.
 * No libraries, no images, no network.
 */
(() => {
"use strict";

const TAU = Math.PI * 2;
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;
const DPR = Math.min(window.devicePixelRatio || 1, 2);
const C = { cyan: "#5ef2ff", mag: "#ff3fd0", acid: "#e8ff3a", vio: "#8a6bff", org: "#ff8a3d", ink: "#ece9ff", dim: "#9a94c4", faint: "#4b4670" };
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const ease = (t) => t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
const hsl = (h, s, l, a = 1) => `hsla(${h},${s}%,${l}%,${a})`;
const popcount = (x) => { let c = 0; while (x) { c += x & 1; x >>>= 1; } return c; };
function hash32(str) { let h = 2166136261; for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 16777619); } return h >>> 0; }
function rng(seed) { let s = seed >>> 0 || 1; return () => { s ^= s << 13; s >>>= 0; s ^= s >> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; }; }

/* ── canvas + visibility-scheduled animation registry ───────────────── */
function fit(cv) {
  const r = cv.getBoundingClientRect();
  const w = Math.max(1, Math.round(r.width * DPR)), h = Math.max(1, Math.round(r.height * DPR));
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  return { ctx: cv.getContext("2d"), w, h };
}
const anims = [];
function animate(el, draw, { always = false } = {}) {
  const a = { el, draw, visible: always, always, drawnOnce: false };
  anims.push(a);
  if (!always) io.observe(el);
  return a;
}
const io = new IntersectionObserver((ents) => {
  for (const e of ents) for (const a of anims) if (a.el === e.target) a.visible = e.isIntersecting;
}, { rootMargin: "120px" });
let t0 = performance.now();
function frame(now) {
  const t = (now - t0) / 1000;
  for (const a of anims) {
    if (a.visible && (!REDUCED || !a.drawnOnce)) {
      try { a.draw(REDUCED ? 6 : t); } catch (err) { console.error(err); a.visible = false; }
      a.drawnOnce = true;
    }
  }
  requestAnimationFrame(frame);
}

/* ═════════════════════════ 0. background formula field ═════════════════ */
const FORMULAE = [
  "Λ_D4 = { x ∈ ℤ⁴ : Σxᵢ ≡ 0 (mod 2) }", "κ(E₈) = 240", "κ(D₄) = 24", "H₆₄ = H₂ ⊗ H₂ ⊗ … ⊗ H₂", "H Hᵀ = n I",
  "Θ_E₈(q) = 1 + 240q² + 2160q⁴ + …", "softcap(x) = c · tanh(x / c)", "hₜ₊₁ = exp(AΔ) hₜ + Δ B xₜ",
  "SQNR = 10 log₁₀ ‖x‖² / ‖x − x̂‖²", "RoPE(k + b) = RoPE(k) + RoPE(b)", "softmax(QKᵀ/√d) V",
  "1.5625 bpw = 25·8 / 128", "∀κ: regs(κ) ≤ 48", "LDL = STL = 0", "#print axioms ⟹ []",
  "bc − ad = 1", "355/113", "⌈R / M⌉ = 6", "92 / 29", "61 / 28", "λ* : ∂D/∂bᵢ = −λ*",
  "Σⱼ ωʲ = 0,  ω³ = 1", "ℤ[√−3]", "1 / N²", "‖ΔWₜ‖ ≤ ρ_max", "zEq (rollback (apply w δ) δ) w",
  "SECDED(72, 64)", "x ⊙ σ(x)", "gelu(x) ≈ ½x(1 + tanh(√(2/π)(x + 0.0447x³)))", "w³⁰ = 1",
  "ζ³⁰ = 1", "∮ ∇·F dV", "eⁱᵖ + 1 = 0", "O(n log n)", "majflt: 161236 → 0",
  "Cold ≡ Warm ≡ Soaked", "φ = (1 + √5)/2", "det [[a,b],[c,d]] = ±1", "MADV_WILLNEED",
  "1 + 240 + 2160 + 6720 + …", "τ(n) mod 691", "∂ℒ/∂θ = 0", "q⊤R_m b_k", "5,845 B/tok",
  "Hamming(72,64)", "7,667,264,384 B", "|θ| = 3.5 × 10¹⁰", "|VRAM| = 2³³ B",
];
(function bgField() {
  const cv = $("#bg");
  const R = rng(7);
  const P = Array.from({ length: 34 }, (_, i) => ({
    s: FORMULAE[i % FORMULAE.length], x: R(), y: R() * 1.6, z: 0.25 + R() * 0.75,
    v: 0.004 + R() * 0.01, hue: [190, 300, 66, 255][i % 4],
  }));
  animate(cv, (t) => {
    const { ctx, w, h } = fit(cv);
    ctx.clearRect(0, 0, w, h);
    const sy = window.scrollY / Math.max(1, innerHeight);
    // faint polar grid centred off-screen right, rotating with scroll
    ctx.save();
    ctx.translate(w * 1.05, h * 0.55);
    ctx.strokeStyle = "rgba(138,107,255,0.05)"; ctx.lineWidth = DPR;
    for (let r = 80 * DPR; r < Math.hypot(w, h) * 1.2; r *= 1.18) { ctx.beginPath(); ctx.arc(0, 0, r, 0, TAU); ctx.stroke(); }
    for (let k = 0; k < 48; k++) {
      const a = k / 48 * TAU + sy * 0.15;
      ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(Math.cos(a) * w * 2, Math.sin(a) * w * 2); ctx.stroke();
    }
    ctx.restore();
    ctx.textBaseline = "middle";
    for (const p of P) {
      const y = (((p.y - t * p.v - sy * 0.35 * p.z) % 1.6) + 1.6) % 1.6 - 0.3;
      const px = p.x * w, py = y * h;
      const fs = (11 + 15 * p.z) * DPR;
      ctx.font = `italic ${fs}px "STIX Two Text","Latin Modern Roman",Georgia,serif`;
      ctx.fillStyle = hsl(p.hue, 90, 72, 0.035 + 0.08 * p.z);
      ctx.fillText(p.s, px - 60 * DPR, py);
    }
  }, { always: true });
})();

/* ═════════════════════════ 1. golden-spiral scroll gauge ════════════════ */
(function spiral() {
  const svg = $("#spiral"), path = $("#spiral-path");
  let x = 0, y = 0, w = 100, h = 100 / 1.6180339887;
  let d = `M ${x} ${y + h}`, frames = "";
  for (let i = 0; i < 9; i++) {
    const s = Math.min(w, h), dir = i % 4;
    if (dir === 0) { frames += `<rect class="frame" x="${x}" y="${y}" width="${s}" height="${s}"/>`; d += ` A ${s} ${s} 0 0 1 ${x + s} ${y}`; x += s; w -= s; }
    else if (dir === 1) { frames += `<rect class="frame" x="${x}" y="${y}" width="${s}" height="${s}"/>`; d += ` A ${s} ${s} 0 0 1 ${x + s} ${y + s}`; y += s; h -= s; }
    else if (dir === 2) { frames += `<rect class="frame" x="${x + w - s}" y="${y}" width="${s}" height="${s}"/>`; d += ` A ${s} ${s} 0 0 1 ${x + w - s} ${y + s}`; w -= s; }
    else { frames += `<rect class="frame" x="${x}" y="${y + h - s}" width="${s}" height="${s}"/>`; d += ` A ${s} ${s} 0 0 1 ${x} ${y + h - s}`; h -= s; }
  }
  path.setAttribute("d", d);
  svg.insertAdjacentHTML("afterbegin", frames);
  const L = path.getTotalLength();
  path.style.strokeDasharray = `${L}`;
  const upd = () => {
    const p = clamp(scrollY / Math.max(1, document.documentElement.scrollHeight - innerHeight), 0, 1);
    path.style.strokeDashoffset = `${L * (1 - p)}`;
  };
  addEventListener("scroll", upd, { passive: true }); upd();
})();

/* ═════════════════════════ 2. hero: domain-coloured complex map ═════════ */
(function hero() {
  const cv = $("#hero-gl");
  const gl = cv.getContext("webgl", { antialias: false, premultipliedAlpha: false });
  if (!gl) return;
  const vs = `attribute vec2 p; void main(){ gl_Position = vec4(p, 0., 1.); }`;
  const fs = `
precision highp float;
uniform vec2 R; uniform float T; uniform vec2 M;
#define PI 3.14159265359
vec2 cm(vec2 a, vec2 b){ return vec2(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x); }
vec2 cd(vec2 a, vec2 b){ return vec2(a.x*b.x + a.y*b.y, a.y*b.x - a.x*b.y) / max(dot(b,b), 1e-9); }
vec3 pal(float t){ return 0.5 + 0.5*cos(2.*PI*(t + vec3(0.0, 0.33, 0.67))); }
float line(float x, float w){ float d = abs(fract(x) - 0.5); return smoothstep(0.5 - w, 0.5, d); }
void main(){
  vec2 uv = (gl_FragCoord.xy - 0.5*R) / min(R.x, R.y);
  vec2 p = uv * 2.4;
  float r = length(p), a = atan(p.y, p.x);
  float n = 6.0, s = 2.*PI/n;
  a = mod(a + T*0.025, s); a = abs(a - 0.5*s);              /* hexagonal kaleidoscope fold */
  vec2 z = r * vec2(cos(a), sin(a));
  vec2 c = 0.55 * vec2(cos(T*0.11), sin(T*0.083));          /* disk automorphism  (z-c)/(1-c̄z) */
  z = cd(z - c, vec2(1., 0.) - cm(vec2(c.x, -c.y), z));
  vec2 m = M * 1.3 + 0.35 * vec2(sin(T*0.13), cos(T*0.17));
  vec2 z2 = cm(z, z), z5 = cm(cm(z2, z2), z);
  vec2 f = cd(z5 - vec2(1., 0.), z2 + m);                    /* f(z) = (z^5 - 1)/(z^2 + c) */
  f = cm(f, f) * 0.35 + z;                                   /* second fold for intricacy  */
  float ph = atan(f.y, f.x) / (2.*PI);
  float lm = log(length(f) + 1e-6);
  vec3 col = pal(ph + lm*0.07 + T*0.02);
  col = pow(col, vec3(1.7));
  float saw = fract(lm*1.25 - T*0.12);
  col *= 0.30 + 0.70*pow(saw, 0.55);                         /* log-modulus sawtooth        */
  float iso = line(ph*18.0, 0.035) + line(lm*2.5 - T*0.3, 0.03);
  col += iso * vec3(0.55, 0.95, 1.0) * 0.55;                 /* phase & modulus isolines    */
  col *= smoothstep(2.6, 0.2, r);                            /* vignette                    */
  col = mix(col, col*vec3(0.75, 0.55, 1.15), 0.35);
  gl_FragColor = vec4(col, 1.0);
}`;
  const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
  let prog;
  try {
    prog = gl.createProgram();
    gl.attachShader(prog, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  } catch (e) { console.warn("hero shader unavailable", e); return; }
  gl.useProgram(prog);
  const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, "p"); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  const uR = gl.getUniformLocation(prog, "R"), uT = gl.getUniformLocation(prog, "T"), uM = gl.getUniformLocation(prog, "M");
  const mouse = { x: 0, y: 0, tx: 0, ty: 0 };
  addEventListener("pointermove", (e) => { mouse.tx = (e.clientX / innerWidth - 0.5) * 2; mouse.ty = -(e.clientY / innerHeight - 0.5) * 2; }, { passive: true });
  const SCALE = 0.75; // render below native resolution; the image is smooth anyway
  animate(cv, (t) => {
    const r = cv.getBoundingClientRect();
    const w = Math.round(r.width * SCALE * Math.min(DPR, 1.5)), h = Math.round(r.height * SCALE * Math.min(DPR, 1.5));
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
    mouse.x += (mouse.tx - mouse.x) * 0.04; mouse.y += (mouse.ty - mouse.y) * 0.04;
    gl.viewport(0, 0, w, h);
    gl.uniform2f(uR, w, h); gl.uniform1f(uT, t + 20); gl.uniform2f(uM, mouse.x, mouse.y);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  });
})();

/* ═════════════════════════ 3. tickers ═══════════════════════════════════ */
(function tickers() {
  const fmt = (v, dp) => v.toLocaleString("en-US", { minimumFractionDigits: dp, maximumFractionDigits: dp });
  const run = (el) => {
    const to = parseFloat(el.dataset.to), dp = parseInt(el.dataset.dp || "0", 10);
    if (REDUCED) { el.textContent = fmt(to, dp); return; }
    const start = performance.now(), dur = 1800 + Math.random() * 600;
    const step = (now) => {
      const p = clamp((now - start) / dur, 0, 1), e = 1 - Math.pow(1 - p, 4);
      // scramble low-order digits while converging: a contraction mapping onto the true value
      const noise = (1 - e) * (Math.random() - 0.5) * Math.max(1, to) * 0.2;
      el.textContent = fmt(p < 1 ? Math.max(0, to * e + noise) : to, dp);
      if (p < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  };
  const obs = new IntersectionObserver((ents) => { for (const e of ents) if (e.isIntersecting) { run(e.target); obs.unobserve(e.target); } }, { threshold: 0.6 });
  $$(".ticker").forEach((el) => obs.observe(el));
})();

/* ═════════════════════════ 4. guilloche frames ══════════════════════════ */
(function guilloche() {
  const NS = "http://www.w3.org/2000/svg";
  const cols = [C.cyan, C.mag, C.acid, C.vio, C.org];
  $$(".thm").forEach((card) => {
    const seed = parseInt(card.dataset.seed, 10);
    const R = rng(seed * 7919);
    const svg = card.querySelector(".guilloche");
    svg.setAttribute("viewBox", "-50 -50 100 100");
    svg.setAttribute("preserveAspectRatio", "xMidYMid slice");
    const g = document.createElementNS(NS, "g");
    g.style.transformOrigin = "0 0";
    if (!REDUCED) g.style.animation = `spin ${60 + seed * 9}s linear infinite ${seed % 2 ? "reverse" : ""}`;
    for (let layer = 0; layer < 3; layer++) {
      // hypotrochoid: (R−r)e^{it} + d e^{−i(R−r)t/r}, closed after r/gcd(R,r) turns
      const Rb = 13 + Math.floor(R() * 9), rb = 3 + Math.floor(R() * 7), dd = 6 + R() * 14;
      const sc = 40 / (Rb - rb + dd) * (1 - layer * 0.18);
      const gcd = (a, b) => b ? gcd(b, a % b) : a;
      const turns = rb / gcd(Rb, rb);
      const N = 1400;
      let d = "";
      for (let i = 0; i <= N; i++) {
        const t = i / N * TAU * turns;
        const x = ((Rb - rb) * Math.cos(t) + dd * Math.cos((Rb - rb) / rb * t)) * sc;
        const y = ((Rb - rb) * Math.sin(t) - dd * Math.sin((Rb - rb) / rb * t)) * sc;
        d += (i ? "L" : "M") + x.toFixed(2) + " " + y.toFixed(2);
      }
      const p = document.createElementNS(NS, "path");
      p.setAttribute("d", d);
      p.setAttribute("fill", "none");
      p.setAttribute("stroke", cols[(seed + layer) % cols.length]);
      p.setAttribute("stroke-width", "0.18");
      p.setAttribute("opacity", String(0.55 - layer * 0.12));
      g.appendChild(p);
    }
    svg.appendChild(g);
    svg.style.transform = "translate(28%, 22%) scale(1.25)";
  });
  const st = document.createElement("style");
  st.textContent = "@keyframes spin { to { transform: rotate(360deg); } }";
  document.head.appendChild(st);
})();

/* ═════════════════════════ 5. the 24-cell (D4 roots) ═══════════════════ */
(function cell24() {
  const cv = $("#cell24");
  const V = [];
  for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) for (const a of [1, -1]) for (const b of [1, -1]) {
    const v = [0, 0, 0, 0]; v[i] = a; v[j] = b; V.push(v);
  }
  const E = [];
  for (let i = 0; i < V.length; i++) for (let j = i + 1; j < V.length; j++) {
    const d = V[i].reduce((s, x, k) => s + x * V[j][k], 0);
    if (d === 1) E.push([i, j]);
  }
  // console.assert(V.length === 24 && E.length === 96)
  animate(cv, (t) => {
    const { ctx, w, h } = fit(cv);
    ctx.fillStyle = "rgba(5,4,10,1)"; ctx.fillRect(0, 0, w, h);
    const a = t * 0.31, b = t * 0.23, c = t * 0.07;
    const P = V.map(([x, y, z, q]) => {
      // double rotation in the xw and yz planes, plus a slow xy drift
      let x1 = x * Math.cos(a) - q * Math.sin(a), w1 = x * Math.sin(a) + q * Math.cos(a);
      let y1 = y * Math.cos(b) - z * Math.sin(b), z1 = y * Math.sin(b) + z * Math.cos(b);
      const x2 = x1 * Math.cos(c) - y1 * Math.sin(c), y2 = x1 * Math.sin(c) + y1 * Math.cos(c);
      const f4 = 2.6 / (3.2 - w1);                 // 4D → 3D perspective
      const X = x2 * f4, Y = y2 * f4, Z = z1 * f4;
      const f3 = 3.4 / (4.6 - Z);                  // 3D → 2D perspective
      const s = Math.min(w, h) * 0.3;
      return { x: w / 2 + X * f3 * s, y: h / 2 + Y * f3 * s, w: w1, z: Z };
    });
    ctx.globalCompositeOperation = "lighter";
    ctx.lineCap = "round";
    for (const [i, j] of E) {
      const p = P[i], q = P[j];
      const depth = (p.w + q.w) / 2;                // colour by the hidden 4th coordinate
      const hue = 190 + depth * 60;
      ctx.strokeStyle = hsl(hue, 100, 62, 0.55 + 0.2 * depth);
      ctx.lineWidth = (1.1 + 0.9 * (depth + 1)) * DPR;
      ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y); ctx.stroke();
    }
    for (const p of P) {
      const r = (2 + 1.6 * (p.w + 1.4)) * DPR;
      const g = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, r * 4);
      g.addColorStop(0, "rgba(232,255,58,0.9)"); g.addColorStop(1, "rgba(232,255,58,0)");
      ctx.fillStyle = g; ctx.beginPath(); ctx.arc(p.x, p.y, r * 4, 0, TAU); ctx.fill();
    }
    ctx.globalCompositeOperation = "source-over";
    label(ctx, w, h, "D₄ ⊂ ℝ⁴ · 24 roots · 96 edges", `θ_xw = ${(a % TAU).toFixed(3)}   θ_yz = ${(b % TAU).toFixed(3)}`);
  });
})();

function label(ctx, w, h, a, b) {
  ctx.font = `${11 * DPR}px "JetBrains Mono",ui-monospace,monospace`;
  ctx.fillStyle = "rgba(154,148,196,0.9)"; ctx.textBaseline = "alphabetic";
  ctx.fillText(a, 12 * DPR, h - 26 * DPR);
  if (b) { ctx.fillStyle = "rgba(94,242,255,0.75)"; ctx.fillText(b, 12 * DPR, h - 11 * DPR); }
}

/* ═════════════════════════ 6. E8 Coxeter-plane projection ══════════════ */
(function e8() {
  const cv = $("#e8");
  const roots = [];
  for (let i = 0; i < 8; i++) for (let j = i + 1; j < 8; j++) for (const a of [1, -1]) for (const b of [1, -1]) {
    const v = new Array(8).fill(0); v[i] = a; v[j] = b; roots.push(v);
  }
  for (let m = 0; m < 256; m++) {
    if (popcount(m) % 2) continue;
    roots.push(Array.from({ length: 8 }, (_, k) => (m >> k) & 1 ? -0.5 : 0.5));
  }
  const dot = (a, b) => { let s = 0; for (let i = 0; i < 8; i++) s += a[i] * b[i]; return s; };
  // simple roots (Bourbaki), Coxeter element w = s1 s2 … s8, order h = 30
  const S = [[.5, -.5, -.5, -.5, -.5, -.5, -.5, .5], [1, 1, 0, 0, 0, 0, 0, 0], [-1, 1, 0, 0, 0, 0, 0, 0], [0, -1, 1, 0, 0, 0, 0, 0],
             [0, 0, -1, 1, 0, 0, 0, 0], [0, 0, 0, -1, 1, 0, 0, 0], [0, 0, 0, 0, -1, 1, 0, 0], [0, 0, 0, 0, 0, -1, 1, 0]];
  const refl = (a, v) => { const c = 2 * dot(a, v) / dot(a, a); return v.map((x, i) => x - c * a[i]); };
  const W = (v) => { for (let k = S.length - 1; k >= 0; k--) v = refl(S[k], v); return v; };
  const orbit = [[0.31, 0.12, -0.71, 0.23, 0.92, -0.41, 0.17, 0.05]];
  for (let k = 1; k < 30; k++) orbit.push(W(orbit[k - 1]));
  // project onto the ζ^e eigenplane of w, for each exponent e of E8
  const plane = (e) => {
    const re = new Array(8).fill(0), im = new Array(8).fill(0);
    for (let k = 0; k < 30; k++) { const th = -TAU * e * k / 30; for (let i = 0; i < 8; i++) { re[i] += Math.cos(th) * orbit[k][i]; im[i] += Math.sin(th) * orbit[k][i]; } }
    const n1 = Math.sqrt(dot(re, re)), n2 = Math.sqrt(dot(im, im));
    return [re.map((x) => x / n1), im.map((x) => x / n2)];
  };
  const PL = [1, 7, 11, 13].map(plane);
  const edges = [];
  for (let i = 0; i < 240; i++) for (let j = i + 1; j < 240; j++) if (Math.abs(dot(roots[i], roots[j]) - 1) < 1e-9) edges.push(i, j);
  // ring index of each root in the Petrie projection → colour
  const r0 = roots.map((r) => Math.hypot(dot(r, PL[0][0]), dot(r, PL[0][1])));
  const radii = [...new Set(r0.map((x) => x.toFixed(4)))].map(Number).sort((a, b) => a - b);
  const ring = r0.map((x) => radii.findIndex((q) => Math.abs(q - x) < 1e-3));
  const ringHue = [190, 205, 230, 260, 290, 315, 335, 60];
  const pts = new Float32Array(480);
  animate(cv, (t) => {
    const { ctx, w, h } = fit(cv);
    ctx.fillStyle = "#05040a"; ctx.fillRect(0, 0, w, h);
    // hold on each symmetric plane, then glide to the next via cos·A + sin·B (orthonormal throughout)
    const per = 9, seg = Math.floor(t / per) % 4, u = (t % per) / per;
    const m = ease(clamp((u - 0.55) / 0.45, 0, 1));
    const A = PL[seg], B = PL[(seg + 1) % 4];
    const ca = Math.cos(m * Math.PI / 2), sa = Math.sin(m * Math.PI / 2);
    const spin = t * 0.05;
    const s = Math.min(w, h) * 0.37;
    for (let i = 0; i < 240; i++) {
      const r = roots[i];
      const x = ca * dot(r, A[0]) + sa * dot(r, B[0]), y = ca * dot(r, A[1]) + sa * dot(r, B[1]);
      pts[2 * i] = w / 2 + (x * Math.cos(spin) - y * Math.sin(spin)) * s;
      pts[2 * i + 1] = h / 2 + (x * Math.sin(spin) + y * Math.cos(spin)) * s;
    }
    ctx.globalCompositeOperation = "lighter";
    ctx.lineWidth = 0.6 * DPR;
    for (let rg = 0; rg < 8; rg++) {
      ctx.strokeStyle = hsl(ringHue[rg], 100, 60, 0.1);
      ctx.beginPath();
      for (let k = 0; k < edges.length; k += 2) {
        const i = edges[k], j = edges[k + 1];
        if (Math.min(ring[i], ring[j]) !== rg) continue;
        ctx.moveTo(pts[2 * i], pts[2 * i + 1]); ctx.lineTo(pts[2 * j], pts[2 * j + 1]);
      }
      ctx.stroke();
    }
    for (let i = 0; i < 240; i++) {
      ctx.fillStyle = hsl(ringHue[ring[i]], 100, 70, 0.95);
      ctx.beginPath(); ctx.arc(pts[2 * i], pts[2 * i + 1], 1.9 * DPR, 0, TAU); ctx.fill();
    }
    ctx.globalCompositeOperation = "source-over";
    const ex = [1, 7, 11, 13];
    label(ctx, w, h, "E₈ · 240 roots · 6720 edges · h = 30", m > 0 && m < 1 ? `ζ^${ex[seg]} → ζ^${ex[(seg + 1) % 4]} plane` : `eigenplane of w for ζ^${ex[m >= 1 ? (seg + 1) % 4 : seg]},  ζ = exp(2πi/30)`);
  });
})();

/* ═════════════════════════ 7. H64 Sylvester matrix ═════════════════════ */
(function hmat() {
  const cv = $("#hmat");
  const seq = Array.from({ length: 64 }, (_, i) => { let c = 0; for (let j = 1; j < 64; j++) if ((popcount(i & j) & 1) !== (popcount(i & (j - 1)) & 1)) c++; return c; });
  animate(cv, (t) => {
    const { ctx, w, h } = fit(cv);
    ctx.fillStyle = "#05040a"; ctx.fillRect(0, 0, w, h);
    const pad = 14 * DPR, top = 10 * DPR, bottom = 64 * DPR;
    const cell = Math.min((w - 2 * pad) / 64, (h - top - bottom) / 64);
    const ox = (w - cell * 64) / 2, oy = top;
    const row = Math.floor(t * 2.2) % 64;
    for (let i = 0; i < 64; i++) for (let j = 0; j < 64; j++) {
      const plus = (popcount(i & j) & 1) === 0;
      const wave = 0.5 + 0.5 * Math.sin(t * 1.5 - (i ^ j) * 0.12);
      const hot = i === row;
      if (plus) ctx.fillStyle = hot ? "rgba(232,255,58,0.95)" : `rgba(94,242,255,${0.18 + 0.35 * wave})`;
      else ctx.fillStyle = hot ? "rgba(255,63,208,0.85)" : `rgba(138,107,255,${0.05 + 0.08 * wave})`;
      ctx.fillRect(ox + j * cell, oy + i * cell, cell - 0.6 * DPR, cell - 0.6 * DPR);
    }
    // waveform of the active row
    const by = oy + 64 * cell + 26 * DPR, amp = 12 * DPR;
    ctx.strokeStyle = C.acid; ctx.lineWidth = 1.5 * DPR; ctx.beginPath();
    for (let j = 0; j < 64; j++) {
      const v = (popcount(row & j) & 1) ? 1 : -1;
      const x0 = ox + j * cell, x1 = x0 + cell;
      if (j === 0) ctx.moveTo(x0, by + v * amp); else ctx.lineTo(x0, by + v * amp);
      ctx.lineTo(x1, by + v * amp);
    }
    ctx.stroke();
    ctx.font = `${11 * DPR}px "JetBrains Mono",ui-monospace,monospace`;
    ctx.fillStyle = C.dim;
    ctx.fillText(`row ${row}  ·  sequency ${seq[row]}  ·  ⟨hᵢ, hⱼ⟩ = 64δᵢⱼ`, ox, h - 8 * DPR);
  });
})();

/* ═════════════════════════ 8. FWHT butterfly network ═══════════════════ */
(function butterfly() {
  const cv = $("#butterfly");
  const N = 64, H = [32, 16, 8, 4, 2, 1];
  const states = (spike) => {
    const S = [new Array(N).fill(0)]; S[0][spike] = 1;
    for (const hh of H) {
      const p = S[S.length - 1].slice(), q = p.slice();
      for (let i = 0; i < N; i++) if (!(i & hh)) { q[i] = p[i] + p[i + hh]; q[i + hh] = p[i] - p[i + hh]; }
      S.push(q);
    }
    return S;
  };
  animate(cv, (t) => {
    const { ctx, w, h } = fit(cv);
    ctx.fillStyle = "#05040a"; ctx.fillRect(0, 0, w, h);
    const cyc = 7, k = Math.floor(t / cyc), u = (t % cyc) / cyc;
    const spike = (k * 37 + 11) % N;
    const S = states(spike);
    const left = 70 * DPR, right = w - 70 * DPR, top = 12 * DPR, bot = h - 22 * DPR;
    const X = (s) => left + (right - left) * s / 6, Y = (i) => top + (bot - top) * i / (N - 1);
    const front = u * 7.2;
    for (let s = 0; s < 6; s++) {
      const hh = H[s];
      const lit = clamp(front - s, 0, 1);
      for (let i = 0; i < N; i++) {
        const j = i ^ hh;
        const active = S[s][i] !== 0;
        ctx.strokeStyle = active ? hsl(i & hh ? 315 : 188, 100, 62, 0.18 + 0.7 * lit) : "rgba(138,107,255,0.10)";
        ctx.lineWidth = (active ? 1.1 : 0.6) * DPR;
        ctx.beginPath(); ctx.moveTo(X(s), Y(i)); ctx.lineTo(X(s + 1), Y(i)); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(X(s), Y(i)); ctx.lineTo(X(s + 1), Y(j)); ctx.stroke();
      }
      ctx.fillStyle = C.dim; ctx.font = `${10 * DPR}px "JetBrains Mono",monospace`;
      ctx.fillText(`h=${hh}`, X(s) + 4 * DPR, h - 6 * DPR);
    }
    // input & output magnitude bars
    const stage = clamp(Math.floor(front), 0, 6);
    for (let i = 0; i < N; i++) {
      const vin = S[0][i], vout = S[stage][i] / 8;           // orthonormal: 1/√64
      ctx.fillStyle = vin ? C.acid : "rgba(138,107,255,0.25)";
      ctx.fillRect(left - 8 * DPR - Math.abs(vin) * 50 * DPR, Y(i) - 1 * DPR, Math.max(2 * DPR, Math.abs(vin) * 50 * DPR), 2 * DPR);
      ctx.fillStyle = vout > 0 ? C.cyan : vout < 0 ? C.mag : "rgba(138,107,255,0.25)";
      const len = Math.max(2 * DPR, Math.abs(vout) * 50 * DPR * (stage === 6 ? 1 : 0.6));
      ctx.fillRect(right + 8 * DPR, Y(i) - 1 * DPR, len, 2 * DPR);
    }
    ctx.fillStyle = C.acid; ctx.font = `${10 * DPR}px "JetBrains Mono",monospace`;
    ctx.fillText(`e_${spike}`, 6 * DPR, top + 8 * DPR);
    ctx.fillStyle = C.cyan;
    ctx.fillText(stage === 6 ? "±1/8" : "…", right + 10 * DPR, top + 8 * DPR);
  });
})();

/* ═════════════════════════ 9. RoPE linearity ═══════════════════════════ */
(function rope() {
  const cv = $("#ropeviz");
  const R = rng(2025);
  const planes = Array.from({ length: 8 }, (_, i) => ({
    th: 0.9 * Math.pow(0.62, i),
    k: [0.25 + R() * 0.35, (R() - 0.5) * 0.6], b: [(R() - 0.5) * 0.4, 0.3 + R() * 0.25],
  }));
  const trails = planes.map(() => []);
  animate(cv, (t) => {
    const { ctx, w, h } = fit(cv);
    ctx.fillStyle = "#05040a"; ctx.fillRect(0, 0, w, h);
    const m = t * 2.2;                    // position index, advancing
    const cw = w / 3, ch = h / 3;
    let idx = 0;
    for (let gy = 0; gy < 3; gy++) for (let gx = 0; gx < 3; gx++) {
      const cx = gx * cw + cw / 2, cy = gy * ch + ch / 2, rr = Math.min(cw, ch) * 0.42;
      if (gx === 1 && gy === 1) {
        ctx.textAlign = "center";
        ctx.fillStyle = C.dim; ctx.font = `${11 * DPR}px "JetBrains Mono",monospace`;
        ctx.fillText("position m", cx, cy - 18 * DPR);
        ctx.fillStyle = C.acid; ctx.font = `${26 * DPR}px "STIX Two Text",Georgia,serif`;
        ctx.fillText(Math.floor(m * 64).toLocaleString("en-US"), cx, cy + 10 * DPR);
        ctx.fillStyle = C.dim; ctx.font = `italic ${12 * DPR}px "STIX Two Text",Georgia,serif`;
        ctx.fillText("θᵢ = β^(−2i/d)", cx, cy + 32 * DPR);
        ctx.textAlign = "left";
        continue;
      }
      const P = planes[idx], tr = trails[idx];
      const a = m * P.th, co = Math.cos(a), si = Math.sin(a);
      const rot = (v) => [v[0] * co - v[1] * si, v[0] * si + v[1] * co];
      const k = rot(P.k), b = rot(P.b), kb = [k[0] + b[0], k[1] + b[1]];
      const X = (v) => cx + v[0] * rr * 1.25, Y = (v) => cy - v[1] * rr * 1.25;
      ctx.strokeStyle = "rgba(138,107,255,0.22)"; ctx.lineWidth = DPR;
      ctx.beginPath(); ctx.arc(cx, cy, rr, 0, TAU); ctx.stroke();
      for (let q = 0; q < 12; q++) { const aa = q / 12 * TAU; ctx.beginPath(); ctx.moveTo(cx + Math.cos(aa) * rr * 0.94, cy + Math.sin(aa) * rr * 0.94); ctx.lineTo(cx + Math.cos(aa) * rr, cy + Math.sin(aa) * rr); ctx.stroke(); }
      tr.push([X(kb), Y(kb)]); if (tr.length > 90) tr.shift();
      ctx.strokeStyle = "rgba(232,255,58,0.25)"; ctx.beginPath();
      tr.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.stroke();
      ctx.setLineDash([3 * DPR, 3 * DPR]); ctx.strokeStyle = "rgba(236,233,255,0.35)";
      ctx.beginPath(); ctx.moveTo(X(k), Y(k)); ctx.lineTo(X(kb), Y(kb)); ctx.lineTo(X(b), Y(b)); ctx.stroke();
      ctx.setLineDash([]);
      const arrow = (v, col, lw) => {
        const x1 = X(v), y1 = Y(v), ang = Math.atan2(y1 - cy, x1 - cx), hs = 6 * DPR;
        ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = lw * DPR;
        ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(x1, y1); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x1 - hs * Math.cos(ang - 0.4), y1 - hs * Math.sin(ang - 0.4)); ctx.lineTo(x1 - hs * Math.cos(ang + 0.4), y1 - hs * Math.sin(ang + 0.4)); ctx.fill();
      };
      arrow(k, C.cyan, 1.6); arrow(b, C.mag, 1.6); arrow(kb, C.acid, 2.2);
      ctx.fillStyle = C.dim; ctx.font = `${10 * DPR}px "JetBrains Mono",monospace`;
      ctx.fillText(`i=${idx}`, cx - rr, cy - rr + 4 * DPR);
      idx++;
    }
  });
})();

/* ═════════════════════════ 10. RGB determinism ═════════════════════════ */
(function rgb() {
  const cv = $("#rgb");
  const SHA = "94ee72a88fee96c6acc78d8b9915fb4783a2f9e20012de7c7f1735f2e0b97f27";
  const B = SHA.match(/../g).map((x) => parseInt(x, 16));
  // 16 Fourier terms, every frequency ≡ 1 (mod 6) ⇒ exact 6-fold rotational symmetry
  const terms = Array.from({ length: 16 }, (_, j) => {
    const b0 = B[(2 * j) % 32], b1 = B[(2 * j + 1) % 32], b2 = B[(7 * j + 3) % 32];
    const n = 1 + 6 * ((b0 % 11) - 5);
    const amp = (0.2 + b1 / 255) / Math.pow(Math.abs(n), 0.72);
    return { n, amp, ph: b2 / 255 * TAU };
  });
  const NPT = 3600;
  const base = new Float32Array(NPT * 2);
  let rmax = 0;
  for (let i = 0; i < NPT; i++) {
    const t = i / NPT * TAU; let x = 0, y = 0;
    for (const q of terms) { x += q.amp * Math.cos(q.n * t + q.ph); y += q.amp * Math.sin(q.n * t + q.ph); }
    base[2 * i] = x; base[2 * i + 1] = y; rmax = Math.max(rmax, Math.hypot(x, y));
  }
  for (let i = 0; i < base.length; i++) base[i] /= rmax;
  const passes = [{ c: "rgb(255,0,0)", d: [0.9, 0.31] }, { c: "rgb(0,255,0)", d: [-0.7, 0.53] }, { c: "rgb(0,80,255)", d: [0.1, -0.83] }];
  animate(cv, (t) => {
    const { ctx, w, h } = fit(cv);
    ctx.globalCompositeOperation = "source-over";
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, w, h);
    const per = 11, u = (t % per) / per;
    const sep = u < 0.55 ? Math.pow(1 - u / 0.55, 2.2) : 0;   // divergence → 0 and stays there
    const s = Math.min(w, h) * 0.43;
    ctx.globalCompositeOperation = "lighter";
    ctx.lineWidth = 1.2 * DPR; ctx.lineJoin = "round";
    passes.forEach((p, k) => {
      const ox = p.d[0] * sep * 0.2, oy = p.d[1] * sep * 0.2, rot = (k - 1) * sep * 0.5;
      const co = Math.cos(rot + t * 0.04), si = Math.sin(rot + t * 0.04);
      ctx.strokeStyle = p.c; ctx.beginPath();
      for (let i = 0; i <= NPT; i++) {
        const j = i % NPT, x = base[2 * j], y = base[2 * j + 1];
        const X = w / 2 + (x * co - y * si + ox) * s, Y = h / 2 + (x * si + y * co + oy) * s;
        i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y);
      }
      ctx.stroke();
    });
    ctx.globalCompositeOperation = "source-over";
    ctx.font = `${11 * DPR}px "JetBrains Mono",monospace`;
    ctx.fillStyle = sep < 0.001 ? "#fff" : C.dim;
    ctx.fillText(sep < 0.001 ? "R + G + B = white  ·  Δ = 0 bits" : `Δ = ${(sep * 100).toFixed(1)}%`, 12 * DPR, h - 26 * DPR);
    ctx.fillStyle = "rgba(154,148,196,0.8)";
    ctx.fillText("sha256: " + SHA.slice(0, 32) + "…", 12 * DPR, h - 11 * DPR);
  });
})();

/* ═════════════════════════ 11. causal DAG ══════════════════════════════ */
(function dag() {
  const cv = $("#dag");
  const nodes = ["sensor", "phasicAlarm", "hormoneState", "pathwayGate"];
  const E = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];
  animate(cv, (t) => {
    const { ctx, w, h } = fit(cv);
    ctx.fillStyle = "#05040a"; ctx.fillRect(0, 0, w, h);
    const X = (i) => w * (0.12 + 0.76 * i / 3), Y0 = h * 0.56;
    E.forEach(([a, b], k) => {
      const x1 = X(a), x2 = X(b), span = b - a;
      const lift = span === 1 ? 0 : -h * 0.15 * span;
      ctx.strokeStyle = "rgba(94,242,255,0.45)"; ctx.lineWidth = 1.3 * DPR;
      ctx.beginPath(); ctx.moveTo(x1, Y0); ctx.quadraticCurveTo((x1 + x2) / 2, Y0 + lift * 2, x2, Y0); ctx.stroke();
      // pulse along the edge: forward only
      const u = ((t * 0.45 + k * 0.17) % 1);
      const px = (1 - u) * (1 - u) * x1 + 2 * (1 - u) * u * (x1 + x2) / 2 + u * u * x2;
      const py = (1 - u) * (1 - u) * Y0 + 2 * (1 - u) * u * (Y0 + lift * 2) + u * u * Y0;
      ctx.fillStyle = C.acid; ctx.beginPath(); ctx.arc(px, py, 2.6 * DPR, 0, TAU); ctx.fill();
    });
    // the forbidden back-edge: drawn, then struck out
    const bx1 = X(3), bx2 = X(0), by0 = Y0 + 48 * DPR, by = h - 8 * DPR;
    ctx.setLineDash([4 * DPR, 4 * DPR]); ctx.strokeStyle = "rgba(255,63,208,0.55)";
    ctx.beginPath(); ctx.moveTo(bx1, by0); ctx.quadraticCurveTo((bx1 + bx2) / 2, 2 * by - by0, bx2, by0); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = C.mag; ctx.font = `${12 * DPR}px "JetBrains Mono",monospace`; ctx.textAlign = "center";
    ctx.fillText("✗ no feedback cycle", (bx1 + bx2) / 2, by - 14 * DPR);
    nodes.forEach((n, i) => {
      ctx.fillStyle = "#05040a"; ctx.strokeStyle = C.acid; ctx.lineWidth = 1.4 * DPR;
      ctx.beginPath(); ctx.arc(X(i), Y0, 7 * DPR, 0, TAU); ctx.fill(); ctx.stroke();
      ctx.fillStyle = C.ink; ctx.font = `${11 * DPR}px "JetBrains Mono",monospace`;
      ctx.fillText(n, X(i), Y0 + 24 * DPR);
      ctx.fillStyle = C.dim; ctx.fillText(`depth ${i}`, X(i), Y0 + 38 * DPR);
    });
    ctx.textAlign = "left";
  });
})();

/* ═════════════════════════ 12. Lean terminal ═══════════════════════════ */
(function term() {
  const out = $("#term-out");
  const TH = ["causal_dag_strict_ordering", "causal_dag_irrefl_and_asymm", "causal_step_future_independence", "causal_reward_feedback_isolation",
    "counterfactual_knockout_exact", "hormone_step_bibo", "hormone_traj_bibo", "somatic_closure_cost_bound", "closed_pathway_zero_compute",
    "alarm_locks_risky_and_plasticity", "three_factor_zero_annihilation", "delta_w_zero_when_gate_closed", "lora_step_norm_bound",
    "lora_cumulative_norm_bound", "atomic_rollback_exact_z", "d3_quadratic_annihilation_z", "b2pro_pcie_and_budget_witnesses",
    "eka1_v5_routing_and_64k_vram_witnesses"];
  const lines = [
    ["p", "$ cat lake-manifest.json | grep packages"], ["", '  "packages": []'],
    ["p", "$ lake build"], ["ok", "Build completed successfully."],
    ["p", "$ lake env lean VerifyAxioms.lean"],
    ...TH.map((n) => ["", `'CausalEndocrineGate.${n}' does not depend on any axioms`]),
    ["ok", "-- 18/18 · axioms: [] · sorry: 0 · Mathlib: 0 · Float: 0"],
  ];
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
  let started = false;
  const run = () => {
    if (started) return; started = true;
    if (REDUCED) { out.innerHTML = lines.map(([c, s]) => `<span class="${c}">${esc(s)}</span>`).join("\n"); return; }
    let li = 0, ci = 0, html = "";
    const tick = () => {
      if (li >= lines.length) { out.innerHTML = html + '<span class="cur"></span>'; return; }
      const [cls, s] = lines[li];
      const isCmd = cls === "p";
      ci += isCmd ? 1 : 6;
      const part = s.slice(0, ci);
      out.innerHTML = html + `<span class="${cls}">${esc(part)}</span><span class="cur"></span>`;
      if (ci >= s.length) { html += `<span class="${cls}">${esc(s)}</span>\n`; li++; ci = 0; setTimeout(tick, isCmd ? 380 : 55); }
      else setTimeout(tick, isCmd ? 34 : 9);
    };
    tick();
  };
  new IntersectionObserver((e) => { if (e[0].isIntersecting) run(); }, { threshold: 0.3 }).observe($("#term"));
})();

/* ═════════════════════════ 13. physics operators ═══════════════════════ */
(function operators() {
  const draw = {
    /* TJI: 8 jets covering 48 targets on a ring; equispaced vs clustered */
    tji(ctx, w, h, t) {
      const cx = w / 2, cy = h / 2, R = Math.min(w, h) * 0.4;
      const clustered = Math.floor(t / 5) % 2 === 1;
      const jets = Array.from({ length: 8 }, (_, j) => clustered ? (j - 3.5) * 0.11 + 0.6 : j / 8 * TAU);
      const rot = t * 0.15;
      const covered = new Array(48).fill(false);
      jets.forEach((ja) => {
        const a = ja + rot;
        for (let k = 0; k < 48; k++) {
          const ta = k / 48 * TAU;
          let d = Math.abs(((ta - a) % TAU + TAU + Math.PI) % TAU - Math.PI);
          if (d <= TAU / 16 + 1e-9) covered[k] = true;
        }
        const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, R);
        g.addColorStop(0, "rgba(94,242,255,0.05)"); g.addColorStop(1, "rgba(94,242,255,0.35)");
        ctx.fillStyle = g;
        ctx.beginPath(); ctx.moveTo(cx, cy); ctx.arc(cx, cy, R * 0.97, a - TAU / 19, a + TAU / 19); ctx.closePath(); ctx.fill();
        // droplets
        for (let q = 0; q < 6; q++) {
          const u = (t * 0.9 + q / 6 + ja) % 1, sp = (q / 5 - 0.5) * TAU / 8;
          ctx.fillStyle = "rgba(232,255,58,0.8)";
          ctx.beginPath(); ctx.arc(cx + Math.cos(a + sp) * R * u, cy + Math.sin(a + sp) * R * u, 1.4 * DPR, 0, TAU); ctx.fill();
        }
      });
      for (let k = 0; k < 48; k++) {
        const ta = k / 48 * TAU;
        ctx.fillStyle = covered[k] ? C.acid : C.mag;
        ctx.beginPath(); ctx.arc(cx + Math.cos(ta) * R, cy + Math.sin(ta) * R, 3 * DPR, 0, TAU); ctx.fill();
      }
      const n = covered.filter(Boolean).length;
      cap(ctx, w, h, clustered ? `clustered M=8: ${n}/48 hit` : `equispaced M=8: ${n}/48 · ⌈48/8⌉ = 6`, clustered ? C.mag : C.acid);
    },
    /* KKT water-filling across 32 layers */
    kkt(ctx, w, h, t) {
      const R = rng(29); const floor = Array.from({ length: 32 }, () => 0.08 + R() * 0.5);
      const pad = 16 * DPR, base = h - 30 * DPR, top = 18 * DPR, bw = (w - 2 * pad) / 32;
      const lvl = 0.3 + 0.5 * (0.5 - 0.5 * Math.cos(t * 0.6));
      const Y = (v) => base - (base - top) * v;
      for (let i = 0; i < 32; i++) {
        const x = pad + i * bw;
        ctx.fillStyle = "rgba(138,107,255,0.35)";
        ctx.fillRect(x + 1, Y(floor[i]), bw - 2, base - Y(floor[i]));
        if (lvl > floor[i]) {
          ctx.fillStyle = "rgba(94,242,255,0.8)";
          ctx.fillRect(x + 1, Y(lvl), bw - 2, Y(floor[i]) - Y(lvl));
        }
      }
      ctx.strokeStyle = C.acid; ctx.lineWidth = 1.5 * DPR; ctx.setLineDash([5 * DPR, 4 * DPR]);
      ctx.beginPath(); ctx.moveTo(pad, Y(lvl)); ctx.lineTo(w - pad, Y(lvl)); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = C.acid; ctx.font = `italic ${15 * DPR}px "STIX Two Text",Georgia,serif`;
      ctx.fillText("λ*", w - pad - 22 * DPR, Y(lvl) - 6 * DPR);
      cap(ctx, w, h, "bits pour to one level · Σb = 128 · D ↓ 92/29", C.cyan);
    },
    /* Ford circles zooming into π: the tangent ones are Stern–Brocot neighbours */
    brocot(ctx, w, h, t) {
      const per = 14, u = (t % per) / per;
      const target = 355 / 113;
      const width = Math.exp(Math.log(1.25) + (Math.log(6e-5) - Math.log(1.25)) * ease(u));
      const centre = 3.0 + (target - 3.0) * Math.min(1, ease(u) * 1.4) + (1 - Math.min(1, u * 3)) * 0.5;
      const lo = centre - width / 2, hi = centre + width / 2;
      const sc = w / width;
      const yb = h - 22 * DPR;
      const qmax = Math.min(4000, Math.floor(Math.sqrt(sc / (2 * 0.6 * DPR))));
      const gcd = (a, b) => { while (b) [a, b] = [b, a % b]; return a; };
      const special = { "3/1": 1, "22/7": 1, "333/106": 1, "355/113": 1 };
      ctx.lineWidth = DPR;
      const labels = [];
      for (let q = 1; q <= qmax; q++) {
        const r = sc / (2 * q * q);
        for (let p = Math.ceil((lo - 1 / (2 * q * q)) * q); p <= Math.floor((hi + 1 / (2 * q * q)) * q); p++) {
          if (gcd(p, q) !== 1) continue;
          const x = (p / q - lo) * sc;
          const key = `${p}/${q}`;
          const sp = special[key];
          ctx.strokeStyle = sp ? C.acid : hsl(190 + (q * 37) % 140, 100, 65, Math.min(0.85, 0.25 + r / (40 * DPR)));
          ctx.beginPath(); ctx.arc(x, yb - r, r, 0, TAU); ctx.stroke();
          if (sp && r > 6 * DPR) labels.push([key, x, yb - Math.min(2 * r, yb - 20 * DPR) + 14 * DPR]);
          else if (r > 22 * DPR && q < 60) labels.push([key, x, yb - r]);
        }
      }
      ctx.textAlign = "center"; ctx.font = `${11 * DPR}px "JetBrains Mono",monospace`;
      labels.forEach(([s, x, y]) => { ctx.fillStyle = special[s] ? C.acid : C.dim; ctx.fillText(s, x, y); });
      ctx.textAlign = "left";
      ctx.strokeStyle = C.mag; ctx.beginPath(); ctx.moveTo((Math.PI - lo) * sc, 0); ctx.lineTo((Math.PI - lo) * sc, yb); ctx.stroke();
      ctx.strokeStyle = "rgba(138,107,255,0.6)"; ctx.beginPath(); ctx.moveTo(0, yb); ctx.lineTo(w, yb); ctx.stroke();
      cap(ctx, w, h, `Ford circles · tangent ⟺ |ps − qr| = 1 · ×${Math.round(1.25 / width).toLocaleString("en-US")}`, C.acid);
    },
    /* Oswatitsch: loss 1/N² vs overhead; optimum at N = 6 */
    osw(ctx, w, h, t) {
      const pad = 30 * DPR, base = h - 30 * DPR, top = 16 * DPR, Nmax = 16;
      const X = (n) => pad + (w - 2 * pad) * (n - 1) / (Nmax - 1);
      const cost = (n) => 1 / (n * n) + n / 100;
      const Y = (v) => base - (base - top) * clamp(v / 1.0, 0, 1);
      ctx.strokeStyle = "rgba(138,107,255,0.4)"; ctx.lineWidth = DPR;
      ctx.beginPath(); ctx.moveTo(pad, top); ctx.lineTo(pad, base); ctx.lineTo(w - pad, base); ctx.stroke();
      const sweep = 1 + ((t * 2) % (Nmax - 1));
      const curve = (f, col) => { ctx.strokeStyle = col; ctx.lineWidth = 1.6 * DPR; ctx.beginPath(); for (let x = 1; x <= Nmax; x += 0.05) { x === 1 ? ctx.moveTo(X(x), Y(f(x))) : ctx.lineTo(X(x), Y(f(x))); } ctx.stroke(); };
      curve((n) => 1 / n, "rgba(154,148,196,0.7)");
      curve((n) => 1 / (n * n), C.cyan);
      curve(cost, C.mag);
      for (let n = 1; n <= Nmax; n++) {
        ctx.fillStyle = n === 6 ? C.acid : n <= sweep ? C.mag : "rgba(255,63,208,0.25)";
        ctx.beginPath(); ctx.arc(X(n), Y(cost(n)), (n === 6 ? 4.5 : 2.6) * DPR, 0, TAU); ctx.fill();
      }
      ctx.fillStyle = C.acid; ctx.font = `${11 * DPR}px "JetBrains Mono",monospace`;
      ctx.fillText("N* = 6", X(6) - 16 * DPR, Y(cost(6)) - 10 * DPR);
      ctx.fillStyle = C.cyan; ctx.fillText("1/N²", X(2.2), Y(1 / 4.84) - 8 * DPR);
      ctx.fillStyle = C.dim; ctx.fillText("1/N", X(3.2), Y(1 / 3.2) - 8 * DPR);
      cap(ctx, w, h, "C(N) = 1/N² + N/100  ·  C(16) > C(6)", C.mag);
    },
    /* Inline-6: k=1 and k=2 phasor polygons close; k=3 does not */
    inline6(ctx, w, h, t) {
      const crank = [0, 120, 240, 240, 120, 0].map((d) => d * Math.PI / 180);
      const om = t * 0.8;
      const panels = [[1, C.cyan], [2, C.acid], [3, C.mag]];
      panels.forEach(([k, col], pi) => {
        const cx = w * (0.18 + 0.32 * pi), cy = h * 0.47, s = Math.min(w / 3, h) * 0.17;
        ctx.save(); ctx.beginPath(); ctx.arc(cx, cy, s * 2.2, 0, TAU); ctx.clip();
        let x = cx, y = cy;
        ctx.strokeStyle = "rgba(138,107,255,0.25)"; ctx.lineWidth = DPR;
        ctx.beginPath(); ctx.arc(cx, cy, s * 2.2, 0, TAU); ctx.stroke();
        ctx.lineWidth = 1.8 * DPR;
        crank.forEach((c, j) => {
          const a = k * (om + c) + (j % 2 ? 0 : 0);
          const nx = x + Math.cos(a) * s * (j < 3 ? 1 : 1), ny = y + Math.sin(a) * s;
          ctx.strokeStyle = hsl(j * 50 + (k === 3 ? 300 : 180), 100, 62, 0.95);
          ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(nx, ny); ctx.stroke();
          x = nx; y = ny;
        });
        const closed = Math.hypot(x - cx, y - cy) < 0.5 * DPR;
        ctx.fillStyle = closed ? C.acid : C.mag;
        ctx.beginPath(); ctx.arc(cx, cy, 3.5 * DPR, 0, TAU); ctx.fill();
        if (!closed) { ctx.strokeStyle = C.mag; ctx.setLineDash([3 * DPR, 3 * DPR]); ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(x, y); ctx.stroke(); ctx.setLineDash([]); }
        ctx.restore();
        ctx.textAlign = "center"; ctx.fillStyle = col; ctx.font = `${11 * DPR}px "JetBrains Mono",monospace`;
        ctx.fillText(`k=${k}: ${closed ? "Σ = 0" : "Σ ≠ 0"}`, cx, h - 34 * DPR);
        ctx.textAlign = "left";
      });
      cap(ctx, w, h, "Σⱼ exp(ik(ωt + φⱼ)),  φ = 0°,120°,240°,240°,120°,0°", C.cyan);
    },
    /* Hadamard-64 shroud: an outlier stream flattened below the cavitation line */
    had(ctx, w, h, t) {
      const R = rng(64); const x = Array.from({ length: 64 }, () => (R() - 0.5) * 0.35); x[23] = 5.2; x[47] = -2.6;
      const H = [32, 16, 8, 4, 2, 1];
      const per = 6, u = (t % per) / per;
      const stages = clamp(Math.floor(u * 9) - 1, 0, 6);
      let v = x.slice();
      for (let s = 0; s < stages; s++) { const hh = H[s]; const q = v.slice(); for (let i = 0; i < 64; i++) if (!(i & hh)) { q[i] = (v[i] + v[i + hh]) / Math.SQRT2; q[i + hh] = (v[i] - v[i + hh]) / Math.SQRT2; } v = q; }
      const pad = 16 * DPR, mid = h * 0.5, bw = (w - 2 * pad) / 64, sc = (h * 0.36) / 5.2;
      ctx.strokeStyle = "rgba(255,138,61,0.8)"; ctx.setLineDash([4 * DPR, 4 * DPR]); ctx.lineWidth = DPR;
      [1, -1].forEach((sg) => { ctx.beginPath(); ctx.moveTo(pad, mid - sg * 1.0 * sc); ctx.lineTo(w - pad, mid - sg * 1.0 * sc); ctx.stroke(); });
      ctx.setLineDash([]);
      v.forEach((val, i) => {
        const over = Math.abs(val) > 1.0;
        ctx.fillStyle = over ? C.mag : C.cyan;
        ctx.fillRect(pad + i * bw + 0.5, val > 0 ? mid - val * sc : mid, bw - 1, Math.abs(val) * sc);
      });
      ctx.fillStyle = C.org; ctx.font = `${10 * DPR}px "JetBrains Mono",monospace`;
      ctx.fillText("σ_c", w - pad - 22 * DPR, mid - sc - 4 * DPR);
      const peak = Math.max(...v.map(Math.abs));
      cap(ctx, w, h, `stage ${stages}/6 · ‖x‖ preserved · peak ${peak.toFixed(2)}`, stages === 6 ? C.acid : C.mag);
    },
  };
  function cap(ctx, w, h, s, col) {
    ctx.fillStyle = col; ctx.font = `${11 * DPR}px "JetBrains Mono",monospace`; ctx.textBaseline = "alphabetic";
    ctx.fillText(s, 12 * DPR, h - 10 * DPR);
  }
  $$(".opviz").forEach((cv) => {
    const f = draw[cv.dataset.op];
    animate(cv, (t) => {
      const { ctx, w, h } = fit(cv);
      ctx.fillStyle = "#05040a"; ctx.fillRect(0, 0, w, h);
      f(ctx, w, h, t);
    });
  });
})();

/* ═════════════════════════ 14. kernel walls ════════════════════════════ */
(function walls() {
  const SV = ["k_fwht64", "k_gl128", "k_gemv_d4_shift256_xrot", "k_gemv_e8_xvec", "k_nvfp4_sparse_gqa_attn", "k_soak_fma",
    "k_gemv_d4_shift256_xrot_batched", "k_gemv_e8_xvec_batched", "k_gemv_mxfp8_g32_batched", "k_rms_norm", "k_silu_mul",
    "k_silu_mul_chunked", "k_rope_apply_bh", "k_gdn_recurrent_step", "k_moe_hot_gate_up_d4", "k_moe_hot_down_accum_d4",
    "k_nvfp4_pack_dev", "k_nvfp4_gqa_decode_dev", "k_geglu_mul", "k_relu2", "k_clamped_swiglu", "k_logit_softcap",
    "k_mamba2_recurrent_step", "k_nvfp4_gqa_v5_decode_dev", "k_gemv_d4_4d4star_xrot_batched", "k_gemv_d4_shift256_h128_xrot_batched"];
  const hues = [188, 315, 66, 255, 25];
  function timesTable(cv, mult, n, hue) {
    const { ctx, w, h } = fit(cv);
    ctx.fillStyle = "#05040a"; ctx.fillRect(0, 0, w, h);
    const cx = w / 2, cy = h / 2, r = Math.min(w, h) * 0.45;
    ctx.globalCompositeOperation = "lighter";
    ctx.strokeStyle = hsl(hue, 100, 62, 0.42); ctx.lineWidth = 0.7 * DPR;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const a = i / n * TAU - Math.PI / 2, b = (i * mult) % n / n * TAU - Math.PI / 2;
      ctx.moveTo(cx + Math.cos(a) * r, cy + Math.sin(a) * r); ctx.lineTo(cx + Math.cos(b) * r, cy + Math.sin(b) * r);
    }
    ctx.stroke();
    ctx.globalCompositeOperation = "source-over";
    ctx.strokeStyle = hsl(hue, 100, 70, 0.35); ctx.beginPath(); ctx.arc(cx, cy, r, 0, TAU); ctx.stroke();
  }
  function build(host, names, count, mini) {
    for (let i = 0; i < count; i++) {
      const name = names ? names[i] : `siliqwen3 · ${i + 1}/62`;
      const hs = hash32(name);
      const tile = document.createElement("div");
      tile.className = "tile reveal";
      tile.title = name + " · ≤48 regs · 0 B spill";
      tile.innerHTML = `<canvas></canvas><div class="kn">${name}</div><div class="kr">≤48r · 0B spill · LDL=0</div>`;
      host.appendChild(tile);
      const cv = tile.querySelector("canvas");
      const n = mini ? 60 : 120, m0 = 2 + (hs % 997) / 997 * 48, hue = hues[hs % hues.length];
      let m = m0, hover = false, raf = 0;
      const loop = () => { m += 0.012; timesTable(cv, m, n, hue); if (hover) raf = requestAnimationFrame(loop); };
      tile.addEventListener("pointerenter", () => { if (REDUCED) return; hover = true; cancelAnimationFrame(raf); raf = requestAnimationFrame(loop); });
      tile.addEventListener("pointerleave", () => { hover = false; });
      requestAnimationFrame(() => timesTable(cv, m, n, hue));
      addEventListener("resize", () => timesTable(cv, m, n, hue));
    }
  }
  build($("#wall-sv"), SV, 26, false);
  build($("#wall-sq"), null, 62, true);
})();

/* ═════════════════════════ 15. static arena ════════════════════════════ */
(function arena() {
  const cv = $("#arena");
  const TOTAL = 8192;
  const rows = [
    { lab: "B=1  @ 128K", arena: 1686.44, live: 2076.06, col: C.cyan },
    { lab: "B=16 @ 32K", arena: 3744.44, live: 4134.06, col: C.mag },
  ];
  animate(cv, (t) => {
    const { ctx, w, h } = fit(cv);
    ctx.fillStyle = "#05040a"; ctx.fillRect(0, 0, w, h);
    const left = 110 * DPR, right = w - 20 * DPR, rh = h * 0.24;
    const X = (mib) => left + (right - left) * mib / TOTAL;
    ctx.font = `${11 * DPR}px "JetBrains Mono",monospace`;
    rows.forEach((r, i) => {
      const y = h * 0.12 + i * (rh + h * 0.14);
      ctx.strokeStyle = "rgba(138,107,255,0.4)"; ctx.lineWidth = DPR; ctx.strokeRect(left, y, right - left, rh);
      const grow = clamp((t - i * 0.4) / 2.2, 0, 1), e = ease(grow);
      ctx.fillStyle = "rgba(138,107,255,0.18)"; ctx.fillRect(left, y, (X(r.live) - left) * e, rh);
      // the arena itself, hatched as a lattice of pages
      ctx.save(); ctx.beginPath(); ctx.rect(left, y, (X(r.arena) - left) * e, rh); ctx.clip();
      ctx.fillStyle = r.col + "33"; ctx.fillRect(left, y, X(r.arena) - left, rh);
      ctx.strokeStyle = r.col; ctx.globalAlpha = 0.55;
      for (let x = left - rh; x < X(r.arena) + rh; x += 7 * DPR) { ctx.beginPath(); ctx.moveTo(x, y + rh); ctx.lineTo(x + rh, y); ctx.stroke(); }
      ctx.globalAlpha = 1; ctx.restore();
      // write head: a token position sweeping the KV region
      const head = X(r.arena * (0.25 + 0.75 * ((t * 0.12 + i * 0.5) % 1)));
      if (grow >= 1) { ctx.fillStyle = C.acid; ctx.fillRect(head - DPR, y - 3 * DPR, 2 * DPR, rh + 6 * DPR); }
      ctx.fillStyle = C.ink; ctx.fillText(r.lab, 10 * DPR, y + rh / 2 + 4 * DPR);
      ctx.fillStyle = r.col; ctx.fillText(`${r.arena.toLocaleString("en-US")} MiB`, X(r.arena) + 8 * DPR, y + rh / 2 + 4 * DPR);
    });
    for (let g = 0; g <= 8; g++) {
      const x = X(g * 1024);
      ctx.fillStyle = C.dim; ctx.fillRect(x, h - 22 * DPR, DPR, 5 * DPR);
      ctx.textAlign = "center"; ctx.fillText(`${g} GiB`, x, h - 6 * DPR); ctx.textAlign = "left";
    }
  });
})();

/* ═════════════════════════ 16. QED: whirling tombstones ════════════════ */
(function qed() {
  const svg = $("#qed"), NS = "http://www.w3.org/2000/svg";
  const g = document.createElementNS(NS, "g");
  const phi = (1 + Math.sqrt(5)) / 2, ga = 360 / (phi * phi);
  for (let i = 0; i < 34; i++) {
    const s = 46 * Math.pow(0.9, i);
    const r = document.createElementNS(NS, "rect");
    r.setAttribute("x", -s); r.setAttribute("y", -s); r.setAttribute("width", 2 * s); r.setAttribute("height", 2 * s);
    r.setAttribute("transform", `rotate(${(i * ga * 0.11).toFixed(3)})`);
    r.setAttribute("fill", "none");
    r.setAttribute("stroke", i % 3 === 0 ? C.cyan : i % 3 === 1 ? C.mag : C.acid);
    r.setAttribute("stroke-width", "0.35");
    r.setAttribute("opacity", (0.25 + 0.6 * (1 - i / 34)).toFixed(2));
    g.appendChild(r);
  }
  const tomb = document.createElementNS(NS, "rect");
  tomb.setAttribute("x", -2.6); tomb.setAttribute("y", -2.6); tomb.setAttribute("width", 5.2); tomb.setAttribute("height", 5.2);
  tomb.setAttribute("fill", C.mag);
  svg.appendChild(g); svg.appendChild(tomb);
  if (!REDUCED) {
    let ang = 0;
    animate(svg, () => { ang += 0.12; g.setAttribute("transform", `rotate(${ang.toFixed(2)})`); });
  }
})();

/* ═════════════════════════ 17. reveal + bars ═══════════════════════════ */
(function reveal() {
  $$(".thm, .op, .fig, .display, pre.code, .term, .exact, .errata, .chips, table").forEach((el) => el.classList.add("reveal"));
  const obs = new IntersectionObserver((ents) => {
    for (const e of ents) if (e.isIntersecting) { e.target.classList.add("in"); obs.unobserve(e.target); }
  }, { threshold: 0.12 });
  $$(".reveal").forEach((el) => obs.observe(el));
  const bars = $("#ropebars");
  new IntersectionObserver((e) => { if (e[0].isIntersecting) bars.classList.add("on"); }, { threshold: 0.5 }).observe(bars);
})();

requestAnimationFrame(frame);
})();
