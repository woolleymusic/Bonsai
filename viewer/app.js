// PRUNE-VIZ Pro-Tool WebGL2 Renderer & 5-View Neural Anatomy Instrument
// Physics & keep-mask parity: core.js | Spectral geometry & small-card budgets: analytics.js
(async function () {
  'use strict';
  const $ = id => document.getElementById(id);
  const Q = new URLSearchParams(location.search);
  const canvas = $('gl');
  const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });
  if (!gl) { $('msg').textContent = 'This browser has no WebGL2, so the instrument cannot run.'; return; }

  let bundle;
  try {
    bundle = window.PV_BUNDLE || await (await fetch(Q.get('bundle') || 'viewer_bundle.json', { cache: 'no-store' })).json();
  } catch (e) {
    $('msg').innerHTML = 'No viewer_bundle.json next to this page.<br>Run: python -m prune_viz viewer-bundle --run &lt;run folder&gt;';
    return;
  }

  const D = PV.decode(bundle), N = D.n, K = D.k, man = D.manifest;
  const S = PV.makeState(D), P = Object.assign({}, D.phys);
  const defaults = man.pruning_defaults || {};
  const lsGet = k => { try { return localStorage.getItem(k); } catch { return null; } };
  const lsSet = (k, v) => { try { localStorage.setItem(k, v); } catch {} };
  const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const wantMetric = Q.get('metric') || 'wanda';
  const initMetric = D.scores[wantMetric] ? wantMetric : Object.keys(D.scores)[0];
  const attnGroups = D.groups.filter(g => g.module === 1);
  const kvPerLayer = attnGroups.length ? attnGroups[0].idx.length : 0;

  const COLOR_MODES = ['usage', 'role', 'layer', 'circuit', 'prune'];
  const initColor = COLOR_MODES.includes(Q.get('color')) ? Q.get('color') : (lsGet('pv_color') || 'usage');
  const TIERS = ['primary', 'cathedral', 'monolith', 'field'];
  const initTier = TIERS.includes(Q.get('tier')) ? Q.get('tier') : 'primary';

  const ui = {
    metric: initMetric,
    mode: Q.get('mode') || defaults.threshold_mode || 'layer_rank',
    tau: +(Q.get('tau') || 0),
    tauAttn: Q.has('tau_attn') ? +Q.get('tau_attn') : (defaults.tau_attn != null ? +defaults.tau_attn : null),
    floor: defaults.min_keep_per_layer != null ? defaults.min_keep_per_layer : 0.2,
    overlay: Q.get('overlay') === '1' && !!D.overlay,
    ovRatio: false,
    paused: false,
    stPick: Q.get('pick') === 'top' ? 'top' : 'spread',
    strandsTier: initTier,
    sel: -1,
    colorMode: COLOR_MODES.includes(initColor) ? initColor : 'usage',
    dissectMode: ['peel', 'split', 'fan'].includes(Q.get('dissect')) ? Q.get('dissect') : 'peel',
    guideOn: lsGet('pv_guide') !== '0',
    zen: Q.has('zen') ? true : Q.has('eco') ? true : false,
    closed: { controls: false, scrub: false, modebar: false, jepa: false },
    anLayer: 0,
    anCmpMetric: D.scores.wanda ? 'wanda' : Object.keys(D.scores)[0],
    extJepa: null,
    availBundles: [],
  };
  $('floor').value = ui.floor;
  $('tau').value = ui.tau;
  $('colormode').value = ui.colorMode;
  if (Q.has('nospin')) $('spin').checked = false;

  // ---------- GL helpers ----------
  function shader(type, src) {
    const s = gl.createShader(type); gl.shaderSource(s, '#version 300 es\nprecision highp float;\n' + src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  function program(vs, fs, attribs) {
    const p = gl.createProgram();
    gl.attachShader(p, shader(gl.VERTEX_SHADER, vs)); gl.attachShader(p, shader(gl.FRAGMENT_SHADER, fs));
    (attribs || []).forEach((a, i) => gl.bindAttribLocation(p, i, a));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) { const name = gl.getActiveUniform(p, i).name; u[name] = gl.getUniformLocation(p, name); }
    return { p, u };
  }

  const HSV = 'vec3 hsv(float h,float s,float v){vec3 k=abs(fract(h+vec3(0.,2./3.,1./3.))*6.-3.)-1.;return v*mix(vec3(1.),clamp(k,0.,1.),s);}';
  const DATA_COLOR_FN = HSV + `
    vec3 dataPalette(int mode, float hue, float lay, float score, float attn, float kept, float j) {
      if (mode == 0) { // Usage / Activity: deep cobalt -> electric cyan -> mint -> warm amber peak
        vec3 lo = vec3(0.05, 0.09, 0.22);
        vec3 mid = vec3(0.08, 0.42, 0.90);
        vec3 hi = vec3(0.18, 0.90, 0.62);
        vec3 peak = vec3(1.00, 0.78, 0.34);
        vec3 c = score < 0.48 ? mix(lo, mid, score / 0.48) : score < 0.82 ? mix(mid, hi, (score - 0.48) / 0.34) : mix(hi, peak, (score - 0.82) / 0.18);
        return mix(c, vec3(1.0, 0.44, 0.14), 0.65 * attn) * mix(0.55, 1.0, j) * (0.18 + 0.84 * score * score);
      }
      if (mode == 1) { // Module Role
        if (attn > 0.5) return vec3(1.0, 0.52, 0.08) * mix(0.85, 1.15, j);
        vec3 mLo = vec3(0.16, 0.28, 0.54), mMid = vec3(0.64, 0.96, 0.18), mHi = vec3(0.92, 0.96, 1.0);
        vec3 c = score < 0.65 ? mix(mLo, mMid, score / 0.65) : mix(mMid, mHi, (score - 0.65) / 0.35);
        return c * mix(0.66, 1.08, j) * (0.40 + 0.82 * score);
      }
      if (mode == 2) { // Layer Depth
        vec3 c = lay < 0.45 ? mix(vec3(0.10, 0.80, 1.0), vec3(0.28, 0.96, 0.60), lay / 0.45)
               : lay < 0.78 ? mix(vec3(0.28, 0.96, 0.60), vec3(1.0, 0.72, 0.20), (lay - 0.45) / 0.33)
                            : mix(vec3(1.0, 0.72, 0.20), vec3(0.90, 0.28, 1.0), (lay - 0.78) / 0.22);
        return mix(c, vec3(1.0), 0.22 * attn) * mix(0.64, 1.06, j) * (0.38 + 0.84 * score);
      }
      if (mode == 4) { // Prune Status
        vec3 live = attn > 0.5 ? vec3(1.0, 0.78, 0.24) : mix(vec3(0.16, 0.70, 0.94), vec3(0.28, 0.98, 0.62), score);
        vec3 cut = vec3(0.88, 0.20, 0.34) * 0.42;
        return mix(cut, live * (0.52 + 0.72 * score), kept) * mix(0.7, 1.05, j);
      }
      // mode 3: Co-Activation circuit family
      vec3 c = hsv(hue + (lay - 0.5) * 0.14, 0.64 + 0.26 * j, mix(0.54, 0.96, j) * (0.34 + 0.84 * score));
      return mix(c, vec3(1.0, 0.86, 0.62), 0.32 * attn);
    }`;

  const ATTR = ['aPos', 'aAct', 'aHue', 'aScore', 'aKind', 'aDelta', 'aVel', 'aMark'];

  const grainProg = program(`
    in vec3 aPos, aVel; in float aAct, aHue, aScore, aKind, aDelta, aMark;
    uniform mat4 uVP;
    uniform float uStrand, uSFog, uFlat, uFocus, uScale, uTime, uSpread, uMotes, uOverlay, uBase, uFog, uDist, uSize, uAspect;
    uniform float uSweep, uSweepOn, uDissect, uJepa, uStPulse, uStPulseOn;
    uniform highp int uShape, uColorMode;
    out vec3 vCol; out vec2 vDir; out float vBox;
    ` + DATA_COLOR_FN + `
    float h1(float n) { return fract(sin(n) * 43758.5453); }
    void main() {
      float id = float(gl_InstanceID), m = float(gl_VertexID), s0 = id * 0.137 + m * 17.31;
      float attn = step(1.5, aKind), lay = aKind - 2. * attn;
      float keptBit = step(3.5, aMark), rem1 = aMark - 4. * keptBit;
      float feat = step(1.5, rem1), mk = rem1 - 2. * feat;
      vBox = 0.;
      if (uStrand > 0.5) {
        if (m > 0.5 || feat > 0.5) { gl_Position = vec4(2., 2., 2., 1.); gl_PointSize = 0.; return; }
      }
      if (uJepa > 0.5 && m > 1.5) { gl_Position = vec4(2., 2., 2., 1.); gl_PointSize = 0.; return; }
      if (m > 0.5 && aAct < 0.08 + 0.8 * (m - 0.5) / uMotes) { gl_Position = vec4(2., 2., 2., 1.); gl_PointSize = 0.; return; }
      vec3 r = vec3(h1(s0 + 1.), h1(s0 + 2.), h1(s0 + 3.)) * 2. - 1.;
      float ang = uTime * (0.12 + 0.28 * h1(s0 + 7.)) * (h1(s0 + 8.) > 0.5 ? 1. : -1.), ca = cos(ang), sa = sin(ang);
      r.yz = mat2(ca, sa, -sa, ca) * r.yz; r.x *= 0.28;
      vec3 p = aPos + step(0.5, m) * (r * uSpread * (1. - 0.84 * uFlat) * mix(1.5, 0.60, aScore) * mix(1., 1.5, attn));
      vec3 tail = aVel * 0.40 * h1(s0 + 4.) * step(0.5, m); float tl = length(tail);
      p -= tail * min(1., 0.24 / (tl + 1e-5));
      vec4 c = uVP * vec4(p, 1.); gl_Position = c;
      float j = h1(s0 + 6.);
      float usageW = aAct * smoothstep(0.24, 0.68, aScore);
      float s = mix(0.42, 0.58 + 0.66 * aScore, aAct) * (0.62 + 0.50 * h1(s0 + 9.)) * mix(1., 1.8, attn);
      s *= mix(1., mix(0.55, 1.06, usageW), uDissect * (1. - uFlat));
      float big = (1. + 0.6 * mk) * uSize * (uShape >= 3 ? 1.6 : uShape == 2 ? 1.25 : 1.);
      float nearFade = smoothstep(0.14, 0.72, c.w);
      float maxPt = min(uScale * 2.25 * big, uShape >= 3 ? 14.5 : 11.0);
      gl_PointSize = clamp(uScale * s * big * pow(uBase / max(0.32, c.w), 0.34) * mix(0.60, 1.0, nearFade), 1., maxPt);
      vec4 c2 = uVP * vec4(p + aVel * 0.05, 1.); vec2 sd = (c2.xy / max(0.05, c2.w) - c.xy / max(0.05, c.w)) * vec2(uAspect, 1.);
      float ra = 6.2832 * h1(id * 0.731); vDir = length(sd) > 2e-4 ? normalize(sd) : vec2(cos(ra), sin(ra));

      vec3 live = dataPalette(uColorMode, aHue, lay, aScore, attn, keptBit, j);
      vec3 dust = (uColorMode == 4) ? vec3(0.40, 0.10, 0.16) : vec3(0.15, 0.20, 0.34) * (0.45 + 0.55 * j);
      if (uOverlay > 1.5) {
        live = (aDelta > 0.5 ? vec3(1.0, 0.60, 0.12) : aDelta < -0.5 ? vec3(0.15, 0.76, 1.0) : vec3(0.84, 0.88, 0.96)) * mix(0.6, 1.05, j) * (0.5 + 0.6 * aScore);
        dust = vec3(0.10, 0.12, 0.18) * (0.5 + 0.4 * j);
      } else if (uOverlay > 0.5) {
        float d = clamp(aDelta * 3.5, -1., 1.);
        live = mix(vec3(0.28, 0.32, 0.42), d > 0. ? vec3(0.18, 1.0, 0.55) : vec3(1.0, 0.18, 0.48), abs(d)) * mix(0.6, 1.05, j);
        dust = vec3(0.08) * (0.6 + 0.4 * j);
      }
      float peelFade = mix(1., mix(0.09, 1.05, usageW), uDissect * (1. - uFlat));
      float depthFog = clamp(exp(-max(0.0, c.w - uDist * 0.52) * uFog * 0.88), 0.16, 1.24);
      vCol = mix(dust, live, smoothstep(0.14, 0.86, aAct)) * peelFade * depthFog * nearFade;

      if (uSweepOn > 0.5 && uStrand < 0.5) {
        float dWave = uSweep - lay;
        float arrived = smoothstep(-0.04, 0.08, dWave);
        float crest = exp(-pow(dWave / 0.065, 2.0)) * (0.35 + 1.40 * usageW);
        vCol = mix(vec3(0.05, 0.08, 0.16), vCol * (0.55 + 0.72 * usageW), arrived) + vec3(0.35, 0.95, 1.0) * crest;
      }

      vec3 lit = mix(dust * 2.0, mix(live, vec3(1.), 0.22) * 1.30, smoothstep(0.15, 0.85, aAct));
      if (uStrand > 0.5) {
        float persp = clamp(uDist / max(0.1, c.w), 0.52, 1.75);
        float fogS = clamp(1. - (c.w - uDist) * uSFog, 0.24, 1.32);
        vBox = 2.0;
        gl_PointSize = clamp(uScale * 1.15 * persp * mix(0.85, 1.12, keptBit), 1.8, 6.2);
        vec3 onCol = uOverlay > 0.5 ? live * 0.85 : (uColorMode == 3 || uColorMode == 1 ? vec3(0.46, 0.54, 0.72) : mix(vec3(0.42, 0.54, 0.72), live, 0.38));
        vec3 offCol = vec3(0.06, 0.08, 0.15);
        vCol = mix(offCol, onCol, keptBit * (0.38 + 0.62 * aScore)) * fogS;
        if (uStPulseOn > 0.5) {
          float dp = abs(uStPulse - lay);
          float glowF = exp(-dp * dp * 60.0) * keptBit;
          vCol = vCol * 0.45 + vec3(0.45, 1.0, 0.75) * glowF * 1.35;
        }
        lit = vCol * 2.2;
      }
      vCol = mix(vCol * (1. - 0.88 * uFocus), lit, mk);
    }`, `
    in vec3 vCol; in vec2 vDir; in float vBox; uniform highp int uShape; out vec4 o;
    void main() {
      vec2 q = gl_PointCoord * 2. - 1.; float r2 = dot(q, q); vec2 aq = abs(q);
      if (vBox > 1.5) {
        float e = max(aq.x, aq.y);
        if (e > 0.84) discard;
        float rim = smoothstep(0.32, 0.48, e);
        o = vec4(vCol * mix(0.20, 1.06, rim), 1.);
        return;
      }
      if (uShape == 0) { if (r2 > 1.) discard; }
      else if (uShape == 2) { if (aq.x + aq.y > 1.) discard; }
      else if (uShape == 3) { if (r2 > 1. || r2 < 0.42) discard; }
      else if (uShape == 4) { vec2 d = vec2(vDir.x, -vDir.y); if (r2 > 1. || abs(q.x * d.y - q.y * d.x) > 0.26) discard; }
      else if (uShape == 5) { if (min(aq.x, aq.y) > 0.24) discard; }
      float core = 0.72 + 0.40 * clamp(1. - dot(q + 0.28, q + 0.28), 0., 1.);
      o = vec4(vCol * core, 1.);
    }`, ATTR);

  const lineProg = program(`
    in vec3 aPos; in float aAct, aHue, aScore, aKind, aDelta;
    uniform mat4 uVP; uniform float uOverlay, uGain, uSweep, uSweepOn, uDissect;
    uniform highp int uColorMode;
    out vec3 vCol; out float vA;
    ` + DATA_COLOR_FN + `
    void main() {
      vec4 clip = uVP * vec4(aPos, 1.);
      gl_Position = clip;
      float attn = step(1.5, aKind), lay = aKind - 2. * attn;
      float usageW = aAct * smoothstep(0.38, 0.72, aScore);
      float nearThin = smoothstep(0.24, 1.15, clip.w);
      vA = mix(aAct * 0.65, usageW, uDissect * 0.96) * nearThin;
      vec3 c = dataPalette(uColorMode, aHue, lay, aScore, attn, step(0.5, aAct), 0.75);
      if (uOverlay > 1.5) c = (aDelta > 0.5 ? vec3(1., 0.6, 0.14) : aDelta < -0.5 ? vec3(0.16, 0.76, 1.) : vec3(0.8, 0.85, 0.95));
      else if (uOverlay > 0.5) { float d = clamp(aDelta * 3.5, -1., 1.); c = mix(vec3(0.45, 0.5, 0.65), d > 0. ? vec3(0.18, 1., 0.55) : vec3(1., 0.18, 0.5), abs(d)); }
      if (uSweepOn > 0.5) {
        float dWave = uSweep - lay;
        float arrived = smoothstep(-0.03, 0.08, dWave);
        vA *= arrived;
        c += vec3(0.25, 0.9, 1.0) * exp(-pow(dWave / 0.07, 2.0));
      }
      vCol = c * uGain;
    }`, `
    in vec3 vCol; in float vA; uniform float uLine; out vec4 o;
    void main() { float a = vA * vA; o = vec4(vCol * a * uLine, 1.); }`, ATTR);

  // TRUE 3D Instanced Wireframe Cubes (now scaled live by uCubeScale + reactive to Forward Pass uPulseY!)
  const cubeCoreProg = program(`
    in vec3 aVert, aCenter, aScale, aCol; in vec4 aMeta;
    uniform mat4 uVP; uniform float uBuild, uDim, uCubeScale, uPulseY, uPulseOn;
    out vec3 vCol; out float vShow, vFill, vY, vIsHub, vPulse;
    void main() {
      vShow = aMeta.x; vFill = aMeta.y; vIsHub = aMeta.z; vY = aVert.y + 0.5;
      if (vShow > uBuild) { gl_Position = vec4(2., 2., 2., 1.); return; }
      float pop = smoothstep(0.0, 0.04, uBuild - vShow);
      float dp = abs(aCenter.y - uPulseY);
      vPulse = uPulseOn * exp(-dp * dp * 14.0);
      float sc = uCubeScale * (1.0 + 0.16 * vPulse);
      vec3 p = aCenter + aVert * (aScale * sc) * (0.94 * pop);
      gl_Position = uVP * vec4(p, 1.);
      vCol = aCol * uDim;
    }`, `
    in vec3 vCol; in float vShow, vFill, vY, vIsHub, vPulse; uniform float uBuild; out vec4 o;
    void main() {
      if (vShow > uBuild) discard;
      vec3 c = (vIsHub > 0.5 && vY < vFill) ? vCol * 0.44 : vec3(0.008, 0.011, 0.018);
      c += vCol * 0.25 * vPulse;
      o = vec4(c, 1.);
    }`, ['aVert', 'aCenter', 'aScale', 'aCol', 'aMeta']);

  const cubeEdgeProg = program(`
    in vec3 aVert, aCenter, aScale, aCol; in vec4 aMeta;
    uniform mat4 uVP; uniform float uBuild, uDim, uDist, uSFog, uCubeScale, uPulseY, uPulseOn;
    out vec3 vCol; out float vShow;
    void main() {
      vShow = aMeta.x;
      if (vShow > uBuild) { gl_Position = vec4(2., 2., 2., 1.); return; }
      float pop = smoothstep(0.0, 0.04, uBuild - vShow);
      float dp = abs(aCenter.y - uPulseY);
      float pulse = uPulseOn * exp(-dp * dp * 12.0);
      float passed = uPulseOn > 0.5 ? smoothstep(aCenter.y - 0.25, aCenter.y + 0.15, uPulseY) : 1.0;
      float sc = uCubeScale * (1.0 + 0.16 * pulse);
      vec3 p = aCenter + aVert * (aScale * sc) * pop;
      vec4 clip = uVP * vec4(p, 1.);
      gl_Position = clip;
      float fog = clamp(1. - (clip.w - uDist) * uSFog, 0.28, 1.38);
      float birthGlow = 1. + 1.15 * smoothstep(0.04, 0.0, uBuild - vShow);
      float energy = mix(0.28, 1.0, passed) + 1.45 * pulse;
      vCol = (aCol * energy + vec3(0.35, 0.98, 0.78) * pulse * 0.55) * uDim * fog * birthGlow;
    }`, `
    in vec3 vCol; in float vShow; uniform float uBuild; out vec4 o;
    void main() { if (vShow > uBuild) discard; o = vec4(vCol, 1.); }`,
    ['aVert', 'aCenter', 'aScale', 'aCol', 'aMeta']);

  // 3D screen-space-width strands + structural skeleton ribs + travelling luminous packet + Forward Pass surge
  const strandProg = program(`in vec3 aA, aB, aCol; in vec4 aMeta; in vec2 aS;
    uniform mat4 uVP; uniform vec2 uRes; uniform float uDist, uPx, uSFog, uPulseY, uPulseOn, uSkel, uTime;
    out vec3 vCol; out float vShow, vDash, vS, vSide, vSkel, vPulse;
    void main(){
      float t = float(gl_VertexID >> 1), side = float(gl_VertexID & 1) * 2. - 1.;
      vec4 ca = uVP * vec4(aA, 1.), cb = uVP * vec4(aB, 1.), c = mix(ca, cb, t);
      if (ca.w < .02 || cb.w < .02) { gl_Position = vec4(2., 2., 2., 1.); return; }
      float isSkel = step(1.5, aMeta.w);
      float dash = aMeta.w - 2.0 * isSkel;
      if (isSkel > 0.5 && uSkel < 0.02) { gl_Position = vec4(2., 2., 2., 1.); return; }
      vec2 d = (cb.xy / cb.w - ca.xy / ca.w) * uRes; float l = length(d); d = l > 1e-4 ? d / l : vec2(1., 0.);
      float wy = mix(aA.y, aB.y, t);
      float dp = abs(wy - uPulseY);
      float pulse = uPulseOn * exp(-dp * dp * 11.0);
      float w = max((aMeta.z * (1.0 + 0.55 * pulse)) * uPx * clamp(uDist / max(0.18, c.w), .55, 2.15), 1.15);
      c.xy += vec2(-d.y, d.x) * side * w / uRes * c.w;
      gl_Position = c; vSide = side * step(1.2, w); vSkel = isSkel; vPulse = pulse;
      float passed = uPulseOn > 0.5 ? smoothstep(wy - 0.25, wy + 0.15, uPulseY) : 1.0;
      float energy = isSkel > 0.5 ? (uSkel * (0.85 + 1.8 * pulse)) : (mix(0.32, 1.0, passed) + 1.65 * pulse);
      vec3 baseC = aCol * energy + vec3(0.45, 0.98, 0.85) * pulse * (isSkel > 0.5 ? 0.35 : 0.85);
      vCol = baseC * clamp(1. - (c.w - uDist) * uSFog, .24, 1.38);
      vShow = mix(aMeta.x, aMeta.y, t); vDash = dash; vS = mix(aS.x, aS.y, t);
    }`,
    `in vec3 vCol; in float vShow, vDash, vS, vSide, vSkel, vPulse; uniform float uBuild, uDim, uTime, uPulseOn; out vec4 o;
    void main(){ if (vShow > uBuild) discard;
      if (vDash > .5 && fract(vS * 38.) > .5) discard;
      float a = abs(vSide);
      float core = exp(-a * a * 7.5);
      float halo = exp(-a * a * 1.9) * 0.45;
      float profile = mix(0.65, 1.15, core) + halo * (0.35 + 0.65 * vPulse);
      // Travelling luminous signal packet along active non-skeleton strands
      float pktPhase = fract(vS * 0.85 - uTime * (uPulseOn > 0.5 ? 1.45 : 0.48));
      float pktHead = smoothstep(0.90, 0.995, pktPhase) * smoothstep(1.0, 0.985, pktPhase);
      float pktTail = smoothstep(0.64, 0.94, pktPhase) * (1.0 - smoothstep(0.94, 1.0, pktPhase)) * 0.48;
      float pkt = (1.0 - vSkel) * (1.0 - vDash) * (pktHead * 1.25 + pktTail) * (uPulseOn > 0.5 ? 1.35 : 0.55);
      vec3 col = vCol * profile + mix(vCol, vec3(0.95, 1.0, 0.98), 0.65) * pkt * core;
      o = vec4(col * uDim * (1. + 1.25 * smoothstep(.03, 0., uBuild - vShow)), 1.); }`,
    ['aA', 'aB', 'aCol', 'aMeta', 'aS']);

  // HIGH-FIDELITY 3-HOP CONNECTION TRAILS (Narrow Luminous Core + Soft Halo + Source->Dest Gradient + Travelling Signal Packet!)
  const traceTubeProg = program(`
    in vec3 aA, aB, aColA, aColB; in vec2 aMeta; // aMeta = [hopBirth, edgeSeed]
    uniform mat4 uVP; uniform vec2 uRes; uniform float uTime, uTraceT, uPx, uPull;
    out vec3 vCol; out float vSide, vT, vAge, vSeed;
    void main() {
      float t = float(gl_VertexID >> 1), side = float(gl_VertexID & 1) * 2. - 1.;
      float age = uTraceT - aMeta.x;
      if (age < 0.0) { gl_Position = vec4(2., 2., 2., 1.); return; }
      float grow = clamp(age * 2.2, 0.0, 1.0);
      vec3 endP = mix(aA, aB, grow);
      vec4 ca = uVP * vec4(aA, 1.), cb = uVP * vec4(endP, 1.), c = mix(ca, cb, t);
      if (ca.w < 0.04 || cb.w < 0.04) { gl_Position = vec4(2., 2., 2., 1.); return; }
      vec2 d = (cb.xy / cb.w - ca.xy / ca.w) * uRes;
      float l = length(d); d = l > 1e-4 ? d / l : vec2(1., 0.);
      float widthPx = (4.6 + 2.4 * uPull) * uPx * clamp(3.2 / max(0.35, c.w), 0.72, 2.2);
      c.xy += vec2(-d.y, d.x) * side * widthPx / uRes * c.w;
      gl_Position = c;
      vSide = side; vT = t * grow; vAge = age; vSeed = aMeta.y;
      vCol = mix(aColA, aColB, vT);
    }`, `
    in vec3 vCol; in float vSide, vT, vAge, vSeed; uniform float uTime, uPull; out vec4 o;
    void main() {
      float a = abs(vSide);
      float core = exp(-a * a * 18.0);
      float halo = exp(-a * a * 2.8) * 0.42;
      // Travelling luminous packet from source (t=0) to destination (t=1) with bright head & fading wake
      float head = fract(uTime * 0.95 + vSeed);
      float dHead = head - vT;
      if (dHead < 0.0) dHead += 1.0;
      float pkt = exp(-dHead * 11.0) * smoothstep(0.32, 0.0, dHead);
      // Initial birth surge right as the hop grows out
      float birthBurst = exp(-pow((vAge * 2.2 - vT) * 4.5, 2.0)) * smoothstep(2.0, 0.0, vAge);
      float baseCore = 0.24 + 0.14 * uPull;
      vec3 c = vCol * (core * (baseCore + 0.85 * pkt + 1.15 * birthBurst) + halo * (0.28 + 0.75 * pkt + 0.85 * birthBurst));
      c += vec3(0.95, 1.0, 0.98) * core * (0.95 * pkt + 1.10 * birthBurst);
      o = vec4(c, 1.0);
    }`, ['aA', 'aB', 'aColA', 'aColB', 'aMeta']);

  const markProg = program('in vec3 aPos; uniform mat4 uVP; uniform float uSize; void main(){ gl_Position = uVP * vec4(aPos, 1.); gl_PointSize = uSize; }',
    'uniform vec3 uCol; uniform float uSize; out vec4 o; void main(){ if (uSize > 1.5) { vec2 q = gl_PointCoord * 2. - 1.; float r = length(q); if (r > 1. || r < .72) discard; } o = vec4(uCol, 1.); }', ['aPos']);

  const QUAD_VS = 'out vec2 uv; void main(){ vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); uv = p; gl_Position = vec4(p * 2. - 1., 0., 1.); }';
  const fadeProg = program(QUAD_VS, 'in vec2 uv; uniform sampler2D uTex; uniform float uDecay; out vec4 o; void main(){ o = vec4(texture(uTex, uv).rgb * uDecay, 1.); }');
  // Selective high-threshold bloom extraction: ONLY luminous pulse heads & hero trails glow; dark space stays razor-crisp!
  const bloomPrepProg = program(QUAD_VS, `in vec2 uv; uniform sampler2D uTex; uniform float uKnee; out vec4 o;
    void main(){ vec3 c = texture(uTex, uv).rgb; float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
      float w = smoothstep(uKnee, uKnee + 0.55, lum); o = vec4(c * w, 1.); }`);
  const blurProg = program(QUAD_VS, `in vec2 uv; uniform sampler2D uTex; uniform vec2 uDir; out vec4 o;
    void main(){ vec3 c = texture(uTex, uv).rgb * 0.227;
      c += (texture(uTex, uv + uDir * 1.385).rgb + texture(uTex, uv - uDir * 1.385).rgb) * 0.316;
      c += (texture(uTex, uv + uDir * 3.231).rgb + texture(uTex, uv - uDir * 3.231).rgb) * 0.070; o = vec4(c, 1.); }`);
  // Filmic ACES tone curve + subtle vector optical fringe (prevents blown-out white light carry-over!)
  const finalProg = program(QUAD_VS, `in vec2 uv; uniform sampler2D uTex, uBloom; uniform float uGlow, uChroma; uniform vec2 uTexel; out vec4 o;
    vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
    void main(){
      vec2 dir = (uv - 0.5) * uTexel * (1.6 * uChroma);
      vec3 base;
      if (uChroma > 0.02) {
        base.r = texture(uTex, uv + dir).r;
        base.g = texture(uTex, uv).g;
        base.b = texture(uTex, uv - dir).b;
      } else {
        base = texture(uTex, uv).rgb;
      }
      vec3 c = aces((base + texture(uBloom, uv).rgb * uGlow) * 1.15);
      float v = smoothstep(1.36, 0.34, length(uv - 0.5));
      o = vec4(pow(c, vec3(0.94)) * mix(0.80, 1.0, v), 1.);
    }`);

  // ---------- Framebuffers ----------
  const floatOK = !!gl.getExtension('EXT_color_buffer_float');
  function target(w, h) {
    const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
    if (floatOK) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
    else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    const fbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT);
    return { tex, fbo, w, h };
  }
  let W = 0, H = 0, acc = [], bl = [], depthRb = null;
  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(2, Math.round(canvas.clientWidth * dpr)), h = Math.max(2, Math.round(canvas.clientHeight * dpr));
    if (w === W && h === H) return;
    W = canvas.width = w; H = canvas.height = h;
    [...acc, ...bl].forEach(t => { gl.deleteTexture(t.tex); gl.deleteFramebuffer(t.fbo); });
    acc = [target(W, H), target(W, H)];
    if (depthRb) gl.deleteRenderbuffer(depthRb);
    depthRb = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, depthRb); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, W, H);
    for (const t of acc) { gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbo); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depthRb); }
    bl = [target(W >> 2 || 1, H >> 2 || 1), target(W >> 2 || 1, H >> 2 || 1)];
  }

  // ---------- Buffers ----------
  const DS = 8;
  const dyn = new Float32Array(N * DS), dynBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, dynBuf); gl.bufferData(gl.ARRAY_BUFFER, dyn.byteLength, gl.DYNAMIC_DRAW);
  const stat = new Float32Array(N * 4), statBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, statBuf); gl.bufferData(gl.ARRAY_BUFFER, stat.byteLength, gl.DYNAMIC_DRAW);
  function bindAttribs(div) {
    gl.bindBuffer(gl.ARRAY_BUFFER, dynBuf);
    for (const [loc, size, off] of [[0, 3, 0], [1, 1, 12], [6, 3, 16], [7, 1, 28]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, DS * 4, off); gl.vertexAttribDivisor(loc, div); }
    gl.bindBuffer(gl.ARRAY_BUFFER, statBuf);
    for (let a = 0; a < 4; a++) { gl.enableVertexAttribArray(2 + a); gl.vertexAttribPointer(2 + a, 1, gl.FLOAT, false, 16, a * 4); gl.vertexAttribDivisor(2 + a, div); }
  }
  const grainVao = gl.createVertexArray(); gl.bindVertexArray(grainVao); bindAttribs(1);
  const vao = gl.createVertexArray(); gl.bindVertexArray(vao); bindAttribs(0);

  const TRACE_MAX = 700;
  const simSorted = Float32Array.from(D.sim).sort();
  const cutWithin = simSorted[Math.floor(simSorted.length * 0.64)];
  const cutCross = simSorted[Math.floor(simSorted.length * 0.88)];
  const el = [];
  for (let i = 0; i < N; i++) {
    for (let k = 0; k < K; k++) {
      const w = D.sim[i * K + k]; if (w <= 0) continue;
      const j = D.nbr[i * K + k];
      if (D.layer[i] === D.layer[j] ? w >= cutWithin : w >= cutCross) el.push(i, j);
    }
  }
  const edges = Uint32Array.from(el);
  const edgeBuf = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, edgeBuf); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, edges, gl.STATIC_DRAW);
  gl.bindVertexArray(null);

  const markVao = gl.createVertexArray(); gl.bindVertexArray(markVao);
  const markBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, markBuf); gl.bufferData(gl.ARRAY_BUFFER, Math.max(12 * (2 * TRACE_MAX + 1), D.nLayers * 96), gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);

  const CUBE_TRIS = new Float32Array([
    -0.5,-0.5, 0.5,  0.5,-0.5, 0.5,  0.5, 0.5, 0.5,  -0.5,-0.5, 0.5,  0.5, 0.5, 0.5, -0.5, 0.5, 0.5,
     0.5,-0.5,-0.5, -0.5,-0.5,-0.5, -0.5, 0.5,-0.5,   0.5,-0.5,-0.5, -0.5, 0.5,-0.5,  0.5, 0.5,-0.5,
    -0.5, 0.5, 0.5,  0.5, 0.5, 0.5,  0.5, 0.5,-0.5,  -0.5, 0.5, 0.5,  0.5, 0.5,-0.5, -0.5, 0.5,-0.5,
    -0.5,-0.5,-0.5,  0.5,-0.5,-0.5,  0.5,-0.5, 0.5,  -0.5,-0.5,-0.5,  0.5,-0.5, 0.5, -0.5,-0.5, 0.5,
     0.5,-0.5, 0.5,  0.5,-0.5,-0.5,  0.5, 0.5,-0.5,   0.5,-0.5, 0.5,  0.5, 0.5,-0.5,  0.5, 0.5, 0.5,
    -0.5,-0.5,-0.5, -0.5,-0.5, 0.5, -0.5, 0.5, 0.5,  -0.5,-0.5,-0.5, -0.5, 0.5, 0.5, -0.5, 0.5,-0.5,
  ]);
  const CUBE_LINES = new Float32Array([
    -0.5,-0.5,-0.5,  0.5,-0.5,-0.5,   0.5,-0.5,-0.5,  0.5, 0.5,-0.5,   0.5, 0.5,-0.5, -0.5, 0.5,-0.5,  -0.5, 0.5,-0.5, -0.5,-0.5,-0.5,
    -0.5,-0.5, 0.5,  0.5,-0.5, 0.5,   0.5,-0.5, 0.5,  0.5, 0.5, 0.5,   0.5, 0.5, 0.5, -0.5, 0.5, 0.5,  -0.5, 0.5, 0.5, -0.5,-0.5, 0.5,
    -0.5,-0.5,-0.5, -0.5,-0.5, 0.5,   0.5,-0.5,-0.5,  0.5,-0.5, 0.5,   0.5, 0.5,-0.5,  0.5, 0.5, 0.5,  -0.5, 0.5,-0.5, -0.5, 0.5, 0.5,
  ]);
  const CUBE_STRIDE = 13;
  const cubeInstBuf = gl.createBuffer();
  const cubeTriBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, cubeTriBuf); gl.bufferData(gl.ARRAY_BUFFER, CUBE_TRIS, gl.STATIC_DRAW);
  const cubeLineBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, cubeLineBuf); gl.bufferData(gl.ARRAY_BUFFER, CUBE_LINES, gl.STATIC_DRAW);
  function makeCubeVao(geomBuf) {
    const v = gl.createVertexArray(); gl.bindVertexArray(v);
    gl.bindBuffer(gl.ARRAY_BUFFER, geomBuf); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0); gl.vertexAttribDivisor(0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, cubeInstBuf);
    for (const [loc, size, off] of [[1, 3, 0], [2, 3, 12], [3, 3, 24], [4, 4, 36]]) {
      gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, CUBE_STRIDE * 4, off); gl.vertexAttribDivisor(loc, 1);
    }
    gl.bindVertexArray(null);
    return v;
  }
  const cubeCoreVao = makeCubeVao(cubeTriBuf);
  const cubeEdgeVao = makeCubeVao(cubeLineBuf);

  const SEG = 15;
  const strandVao = gl.createVertexArray(), strandBuf = gl.createBuffer();
  gl.bindVertexArray(strandVao); gl.bindBuffer(gl.ARRAY_BUFFER, strandBuf);
  for (const [loc, size, off] of [[0, 3, 0], [1, 3, 12], [2, 3, 24], [3, 4, 36], [4, 2, 52]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, SEG * 4, off); gl.vertexAttribDivisor(loc, 1); }
  const jepaStrandVao = gl.createVertexArray(), jepaStrandBuf = gl.createBuffer();
  gl.bindVertexArray(jepaStrandVao); gl.bindBuffer(gl.ARRAY_BUFFER, jepaStrandBuf);
  for (const [loc, size, off] of [[0, 3, 0], [1, 3, 12], [2, 3, 24], [3, 4, 36], [4, 2, 52]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, SEG * 4, off); gl.vertexAttribDivisor(loc, 1); }

  // High-fidelity instanced trace ribbon VAO (14 floats/edge: aA[3], aB[3], aColA[3], aColB[3], aMeta[2])
  const TRACE_SEG = 14;
  const traceTubeData = new Float32Array(TRACE_MAX * 2 * TRACE_SEG);
  const traceTubeVao = gl.createVertexArray(), traceTubeBuf = gl.createBuffer();
  gl.bindVertexArray(traceTubeVao); gl.bindBuffer(gl.ARRAY_BUFFER, traceTubeBuf);
  gl.bufferData(gl.ARRAY_BUFFER, traceTubeData.byteLength, gl.DYNAMIC_DRAW);
  for (const [loc, size, off] of [[0, 3, 0], [1, 3, 12], [2, 3, 24], [3, 3, 36], [4, 2, 48]]) {
    gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, TRACE_SEG * 4, off); gl.vertexAttribDivisor(loc, 1);
  }
  gl.bindVertexArray(null);

  // ---------- Threshold, Vernier Scrubber & Compare ----------
  const target_a = new Float64Array(N).fill(1), keptMask = new Uint8Array(N).fill(1);
  let score = D.scores[ui.metric][ui.mode], thrInfo = null;
  let lastBreakdown = null, lastJepa = null;
  let B = null, cmpCat = new Float32Array(N);
  const taskName = d => d.manifest.task_name || 'task';

  function syncColorLegend() {
    const el = $('color-legend');
    const map = {
      usage: '<span style="background:#132040;margin-left:0"></span>unused<span style="background:#1ca8ff"></span>mid<span style="background:#4dff9e"></span>high<span style="background:#ffcf5a"></span>peak',
      role: '<span style="background:#ff7b18;margin-left:0"></span>attn KV<span style="background:#eef6ff"></span>MLP peak<span style="background:#a6ff24"></span>MLP mid',
      layer: '<span style="background:#1cd4ff;margin-left:0"></span>early L0<span style="background:#4dff9e"></span>mid<span style="background:#e048ff"></span>late',
      circuit: '<span style="background:#ff5588;margin-left:0"></span><span style="background:#4dff9e;margin-left:2px"></span><span style="background:#34b8ff;margin-left:2px"></span>co-activation families',
      prune: '<span style="background:#38f29e;margin-left:0"></span>kept<span style="background:#ffd04a"></span>attn<span style="background:#ff3558"></span>cut',
    };
    el.innerHTML = map[ui.colorMode] || '';
    el.style.display = (!ui.cmpOn && !ui.overlay) ? 'block' : 'none';
  }
  function syncCmpLegend() {
    const el = $('cmplegend');
    if (ui.cmpOn && B) {
      el.innerHTML = `<span style="background:#ff991f;margin-left:0"></span>only ${esc(taskName(D))}<span style="background:#26b8ff"></span>only ${esc(taskName(B))}<span style="background:#ccd1e6"></span>shared`;
      el.style.display = 'block';
    } else el.style.display = 'none';
    const cmpBtn = $('st-test-cmp');
    if (cmpBtn) cmpBtn.classList.toggle('running', !!(ui.cmpOn && B));
    syncColorLegend();
  }
  async function loadCompare(file) {
    B = null; ui.cmpOn = false;
    const here = Q.get('bundle') || 'viewer_bundle.json';
    if (file && file === here) flash('cannot compare a bundle with itself');
    else if (file) {
      try {
        const d = PV.decode(await (await fetch(file, { cache: 'no-store' })).json());
        let same = d.n === N && d.manifest.model_id === man.model_id;
        for (let i = 0; same && i < N; i += 97) same = d.layer[i] === D.layer[i] && d.orig[i] === D.orig[i] && d.module[i] === D.module[i];
        if (!same) flash('cannot compare: ' + file + ' is a different model or particle grid');
        else {
          B = d; ui.cmpOn = true;
          if (ui.overlay) {
            ui.overlay = false; $('overlay').checked = false;
            $('legend').style.display = 'none'; $('ovratiorow').style.display = 'none'; $('tau').disabled = false;
          }
          flash('amber: only ' + taskName(D) + '   cyan: only ' + taskName(B) + '   white: shared core');
        }
      } catch (e) { flash('could not load ' + file); }
    }
    $('cmp').value = B ? file : ''; syncCmpLegend(); rethink();
  }
  function setCompare(on) {
    if (!B) {
      const other = ui.availBundles.find(r => r.file !== (Q.get('bundle') || 'viewer_bundle.json') && r.model === man.model_id && r.particles === N);
      if (on && other) { loadCompare(other.file); return; }
      flash('pick a second task under Compare in Parameters'); return;
    }
    ui.cmpOn = on;
    if (!on) $('cmp').value = '';
    if (on && ui.overlay) setOverlay(false);
    syncCmpLegend(); rethink();
  }
  function refreshStatic() {
    score = D.scores[ui.metric][ui.mode];
    if (ui.cmpOn && !(B && B.scores[ui.metric])) {
      ui.cmpOn = false; $('cmp').value = ''; syncCmpLegend();
      flash(taskName(B || D) + ' has no ' + ui.metric + ' scores, compare is off');
    }
    const delta = ui.cmpOn ? cmpCat : D.overlay ? D.overlay.delta[ui.metric] : null;
    const stab = (!ui.cmpOn && D.overlay && ui.ovRatio) ? D.overlay.stability[ui.metric] : null;
    for (let i = 0; i < N; i++) {
      stat[i * 4] = D.hue[i]; stat[i * 4 + 1] = score[i]; stat[i * 4 + 2] = D.module[i] * 2 + (D.nLayers > 1 ? D.layer[i] / (D.nLayers - 1) : 0.5);
      stat[i * 4 + 3] = stab ? Math.log2(Math.max(1e-6, stab[i])) * 0.25 : delta ? delta[i] : 0;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, statBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, stat);
  }
  function reduction(tau) {
    const { thr } = PV.groupThresholds(D, ui.metric, ui.mode, tau, ui.floor, ui.tauAttn);
    let removed = 0;
    for (let i = 0; i < N; i++) if (score[i] < thr[i]) removed += D.params[i];
    return removed / man.total_params;
  }

  function refreshThreshold() {
    thrInfo = PV.groupThresholds(D, ui.metric, ui.mode, ui.tau, ui.floor, ui.tauAttn);
    $('globnote').style.display = ui.mode === 'global_score' ? 'block' : 'none';
    if (attnGroups.length) {
      $('attn-row').style.display = 'block';
      const unlocked = ui.tauAttn != null;
      $('attn-unlock').checked = unlocked;
      $('attn-sl').style.display = unlocked ? 'grid' : 'none';
      if (unlocked) $('tau-attn').value = ui.tauAttn;
      $('attnnote').textContent = unlocked
        ? 'attention threshold: ' + ui.tauAttn.toFixed(2)
        : kvPerLayer <= 2 ? kvPerLayer + ' KV heads/layer protected' : 'attention follows main threshold';
    }
    let kept = 0, removed = 0;
    if (ui.overlay) {
      for (let i = 0; i < N; i++) { target_a[i] = D.overlay.pruned[i] ? 0 : 1; if (D.overlay.pruned[i]) removed += D.params[i]; else kept++; }
    } else {
      PV.activation(score, thrInfo.thr, +$('soft').value, target_a);
      const gtauMap = new Map(thrInfo.stats.map(s => [s.layer * 2 + s.module, s.gtau]));
      for (let i = 0; i < N; i++) {
        if (score[i] >= thrInfo.thr[i]) {
          kept++;
          const gtau = gtauMap.get(D.layer[i] * 2 + D.module[i]);
          if (thrInfo.thr[i] !== gtau || gtau === 0) target_a[i] = 1;
        } else removed += D.params[i];
      }
    }
    for (let i = 0; i < N; i++) keptMask[i] = ui.overlay ? (D.overlay.pruned[i] ? 0 : 1) : score[i] >= thrInfo.thr[i] ? 1 : 0;
    ui.cmp = null;
    if (ui.cmpOn && B && B.scores[ui.metric]) {
      const sb = B.scores[ui.metric][ui.mode], tb = PV.groupThresholds(B, ui.metric, ui.mode, ui.tau, ui.floor, ui.tauAttn).thr;
      let both = 0, onlyA = 0, onlyB = 0;
      for (let i = 0; i < N; i++) {
        const a = score[i] >= thrInfo.thr[i], b = sb[i] >= tb[i];
        cmpCat[i] = a && b ? 0 : a ? 1 : -1; target_a[i] = keptMask[i] = a || b ? 1 : 0;
        if (a && b) both++; else if (a) onlyA++; else if (b) onlyB++;
      }
      ui.cmp = { both, onlyA, onlyB, neither: N - both - onlyA - onlyB };
      for (let i = 0; i < N; i++) stat[i * 4 + 3] = cmpCat[i];
      gl.bindBuffer(gl.ARRAY_BUFFER, statBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, stat);
    }
    const cutPct = (100 * removed / man.total_params).toFixed(1);
    $('kept').textContent = kept.toLocaleString() + ' / ' + N.toLocaleString();
    $('red').textContent = cutPct + '%';
    $('tauv').textContent = ui.overlay ? 'locked' : ui.tau.toFixed(3);
    const remParams = Math.max(1, man.total_params - removed);
    $('vram-now').textContent = ((remParams * 0.56 / 1e9) + 0.55).toFixed(2) + ' GB';

    // Update tactile Vernier-Caliper playhead needle & live floating handle badge
    const pct = Math.max(0, Math.min(100, ui.tau * 100));
    $('playhead').style.left = pct + '%';
    const hb = $('handle-badge');
    hb.style.left = Math.max(7, Math.min(93, pct)) + '%';
    hb.textContent = ui.overlay ? 'APPLIED CUT' : `τ ${ui.tau.toFixed(3)} · -${cutPct}%`;

    const strip = $('strip'), mlp = thrInfo.stats.filter(s => s.module === 0), src = mlp.length ? mlp : thrInfo.stats;
    if (strip.children.length !== src.length) strip.innerHTML = src.map(() => '<i></i>').join('');
    src.forEach((s, i) => {
      const el = strip.children[i]; let frac = s.kept / s.n;
      if (ui.overlay) { let k = 0; for (const j of D.groups.find(g => g.layer === s.layer && g.module === s.module).idx) k += D.overlay.pruned[j] ? 0 : 1; frac = k / s.n; }
      el.style.height = Math.max(4, frac * 100) + '%'; el.className = s.onFloor && !ui.overlay ? 'floor' : '';
      el.title = 'Layer ' + s.layer + ': ' + Math.round(frac * s.n) + ' of ' + s.n + ' kept' + (s.onFloor ? ' (safety floor)' : '');
    });
    const onFloor = new Set(thrInfo.floorHit.map(f => f[0])).size;
    $('floornote').textContent = ui.overlay ? 'applied cut overlay' : onFloor ? onFloor + '/' + D.nLayers + ' layers on ' + Math.round(ui.floor * 100) + '% floor' : 'all layers above floor';
    $('floornote').style.color = onFloor && !ui.overlay ? 'var(--led-amber)' : '';
    ui.kept = kept; ui.red = removed / man.total_params;
    if (typeof st !== 'undefined') st.dirty = true;
    if (typeof jp !== 'undefined') jp.dirty = true;

    const tick = $('edge').firstElementChild; tick.style.top = tick.nextElementSibling.style.top = (1 - ui.tau) * 100 + '%';
    tick.nextElementSibling.textContent = ui.overlay ? 'after recovery' : 'τ ' + ui.tau.toFixed(2);

    lastBreakdown = null; lastJepa = null;
    if (typeof viewNow === 'function') {
      const vn = viewNow();
      if (vn === 3) refreshJepaUI();
      if (vn === 4) refreshAnatomyUI();
    }
    syncSplitTags();
  }

  // ---------- Camera & Anti-Smear Motion Tracker ----------
  const MOTES = Math.min(8, Math.max(4, man.group_sizes.mlp || 1));
  const span = 1.85;
  const cam = { yaw: Math.PI / 2, pitch: 0, sway: 0, turn: 0, dist: span * 1.9, base: span * 1.9, tx: 0, ty: 0, tz: 0, free: { active: false, eye: [0, 0, 3.5], target: [0, 0, 0], fov: 0.84, roll: 0 } };
  let prevCam = { yaw: cam.yaw, pitch: cam.pitch, dist: cam.dist, tx: 0, ty: 0, tz: 0 };
  let camMotionCooldown = 0;
  const VP = new Float32Array(16);
  const ST_AIM = 0.44, ST_BACK = 0.64, SFOG = 0.34;

  let ex = 0, exT = 0, gcx = 0, gcy = 0;
  const PULL = 0.42;
  for (let i = 0; i < N; i++) { gcx += S.cx[i] / N; gcy += S.cy[i] / N; }

  const sheet = new Float32Array(N * 2), GAP = 0.33;
  for (const g of D.groups) {
    const idx = Array.from(g.idx), n = idx.length;
    if (g.module === 1) { idx.forEach((i, r) => { sheet[i * 2] = 1.14; sheet[i * 2 + 1] = n > 1 ? (r / (n - 1)) * 1.8 - 0.9 : 0; }); continue; }
    const cols = Math.ceil(Math.sqrt(n)), rows = Math.ceil(n / cols);
    idx.sort((p, q) => D.home[p * 3] - D.home[q * 3]);
    for (let c = 0; c < cols; c++) {
      const col = idx.slice(c * rows, (c + 1) * rows).sort((p, q) => D.home[p * 3 + 1] - D.home[q * 3 + 1]);
      col.forEach((i, r) => { sheet[i * 2] = (c / Math.max(1, cols - 1)) * 1.8 - 0.9; sheet[i * 2 + 1] = (r / Math.max(1, rows - 1)) * 1.8 - 0.9; });
    }
  }

  let vm = 0, vmT = Q.has('sheets') ? 1 : 0;
  let sm = 0, smT = Q.has('strands') ? 1 : 0;
  let jm = 0, jmT = Q.has('jepa') ? 1 : 0;
  let activeView = Q.has('anatomy') ? 4 : jmT ? 3 : smT ? 2 : vmT ? 1 : 0;
  const VIEWS = ['DISSECT', 'SHEETS', 'STRANDS', 'JEPA LAB', 'ANATOMY'];
  const GUIDES = [
    'Prunable groups in 3D space. Use Dissect (X) to peel unused ballast or run Test Sweep across L0 → final.',
    'One plane per transformer layer (L0 → final). MLP grids fill each sheet; protected Attention KV heads line the right rail.',
    '3D transformer tower: switch Primary / Cathedral / Monolith and run live Forward Pass or Stress tests on the strands.',
    'CleanJepa spectral eigen-shells track effective rank & collapse drift live alongside 8–24 GB small-card VRAM budgets.',
    'Inspect Fixed vs Attention vs MLP parameters, inter-layer bridges, and how real data reshapes weight importance.',
  ];
  const viewNow = () => activeView;
  const layerX = l => (l - (D.nLayers - 1) / 2) * GAP * (1 + 1.15 * ex);

  function viewDist() {
    const splitZoom = (activeView === 0 && ui.dissectMode === 'split') ? (1 + 0.36 * ex) : (1 + PULL * ex);
    const tierZoom = activeView === 2
      ? (ui.strandsTier === 'field' ? 1.66 : ui.strandsTier === 'monolith' ? 1.16 : ui.strandsTier === 'cathedral' ? 1.07 : 1.0)
      : 1.0;
    return cam.dist * (ui.zen || ui.closed.controls ? 1.02 : 1.22) * splitZoom * tierZoom * (1 + 1.12 * vm + ST_BACK * sm + 0.25 * jm);
  }
  function updateCamera() {
    if (cam.free && cam.free.active) {
      const e = cam.free.eye, t = cam.free.target;
      let fx = t[0] - e[0], fy = t[1] - e[1], fz = t[2] - e[2];
      const fl = Math.hypot(fx, fy, fz) || 1e-6; fx /= fl; fy /= fl; fz /= fl;
      const roll = cam.free.roll || 0;
      const upRefX = Math.sin(roll), upRefY = Math.cos(roll), upRefZ = 0;
      let rx = fy * upRefZ - fz * upRefY, ry = fz * upRefX - fx * upRefZ, rz = fx * upRefY - fy * upRefX;
      let rl = Math.hypot(rx, ry, rz);
      if (rl < 1e-5) { rx = 1; ry = 0; rz = 0; rl = 1; }
      rx /= rl; ry /= rl; rz /= rl;
      const ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
      const f = 1 / Math.tan((cam.free.fov || 0.84) * 0.5), asp = W / H, near = 0.04, far = 200;
      const V = [rx, ux, -fx, 0, ry, uy, -fy, 0, rz, uz, -fz, 0, -(rx * e[0] + ry * e[1] + rz * e[2]), -(ux * e[0] + uy * e[1] + uz * e[2]), fx * e[0] + fy * e[1] + fz * e[2], 1];
      const Pm = [f / asp, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0];
      for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += Pm[k * 4 + r] * V[c * 4 + k]; VP[c * 4 + r] = s; }
      if (!ui.zen && !ui.closed.scrub && activeView !== 4) for (let c = 0; c < 4; c++) VP[c * 4 + 1] += 0.13 * VP[c * 4 + 3];
      if (jm > 0.01 && !ui.zen && !ui.closed.jepa) for (let c = 0; c < 4; c++) VP[c * 4 + 0] -= 0.21 * jm * VP[c * 4 + 3];
      cam.right = [rx, ry, rz]; cam.up = [ux, uy, uz]; cam.fwd = [fx, fy, fz];
      cam.dist = fl;
      camMotionCooldown = 6;
      return;
    }
    const isField = activeView === 2 && ui.strandsTier === 'field';
    const yaw = cam.yaw + 0.08 * cam.turn * (sm + 0.8 * jm) - 0.92 * vm + 0.22 * (1 - 0.65 * vm) * Math.sin(cam.sway * 0.10) + (isField ? 0.38 : 0);
    const pitch = Math.max(-1.48, Math.min(1.48, cam.pitch + 0.20 * vm + (isField ? 0.56 : 0.34) * sm + 0.16 * jm + 0.09 * Math.sin(cam.sway * 0.08)));
    // Detect camera motion so accumulation trails flush immediately and NEVER smear light during orbit/zoom
    const camDelta = Math.abs(yaw - prevCam.yaw) + Math.abs(pitch - prevCam.pitch) + Math.abs(cam.dist - prevCam.dist) + Math.abs(cam.tx - prevCam.tx) + Math.abs(cam.ty - prevCam.ty) + Math.abs(cam.tz - prevCam.tz);
    if (camDelta > 0.0012) camMotionCooldown = 6;
    else if (camMotionCooldown > 0) camMotionCooldown--;
    prevCam.yaw = yaw; prevCam.pitch = pitch; prevCam.dist = cam.dist; prevCam.tx = cam.tx; prevCam.ty = cam.ty; prevCam.tz = cam.tz;

    const cp = Math.cos(pitch), sp = Math.sin(pitch), cy = Math.cos(yaw), sy = Math.sin(yaw);
    const dist = viewDist(), ty = cam.ty + (isField ? -0.58 : ST_AIM) * sm;
    const exCam = cam.tx + dist * cp * sy, eyCam = ty + dist * sp, ezCam = cam.tz + dist * cp * cy;
    let fx = cam.tx - exCam, fy = ty - eyCam, fz = cam.tz - ezCam;
    const fl = Math.hypot(fx, fy, fz); fx /= fl; fy /= fl; fz /= fl;
    let rx = -fz, ry = 0, rz = fx;
    const rl = Math.hypot(rx, ry, rz); rx /= rl; rz /= rl;
    const ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
    const f = 1 / Math.tan(0.42), asp = W / H, near = 0.05, far = 200;
    const V = [rx, ux, -fx, 0, ry, uy, -fy, 0, rz, uz, -fz, 0, -(rx * exCam + ry * eyCam + rz * ezCam), -(ux * exCam + uy * eyCam + uz * ezCam), fx * exCam + fy * eyCam + fz * ezCam, 1];
    const Pm = [f / asp, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0];
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += Pm[k * 4 + r] * V[c * 4 + k]; VP[c * 4 + r] = s; }
    if (!ui.zen && !ui.closed.scrub && activeView !== 4) for (let c = 0; c < 4; c++) VP[c * 4 + 1] += 0.13 * VP[c * 4 + 3];
    if (jm > 0.01 && !ui.zen && !ui.closed.jepa) for (let c = 0; c < 4; c++) VP[c * 4 + 0] -= 0.21 * jm * VP[c * 4 + 3];
    cam.right = [rx, ry, rz]; cam.up = [ux, uy, uz]; cam.fwd = [fx, fy, fz];
  }

  // ---------- Panel Visibility, Zen Mode & Context-Aware Look Sync ----------
  function syncPanels() {
    document.body.classList.toggle('zen', ui.zen);
    document.body.classList.toggle('controls-closed', ui.closed.controls);
    document.body.classList.toggle('scrub-closed', ui.closed.scrub);
    $('controls').classList.toggle('closed', ui.closed.controls);
    $('scrub').classList.toggle('closed', ui.closed.scrub);
    $('jepa-panel').classList.toggle('closed', ui.closed.jepa);
    $('dissect-bar').classList.toggle('hide', activeView !== 0 || ui.closed.modebar);
    $('strands-bar').classList.toggle('hide', activeView !== 2 || ui.closed.modebar);
    $('view-guide').classList.toggle('off', !ui.guideOn);
    $('guide-btn').classList.toggle('on', ui.guideOn);
    $('mode-dot').classList.toggle('on', ui.zen);

    // Corner restore pills — only appear for panels explicitly dismissed outside Zen mode
    $('reopen-controls').classList.toggle('hide', ui.zen || !ui.closed.controls || activeView === 4);
    $('reopen-scrub').classList.toggle('hide', ui.zen || !ui.closed.scrub);
    $('reopen-modebar').classList.toggle('hide', ui.zen || !ui.closed.modebar || (activeView !== 0 && activeView !== 2));
    $('reopen-jepa').classList.toggle('hide', ui.zen || !ui.closed.jepa || activeView !== 3);
    syncSkeyCollision();
  }
  function syncSkeyCollision() {
    const showKey = activeView === 2 && st.key_on && !ui.zen;
    $('skey').style.display = showKey ? 'block' : 'none';
    if (!showKey) return;
    const inspectOpen = ui.sel >= 0 && $('inspect').style.display === 'block';
    $('skey').style.maxHeight = inspectOpen ? '32vh' : '46vh';
    $('skey').style.bottom = ui.closed.scrub ? '14px' : '14px';
  }
  function syncLookForView(k) {
    const ks = String(k);
    $('look-hdr').textContent = 'Look — ' + VIEWS[k];
    const sizeLbl = $('size-lbl');
    if (sizeLbl) sizeLbl.firstChild.textContent = k === 2 ? 'Cube sz' : 'Size';
    document.querySelectorAll('#controls [data-views]').forEach(el => {
      const allowed = el.getAttribute('data-views').split(',');
      el.style.display = allowed.includes(ks) ? '' : 'none';
    });
  }
  function syncSplitTags() {
    const on = activeView === 0 && ui.dissectMode === 'split' && ex > 0.22;
    $('split-labels').classList.toggle('on', on);
    if (!on) return;
    if (ui.cmpOn && B) {
      $('split-left').textContent = `ONLY ${taskName(D).toUpperCase()} · ${ui.cmp ? ui.cmp.onlyA.toLocaleString() : ''}`;
      $('split-right').textContent = `ONLY ${taskName(B).toUpperCase()} · ${ui.cmp ? ui.cmp.onlyB.toLocaleString() : ''}`;
    } else {
      let used = 0;
      for (let i = 0; i < N; i++) if (keptMask[i] && score[i] >= Math.max(0.42, ui.tau)) used++;
      $('split-left').textContent = `UNUSED / LOW-PULL · ${(N - used).toLocaleString()} groups`;
      $('split-right').textContent = `ACTIVE CIRCUIT · ${used.toLocaleString()} groups`;
    }
  }
  function setKey(on) { st.key_on = on; $('skey-chk').checked = on; syncSkeyCollision(); }
  function setView(k) {
    k = ((k % 5) + 5) % 5;
    activeView = k;
    vmT = k === 1 ? 1 : 0;
    smT = k === 2 ? 1 : 0;
    jmT = k === 3 ? 1 : 0;
    if (tr.pullT) { tr.pullT = 0; if (ui.sel >= 0) select(ui.sel); }
    if (k === 2) { st.build = ui.paused ? 1.2 : 0.04; st.dirty = true; }
    if (k === 3) { jp.dirty = true; refreshJepaUI(); }
    if (k === 4) { refreshAnatomyUI(); }
    document.body.classList.toggle('in-anatomy', k === 4);
    document.body.classList.toggle('in-jepa', k === 3);
    $('st-ribbon').classList.toggle('on', k === 2);
    $('jepa-panel').classList.toggle('on', k === 3);
    $('anatomy-stage').classList.toggle('on', k === 4);
    $('viewtabs').querySelectorAll('button').forEach(b => b.classList.toggle('on', +b.dataset.v === k));
    $('view').value = k;
    $('guide-tag').textContent = VIEWS[k];
    $('guide-txt').textContent = GUIDES[k];
    syncLookForView(k);
    syncPanels();
    syncSplitTags();
    flash('view: ' + VIEWS[k]);
  }

  // ---------- View 3: 3-Tier Grand Strands Architecture + Illuminated Model Skeleton + Test Runner ----------
  const st = {
    feat: new Uint8Array(N), pos: new Float32Array(N * 3), floor: new Float32Array(N * 3),
    birth: new Float32Array(N), build: 0, dirty: true, key: '',
    nSeg: 0, nCubes: 0, anchors: {}, hubs: [], subHubs: [], attn: [], arcs: [], towers: [],
    share: new Float32Array(D.nLayers), key_on: true,
    pulseOn: false, pulseY: -1.6,
    stressOn: false, stressT: 0, stressOrigTau: 0,
  };
  const ST_BOT = -0.62, ST_TOP = 2.12, ST_FLOOR = -1.24;
  const FCOLS = Math.ceil(Math.sqrt(D.nLayers * 2.4)), FROWS = Math.ceil(D.nLayers / FCOLS), FP = 0.46, FC = 0.18;
  const FIELD_COLS = 6, FIELD_ROWS = Math.ceil(D.nLayers / FIELD_COLS), FIELD_P = 1.62, FIELD_C = 0.44;
  const lfrac = l => D.nLayers > 1 ? l / (D.nLayers - 1) : 0.5;
  const layY = l => ST_BOT + lfrac(l) * (ST_TOP - ST_BOT);
  const taperOf = l => (ui.strandsTier === 'monolith' ? 1.24 : ui.strandsTier === 'cathedral' ? 1.15 : 1.06) - 0.40 * lfrac(l);
  const bornAt = l => 0.04 + 0.80 * lfrac(l);
  const floorC = l => {
    if (ui.strandsTier === 'field') {
      return [((FIELD_ROWS - 1) / 2 - ((l / FIELD_COLS) | 0)) * FIELD_P, ST_FLOOR, ((FIELD_COLS - 1) / 2 - (l % FIELD_COLS)) * FIELD_P];
    }
    return [((FROWS - 1) / 2 - ((l / FCOLS) | 0)) * FP, ST_FLOOR, ((FCOLS - 1) / 2 - (l % FCOLS)) * FP];
  };
  let stExt = 0.42;
  function refreshFloorCoords() {
    const fcSize = ui.strandsTier === 'field' ? FIELD_C : FC;
    for (let i = 0; i < N; i++) {
      const l = D.layer[i], fc = floorC(l);
      st.floor[i * 3] = fc[0] + sheet[i * 2 + 1] * fcSize / 0.9;
      st.floor[i * 3 + 1] = ST_FLOOR;
      st.floor[i * 3 + 2] = fc[2] - sheet[i * 2] * fcSize / 0.9;
      st.birth[i] = bornAt(l);
    }
  }
  refreshFloorCoords();
  const islOf = i => D.island ? D.island[i] : 0;

  // Crisp 3D vector stroke glyphs for floor pad stamps ("L-00" .. "L-20" .. "L-23")
  const GLYPHS = {
    L: [[0,1,0,0],[0,0,1,0]],
    '-': [[0.15,0.5,0.85,0.5]],
    '0': [[0,0,1,0],[1,0,1,1],[1,1,0,1],[0,1,0,0],[0,0,1,1]],
    '1': [[0.5,0,0.5,1],[0.2,0.8,0.5,1],[0.15,0,0.85,0]],
    '2': [[0,1,1,1],[1,1,1,0.5],[1,0.5,0,0.5],[0,0.5,0,0],[0,0,1,0]],
    '3': [[0,1,1,1],[1,1,1,0],[0.2,0.5,1,0.5],[0,0,1,0]],
    '4': [[0,1,0,0.5],[0,0.5,1,0.5],[1,1,1,0]],
    '5': [[1,1,0,1],[0,1,0,0.5],[0,0.5,1,0.5],[1,0.5,1,0],[1,0,0,0]],
    '6': [[1,1,0,1],[0,1,0,0],[0,0,1,0],[1,0,1,0.5],[1,0.5,0,0.5]],
    '7': [[0,1,1,1],[1,1,0.35,0]],
    '8': [[0,0,1,0],[1,0,1,1],[1,1,0,1],[0,1,0,0],[0,0.5,1,0.5]],
    '9': [[0,0,1,0],[1,0,1,1],[1,1,0,1],[0,1,0,0.5],[0,0.5,1,0.5]],
  };
  function drawFloorStamp(segFn, text, cx, cz, y, charW, charH, col, birth) {
    // Draws crisp 3D vector text inlaid onto the floor pad, oriented readable from the front-right isometric camera
    const gap = charW * 0.36;
    const totalW = text.length * charW + (text.length - 1) * gap;
    const startZ = cz + totalW * 0.5;
    for (let ci = 0; ci < text.length; ci++) {
      const g = GLYPHS[text[ci]]; if (!g) continue;
      const z0 = startZ - ci * (charW + gap);
      for (const s of g) {
        const ax = cx + (1 - s[1]) * charH - charH * 0.5, az = z0 - s[0] * charW;
        const bx = cx + (1 - s[3]) * charH - charH * 0.5, bz = z0 - s[2] * charW;
        segFn([ax, y, az], [bx, y, bz], col, birth, birth + 0.02, 1.9, 0);
      }
    }
  }

  function pickStrands() {
    st.key = ui.metric + '/' + ui.mode + '/' + ui.stPick + '/' + ui.strandsTier;
    st.feat.fill(0); st.hubs = []; st.subHubs = []; st.attn = []; st.arcs = []; st.towers = []; st.fieldTowers = [];
    refreshFloorCoords();
    const tier = ui.strandsTier;
    const P = st.pos, grp = new Map(), attn = Array.from({ length: D.nLayers }, () => []);
    for (let i = 0; i < N; i++) {
      if (D.module[i]) { attn[D.layer[i]].push(i); continue; }
      const key = islOf(i) * 1000 + D.layer[i];
      if (!grp.has(key)) grp.set(key, { key, l: D.layer[i], isl: islOf(i), mass: 0, m: [] });
      const g = grp.get(key); g.mass += score[i]; g.m.push(i);
    }

    // MODE 4: LAYER FIELD (Zoomed-out 24-panel grid — EVERY layer L-00..L-23 spawns its own unique tower on its floor pad!)
    if (tier === 'field') {
      for (let l = 0; l < D.nLayers; l++) {
        const fc = floorC(l);
        const topIslands = [...grp.values()].filter(g => g.l === l).sort((a, b) => b.mass - a.mass).slice(0, 4);
        let meanScore = 0, cntL = 0;
        for (const g of topIslands) { meanScore += g.mass; cntL += g.m.length; }
        meanScore = cntL ? meanScore / cntL : 0.5;
        const species = (l * 7 + (topIslands[0] ? topIslands[0].isl : 0)) % 4;
        const towerH = 0.78 + 0.74 * Math.min(1, meanScore * 1.45) + (species === 0 ? 0.42 : species === 3 ? 0.24 : 0);
        const hubs = [];
        topIslands.forEach((g, hi) => {
          g.m.sort((a, b) => score[b] - score[a]);
          const cnt = Math.min(5, g.m.length);
          g.pick = Array.from({ length: cnt }, (_, k) => g.m[ui.stPick === 'top' || cnt < 2 ? k : Math.round(k * (g.m.length - 1) / (cnt - 1))]);
          const ang = hi * 1.5708 + l * 0.55;
          const elev = ST_FLOOR + towerH * (species === 1 ? (0.45 + 0.14 * hi) : (0.34 + 0.20 * hi));
          const rad = species === 1 ? (0.18 + 0.08 * hi) : (0.12 + 0.08 * (hi % 2));
          g.p = [fc[0] + Math.cos(ang) * rad, elev, fc[2] + Math.sin(ang) * rad];
          g.pick.forEach((id, k) => {
            const ka = ang + (k - (cnt - 1) * 0.5) * 0.95;
            const kr = 0.11 + 0.07 * (k % 2);
            st.feat[id] = 1;
            P[id * 3] = fc[0] + Math.cos(ka) * (rad + kr);
            P[id * 3 + 1] = Math.max(ST_FLOOR + 0.06, elev - 0.16 - 0.05 * (k % 2));
            P[id * 3 + 2] = fc[2] + Math.sin(ka) * (rad + kr);
          });
          hubs.push(g); st.hubs.push(g);
        });
        const aList = attn[l].sort((a, b) => score[b] - score[a]).slice(0, 2);
        aList.forEach((id, k) => {
          st.feat[id] = 1;
          const aa = k * Math.PI + l * 0.7;
          P[id * 3] = fc[0] + Math.cos(aa) * 0.11;
          P[id * 3 + 1] = ST_FLOOR + towerH * 0.86;
          P[id * 3 + 2] = fc[2] + Math.sin(aa) * 0.11;
          st.attn.push(id);
        });
        st.fieldTowers.push({ l, fc, species, towerH, hubs, attn: aList });
      }
      for (let i = 0; i < N; i++) if (!st.feat[i]) { P[i * 3] = st.floor[i * 3]; P[i * 3 + 1] = st.floor[i * 3 + 1]; P[i * 3 + 2] = st.floor[i * 3 + 2]; }
      return;
    }

    const hubsPerLayer = tier === 'monolith' ? 7 : tier === 'cathedral' ? 5 : 3;
    const cubesPerHub = tier === 'monolith' ? 9 : tier === 'cathedral' ? 7 : 5;
    const radialScale = tier === 'monolith' ? 1.48 : tier === 'cathedral' ? 1.32 : 1.18;
    const maxArcs = tier === 'monolith' ? 185 : tier === 'cathedral' ? 135 : 92;
    const hubOf = new Map();
    for (let l = 0; l < D.nLayers; l++) {
      const y = layY(l), taper = taperOf(l);
      const topIslands = [...grp.values()].filter(g => g.l === l).sort((a, b) => b.mass - a.mass).slice(0, hubsPerLayer);
      topIslands.forEach((g, hi) => {
        g.m.sort((a, b) => score[b] - score[a]);
        const n = g.m.length, cnt = Math.min(cubesPerHub, n), i0 = g.m[0];
        g.pick = Array.from({ length: cnt }, (_, k) => g.m[ui.stPick === 'top' || cnt < 2 ? k : Math.round(k * (n - 1) / (cnt - 1))]);
        // Distribute hubs cleanly around the skeleton ring with slight elevation stagger for outer tiers
        const ringBoost = hi >= 3 ? 1.24 : 1.0;
        const cx = (S.cx[i0] - gcx) * radialScale * taper * ringBoost;
        const cz = (S.cy[i0] - gcy) * radialScale * taper * ringBoost;
        g.p = [cx, y + (hi >= 3 ? 0.065 : 0.115), cz];
        g.tierRank = hi;

        // Primary chandelier fan-out cubes hanging cleanly beneath hub
        const primaryCnt = tier === 'primary' ? cnt : Math.min(5, cnt);
        for (let k = 0; k < primaryCnt; k++) {
          const i = g.pick[k];
          const a = g.isl * 1.3 + k * 6.2832 / primaryCnt, r = 0.088 + 0.022 * (k % 2);
          st.feat[i] = 1;
          P[i * 3] = cx + Math.cos(a) * r;
          P[i * 3 + 1] = g.p[1] - 0.145 - 0.015 * (k % 2);
          P[i * 3 + 2] = cz + Math.sin(a) * r;
        }
        // Cathedral & Monolith: secondary relay sub-hubs stepping outward to satellite cubes!
        if (tier !== 'primary' && cnt > primaryCnt) {
          const angOut = Math.atan2(cz, cx);
          const subR = Math.hypot(cx, cz) + (tier === 'monolith' ? 0.24 : 0.18);
          const sp = [Math.cos(angOut) * subR, g.p[1] - 0.05, Math.sin(angOut) * subR];
          const satIds = g.pick.slice(primaryCnt);
          satIds.forEach((id, k) => {
            const a = angOut + (k - (satIds.length - 1) * 0.5) * 0.72;
            const sr = 0.082;
            st.feat[id] = 1;
            P[id * 3] = sp[0] + Math.cos(a) * sr;
            P[id * 3 + 1] = sp[1] - 0.12 - 0.016 * (k % 2);
            P[id * 3 + 2] = sp[2] + Math.sin(a) * sr;
          });
          st.subHubs.push({ parent: g, l, p: sp, satIds });
        }
        st.hubs.push(g); hubOf.set(g.key, g);
      });

      // Vertical chartreuse mini-towers rising cleanly from floor blocks (taller in Cathedral/Monolith!)
      const fc = floorC(l);
      const tHeight = tier === 'monolith' ? 5 : tier === 'cathedral' ? 4 : 3;
      if (topIslands.length && topIslands[0].m.length > cubesPerHub + tHeight) {
        const tIds = topIslands[0].m.slice(cubesPerHub, cubesPerHub + tHeight);
        const tx = fc[0] + (l % 2 ? 0.08 : -0.08), tz = fc[2] + ((l >> 1) % 2 ? 0.08 : -0.08);
        tIds.forEach((id, k) => {
          st.feat[id] = 1;
          P[id * 3] = tx; P[id * 3 + 1] = ST_FLOOR + 0.09 + k * 0.068; P[id * 3 + 2] = tz;
        });
        st.towers.push({ l, ids: tIds, x: tx, z: tz, hub: topIslands[0] });
      }

      attn[l].sort((a, b) => score[b] - score[a]).slice(0, 4).forEach((i, k, arr) => {
        const a = l * 0.85 + k * 6.2832 / arr.length, r = tier === 'monolith' ? 0.19 : 0.165;
        st.feat[i] = 1;
        P[i * 3] = r * Math.cos(a); P[i * 3 + 1] = y + 0.02; P[i * 3 + 2] = r * Math.sin(a);
        st.attn.push(i);
      });
    }

    stExt = 0.42;
    for (const h of st.hubs) stExt = Math.max(stExt, (Math.abs(h.p[0]) + 0.24) / taperOf(h.l), (Math.abs(h.p[2]) + 0.24) / taperOf(h.l));
    for (let i = 0; i < N; i++) if (!st.feat[i]) { P[i * 3] = st.floor[i * 3]; P[i * 3 + 1] = st.floor[i * 3 + 1]; P[i * 3 + 2] = st.floor[i * 3 + 2]; }

    const pair = new Map();
    for (const g of st.hubs) for (const i of g.m) for (let k = 0; k < K; k++) {
      const j = D.nbr[i * K + k], w = D.sim[i * K + k]; if (w <= 0 || D.module[j]) continue;
      const kj = islOf(j) * 1000 + D.layer[j]; if (kj === g.key || !hubOf.has(kj)) continue;
      const pk = g.key < kj ? g.key + ':' + kj : kj + ':' + g.key;
      if (!pair.has(pk)) pair.set(pk, { a: hubOf.get(Math.min(g.key, kj)), b: hubOf.get(Math.max(g.key, kj)), w: 0, links: [] });
      const e = pair.get(pk); e.w += w; e.links.push(i, j, w);
    }
    st.arcs = [...pair.values()].sort((a, b) => b.w - a.w).slice(0, maxArcs);
  }

  function cubeColor(i, defaultCol, on) {
    if (!on) return [0.28, 0.31, 0.40];
    if (ui.cmpOn && B) return cmpCat[i] > 0.5 ? [1.0, 0.60, 0.14] : cmpCat[i] < -0.5 ? [0.18, 0.78, 1.0] : [0.92, 0.96, 1.0];
    if (ui.overlay && D.overlay) {
      const d = D.overlay.delta[ui.metric][i];
      return d > 0.04 ? [0.22, 1.0, 0.58] : d < -0.04 ? [1.0, 0.22, 0.52] : [0.78, 0.84, 0.94];
    }
    if (ui.colorMode === 'layer') {
      const f = lfrac(D.layer[i]);
      return f < 0.5 ? [0.12 + 0.2 * f, 0.85 + 0.15 * f, 1.0 - 0.5 * f] : [0.32 + 0.65 * (f - 0.5) * 2, 1.0 - 0.65 * (f - 0.5) * 2, 0.5 + 0.5 * (f - 0.5) * 2];
    }
    if (ui.colorMode === 'prune') return D.module[i] ? [1.0, 0.80, 0.24] : [0.30, 1.0, 0.64];
    return defaultCol;
  }

  function buildStrands() {
    if (st.key !== ui.metric + '/' + ui.mode + '/' + ui.stPick + '/' + ui.strandsTier) pickStrands();
    st.dirty = false;
    const tier = ui.strandsTier;
    const V = [], C = [], P = st.pos, kept = i => keptMask[i] === 1;
    // aMeta.w encodes: 0=solid data, 1=dashed cut, 2=solid skeleton, 3=dashed skeleton
    const seg = (a, b, c, b0, b1, w, flag, s0, s1) => V.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], b0, b1, w, flag || 0, s0 || 0, s1 || 0);
    const curve = (a, b, m, c, b0, b1, segs, w, flag) => {
      let p = a, len = 0;
      for (let k = 1; k <= segs; k++) {
        const t = k / segs, u = 1 - t;
        const q = [u * u * a[0] + 2 * u * t * m[0] + t * t * b[0], u * u * a[1] + 2 * u * t * m[1] + t * t * b[1], u * u * a[2] + 2 * u * t * m[2] + t * t * b[2]];
        const d = Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]);
        seg(p, q, c, b0 + (b1 - b0) * (k - 1) / segs, b0 + (b1 - b0) * t, w, flag, len, len + d);
        p = q; len += d;
      }
    };
    const pushCube = (p, sx, sy, sz, col, birth, fillFrac, isHub, kind) => {
      C.push(p[0], p[1], p[2], sx, sy, sz, col[0], col[1], col[2], birth, fillFrac, isHub ? 1 : 0, kind || 0);
    };

    const RED = [1.0, 0.22, 0.08], BLUE = [0.16, 0.56, 1.0], CYAN = [0.18, 0.80, 1.0];
    const YEL = [1.0, 0.90, 0.08], LIME = [0.74, 1.0, 0.16], ORG = [1.0, 0.48, 0.06];
    const WHITE = [0.94, 0.97, 1.0], GREY = [0.22, 0.25, 0.33];
    const SKEL_MAIN = [0.16, 0.25, 0.40], SKEL_RIB = [0.18, 0.34, 0.52], SKEL_FLOOR = [0.13, 0.19, 0.30];
    const MAGENTA = [1.0, 0.14, 0.48], VIOLET = [0.56, 0.28, 1.0];
    const at = i => [P[i * 3], P[i * 3 + 1], P[i * 3 + 2]];

    // SPECIAL BUILDER FOR MODE 4: LAYER FIELD (24 Individual Spawning Layer Towers with L-00 .. L-20 .. L-23 Floor Stamps!)
    if (tier === 'field') {
      for (const ft of st.fieldTowers) {
        const { l, fc, species, towerH, hubs, attn } = ft;
        const b = 0.03 + 0.82 * lfrac(l);
        const topPt = [fc[0], ST_FLOOR + towerH, fc[2]];
        let lKept = 0, lTot = 0;
        for (const h of hubs) { h.kept = 0; for (const id of h.m) { h.kept += keptMask[id]; lKept += keptMask[id]; lTot++; } }
        const lFrac = lTot ? lKept / lTot : 1;

        // 1) Floor pad matrix frame + sub-grid dividers (matching Kat's 7ZCdPryRJ9-R2DjE crisp isolated pads)
        const h = FIELD_C + 0.035;
        const q = j => [fc[0] + (j === 0 || j === 3 ? -h : h), ST_FLOOR, fc[2] + (j < 2 ? -h : h)];
        for (let k = 0; k < 4; k++) seg(q(k), q((k + 1) % 4), SKEL_FLOOR.map(v => v * 1.45), b * 0.4, b * 0.4, 1.15, 2);

        // 2) BOLD 3D VECTOR FLOOR STAMP ("L-00" .. "L-20" .. "L-23") placed right at the front lip of each pad!
        const tag = 'L-' + String(l).padStart(2, '0');
        drawFloorStamp(seg, tag, fc[0] + FIELD_C + 0.18, fc[2], ST_FLOOR + 0.018, 0.145, 0.21, lFrac > 0.25 ? [0.92, 0.98, 1.0] : GREY, b * 0.45);

        // 3) Species-specific unique botanical/circuit tower rising from pad center!
        const spPal = species === 0 ? [RED, LIME, CYAN] : species === 1 ? [MAGENTA, LIME, RED] : species === 2 ? [BLUE, CYAN, LIME] : [YEL, ORG, CYAN];
        // Multi-strand central mini-spine
        for (let sIdx = 0; sIdx < 3; sIdx++) {
          const ox = (sIdx - 1) * 0.014, oz = (sIdx % 2 ? 0.01 : -0.01);
          seg([fc[0] + ox, ST_FLOOR, fc[2] + oz], [topPt[0] + ox * 0.5, topPt[1], topPt[2] + oz * 0.5], lFrac > 0.15 ? spPal[sIdx] : GREY, b, b + 0.06, 1.75, lFrac <= 0.15 ? 1 : 0);
        }

        // Species crown & organic arching canopy tendrils dropping straight to the floor matrix pad!
        const nTendrils = species === 1 ? 14 : species === 2 ? 12 : 9;
        for (let t = 0; t < nTendrils; t++) {
          const a = t * (6.2832 / nTendrils) + l * 0.37;
          const footR = FIELD_C * (0.58 + 0.36 * ((t * 0.618) % 1));
          const foot = [fc[0] + Math.cos(a) * footR, ST_FLOOR + 0.012, fc[2] + Math.sin(a) * footR];
          const srcY = ST_FLOOR + towerH * (species === 1 ? 0.88 : species === 0 ? (t % 2 ? 0.42 : 0.94) : (0.52 + 0.38 * ((t * 0.381) % 1)));
          const src = [fc[0], srcY, fc[2]];
          const flare = species === 1 ? 1.48 : species === 2 ? 1.15 : 0.72;
          const mid = [fc[0] + Math.cos(a) * footR * flare, ST_FLOOR + (srcY - ST_FLOOR) * (species === 1 ? 0.85 : 0.52), fc[2] + Math.sin(a) * footR * flare];
          const tCol = lFrac > 0.2 ? spPal[t % 3] : GREY;
          curve(src, foot, mid, tCol, b + 0.02, b + 0.09, 10, species === 1 ? 1.7 : 1.45, lFrac <= 0.2 ? 1 : 0);
          // Tiny root tripod feet touching the floor grid (signature detail in 7ZCdPryRJ9-R2DjE!)
          if (lFrac > 0.2) {
            const subFootA = [foot[0] + Math.cos(a + 0.5) * 0.055, ST_FLOOR + 0.01, foot[2] + Math.sin(a + 0.5) * 0.055];
            const subFootB = [foot[0] + Math.cos(a - 0.5) * 0.055, ST_FLOOR + 0.01, foot[2] + Math.sin(a - 0.5) * 0.055];
            const ankle = [foot[0] * 0.92 + fc[0] * 0.08, ST_FLOOR + 0.09, foot[2] * 0.92 + fc[2] * 0.08];
            seg(ankle, subFootA, LIME, b + 0.08, b + 0.10, 1.15, 0);
            seg(ankle, subFootB, LIME, b + 0.08, b + 0.10, 1.15, 0);
          }
        }

        // Apex bloom / collector halo / helix ring depending on species
        const crownR = species === 1 ? 0.11 : species === 3 ? 0.14 : 0.085;
        for (let k = 0; k < 14; k++) {
          const a0 = k * 6.2832 / 14, a1 = (k + 1) * 6.2832 / 14;
          seg([topPt[0] + Math.cos(a0) * crownR, topPt[1], topPt[2] + Math.sin(a0) * crownR],
              [topPt[0] + Math.cos(a1) * crownR, topPt[1], topPt[2] + Math.sin(a1) * crownR],
              lFrac > 0.2 ? spPal[0] : GREY, b + 0.05, b + 0.08, 1.5, 0);
        }
        if (species === 3) {
          let prev = null;
          for (let k = 0; k <= 18; k++) {
            const u = k / 18, y = ST_FLOOR + 0.12 + u * (towerH - 0.16), a = u * 9.5 + l;
            const r = 0.08 + 0.11 * Math.sin(u * Math.PI);
            const pt = [fc[0] + Math.cos(a) * r, y, fc[2] + Math.sin(a) * r];
            if (prev) seg(prev, pt, lFrac > 0.2 ? VIOLET : GREY, b + 0.02, b + 0.08, 1.45, 0);
            prev = pt;
          }
        }

        // 4) Real data-driven Blue Projection Hubs + Crimson Fan Cables + 3D Opaque-Core Wireframe Cubes!
        for (const h of hubs) {
          const fr = h.kept / h.m.length;
          pushCube(h.p, 0.044, 0.068, 0.044, h.kept ? BLUE : GREY, b + 0.03, fr, true, 2);
          seg([fc[0], h.p[1], fc[2]], h.p, SKEL_RIB, b + 0.02, b + 0.04, 1.0, 2);
          for (const id of h.pick) {
            const q = at(id), on = kept(id);
            curve([h.p[0], h.p[1] - 0.034, h.p[2]], q, [(h.p[0] + q[0]) * 0.5, h.p[1] - 0.02, (h.p[2] + q[2]) * 0.5], on ? RED : GREY, b + 0.04, b + 0.07, 5, on ? 1.4 : 0.85, on ? 0 : 1);
            const cs = 0.032 + 0.018 * score[id];
            pushCube(q, cs, cs, cs, cubeColor(id, score[id] > 0.58 ? WHITE : LIME, on), b + 0.05, on ? 1 : 0, false, 0);
          }
        }
        // Attention KV crown cubes
        for (const id of attn) {
          const q = at(id), on = kept(id);
          seg([fc[0], q[1], fc[2]], q, on ? ORG : GREY, b + 0.05, b + 0.07, 1.4, on ? 0 : 1);
          pushCube(q, 0.042, 0.048, 0.042, cubeColor(id, ORG, on), b + 0.06, on ? 1 : 0, false, 1);
        }
      }

      st.nSeg = V.length / SEG;
      st.nCubes = C.length / CUBE_STRIDE;
      gl.bindBuffer(gl.ARRAY_BUFFER, strandBuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(V), gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, cubeInstBuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(C), gl.DYNAMIC_DRAW);

      const tot = new Float32Array(D.nLayers); st.share.fill(0);
      for (let i = 0; i < N; i++) { tot[D.layer[i]]++; st.share[D.layer[i]] += keptMask[i]; }
      const barCol = $('st-bar-col');
      if (barCol.children.length !== D.nLayers) barCol.innerHTML = Array.from({ length: D.nLayers }, () => '<i></i>').join('');
      for (let l = 0; l < D.nLayers; l++) {
        st.share[l] /= tot[l] || 1;
        const pc = Math.round(st.share[l] * 100);
        slabs[l].innerHTML = `<b>L${l}</b><i><u style="width:${pc}%"></u></i>${pc}%`;
        const segEl = barCol.children[l];
        segEl.style.background = pc > 75 ? '#2064ff' : pc > 45 ? '#ff2a70' : '#ff3814';
        segEl.style.opacity = String(0.35 + 0.65 * st.share[l]);
      }
      $('st-vert-name').textContent = taskName(D);
      const pad0 = floorC(0), pad20 = floorC(Math.min(20, D.nLayers - 1)), padLast = floorC(D.nLayers - 1);
      st.anchors = {
        'L-00 input layer tower': [pad0[0], ST_FLOOR + 1.05, pad0[2], 0.05],
        'L-20 deep circuit tower': [pad20[0], ST_FLOOR + 1.15, pad20[2], 0.55],
        'L-23 output layer tower': [padLast[0], ST_FLOOR + 1.05, padLast[2], 0.75],
      };
      let nk = 0; for (let i = 0; i < N; i++) nk += keptMask[i];
      $('skey-now').textContent = `LAYER FIELD · 24 spawning towers · ${st.nCubes} 3D cubes · ${nk.toLocaleString()}/${N.toLocaleString()} kept`;
      return;
    }

    // 1. ILLUMINATED 3D MODEL SKELETON (architectural elevation rings, vertical spine-to-hub ribs, corner pillars)
    const skelStep = tier === 'monolith' ? 1 : tier === 'cathedral' ? 2 : 3;
    const corner = (l, k, scaleR) => {
      const r = stExt * taperOf(l) * (scaleR || 0.92);
      const a = k * 0.785398 + 0.3927; // crisp octagonal architectural frame!
      return [Math.cos(a) * r, layY(l), Math.sin(a) * r];
    };
    for (let l = 0; l < D.nLayers; l++) {
      const b = bornAt(l);
      // Floor block crisp borders
      const f = floorC(l), h = FC + 0.024, q = j => [f[0] + (j === 0 || j === 3 ? -h : h), ST_FLOOR, f[2] + (j < 2 ? -h : h)];
      for (let k = 0; k < 4; k++) seg(q(k), q((k + 1) % 4), SKEL_FLOOR, 0, 0, 1.0, 2);
      // Octagonal structural elevation rings
      if (l % skelStep === 0 || l === D.nLayers - 1) {
        for (let k = 0; k < 8; k++) seg(corner(l, k), corner(l, (k + 1) % 8), SKEL_MAIN, b, b, 1.05, 2);
      }
      // 4 primary vertical architectural corner columns
      if (l > 0) {
        for (let k = 0; k < 8; k += 2) seg(corner(l - 1, k), corner(l, k), SKEL_MAIN, bornAt(l - 1), b, 1.0, 2);
      }
    }

    // 2. 4-STRAND PARALLEL MULTI-COLOR RESIDUAL STREAM SPINE + APEX HALO CROWN
    const SPINE = [
      { ox: -0.022, oz: -0.010, col: YEL },
      { ox: -0.007, oz:  0.012, col: ORG },
      { ox:  0.008, oz: -0.012, col: RED },
      { ox:  0.022, oz:  0.010, col: BLUE },
    ];
    for (const sp of SPINE) {
      for (let k = 0; k < 24; k++) {
        const y0 = ST_FLOOR + (ST_TOP + 0.28 - ST_FLOOR) * k / 24;
        const y1 = ST_FLOOR + (ST_TOP + 0.28 - ST_FLOOR) * (k + 1) / 24;
        seg([sp.ox, y0, sp.oz], [sp.ox, y1, sp.oz], sp.col, k / 24 * 0.88, (k + 1) / 24 * 0.88, 2.0, 0);
      }
    }
    const ringY = ST_TOP + 0.26, ringR = tier === 'monolith' ? 0.12 : 0.08, ringSegs = 24;
    for (let k = 0; k < ringSegs; k++) {
      const a0 = k * 6.2832 / ringSegs, a1 = (k + 1) * 6.2832 / ringSegs;
      seg([Math.cos(a0) * ringR, ringY, Math.sin(a0) * ringR], [Math.cos(a1) * ringR, ringY, Math.sin(a1) * ringR], ORG, 0.86, 0.90, 1.9, 0);
      if (tier === 'monolith') {
        const r2 = ringR * 1.9;
        seg([Math.cos(a0) * r2, ringY - 0.08, Math.sin(a0) * r2], [Math.cos(a1) * r2, ringY - 0.08, Math.sin(a1) * r2], CYAN, 0.86, 0.92, 1.3, 0);
      }
    }
    seg([-0.04, ringY, 0.02], [-0.10, ringY + 0.22, 0.05], ORG, 0.88, 0.94, 1.5, 0);
    seg([ 0.04, ringY,-0.02], [ 0.11, ringY + 0.25,-0.04], ORG, 0.88, 0.94, 1.5, 0);

    // 3. ATTENTION COILED RIBBONS AROUND SPINE (3 in Primary, 5 double-helix in Cathedral, 7 in Monolith)
    const nCoils = tier === 'monolith' ? 7 : tier === 'cathedral' ? 5 : 3;
    for (let c = 0; c < nCoils; c++) {
      const baseA = c * (6.2832 / nCoils) + 0.4;
      const col = c % 2 === 0 ? ORG : (tier === 'monolith' ? CYAN : RED);
      let prev = null;
      for (let k = 0; k <= 28; k++) {
        const t = k / 28, y = ST_BOT + 0.35 + t * (ST_TOP - ST_BOT - 0.20);
        const rad = (0.18 + 0.05 * (c % 2)) + 0.16 * Math.sin(t * Math.PI) + 0.035 * Math.sin(t * 14);
        const a = baseA + t * (c % 2 ? -2.6 : 2.6);
        const pt = [Math.cos(a) * rad, y, Math.sin(a) * rad];
        if (prev) seg(prev, pt, col, 0.25 + t * 0.6, 0.25 + (k / 28) * 0.6, 1.55, 0);
        prev = pt;
      }
    }

    // 4. ATTENTION KV HEAD CUBES + SPURS
    for (const i of st.attn) {
      const q = at(i), on = kept(i), b = bornAt(D.layer[i]);
      curve([0, q[1] - 0.05, 0], q, [q[0] * 0.68, q[1] - 0.04, q[2] * 0.68], on ? ORG : GREY, b, b + 0.02, 6, on ? 1.8 : 1.0, on ? 0 : 1);
      const sz = 0.044 + 0.016 * score[i];
      pushCube(q, sz, sz * 1.15, sz, cubeColor(i, ORG, on), b, on ? 1 : 0, false, 1);
    }

    // 5. BLUE PROJECTION HUBS + STRUCTURAL SPINE-TO-HUB RIBS + CRIMSON CHANDELIERS -> 3D WEIGHT CUBES
    const primaryCntMax = tier === 'primary' ? 5 : 5;
    for (const h of st.hubs) {
      h.kept = 0; for (const i of h.m) h.kept += keptMask[i];
      const fr = h.kept / h.m.length, b = bornAt(h.l);
      const hubCol = h.kept ? BLUE : GREY;
      const hs = (0.044 + 0.016 * Math.min(1, Math.sqrt(h.m.length / 180))) * (h.tierRank >= 3 ? 0.86 : 1.0);
      pushCube(h.p, hs, hs * 1.55, hs, hubCol, b, fr, true, 2);
      // Structural radial skeleton rib from central spine directly to this hub!
      seg([0, h.p[1], 0], h.p, SKEL_RIB, b, b + 0.02, 1.1, 2);

      const fanCnt = Math.min(primaryCntMax, h.pick.length);
      for (let k = 0; k < fanCnt; k++) {
        const i = h.pick[k], q = at(i), on = kept(i);
        const src = [h.p[0], h.p[1] - hs * 0.78, h.p[2]];
        const mid = [(src[0] + q[0]) * 0.5, (src[1] + q[1]) * 0.5 + 0.025, (src[2] + q[2]) * 0.5];
        curve(src, q, mid, on ? RED : GREY, b, b + 0.03, 6, on ? 1.6 : 1.0, on ? 0 : 1);
        const cs = 0.034 + 0.018 * score[i];
        pushCube(q, cs, cs, cs, cubeColor(i, score[i] > 0.60 ? WHITE : LIME, on), b + 0.01, on ? 1 : 0, false, 0);
      }
    }

    // 6. CATHEDRAL & MONOLITH: SECONDARY RELAY SUB-HUBS & OUTER SATELLITE CHANDELIERS
    for (const sh of st.subHubs) {
      const onHub = sh.parent.kept > 0, b = bornAt(sh.l) + 0.02;
      curve(sh.parent.p, sh.p, [(sh.parent.p[0] + sh.p[0]) * 0.5, sh.parent.p[1] + 0.04, (sh.parent.p[2] + sh.p[2]) * 0.5], onHub ? CYAN : GREY, b, b + 0.03, 6, onHub ? 1.5 : 0.9, onHub ? 0 : 1);
      pushCube(sh.p, 0.034, 0.046, 0.034, onHub ? CYAN : GREY, b + 0.01, onHub ? sh.parent.kept / sh.parent.m.length : 0, true, 4);
      for (const id of sh.satIds) {
        const q = at(id), on = kept(id);
        curve([sh.p[0], sh.p[1] - 0.023, sh.p[2]], q, [(sh.p[0] + q[0]) * 0.5, sh.p[1] - 0.01, (sh.p[2] + q[2]) * 0.5], on ? RED : GREY, b + 0.02, b + 0.04, 5, on ? 1.35 : 0.9, on ? 0 : 1);
        const cs = 0.028 + 0.014 * score[id];
        pushCube(q, cs, cs, cs, cubeColor(id, score[id] > 0.55 ? WHITE : LIME, on), b + 0.02, on ? 1 : 0, false, 0);
      }
    }

    // 7. VERTICAL CHARTREUSE MINI-TOWERS + CATHEDRAL/MONOLITH FLOOR-TO-HUB DATA RISERS
    for (const tw of st.towers) {
      const b = bornAt(tw.l) * 0.72;
      tw.ids.forEach((id, k) => {
        const q = at(id), on = kept(id);
        const cs = 0.032 + 0.010 * score[id];
        pushCube(q, cs, cs * 1.25, cs, cubeColor(id, LIME, on), b + k * 0.01, on ? 1 : 0, false, 3);
        if (k === 0) seg([tw.x, ST_FLOOR, tw.z], q, on ? RED : GREY, b, b + 0.02, 1.3, on ? 0 : 1);
        if (k === tw.ids.length - 1 && on) {
          const topTip = [q[0], q[1] + cs * 0.65 + 0.085, q[2]];
          seg([q[0], q[1] + cs * 0.65, q[2]], topTip, WHITE, b + 0.02, b + 0.04, 1.2, 0);
          // Cathedral & Monolith: vertical data riser conduit connecting active floor tower up into its layer hub!
          if (tier !== 'primary' && tw.hub && tw.hub.kept > 0 && tw.l % (tier === 'monolith' ? 2 : 3) === 0) {
            curve(topTip, tw.hub.p, [topTip[0], (topTip[1] + tw.hub.p[1]) * 0.5, topTip[2]], CYAN.map(v => v * 0.65), b + 0.03, bornAt(tw.l), 10, 1.15, 0);
          }
        }
      });
    }

    // 8. VERTICAL ISLAND CONTINUITY CHAINS + MONOLITH INTRA-LAYER HORIZONTAL RING BUSES
    const byIsl = new Map(); for (const h of st.hubs) { if (!byIsl.has(h.isl)) byIsl.set(h.isl, []); byIsl.get(h.isl).push(h); }
    for (const list of byIsl.values()) {
      list.sort((a, b) => a.l - b.l);
      for (let k = 1; k < list.length; k++) {
        const a = list[k - 1], b = list[k], on = a.kept > 0 && b.kept > 0;
        curve(a.p, b.p, [(a.p[0] + b.p[0]) * 0.46, (a.p[1] + b.p[1]) * 0.5, (a.p[2] + b.p[2]) * 0.46], on ? CYAN : GREY, bornAt(a.l), bornAt(b.l), 8, on ? 1.75 : 0.9, on ? 0 : 1);
      }
    }
    if (tier !== 'primary') {
      for (let l = 0; l < D.nLayers; l += (tier === 'monolith' ? 2 : 4)) {
        const lHubs = st.hubs.filter(h => h.l === l && h.kept > 0).sort((a, b) => Math.atan2(a.p[2], a.p[0]) - Math.atan2(b.p[2], b.p[0]));
        for (let k = 0; k < lHubs.length; k++) {
          const a = lHubs[k], b = lHubs[(k + 1) % lHubs.length];
          if (a !== b) curve(a.p, b.p, [(a.p[0] + b.p[0]) * 0.56, a.p[1] + 0.03, (a.p[2] + b.p[2]) * 0.56], BLUE.map(v => v * 0.72), bornAt(l), bornAt(l) + 0.02, 6, 1.15, 0);
        }
      }
    }

    // 9. SWEEPING DOME CANOPY CONDUITS WITH 90° FLOOR DROPS
    const nCanopy = tier === 'monolith' ? 18 : tier === 'cathedral' ? 14 : 10;
    const outerHubs = [...st.hubs].sort((a, b) => Math.hypot(b.p[0], b.p[2]) - Math.hypot(a.p[0], a.p[2])).slice(0, nCanopy);
    st.canopyCurves = [];
    outerHubs.forEach((h, idx) => {
      const fc = floorC(h.l), on = h.kept > 0, b = bornAt(h.l);
      const ang = Math.atan2(h.p[2], h.p[0]);
      const wingR = stExt * (0.98 + 0.10 * (idx % 3));
      const apexY = Math.min(ST_TOP + 0.10, Math.max(h.p[1] + 0.55, ST_BOT + 1.35));
      const shoulderY = ST_BOT + 0.25 + 0.20 * (idx % 3);
      const elbow = [Math.cos(ang) * wingR, shoulderY, Math.sin(ang) * wingR];
      const dropEnd = [elbow[0], ST_FLOOR + 0.02, elbow[2]];
      const ctrl = [elbow[0] * 0.62, apexY - 0.18, elbow[2] * 0.62];
      const col = on ? (idx % 2 === 0 ? LIME : YEL) : GREY;
      st.canopyCurves.push({ idx, ang, apex: [0, apexY, 0], ctrl, elbow, dropEnd, hub: h, on });
      curve([0, apexY, 0], elbow, ctrl, col, b, b + 0.08, 16, on ? 1.45 : 0.9, on ? 0 : 1);
      seg(elbow, dropEnd, col, b + 0.08, b + 0.12, on ? 1.35 : 0.9, on ? 0 : 1);
      seg(dropEnd, [fc[0], ST_FLOOR + 0.02, fc[2]], on ? CYAN : GREY, b + 0.12, b + 0.14, 0.95, on ? 0 : 1);
    });

    // 10. CROSS-HUB CO-ACTIVATION ARCS
    const wMax = st.arcs.length ? st.arcs[0].w : 1;
    for (const e of st.arcs) {
      let kw = 0; for (let k = 0; k < e.links.length; k += 3) if (keptMask[e.links[k]] && keptMask[e.links[k + 1]]) kw += e.links[k + 2];
      const f = kw / e.w, a = e.a.p, b = e.b.p, mx = (a[0] + b[0]) * 0.5, mz = (a[2] + b[2]) * 0.5;
      const r = Math.hypot(mx, mz) + 1e-6, d = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]), out = 0.08 + 0.24 * d;
      const col = f > 0 ? (e.a.isl === e.b.isl ? YEL : LIME).map(x => x * (0.34 + 0.66 * f)) : GREY;
      curve(a, b, [mx + mx / r * out, (a[1] + b[1]) * 0.5 + 0.20 * d, mz + mz / r * out], col, bornAt(e.a.l), bornAt(e.b.l) + 0.02, 14, 1.0 + 1.35 * Math.sqrt(e.w / wMax), f <= 0 ? 1 : 0);
    }

    st.nSeg = V.length / SEG;
    st.nCubes = C.length / CUBE_STRIDE;
    gl.bindBuffer(gl.ARRAY_BUFFER, strandBuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(V), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, cubeInstBuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(C), gl.DYNAMIC_DRAW);

    const tot = new Float32Array(D.nLayers); st.share.fill(0);
    for (let i = 0; i < N; i++) { tot[D.layer[i]]++; st.share[D.layer[i]] += keptMask[i]; }
    const barCol = $('st-bar-col');
    if (barCol.children.length !== D.nLayers) barCol.innerHTML = Array.from({ length: D.nLayers }, () => '<i></i>').join('');
    for (let l = 0; l < D.nLayers; l++) {
      st.share[l] /= tot[l] || 1;
      const pc = Math.round(st.share[l] * 100);
      slabs[l].innerHTML = `<b>L${l}</b><i><u style="width:${pc}%"></u></i>${pc}%`;
      const segEl = barCol.children[l];
      segEl.style.background = pc > 75 ? '#2064ff' : pc > 45 ? '#ff2a70' : '#ff3814';
      segEl.style.opacity = String(0.35 + 0.65 * st.share[l]);
    }
    $('st-vert-name').textContent = taskName(D);

    const midA = st.attn[st.attn.length >> 1], topHub = st.hubs[st.hubs.length - 1];
    st.anchors = {
      'residual stream': [0, ST_TOP * 0.52, 0, 0.30],
      'weights': topHub ? [topHub.p[0], topHub.p[1], topHub.p[2], 0.55] : [0, ST_TOP, 0, 0.55],
      'projections Wq / Wk / Wv': midA != null ? [...at(midA), bornAt(D.layer[midA])] : [0.2, 0.8, 0, 0.4],
      'input tokens': [(FROWS - 1) / 2 * FP + 0.08, ST_FLOOR, 0.10, 0.05],
      'output text': [-(FROWS - 1) / 2 * FP - 0.08, ST_FLOOR, (FCOLS - 1) / 2 * FP * 0.55, 0.15],
    };
    let nk = 0; for (let i = 0; i < N; i++) nk += keptMask[i];
    $('skey-now').textContent = `${tier.toUpperCase()} · ${st.nCubes} 3D cubes · ${nk.toLocaleString()}/${N.toLocaleString()} kept`;
  }

  function triggerStrandsForwardPass() {
    st.pulseOn = true;
    st.pulseY = ST_FLOOR - 0.25;
    st.build = 1.2;
    $('st-test-fwd').classList.add('running');
    $('st-test-fwd').textContent = '● Running L0→L' + (D.nLayers - 1);
    flash('forward pass test: sweeping loaded ' + taskName(D) + ' activations through 3D Strands…');
  }
  function toggleStrandsStress() {
    if (st.stressOn) {
      st.stressOn = false;
      setTau(st.stressOrigTau);
      $('st-test-stress').classList.remove('running');
      $('st-test-stress').textContent = '▶ Stress Sweep';
      flash('stress sweep stopped');
      return;
    }
    if (ui.overlay) setOverlay(false);
    st.stressOn = true; st.stressT = 0; st.stressOrigTau = ui.tau;
    $('st-test-stress').classList.add('running');
    $('st-test-stress').textContent = '■ Stop Stress';
    flash('pruning stress sweep: τ 0.00 → 0.72 across live 3D Strands…');
  }

  // ---------- View 4: 3D Spectral Latent Manifold (CleanJepa Lab) ----------
  const jp = { pos: new Float32Array(N * 3), dirty: true, nSeg: 0 };
  function buildJepaManifold() {
    jp.dirty = false;
    const jg = lastJepa || (lastJepa = PVA.jepaGeometry(D, keptMask, score));
    const L = D.nLayers, nIsl = jg.nIsl;
    const V = [];
    const seg = (a, b, c, w, dash) => V.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], 0, 0, w, dash ? 1 : 0, 0, 1);

    const isoScale = 0.55 + 0.55 * jg.now.rankRatio;
    for (let i = 0; i < N; i++) {
      const l = D.layer[i], c = D.island ? D.island[i] : (i % nIsl);
      const fracL = lfrac(l), y = (fracL - 0.5) * 2.25;
      const theta = (c / nIsl) * 6.2832 + fracL * 0.9 + ((i * 0.6180339) % 1) * (6.2832 / nIsl) * 0.78;
      const drift = jg.layerDrift[l];
      const baseR = (0.48 + 0.72 * Math.sin(fracL * Math.PI * 0.85 + 0.25)) * isoScale;
      const r = keptMask[i] ? baseR * (0.72 + 0.42 * score[i]) + drift * 0.45 : baseR * (1.36 + 0.35 * ((i * 0.381966) % 1));
      jp.pos[i * 3] = Math.cos(theta) * r;
      jp.pos[i * 3 + 1] = y + (keptMask[i] ? 0 : 0.08 * Math.sin(theta * 3));
      jp.pos[i * 3 + 2] = Math.sin(theta) * r;
    }
    const ringSegs = 40;
    for (let l = 0; l < L; l += 2) {
      const fracL = lfrac(l), y = (fracL - 0.5) * 2.25;
      const refR = (0.48 + 0.72 * Math.sin(fracL * Math.PI * 0.85 + 0.25)) * 1.05;
      const actR = refR * isoScale * (1 - 0.35 * jg.layerDrift[l]);
      const colAct = jg.layerDrift[l] > 0.22 ? [1.0, 0.32, 0.42] : jg.layerDrift[l] > 0.10 ? [1.0, 0.80, 0.28] : [0.24, 0.96, 0.64];
      for (let k = 0; k < ringSegs; k++) {
        const a0 = k * 6.2832 / ringSegs, a1 = (k + 1) * 6.2832 / ringSegs;
        seg([Math.cos(a0) * refR, y, Math.sin(a0) * refR], [Math.cos(a1) * refR, y, Math.sin(a1) * refR], [0.14, 0.22, 0.38], 1.0, true);
        seg([Math.cos(a0) * actR, y, Math.sin(a0) * actR], [Math.cos(a1) * actR, y, Math.sin(a1) * actR], colAct, 1.55, false);
      }
    }
    seg([0, -1.28, 0], [0, 1.28, 0], [0.22, 0.62, 1.0], 1.9, false);
    jp.nSeg = V.length / SEG;
    gl.bindBuffer(gl.ARRAY_BUFFER, jepaStrandBuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(V), gl.DYNAMIC_DRAW);
  }

  function refreshJepaUI() {
    const bd = lastBreakdown || (lastBreakdown = PVA.modelBreakdown(D, keptMask, score, thrInfo));
    const jg = lastJepa || (lastJepa = PVA.jepaGeometry(D, keptMask, score));
    const ext = ui.extJepa;
    const effRank = ext && ext.effRank != null ? ext.effRank : jg.now.effRank;
    const rankPct = Math.round((jg.now.effRank / Math.max(1, jg.base.effRank)) * 100);
    const iso = ext && ext.isotropy != null ? ext.isotropy : jg.now.rankRatio;
    const riskPct = Math.round(jg.collapseRisk * 100);
    const riskCls = riskPct > 35 ? 'bad' : riskPct > 16 ? 'warn' : 'good';

    $('jp-kpis').innerHTML = `
      <div class="kpi ${rankPct < 75 ? 'warn' : 'good'}"><div class="k-lbl"><span>Effective Rank</span><i class="k-dot"></i></div><div class="k-val">${effRank.toFixed(1)} <small style="font-size:9.5px;color:var(--dim)">/ ${jg.now.maxRank}</small></div><div class="k-sub">${rankPct}% of dense rank (${jg.base.effRank.toFixed(1)})</div></div>
      <div class="kpi ${iso < 0.45 ? 'warn' : 'good'}"><div class="k-lbl"><span>Spectral Isotropy</span><i class="k-dot"></i></div><div class="k-val">${(iso * 100).toFixed(0)}%</div><div class="k-sub">top-5 energy: ${(jg.now.top5 * 100).toFixed(0)}%</div></div>
      <div class="kpi ${jg.meanCos < 0.85 ? 'warn' : 'good'}"><div class="k-lbl"><span>Latent Retention</span><i class="k-dot"></i></div><div class="k-val">${(jg.meanCos * 100).toFixed(1)}%</div><div class="k-sub">mean cosine vs dense</div></div>
      <div class="kpi ${riskCls}"><div class="k-lbl"><span>Collapse Risk</span><i class="k-dot"></i></div><div class="k-val">${riskPct}%</div><div class="k-sub">${jg.deadIslands} dead islands · ${bd.layers.filter(l => l.onFloor).length} floor</div></div>`;
    $('jp-ext-badge').textContent = ext ? ('loaded: ' + ext.source) : 'bundle-derived';
    const spec = $('jp-spectrum'), maxS = Math.max(1e-6, jg.now.shares[0] || 1);
    spec.innerHTML = Array.from(jg.now.shares, (s, i) => `<i style="height:${Math.max(4, Math.sqrt(s / maxS) * 100)}%" title="Mode ${i + 1}: ${(s * 100).toFixed(1)}%"></i>`).join('');

    const quant = $('jp-quant').value, ctx = +$('jp-ctx').value, scaleB = +$('jp-scale').value, ckpt = $('jp-ckpt').checked;
    const vram = PVA.smallCardBudgets(D, bd, { quant, ctx, gradCkpt: ckpt, scaleB });
    $('jp-vram-save').textContent = `saves ${vram.savedGB.toFixed(2)} GB · ~${vram.speedupEst.toFixed(2)}×`;
    $('jp-cards').innerHTML = vram.cards.map(c => {
      const b = c.inferPrunedFits ? (c.utilInfer > 0.78 ? 'tight' : 'fit') : 'no';
      const txt = c.inferPrunedFits ? (c.tunePrunedFits ? 'INFER + TUNE' : 'INFER FITS') : 'OVERFLOW';
      const fillCol = b === 'fit' ? '#6bd49c' : b === 'tight' ? '#dfa446' : '#d95b6a';
      return `<div class="gpu-row">
        <div class="gpu-top"><span><b>${esc(c.name)}</b> <span style="color:var(--dim)">${c.vram} GB</span></span><span class="gpu-badge ${b}">${txt}</span></div>
        <div class="gpu-bar"><div class="gpu-fill" style="width:${Math.min(100, c.utilInfer * 100).toFixed(1)}%;background:${fillCol}"></div></div>
        <div style="display:flex;justify-content:space-between;font-size:9px;color:var(--dim);margin-top:3px">
          <span>Infer: <b style="color:var(--ink)">${vram.inferPrunedGB.toFixed(2)} GB</b> (was ${vram.inferOrigGB.toFixed(2)})</span>
          <span>Tune: <b style="color:var(--ink)">${vram.tunePrunedGB.toFixed(2)} GB</b></span>
        </div></div>`;
    }).join('');
    $('jp-cmd').textContent = `# 1. Export keep mask at tau=${ui.tau.toFixed(3)} (${(bd.reductionFrac * 100).toFixed(1)}% cut)
python -m prune_viz keep-mask --run runs/${taskName(D)}/pre --tau ${ui.tau.toFixed(3)} --out keep_mask.json
# 2. Prune + small-card BF16/LoRA recovery
python -m prune_viz prune --spec specs/spec.yaml --run runs/${taskName(D)}/pre --keep-mask keep_mask.json --out pruned/
# 3. CleanJepa latent health & sparse RDMReg check
python recipes/eval_health.py --ckpt runs/lejepa/pretrained --synthetic --out health.json`;
  }

  // ---------- View 5: Data x Model Anatomy Workbench ----------
  function fmtParams(n) { return n >= 1e9 ? (n / 1e9).toFixed(2) + 'B' : (n / 1e6).toFixed(1) + 'M'; }
  function refreshAnatomyUI() {
    const bd = lastBreakdown || (lastBreakdown = PVA.modelBreakdown(D, keptMask, score, thrInfo));
    const ld = man.current_dims || man.layer_dims || {};
    $('an-model-meta').textContent = `${man.model_id} · ${fmtParams(bd.totalParams)}`;
    $('an-lmax').textContent = String(D.nLayers - 1);

    const pFix = (bd.fixedParams / bd.totalParams) * 100;
    const pAttn = (bd.attn.keptParams / bd.totalParams) * 100;
    const pMlpK = (bd.mlp.keptParams / bd.totalParams) * 100;
    const pCut = (bd.removedParams / bd.totalParams) * 100;
    $('an-param-bar').innerHTML = `
      <div style="width:${pFix.toFixed(1)}%;background:#4a5568" title="Fixed embeddings & norms"></div>
      <div style="width:${pAttn.toFixed(1)}%;background:#dfa446" title="Attention KV heads kept"></div>
      <div style="width:${pMlpK.toFixed(1)}%;background:#7ec8e3" title="MLP channels kept"></div>
      <div style="width:${pCut.toFixed(1)}%;background:rgba(217,91,106,0.48)" title="Pruned parameters"></div>`;
    $('an-param-pills').innerHTML = `
      <span class="an-pill">Fixed Emb: <b>${fmtParams(bd.fixedParams)}</b> (${pFix.toFixed(0)}%)</span>
      <span class="an-pill">Attn KV: <b style="color:var(--led-amber)">${fmtParams(bd.attn.keptParams)}</b> (${bd.attn.kept}/${bd.attn.total})</span>
      <span class="an-pill">MLP Kept: <b style="color:var(--led-ice)">${fmtParams(bd.mlp.keptParams)}</b> (${bd.mlp.kept.toLocaleString()})</span>
      <span class="an-pill">Pruned: <b style="color:var(--led-red)">-${fmtParams(bd.removedParams)}</b></span>`;

    $('an-task-badge').textContent = `${taskName(D)} · ${ui.metric}`;
    $('an-data-pills').innerHTML = `
      <span class="an-pill">Task: <b>${esc(taskName(D))}</b></span>
      <span class="an-pill">Samples: <b>${man.calibration_samples || '—'}</b></span>
      <span class="an-pill">Tokens: <b>${(man.calibration_tokens || 0).toLocaleString()}</b></span>
      <span class="an-pill">Hidden: <b>${ld.hidden || '—'}</b> · MLP: <b>${ld.intermediate || '—'}</b></span>
      <span class="an-pill">Heads: <b>${ld.heads || '—'}Q / ${ld.kv_heads || '—'}KV</b></span>
      <span class="an-pill">Islands: <b>${D.islandRing ? D.islandRing.length : '—'}</b></span>`;

    const vram = PVA.smallCardBudgets(D, bd, { quant: 'int4', ctx: 4096, gradCkpt: true, scaleB: 0 });
    $('an-impact-badge').textContent = `τ = ${ui.tau.toFixed(3)}`;
    $('an-impact-pills').innerHTML = `
      <span class="an-pill">Remaining: <b style="color:var(--led-mint)">${fmtParams(bd.remainingParams)}</b></span>
      <span class="an-pill">Cut: <b style="color:var(--led-amber)">-${(bd.reductionFrac * 100).toFixed(1)}%</b></span>
      <span class="an-pill">INT4 VRAM: <b>${vram.inferPrunedGB.toFixed(2)} GB</b></span>
      <span class="an-pill">Est. Speedup: <b>~${vram.speedupEst.toFixed(2)}×</b></span>
      <span class="an-pill">Floor Layers: <b>${bd.layers.filter(l => l.onFloor).length}/${D.nLayers}</b></span>`;

    const svg = $('an-flow-svg'), Wv = 1200, padX = 36, baseY = 224, barMaxH = 128, topArcY = 74;
    const colW = (Wv - padX * 2) / D.nLayers;
    let out = `<defs>
      <linearGradient id="gMlp" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#7ec8e3"/><stop offset="100%" stop-color="#2c4e7a"/></linearGradient>
      <linearGradient id="gFlr" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#dfa446"/><stop offset="100%" stop-color="#8c5420"/></linearGradient>
    </defs>`;
    for (const br of bd.topBridges.slice(0, 26)) {
      const xa = padX + (br.a + 0.5) * colW, xb = padX + (br.b + 0.5) * colW;
      const spanRatio = (br.b - br.a) / Math.max(1, D.nLayers - 1);
      const cy = Math.max(8, topArcY - spanRatio * 74 - br.norm * 20);
      const hi = br.a === ui.anLayer || br.b === ui.anLayer;
      out += `<path d="M${xa.toFixed(1)},${topArcY + 8} Q${((xa + xb) / 2).toFixed(1)},${cy.toFixed(1)} ${xb.toFixed(1)},${topArcY + 8}" fill="none" stroke="${hi ? '#dfa446' : '#7ec8e3'}" stroke-opacity="${(hi ? 0.88 : 0.14 + 0.30 * br.norm).toFixed(2)}" stroke-width="${(hi ? 2.0 : 0.8 + 1.4 * br.norm).toFixed(2)}"/>`;
    }
    for (const ly of bd.layers) {
      const cx = padX + (ly.l + 0.5) * colW, bx = cx - colW * 0.34, bw = colW * 0.68;
      const h = Math.max(4, ly.mlpFrac * barMaxH), sel = ly.l === ui.anLayer;
      out += `<g class="an-col" data-l="${ly.l}" style="cursor:pointer">`;
      if (sel) out += `<rect x="${(cx - colW * 0.46).toFixed(1)}" y="${topArcY - 2}" width="${(colW * 0.92).toFixed(1)}" height="${baseY - topArcY + 26}" rx="2" fill="rgba(255,255,255,0.05)" stroke="rgba(223,164,70,0.55)" stroke-width="1"/>`;
      out += `<rect x="${bx.toFixed(1)}" y="${(baseY - barMaxH).toFixed(1)}" width="${bw.toFixed(1)}" height="${barMaxH}" rx="1" fill="rgba(255,255,255,0.04)"/>`;
      out += `<rect x="${bx.toFixed(1)}" y="${(baseY - h).toFixed(1)}" width="${bw.toFixed(1)}" height="${h.toFixed(1)}" rx="1" fill="url(#${ly.onFloor ? 'gFlr' : 'gMlp'})"/>`;
      const dots = Math.min(4, ly.attnTotal);
      for (let k = 0; k < dots; k++) {
        const dx = cx + (k - (dots - 1) / 2) * 7;
        out += `<circle cx="${dx.toFixed(1)}" cy="${topArcY + 12}" r="2.4" fill="${k < ly.attnKept ? '#dfa446' : '#262b36'}"/>`;
      }
      out += `<text x="${cx.toFixed(1)}" y="${baseY + 15}" text-anchor="middle" fill="${sel ? '#dfa446' : '#6e7788'}" font-size="9.5" font-family="ui-monospace,monospace">L${ly.l}</text>`;
      out += `<text x="${cx.toFixed(1)}" y="${(baseY - h - 4).toFixed(1)}" text-anchor="middle" fill="${sel ? '#fff' : '#5f6878'}" font-size="8.5" font-family="ui-monospace,monospace">${Math.round(ly.mlpFrac * 100)}%</text>`;
      out += `</g>`;
    }
    svg.innerHTML = out;
    svg.querySelectorAll('.an-col').forEach(g => { g.onclick = () => { ui.anLayer = +g.dataset.l; refreshAnatomyUI(); }; });

    const ly = bd.layers[Math.min(bd.layers.length - 1, Math.max(0, ui.anLayer))];
    $('an-lay-title').textContent = `Layer L${ly.l} Anatomy`;
    $('an-lay-status').textContent = ly.onFloor ? 'SAFETY FLOOR' : (ly.attnProtected ? 'KV PROTECTED' : 'ACTIVE');
    $('an-lay-status').style.color = ly.onFloor ? 'var(--led-amber)' : 'var(--led-mint)';
    $('an-lay-kpis').innerHTML = `
      <div class="kpi"><div class="k-lbl"><span>MLP Groups</span><i class="k-dot"></i></div><div class="k-val">${ly.mlpKept.toLocaleString()}</div><div class="k-sub">of ${ly.mlpTotal.toLocaleString()} (${(ly.mlpFrac * 100).toFixed(0)}%)</div></div>
      <div class="kpi"><div class="k-lbl"><span>Attn KV</span><i class="k-dot" style="background:var(--led-amber)"></i></div><div class="k-val">${ly.attnKept}/${ly.attnTotal}</div><div class="k-sub">${ly.attnProtected ? 'protected' : 'prunable'}</div></div>
      <div class="kpi"><div class="k-lbl"><span>Layer Params</span><i class="k-dot"></i></div><div class="k-val">${fmtParams(ly.keptParams)}</div><div class="k-sub">-${fmtParams(ly.cutParams)} cut</div></div>`;
    $('an-lay-thr').textContent = `mean kept: ${ly.keptMeanScore.toFixed(3)}`;
    const maxBin = Math.max(1, ...ly.hist);
    $('an-lay-hist').innerHTML = Array.from(ly.hist, (v, b) => `<i class="${(b / 10) < ui.tau ? 'cutbin' : ''}" style="height:${Math.max(4, (v / maxBin) * 100)}%" title="Score ${(b / 10).toFixed(1)}–${((b + 1) / 10).toFixed(1)}: ${v}"></i>`).join('');
    $('an-lay-desc').textContent = `Layer ${ly.l} holds ${fmtParams(ly.keptParams + ly.cutParams)} prunable weights across ${ly.mlpTotal} MLP groups and ${ly.attnTotal} KV head groups. Cutting at τ=${ui.tau.toFixed(2)} retains ${(ly.keptFrac * 100).toFixed(1)}% capacity.`;

    const cmpKey = D.scores[ui.anCmpMetric] ? ui.anCmpMetric : Object.keys(D.scores)[0];
    $('an-cmp-metric').value = cmpKey;
    const agr = PVA.metricAgreement(D, keptMask, 'mag', cmpKey, 340);
    $('an-scatter-note').innerHTML = `Pearson <b>r = ${agr.corr.toFixed(2)}</b> · Top-30% agreement: <b>${(agr.topOverlap * 100).toFixed(0)}%</b> · <b style="color:var(--led-amber)">${(agr.flipRate * 100).toFixed(0)}%</b> of groups flip above/below median under <b>${esc(taskName(D))}</b> data.`;
    const sSvg = $('an-scatter-svg'), sx0 = 44, sy0 = 194, sw = 496, sh = 172;
    let sOut = `
      <rect x="${sx0}" y="${sy0 - sh}" width="${sw}" height="${sh}" fill="rgba(0,0,0,0.55)" stroke="rgba(255,255,255,0.12)"/>
      <line x1="${sx0}" y1="${sy0}" x2="${sx0 + sw}" y2="${sy0 - sh}" stroke="rgba(223,164,70,0.35)" stroke-dasharray="4 4"/>
      <line x1="${sx0}" y1="${(sy0 - ui.tau * sh).toFixed(1)}" x2="${sx0 + sw}" y2="${(sy0 - ui.tau * sh).toFixed(1)}" stroke="rgba(126,200,227,0.45)" stroke-dasharray="3 3"/>
      <text x="${sx0 + sw / 2}" y="${sy0 + 22}" text-anchor="middle" fill="#6e7788" font-size="9.5" font-family="ui-monospace,monospace">Weight Magnitude |W| (data-blind rank)</text>
      <text x="14" y="${sy0 - sh / 2}" text-anchor="middle" fill="#6e7788" font-size="9.5" font-family="ui-monospace,monospace" transform="rotate(-90 14 ${sy0 - sh / 2})">${cmpKey === 'grad' ? 'Taylor |g·h|' : 'Wanda |W|·|X|'} (data-driven)</text>`;
    for (const pt of agr.pts) {
      const px = sx0 + pt.x * sw, py = sy0 - pt.y * sh;
      const col = pt.mod ? '#dfa446' : pt.kept ? '#6bd49c' : '#d95b6a';
      sOut += `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${pt.mod ? 3.4 : 2.0}" fill="${col}" fill-opacity="${pt.mod ? 0.95 : pt.kept ? 0.68 : 0.34}"/>`;
    }
    sSvg.innerHTML = sOut;
  }

  // ---------- Spatial Layout & Jarvis Dissect ----------
  function islandPos(i, out, o) {
    const cx = S.cx[i], cy = S.cy[i];
    const baseX = S.p[i * 3 + 2] * depth, baseY = S.p[i * 3 + 1], baseZ = S.p[i * 3];
    if (ex <= 0.0005) { out[o] = baseX; out[o + 1] = baseY; out[o + 2] = baseZ; return; }
    const scorePull = Math.max(0, Math.min(1, (score[i] - 0.24) / 0.36));
    const activeW = ui.tau > 0.02 ? (S.a[i] * (0.35 + 0.65 * scorePull)) : scorePull;
    const unusedW = 1.0 - activeW;
    if (ui.dissectMode === 'split') {
      let side = activeW >= 0.5 ? -1 : 1;
      if (ui.cmpOn && B) side = cmpCat[i] > 0.5 ? 1.15 : cmpCat[i] < -0.5 ? -1.15 : 0;
      const tight = side < 0 ? 0.88 : 0.78;
      out[o] = baseX * (1 + 0.35 * ex);
      out[o + 1] = gcy + (baseY - gcy) * (1 - (1 - tight) * ex);
      out[o + 2] = gcx + (baseZ - gcx) * (1 - (1 - tight) * ex) + side * 1.55 * ex;
      return;
    }
    if (ui.dissectMode === 'fan') {
      out[o] = baseX * (1 + 2.8 * ex) + (lfrac(D.layer[i]) - 0.5) * 1.4 * ex;
      out[o + 1] = gcy + (cy - gcy) * (1 + 0.65 * ex) + (baseY - cy) * (1 + 0.35 * ex);
      out[o + 2] = gcx + (cx - gcx) * (1 + 0.65 * ex) + (baseZ - cx) * (1 + 0.35 * ex);
      return;
    }
    const icY = gcy + (cy - gcy) * (1 + 1.05 * ex), icZ = gcx + (cx - gcx) * (1 + 1.05 * ex);
    const locY = (baseY - cy) * (1 - 0.22 * ex * activeW), locZ = (baseZ - cx) * (1 - 0.22 * ex * activeW);
    const dy = baseY - gcy, dz = baseZ - gcx, r = Math.hypot(dy, dz) + 1e-5;
    const peelOut = unusedW * 2.15 * ex;
    out[o] = baseX * (1 + 0.55 * ex) - unusedW * 1.25 * ex;
    out[o + 1] = icY + locY + (dy / r) * peelOut;
    out[o + 2] = icZ + locZ + (dz / r) * peelOut;
  }
  function worldBase(i, out, o) {
    islandPos(i, out, o);
    if (sm > 0.001) {
      const e = sm * sm * (3 - 2 * sm);
      const f = st.feat[i] ? Math.max(0, Math.min(1, (st.build - st.birth[i]) / 0.06)) : 0;
      const g = f * f * (3 - 2 * f);
      for (let k = 0; k < 3; k++) { const t = st.floor[i * 3 + k] + (st.pos[i * 3 + k] - st.floor[i * 3 + k]) * g; out[o + k] += (t - out[o + k]) * e; }
    }
    if (vm > 0.001) {
      const e = vm * vm * (3 - 2 * vm);
      out[o] += (layerX(D.layer[i]) - out[o]) * e; out[o + 1] += (sheet[i * 2 + 1] - out[o + 1]) * e; out[o + 2] += (sheet[i * 2] - out[o + 2]) * e;
    }
    if (jm > 0.001) {
      const e = jm * jm * (3 - 2 * jm);
      out[o] += (jp.pos[i * 3] - out[o]) * e; out[o + 1] += (jp.pos[i * 3 + 1] - out[o + 1]) * e; out[o + 2] += (jp.pos[i * 3 + 2] - out[o + 2]) * e;
    }
  }

  // ---------- 3-Hop Co-Activation Trace ----------
  const tr = { hop: new Int8Array(N).fill(-1), list: [], edges: [], t: 0, pull: 0, pullT: 0, focus: 0, c: [0, 0, 0], info: null };
  const lit = new Float32Array(N);
  function world(i, out, o) {
    worldBase(i, out, o);
    if (tr.pull > 0.001 && tr.hop[i] >= 0) {
      const g = 1 + 1.3 * tr.pull, lift = 0.42 * viewDist() * tr.pull;
      for (let k = 0; k < 3; k++) out[o + k] = tr.c[k] + (out[o + k] - tr.c[k]) * g - cam.fwd[k] * lift;
    }
  }
  function startTrace(i) {
    for (const j of tr.list) { tr.hop[j] = -1; lit[j] = 0; }
    tr.list = []; tr.edges = []; tr.t = 0; tr.info = null;
    if (i < 0) { tr.pullT = 0; return; }
    tr.hop[i] = 0; tr.list.push(i);
    for (let q = 0; q < tr.list.length && tr.list.length < TRACE_MAX; q++) {
      const a = tr.list[q]; if (tr.hop[a] >= 3) break;
      for (let k = 0; k < K && tr.list.length < TRACE_MAX; k++) {
        const b = D.nbr[a * K + k];
        if (D.sim[a * K + k] > 0 && tr.hop[b] < 0) { tr.hop[b] = tr.hop[a] + 1; tr.list.push(b); tr.edges.push(a, b); }
      }
    }
    const layers = new Set(), isl = new Set(); let cutN = 0, par = 0;
    for (const j of tr.list) { layers.add(D.layer[j]); if (D.island) isl.add(D.island[j]); par += D.params[j]; if (ui.overlay ? D.overlay.pruned[j] : score[j] < thrInfo.thr[j]) cutN++; }
    tr.info = { n: tr.list.length, layers: layers.size, islands: isl.size, cut: cutN, params: par };
  }
  function startTraceInfo() { let cutN = 0; for (const j of tr.list) if (ui.overlay ? D.overlay.pruned[j] : score[j] < thrInfo.thr[j]) cutN++; tr.info.cut = cutN; }
  function setPull(on) { if (ui.sel < 0) return; tr.pullT = on ? 1 : 0; flash(on ? 'pulled out: P or Esc puts it back' : 'back in place'); }

  function setExpand(t) {
    exT = Math.max(0, Math.min(1, t));
    $('expand').value = exT; $('dissect-sl').value = exT;
    $('dissect-val').textContent = Math.round(exT * 100) + '%';
    syncSplitTags();
  }
  const SHAPES = ['bead', 'square', 'diamond', 'ring', 'dash', 'cross'];
  let shape = Math.max(0, SHAPES.indexOf(lsGet('pv_shape') || 'bead'));
  function setShape(k) { shape = (k + SHAPES.length) % SHAPES.length; lsSet('pv_shape', SHAPES[shape]); $('shape').value = shape; flash('form: ' + SHAPES[shape]); }
  function flash(text) { const h = $('hint'); h.textContent = text; h.style.opacity = 0.94; clearTimeout(flash.t); flash.t = setTimeout(() => { h.style.opacity = 0; }, 2600); }

  const sweep = { on: false, phase: 0 };
  function triggerSweep() {
    sweep.on = true; sweep.phase = -0.12;
    $('pulse-btn').classList.add('running');
    $('pulse-btn').textContent = '● L0→L' + (D.nLayers - 1);
    flash('test sweep: illuminating active circuits L0 → L' + (D.nLayers - 1));
  }

  let depth = +$('depth').value;
  $('depth').oninput = e => { depth = +e.target.value; };
  let drag = null, moved = 0;
  canvas.addEventListener('pointerdown', e => { drag = { x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2 }; moved = 0; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointermove', e => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY; moved += Math.abs(dx) + Math.abs(dy);
    if (drag.pan) { const s = cam.dist * 0.0016; for (const [k, j] of [['tx', 0], ['ty', 1], ['tz', 2]]) cam[k] += -dx * s * cam.right[j] + dy * s * cam.up[j]; }
    else { cam.yaw -= dx * 0.006; cam.pitch = Math.max(-1.48, Math.min(1.48, cam.pitch + dy * 0.006)); }
  });
  canvas.addEventListener('pointerup', e => { if (moved < 5) pick(e.clientX, e.clientY); drag = null; });
  canvas.addEventListener('contextmenu', e => e.preventDefault());
  canvas.addEventListener('wheel', e => {
    if (activeView === 4) return;
    e.preventDefault();
    if (e.shiftKey) { setTau(ui.tau - (e.deltaY || e.deltaX) * 0.0004); return; }
    cam.dist = Math.max(0.28, Math.min(cam.base * 4.2, cam.dist * Math.exp(e.deltaY * 0.0015)));
  }, { passive: false });

  // ---------- Inspector ----------
  const pickTmp = [0, 0, 0];
  function pick(cx, cy) {
    const r = canvas.getBoundingClientRect(), mx = (cx - r.left) / r.width * 2 - 1, my = 1 - (cy - r.top) / r.height * 2;
    let best = -1, bd = 1e9;
    for (let i = 0; i < N; i++) {
      world(i, pickTmp, 0);
      const cw = VP[3] * pickTmp[0] + VP[7] * pickTmp[1] + VP[11] * pickTmp[2] + VP[15]; if (cw <= 0) continue;
      const sx = (VP[0] * pickTmp[0] + VP[4] * pickTmp[1] + VP[8] * pickTmp[2] + VP[12]) / cw;
      const sy = (VP[1] * pickTmp[0] + VP[5] * pickTmp[1] + VP[9] * pickTmp[2] + VP[13]) / cw;
      const px = (sx - mx) * r.width / 2, py = (sy - my) * r.height / 2;
      const d = px * px + py * py + (1 - S.a[i]) * 140;
      if (d < bd) { bd = d; best = i; }
    }
    select(bd < 440 ? best : -1);
  }
  function select(i) {
    const box = $('inspect');
    if (i !== ui.sel || i < 0 || !tr.info) startTrace(i); else startTraceInfo();
    ui.sel = i;
    if (i < 0) { box.style.display = 'none'; syncSkeyCollision(); return; }
    const fmt = x => x >= 100 || x < 0.01 ? x.toExponential(2) : x.toFixed(3);
    const g = man.group_sizes.mlp, isAttn = D.module[i] === 1;
    const kept = ui.overlay ? !D.overlay.pruned[i] : score[i] >= thrInfo.thr[i];
    let rows = `<tr><td>Layer</td><td>L${D.layer[i]} / L${D.nLayers - 1}</td></tr>
      <tr><td>Module</td><td>${isAttn ? 'Attention KV head' : 'MLP channels' + (g > 1 ? ' (×' + g + ')' : '')}</td></tr>
      <tr><td>Index</td><td>${isAttn ? D.orig[i] : g > 1 ? D.orig[i] * g + '–' + (D.orig[i] * g + g - 1) : D.orig[i]}</td></tr>
      <tr><td>Params</td><td>${D.params[i].toLocaleString()}</td></tr>
      <tr><td>Status</td><td style="color:${kept ? 'var(--led-mint)' : 'var(--led-red)'}">${kept ? 'KEPT' : 'CUT'} at τ=${ui.tau.toFixed(2)}</td></tr>`;
    for (const m in D.scores) rows += `<tr><td>${{ wanda: 'Wanda', mag: 'Magnitude', grad: 'Taylor' }[m]}</td><td>${fmt(D.raw[m][i])} <span style="color:var(--dim)">L:${D.scores[m].layer_rank[i].toFixed(2)} G:${D.scores[m].global_score[i].toFixed(2)}</span></td></tr>`;
    if (D.overlay && !D.overlay.pruned[i]) rows += `<tr><td>Recovery</td><td>Δrank ${(D.overlay.delta[ui.metric][i] >= 0 ? '+' : '') + D.overlay.delta[ui.metric][i].toFixed(3)} · ×${D.overlay.stability[ui.metric][i].toFixed(2)}</td></tr>`;
    if (ui.cmp) rows += `<tr><td>Compare</td><td>${!target_a[i] ? 'neither' : cmpCat[i] > 0.5 ? 'only ' + esc(taskName(D)) : cmpCat[i] < -0.5 ? 'only ' + esc(taskName(B)) : 'shared'}</td></tr>`;
    let nb = '';
    for (let k = 0; k < Math.min(K, 5); k++) { const j = D.nbr[i * K + k]; nb += `<div><a data-j="${j}">${PV.particleId(D.layer[j], D.module[j], D.orig[j])}</a> <span style="color:var(--dim)">${D.sim[i * K + k].toFixed(2)}</span></div>`; }
    box.innerHTML = `<div class="p-head"><h2>Node Telemetry</h2><button class="xbtn" id="close-inspect" title="Close telemetry (Esc)">×</button></div>
      <div class="id">${PV.particleId(D.layer[i], D.module[i], D.orig[i])}</div><table>${rows}</table>
      <div class="nb">Co-activates with</div>${nb}
      <div class="nb">3-hop subcircuit</div><div>${tr.info.n} groups · ${tr.info.layers} layers · ${tr.info.islands} islands</div>
      <div><span style="color:var(--led-red)">${tr.info.cut} cut</span> · <span style="color:var(--led-mint)">${tr.info.n - tr.info.cut} kept</span></div>
      <div style="margin-top:5px"><a id="pullout">${tr.pullT ? '↩ Put subcircuit back' : '↗ Pull subcircuit out'}</a> <span style="color:var(--dim)">(P)</span></div>`;
    box.style.display = 'block';
    box.querySelectorAll('a[data-j]').forEach(a => a.onclick = () => select(+a.dataset.j));
    $('pullout').onclick = () => { setPull(!tr.pullT); select(ui.sel); };
    $('close-inspect').onclick = () => select(-1);
    syncSkeyCollision();
  }

  // ---------- Controls & Close/Reopen Wiring ----------
  const painters = [], paintSegs = () => painters.forEach(f => f());
  function seg(id, key, after) {
    const el = $(id);
    el.querySelectorAll('button').forEach(b => {
      if (id === 'metric' && !D.scores[b.dataset.v]) { b.disabled = true; b.title = 'Not in this run. Extract with with_grads: true.'; }
      b.onclick = () => { ui[key] = b.dataset.v; paint(); after(); };
    });
    const paint = () => el.querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset.v === ui[key]));
    paint(); painters.push(paint);
  }
  const rethink = () => { refreshStatic(); refreshThreshold(); if (ui.sel >= 0) select(ui.sel); };
  seg('metric', 'metric', rethink); seg('mode', 'mode', rethink);

  function setTau(t) {
    if (ui.overlay) return;
    ui.tau = Math.max(0, Math.min(1, Math.round(t * 1000) / 1000)); $('tau').value = ui.tau;
    refreshThreshold(); if (ui.sel >= 0) select(ui.sel);
  }
  $('tau').oninput = e => setTau(+e.target.value);
  const edge = $('edge');
  const edgeTau = e => { const r = edge.getBoundingClientRect(); setTau(1 - (e.clientY - r.top) / r.height); };
  edge.addEventListener('pointerdown', e => { edge.setPointerCapture(e.pointerId); edge.classList.add('on'); edgeTau(e); });
  edge.addEventListener('pointermove', e => { if (edge.classList.contains('on')) edgeTau(e); });
  edge.addEventListener('pointerup', () => edge.classList.remove('on'));

  function setZen(on) {
    ui.zen = on;
    syncPanels();
    flash(on ? 'Zen Mode: press Tab or H to restore UI' : 'UI restored');
  }
  $('mode-dot').onclick = () => setZen(!ui.zen);
  $('zen-exit').onclick = () => setZen(false);
  $('credits-btn').onclick = () => {
    const c = $('credits-card');
    const open = c.classList.toggle('closed');
    $('credits-btn').classList.toggle('on', !open);
  };
  $('close-credits').onclick = () => { $('credits-card').classList.add('closed'); $('credits-btn').classList.remove('on'); };
  $('guide-btn').onclick = () => { ui.guideOn = !ui.guideOn; lsSet('pv_guide', ui.guideOn ? '1' : '0'); syncPanels(); };
  $('close-guide').onclick = () => { ui.guideOn = false; lsSet('pv_guide', '0'); syncPanels(); };
  $('close-controls').onclick = () => { ui.closed.controls = true; syncPanels(); };
  $('reopen-controls').onclick = () => { ui.closed.controls = false; syncPanels(); };
  $('close-scrub').onclick = () => { ui.closed.scrub = true; syncPanels(); };
  $('reopen-scrub').onclick = () => { ui.closed.scrub = false; syncPanels(); };
  $('close-dissect-bar').onclick = () => { ui.closed.modebar = true; syncPanels(); };
  $('close-strands-bar').onclick = () => { ui.closed.modebar = true; syncPanels(); };
  $('reopen-modebar').onclick = () => { ui.closed.modebar = false; syncPanels(); };
  $('close-skey').onclick = () => setKey(false);
  $('close-jepa').onclick = () => { ui.closed.jepa = true; syncPanels(); };
  $('reopen-jepa').onclick = () => { ui.closed.jepa = false; syncPanels(); };

  $('colormode').onchange = e => { ui.colorMode = e.target.value; lsSet('pv_color', ui.colorMode); st.dirty = true; syncColorLegend(); flash('color by: ' + ui.colorMode); };
  $('viewtabs').querySelectorAll('button').forEach(b => { b.onclick = () => setView(+b.dataset.v); });
  $('dissect-mode').querySelectorAll('button').forEach(b => {
    b.onclick = () => {
      ui.dissectMode = b.dataset.m;
      $('dissect-mode').querySelectorAll('button').forEach(x => x.classList.toggle('on', x.dataset.m === ui.dissectMode));
      if (exT < 0.15) setExpand(0.85);
      syncSplitTags(); flash('dissect: ' + ui.dissectMode);
    };
  });
  $('dissect-sl').oninput = e => setExpand(+e.target.value);
  $('pulse-btn').onclick = triggerSweep;

  // View 3 Strands 3-Tier Architecture & Test Runner controls
  function setStrandsTier(t) {
    ui.strandsTier = t;
    $('strands-tier').querySelectorAll('button').forEach(x => x.classList.toggle('on', x.dataset.t === t));
    st.dirty = true; st.build = ui.paused ? 1.2 : 0.08;
    flash('strands architecture: ' + t.toUpperCase());
  }
  $('strands-tier').querySelectorAll('button').forEach(b => { b.onclick = () => setStrandsTier(b.dataset.t); });
  $('st-test-fwd').onclick = triggerStrandsForwardPass;
  $('st-test-stress').onclick = toggleStrandsStress;
  $('st-test-cmp').onclick = () => setCompare(!ui.cmpOn);

  // View 4 CleanJepa controls
  for (const id of ['jp-quant', 'jp-ctx', 'jp-scale', 'jp-ckpt']) $(id).onchange = refreshJepaUI;
  $('jp-copy').onclick = () => { navigator.clipboard && navigator.clipboard.writeText($('jp-cmd').textContent).then(() => flash('copied CleanJepa + prune-viz CLI')); };
  $('jp-load').onclick = () => $('jp-file').click();
  $('jp-file').onchange = async e => {
    const f = e.target.files && e.target.files[0]; if (!f) return;
    try {
      const parsed = PVA.parseCleanJepaHealth(JSON.parse(await f.text()));
      if (!parsed) { flash('unrecognized CleanJepa JSON (expected eval_health.py output)'); return; }
      ui.extJepa = parsed; refreshJepaUI(); flash('loaded CleanJepa report: ' + f.name);
    } catch { flash('could not parse JSON file'); }
  };

  // View 5 Anatomy controls
  $('an-cmp-metric').onchange = e => { ui.anCmpMetric = e.target.value; refreshAnatomyUI(); };
  document.querySelectorAll('[data-jump]').forEach(b => {
    b.onclick = () => { const tv = +b.dataset.jump; setView(tv); if (tv === 0) { ui.dissectMode = 'fan'; setExpand(0.8); } };
  });

  function setPaused(on) { ui.paused = on; $('pause').checked = on; flash(on ? 'paused (Space)' : 'running'); }
  function setOverlay(on) {
    if (!D.overlay) return;
    if (on) { ui.cmpOn = false; $('cmp').value = ''; syncCmpLegend(); }
    ui.overlay = on; $('overlay').checked = on;
    $('legend').style.display = on ? 'block' : 'none';
    $('ovratiorow').style.display = on ? 'flex' : 'none';
    $('tau').disabled = on;
    syncColorLegend(); rethink();
  }

  window.addEventListener('keydown', e => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key.toLowerCase(), step = e.shiftKey ? 0.05 : 0.01;
    const tag = e.target && e.target.tagName;
    if (k === 'tab') { e.preventDefault(); setZen(!ui.zen); return; }
    if (k !== 'escape' && (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || tag === 'BUTTON')) return;
    if (k >= '1' && k <= '5') setView(+k - 1);
    else if (k === 'h') setZen(!ui.zen);
    else if (k === 'e') { ui.closed.controls = !ui.closed.controls; syncPanels(); }
    else if (k === 'arrowup' || k === 'arrowright') setTau(ui.tau + step);
    else if (k === 'arrowdown' || k === 'arrowleft') setTau(ui.tau - step);
    else if (k === 'o') setOverlay(!ui.overlay);
    else if (k === 'v') setView(viewNow() + (e.shiftKey ? -1 : 1));
    else if (k === 'c') setCompare(!ui.cmpOn);
    else if (k === 'k') setKey(!st.key_on);
    else if (k === 'x') setExpand(exT > 0.05 ? 0 : 0.9);
    else if (k === ']') setExpand(exT + 0.1);
    else if (k === '[') setExpand(exT - 0.1);
    else if (k === 's') setShape(shape + (e.shiftKey ? -1 : 1));
    else if (k === 'm') { const ms = Object.keys(D.scores); ui.metric = ms[(ms.indexOf(ui.metric) + 1) % ms.length]; paintSegs(); rethink(); }
    else if (k === 'g') { ui.mode = ui.mode === 'layer_rank' ? 'global_score' : 'layer_rank'; paintSegs(); rethink(); }
    else if (k === ' ') setPaused(!ui.paused);
    else if (k === 'p' || k === 'enter') { setPull(!tr.pullT); if (ui.sel >= 0) select(ui.sel); }
    else if (k === 'escape') { if (tr.pullT) { setPull(false); select(ui.sel); } else select(-1); }
    else return;
    e.preventDefault();
  });

  $('pause').onchange = e => setPaused(e.target.checked);
  $('ov-ratio').onchange = e => { ui.ovRatio = e.target.checked; $('leg-up').textContent = ui.ovRatio ? 'score up' : 'rank up'; $('leg-dn').textContent = ui.ovRatio ? 'score down' : 'rank down'; rethink(); };
  $('attn-unlock').onchange = e => { ui.tauAttn = e.target.checked ? +$('tau-attn').value : null; refreshThreshold(); if (ui.sel >= 0) select(ui.sel); };
  $('tau-attn').oninput = e => { if (ui.overlay) return; ui.tauAttn = +e.target.value; refreshThreshold(); if (ui.sel >= 0) select(ui.sel); };
  $('spick').value = ui.stPick;
  $('spick').onchange = e => { ui.stPick = e.target.value; st.dirty = true; };
  $('skey-chk').onchange = e => setKey(e.target.checked);
  $('soft').oninput = refreshThreshold;
  $('view').onchange = e => setView(+e.target.value);
  $('cmp').onchange = e => loadCompare(e.target.value);
  $('task').onchange = async e => {
    const ok = await switchTaskInPlace(e.target.value);
    if (!ok) { const q = new URLSearchParams(location.search); q.set('bundle', e.target.value); if (q.get('cmp') === e.target.value) q.delete('cmp'); location.search = q.toString(); }
  };
  fetch('bundles.json', { cache: 'no-store' }).then(r => r.json()).then(rows => {
    ui.availBundles = rows || [];
    const here = Q.get('bundle') || 'viewer_bundle.json', same = rows.filter(r => r.model === man.model_id && r.particles === N);
    $('task').innerHTML = rows.map(r => `<option value="${esc(r.file)}">${esc(r.task)} (${esc(r.file)})</option>`).join(''); $('task').value = here;
    $('cmp').innerHTML = '<option value="">none</option>' + same.filter(r => r.file !== here).map(r => `<option value="${esc(r.file)}">${esc(r.task)}</option>`).join('');
    if (Q.get('cmp')) loadCompare(Q.get('cmp'));
  }).catch(() => { $('task').parentElement.style.display = $('cmp').parentElement.style.display = 'none'; });
  $('expand').oninput = e => setExpand(+e.target.value);
  $('shape').onchange = e => setShape(+e.target.value);
  $('shape').innerHTML = SHAPES.map((n, i) => `<option value="${i}">${n}</option>`).join(''); $('shape').value = shape;
  $('floor').oninput = e => { ui.floor = +e.target.value; refreshThreshold(); if (ui.sel >= 0) select(ui.sel); };
  if (D.overlay) {
    $('ovrow').style.display = 'flex'; $('overlay').checked = ui.overlay;
    $('overlay').onchange = e => setOverlay(e.target.checked);
    $('legend').style.display = ui.overlay ? 'block' : 'none';
    $('ovratiorow').style.display = ui.overlay ? 'flex' : 'none';
    $('tau').disabled = ui.overlay;
  }
  const goal = defaults.target_sparsity;
  if (goal == null) $('snap').style.display = 'none';
  else {
    $('snap').textContent = 'Snap to ' + Math.round(goal * 100) + '% target';
    $('snap').onclick = () => {
      let lo = 0, hi = 1;
      for (let i = 0; i < 22; i++) { const mid = (lo + hi) / 2; if (reduction(mid) < goal) lo = mid; else hi = mid; }
      setTau(hi);
      const got = reduction(ui.tau);
      if (got < goal - 0.005) $('floornote').textContent = 'capped at ' + (got * 100).toFixed(1) + '% by safety floor';
    };
  }
  $('export').onclick = () => {
    const km = PV.keepMask(D, ui.metric, ui.mode, ui.tau, ui.floor, ui.tauAttn);
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([JSON.stringify(km, null, 1)], { type: 'application/json' }));
    a.download = 'keep_mask.json'; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };

  const shortModel = (man.model_id || '').split('/').pop();
  $('brand-pill').innerHTML = `<b>${esc(shortModel)}</b> · ${esc(taskName(D))} · ${(man.total_params / 1e6).toFixed(0)}M`;
  $('title').textContent = man.model_id + ' · ' + taskName(D) + ' · ' + (man.total_params / 1e6).toFixed(0) + 'M params' + (floatOK ? '' : ' (8-bit)');
  $('msg').style.display = 'none';

  // ---------- Physics & Curl Flow ----------
  const turn = new Float64Array(D.islandRing ? D.islandRing.length : 0);
  const rate = Float64Array.from(turn, (_, c) => (c % 2 ? -1 : 1) * (0.032 + 0.068 * ((c * 0.6180339887) % 1)));
  function spinIslands(dt) {
    if (!D.island) return;
    for (let c = 0; c < turn.length; c++) turn[c] += rate[c] * dt;
    for (let i = 0; i < N; i++) {
      const c = D.island[i], co = Math.cos(turn[c]), si = Math.sin(turn[c]), x = D.home[i * 3] - S.cx[i], y = D.home[i * 3 + 1] - S.cy[i];
      S.p0[i * 3] = S.cx[i] + co * x - si * y; S.p0[i * 3 + 1] = S.cy[i] + si * x + co * y;
    }
  }
  function physics(steps) {
    const cohesion = $('cohesion').checked;
    for (let s = 0; s < steps; s++) {
      for (let i = 0; i < N; i++) S.a[i] += (target_a[i] - S.a[i]) * 0.12;
      PV.simStep(S, ui.overlay ? 0.4 : ui.tau, tick++, cohesion, P);
    }
  }
  const FG = 80, fU = new Float32Array(FG * FG), fV = new Float32Array(FG * FG), dU = new Float32Array(FG * FG), dV = new Float32Array(FG * FG), dW = new Float32Array(FG * FG);
  let bx0 = 1e9, by0 = 1e9, bx1 = -1e9, by1 = -1e9;
  for (let i = 0; i < N; i++) { const x = D.home[i * 3], y = D.home[i * 3 + 1]; if (x < bx0) bx0 = x; if (x > bx1) bx1 = x; if (y < by0) by0 = y; if (y > by1) by1 = y; }
  bx0 -= 0.5; by0 -= 0.5; bx1 += 0.5; by1 += 0.5;
  const fsx = (FG - 1) / (bx1 - bx0), fsy = (FG - 1) / (by1 - by0);
  let flowT = 0, simDt = 0;
  function flow(dt) {
    flowT += dt; dU.fill(0); dV.fill(0); dW.fill(0);
    const p = S.p, v = S.v;
    for (let i = 0; i < N; i++) {
      const gx = Math.max(0, Math.min(FG - 1, Math.round((p[i * 3] - bx0) * fsx))), gy = Math.max(0, Math.min(FG - 1, Math.round((p[i * 3 + 1] - by0) * fsy))), c = gy * FG + gx;
      dU[c] += v[i * 3]; dV[c] += v[i * 3 + 1]; dW[c] += 1;
    }
    for (let c = 0; c < FG * FG; c++) { const w = dW[c] / (dW[c] + 2); fU[c] += 0.25 * (dU[c] / (dW[c] + 1e-9) * w - fU[c]); fV[c] += 0.25 * (dV[c] / (dW[c] + 1e-9) * w - fV[c]); }
    for (const f of [fU, fV]) {
      for (let y = 1; y < FG - 1; y++) for (let x = 1; x < FG - 1; x++) { const c = y * FG + x; dU[c] = 0.4 * f[c] + 0.15 * (f[c - 1] + f[c + 1] + f[c - FG] + f[c + FG]); }
      for (let y = 1; y < FG - 1; y++) for (let x = 1; x < FG - 1; x++) { const c = y * FG + x; f[c] = dU[c]; }
    }
    const t = flowT, A = 0.10;
    for (let i = 0; i < N; i++) {
      const x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2];
      const fx = Math.max(0, Math.min(FG - 1.001, (x - bx0) * fsx)), fy = Math.max(0, Math.min(FG - 1.001, (y - by0) * fsy));
      const ix = fx | 0, iy = fy | 0, tx = fx - ix, ty = fy - iy, c = iy * FG + ix;
      let u = (fU[c] * (1 - tx) + fU[c + 1] * tx) * (1 - ty) + (fU[c + FG] * (1 - tx) + fU[c + FG + 1] * tx) * ty;
      let w = (fV[c] * (1 - tx) + fV[c + 1] * tx) * (1 - ty) + (fV[c + FG] * (1 - tx) + fV[c + FG + 1] * tx) * ty;
      const a1 = 2.3 * x + 1.1 * y + 0.21 * t + 0.6 * z, a2 = -1.7 * x + 3.9 * y - 0.17 * t + 0.4 * z, a3 = 6.1 * x + 4.3 * y + 0.29 * t - 0.5 * z;
      const c1 = Math.cos(a1), c2 = Math.cos(a2), c3 = 0.45 * Math.cos(a3);
      u = 0.9 * u + A * (1.1 * c1 + 3.9 * c2 + 4.3 * c3) / 3;
      w = 0.9 * w - A * (2.3 * c1 - 1.7 * c2 + 6.1 * c3) / 3;
      const mob = 1 - 0.76 * S.a[i] * score[i];
      p[i * 3] += dt * u * mob; p[i * 3 + 1] += dt * w * mob;
    }
  }
  function advance(steps, moving) { physics(steps); simDt = steps * P.dt; if (moving) flow(simDt); }
  function quad(prog, dst, w, h) { gl.bindFramebuffer(gl.FRAMEBUFFER, dst); gl.viewport(0, 0, w, h); gl.useProgram(prog.p); gl.drawArrays(gl.TRIANGLES, 0, 3); }

  let tick = 0, flip = 0, frames = 0, fps = 0, sps = 0, stepsDone = 0, lastStat = performance.now(), lastT = performance.now();
  const mark = new Float32Array(3 * (2 * TRACE_MAX + 1)), sheetFrames = new Float32Array(D.nLayers * 24);
  const calls = Array.from({ length: 6 }, () => { const el = document.createElement('div'); el.className = 'call'; el.style.display = 'none'; document.body.appendChild(el); return el; });
  const labels = Array.from({ length: D.nLayers }, (_, l) => { const el = document.createElement('div'); el.className = 'lay'; el.textContent = 'L' + l; el.style.display = 'none'; document.body.appendChild(el); return el; });
  const slabs = Array.from({ length: D.nLayers }, () => { const el = document.createElement('div'); el.className = 'slay'; el.style.display = 'none'; document.body.appendChild(el); return el; });
  const projOut = [0, 0, 0];
  function project(x, y, z) {
    const cw = VP[3] * x + VP[7] * y + VP[11] * z + VP[15];
    if (cw <= 0) return null;
    projOut[0] = ((VP[0] * x + VP[4] * y + VP[8] * z + VP[12]) / cw * 0.5 + 0.5) * canvas.clientWidth;
    projOut[1] = (0.5 - (VP[1] * x + VP[5] * y + VP[9] * z + VP[13]) / cw * 0.5) * canvas.clientHeight;
    projOut[2] = cw;
    return projOut;
  }

  let sub = 2, drawn = false;
  const traceTmp = [0, 0, 0];

  function frame(now) {
    const dtReal = Math.min(0.05, (now - lastT) / 1000); lastT = now;
    vm += (vmT - vm) * Math.min(1, dtReal * 2.6); if (Math.abs(vmT - vm) < 1e-3) vm = vmT;
    sm += (smT - sm) * Math.min(1, dtReal * 2.6); if (Math.abs(smT - sm) < 1e-3) sm = smT;
    jm += (jmT - jm) * Math.min(1, dtReal * 2.6); if (Math.abs(jmT - jm) < 1e-3) jm = jmT;

    if (sweep.on) {
      sweep.phase += dtReal * 0.42;
      if (sweep.phase > 1.38) {
        sweep.on = false;
        $('pulse-btn').classList.remove('running');
        $('pulse-btn').textContent = '▶ Test Sweep';
      }
    }
    if (st.pulseOn) {
      st.pulseY += dtReal * 1.15;
      if (st.pulseY > ST_TOP + 0.65) {
        st.pulseOn = false;
        $('st-test-fwd').classList.remove('running');
        $('st-test-fwd').textContent = '▶ Forward Pass';
      }
    }
    if (st.stressOn) {
      st.stressT += dtReal * 0.32;
      if (st.stressT >= 2.0) {
        st.stressOn = false;
        setTau(st.stressOrigTau);
        $('st-test-stress').classList.remove('running');
        $('st-test-stress').textContent = '▶ Stress Sweep';
      } else {
        const tri = st.stressT <= 1.0 ? st.stressT : (2.0 - st.stressT);
        setTau(tri * 0.72);
      }
    }

    if (!ui.paused && activeView !== 4) {
      if (smT) st.build = Math.min(1.2, st.build + dtReal / 8.5);
      if ($('spin').checked) {
        if (smT || jmT) cam.turn += dtReal;
        cam.sway += dtReal; spinIslands(dtReal);
      }
      const t0 = performance.now(); advance(sub, $('spin').checked); stepsDone += sub;
      const cost = (performance.now() - t0) / sub; sub = cost > 6.5 ? 1 : cost < 4.5 ? 2 : sub;
    } else simDt = 0;

    tr.t += dtReal * 2.4; tr.pull += (tr.pullT - tr.pull) * Math.min(1, dtReal * 3); if (Math.abs(tr.pullT - tr.pull) < 1e-3) tr.pull = tr.pullT;
    tr.focus += ((ui.sel < 0 ? 0 : 0.55 + 0.4 * tr.pull) - tr.focus) * Math.min(1, dtReal * 4);
    for (const j of tr.list) lit[j] += ((tr.hop[j] <= tr.t ? 1 : 0) - lit[j]) * 0.18;
    const prevEx = ex;
    ex += (exT - ex) * Math.min(1, dtReal * 3.8); if (Math.abs(exT - ex) < 1e-4) ex = exT;
    if (Math.abs(ex - prevEx) > 0.004 && activeView === 0 && ui.dissectMode === 'split') syncSplitTags();

    draw();
    frames++;
    if (now - lastStat > 500) {
      fps = frames * 1000 / (now - lastStat); sps = stepsDone * 1000 / (now - lastStat); frames = 0; stepsDone = 0; lastStat = now;
      $('hud').innerHTML = `zoom=${(cam.base / cam.dist).toFixed(1)}x  pop=${N.toLocaleString()}  kept=<b>${ui.kept.toLocaleString()}</b>  cut=<b>-${(ui.red * 100).toFixed(1)}%</b>  τ=${ui.overlay ? 'after' : ui.tau.toFixed(2)}  ${ui.paused ? 'paused' : sps.toFixed(0) + ' steps/s'}  ${fps.toFixed(0)} fps`;
    }
    requestAnimationFrame(frame);
  }

  function draw() {
    resize();
    if (smT && st.dirty) buildStrands();
    if (jmT && jp.dirty) buildJepaManifold();
    updateCamera();
    if (tr.list.length) {
      tr.c[0] = tr.c[1] = tr.c[2] = 0;
      for (const j of tr.list) { worldBase(j, traceTmp, 0); tr.c[0] += traceTmp[0] / tr.list.length; tr.c[1] += traceTmp[1] / tr.list.length; tr.c[2] += traceTmp[2] / tr.list.length; }
    }
    const invDt = simDt > 0 ? 1 / simDt : 0;
    for (let i = 0; i < N; i++) {
      const o = i * DS, px = dyn[o], py = dyn[o + 1], pz = dyn[o + 2];
      world(i, dyn, o); dyn[o + 3] = S.a[i]; dyn[o + 7] = lit[i] + 2 * st.feat[i] + 4 * keptMask[i];
      if (invDt > 0 && drawn) {
        dyn[o + 4] += 0.3 * ((dyn[o] - px) * invDt - dyn[o + 4]);
        dyn[o + 5] += 0.3 * ((dyn[o + 1] - py) * invDt - dyn[o + 5]);
        dyn[o + 6] += 0.3 * ((dyn[o + 2] - pz) * invDt - dyn[o + 6]);
      }
    }
    drawn = true;
    gl.bindBuffer(gl.ARRAY_BUFFER, dynBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, dyn);

    const src = acc[flip], dst = acc[flip ^= 1];
    gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, src.tex);
    gl.useProgram(fadeProg.p); gl.uniform1i(fadeProg.u.uTex, 0);
    // ANTI-SMEAR FIX: Trails ONLY in View 1 when user enables it AND camera is stationary! Zero light carry-over on orbit/zoom or in Sheets/Strands/JEPA!
    const rawTrail = activeView === 0 ? Math.min(0.72, +$('trails').value) : 0.0;
    const decay = camMotionCooldown > 0 ? 0.0 : rawTrail;
    gl.uniform1f(fadeProg.u.uDecay, decay);
    quad(fadeProg, dst.fbo, W, H);
    gl.clear(gl.DEPTH_BUFFER_BIT);

    const colorIdx = Math.max(0, COLOR_MODES.indexOf(ui.colorMode));
    const splitScale = (activeView === 0 && ui.dissectMode === 'split') ? (1 - 0.78 * ex) : 1;
    const lineAmt = (0.42 + 2.4 * ex + (sweep.on ? 1.4 : 0)) * splitScale * (1 - 0.85 * tr.focus) * (1 - sm);
    if ($('filaments').checked && lineAmt > 0.01) {
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); gl.bindVertexArray(vao);
      const gain = (1 - decay * 0.85) * 0.48 * Math.min(1.4, Math.max(0.35, Math.sqrt(30000 / N)));
      const lu = lineProg.u; gl.useProgram(lineProg.p);
      gl.uniformMatrix4fv(lu.uVP, false, VP);
      gl.uniform1f(lu.uOverlay, ui.cmpOn ? 2 : ui.overlay ? 1 : 0);
      gl.uniform1f(lu.uGain, gain); gl.uniform1f(lu.uLine, 0.12 * lineAmt);
      gl.uniform1f(lu.uSweep, sweep.phase); gl.uniform1f(lu.uSweepOn, sweep.on ? 1 : 0);
      gl.uniform1f(lu.uDissect, ex); gl.uniform1i(lu.uColorMode, colorIdx);
      gl.drawElements(gl.LINES, edges.length, gl.UNSIGNED_INT, 0);
      gl.disable(gl.BLEND);
    }

    const psize = +$('psize').value;
    const stPulseFrac = Math.max(0, Math.min(1, (st.pulseY - ST_BOT) / (ST_TOP - ST_BOT)));
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); gl.bindVertexArray(grainVao);
    const gu = grainProg.u; gl.useProgram(grainProg.p); gl.uniformMatrix4fv(gu.uVP, false, VP);
    gl.uniform1f(gu.uScale, H * 0.00255); gl.uniform1f(gu.uTime, flowT);
    gl.uniform1f(gu.uSpread, +$('grain').value); gl.uniform1f(gu.uMotes, MOTES);
    gl.uniform1f(gu.uOverlay, ui.cmpOn ? 2 : ui.overlay ? 1 : 0);
    gl.uniform1f(gu.uBase, cam.base * (1 + PULL * ex)); gl.uniform1f(gu.uDist, viewDist());
    gl.uniform1f(gu.uFocus, tr.focus); gl.uniform1i(gu.uShape, shape); gl.uniform1i(gu.uColorMode, colorIdx);
    gl.uniform1f(gu.uSize, psize); gl.uniform1f(gu.uAspect, W / H);
    gl.uniform1f(gu.uFog, 0.48 / (1 + 5 * vm) * (1 - sm)); gl.uniform1f(gu.uStrand, sm);
    gl.uniform1f(gu.uSFog, SFOG); gl.uniform1f(gu.uFlat, Math.max(vm, sm, jm));
    gl.uniform1f(gu.uSweep, sweep.phase); gl.uniform1f(gu.uSweepOn, sweep.on ? 1 : 0);
    gl.uniform1f(gu.uDissect, activeView === 0 ? ex : 0); gl.uniform1f(gu.uJepa, jm);
    gl.uniform1f(gu.uStPulse, stPulseFrac); gl.uniform1f(gu.uStPulseOn, st.pulseOn ? 1 : 0);
    gl.drawArraysInstanced(gl.POINTS, 0, MOTES, N);

    // View 3 Strands: OPAQUE CUBE CORES FIRST (true physical depth occlusion when strands pass behind cubes!), then edges, then high-fi strands!
    if (sm > 0.45) {
      const dim = Math.min(1, (sm - 0.45) / 0.45) * (1 - 0.8 * tr.focus);
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const skelVal = +$('skel').value;
      gl.enable(gl.DEPTH_TEST); gl.depthMask(true); gl.disable(gl.BLEND);

      gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1.0, 1.0);
      gl.bindVertexArray(cubeCoreVao);
      const cu = cubeCoreProg.u; gl.useProgram(cubeCoreProg.p);
      gl.uniformMatrix4fv(cu.uVP, false, VP); gl.uniform1f(cu.uBuild, st.build); gl.uniform1f(cu.uDim, dim);
      gl.uniform1f(cu.uCubeScale, psize); gl.uniform1f(cu.uPulseY, st.pulseY); gl.uniform1f(cu.uPulseOn, st.pulseOn ? 1 : 0);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, st.nCubes);
      gl.disable(gl.POLYGON_OFFSET_FILL);

      gl.bindVertexArray(cubeEdgeVao);
      const eu = cubeEdgeProg.u; gl.useProgram(cubeEdgeProg.p);
      gl.uniformMatrix4fv(eu.uVP, false, VP); gl.uniform1f(eu.uBuild, st.build); gl.uniform1f(eu.uDim, dim);
      gl.uniform1f(eu.uDist, viewDist()); gl.uniform1f(eu.uSFog, SFOG); gl.uniform1f(eu.uCubeScale, psize);
      gl.uniform1f(eu.uPulseY, st.pulseY); gl.uniform1f(eu.uPulseOn, st.pulseOn ? 1 : 0);
      gl.drawArraysInstanced(gl.LINES, 0, 24, st.nCubes);

      gl.bindVertexArray(strandVao);
      const su = strandProg.u; gl.useProgram(strandProg.p);
      gl.uniformMatrix4fv(su.uVP, false, VP); gl.uniform1f(su.uBuild, st.build); gl.uniform1f(su.uDim, dim);
      gl.uniform2f(su.uRes, W, H); gl.uniform1f(su.uDist, viewDist()); gl.uniform1f(su.uPx, dpr); gl.uniform1f(su.uSFog, SFOG);
      gl.uniform1f(su.uPulseY, st.pulseY); gl.uniform1f(su.uPulseOn, st.pulseOn ? 1 : 0); gl.uniform1f(su.uSkel, skelVal);
      gl.uniform1f(su.uTime, flowT);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, st.nSeg);
    }

    if (jm > 0.45 && jp.nSeg > 0) {
      const dim = Math.min(1, (jm - 0.45) / 0.45), dpr = Math.min(window.devicePixelRatio || 1, 2);
      gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND);
      gl.bindVertexArray(jepaStrandVao);
      const su = strandProg.u; gl.useProgram(strandProg.p);
      gl.uniformMatrix4fv(su.uVP, false, VP); gl.uniform1f(su.uBuild, 2.0); gl.uniform1f(su.uDim, dim);
      gl.uniform2f(su.uRes, W, H); gl.uniform1f(su.uDist, viewDist()); gl.uniform1f(su.uPx, dpr); gl.uniform1f(su.uSFog, 0.25);
      gl.uniform1f(su.uPulseY, 0); gl.uniform1f(su.uPulseOn, 0); gl.uniform1f(su.uSkel, 1);
      gl.uniform1f(su.uTime, flowT);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, jp.nSeg);
    }

    let ci = 0;
    for (const name in st.anchors) {
      const el = calls[ci++], a = st.anchors[name], q = sm > 0.65 ? project(a[0], a[1], a[2]) : null;
      if (!q || activeView === 4) { el.style.display = 'none'; continue; }
      el.style.display = 'block'; el.textContent = name; el.style.opacity = st.build >= (a[3] || 0) ? 1 : 0;
      el.style.left = q[0] + 'px'; el.style.top = q[1] + 'px';
    }
    for (; ci < calls.length; ci++) calls[ci].style.display = 'none';

    let lk = 0, lx = 1e9;
    if (sm > 0.65) for (let k = 0; k < 4; k++) { const r = stExt * taperOf(0), q = project(k === 0 || k === 3 ? -r : r, layY(0), k < 2 ? -r : r); if (q && q[0] < lx) { lx = q[0]; lk = k; } }
    const slabMinX = (!ui.zen && !ui.closed.controls) ? 330 : 96;
    for (let l = 0; l < D.nLayers; l++) {
      const el = slabs[l], r = stExt * taperOf(l);
      const q = (sm > 0.65 && activeView === 2 && ui.strandsTier !== 'field') ? project(lk === 0 || lk === 3 ? -r : r, layY(l), lk < 2 ? -r : r) : null;
      if (!q || q[0] < slabMinX) { el.style.display = 'none'; continue; }
      el.style.display = 'flex'; el.style.opacity = st.build >= bornAt(l) ? Math.max(0.45, Math.min(1, viewDist() / q[2])) : 0;
      el.style.left = q[0] + 'px'; el.style.top = q[1] + 'px';
    }

    gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
    if (vm > 0.02) {
      let o = 0;
      for (let l = 0; l < D.nLayers; l++) {
        const x = layerX(l) * vm;
        for (const [y, z] of [[-1, -1], [1, -1], [1, -1], [1, 1], [1, 1], [-1, 1], [-1, 1], [-1, -1]]) {
          sheetFrames[o++] = x; sheetFrames[o++] = y * 0.96; sheetFrames[o++] = z * 0.96;
        }
      }
      gl.bindVertexArray(markVao); gl.bindBuffer(gl.ARRAY_BUFFER, markBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, sheetFrames);
      gl.useProgram(markProg.p); gl.uniformMatrix4fv(markProg.u.uVP, false, VP);
      const fv = 0.11 * vm * (1 - 0.6 * tr.focus); gl.uniform3f(markProg.u.uCol, fv * 0.7, fv * 1.15, fv * 1.6); gl.uniform1f(markProg.u.uSize, 1); gl.drawArrays(gl.LINES, 0, D.nLayers * 8);
    }
    for (let l = 0; l < D.nLayers; l++) {
      const el = labels[l], onFloor = sm > 0.65 && activeView === 2, f = floorC(l);
      const isF = ui.strandsTier === 'field';
      const fcS = isF ? FIELD_C : FC;
      el.textContent = isF ? ('L-' + String(l).padStart(2, '0')) : ('L' + l);
      el.style.color = isF ? '#9be8c2' : '';
      const q = (vm >= 0.5 && activeView === 1) ? project(layerX(l), 1.04, -0.96) : onFloor ? project(f[0] + fcS + (isF ? 0.34 : 0.06), f[1], f[2] + (isF ? 0 : fcS * 0.7)) : null;
      if (!q) { el.style.display = 'none'; continue; }
      el.style.display = 'block'; el.style.opacity = onFloor ? (isF ? 0.92 : 0.78) : (vm - 0.5) * 2;
      el.style.left = q[0] + 'px'; el.style.top = q[1] + 'px';
    }

    if (ui.sel >= 0 && activeView !== 4) {
      // HIGH-FIDELITY 3-HOP CONNECTION TRAILS: narrow luminous core + soft halo + layer gradient + travelling signal packet!
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const layCol = id => {
        if (D.module[id] === 1) return [1.0, 0.62, 0.16];
        const f = lfrac(D.layer[id]);
        return f < 0.5 ? [0.14 + 0.20 * f * 2, 0.88 + 0.12 * f * 2, 1.0 - 0.36 * f * 2] : [0.34 + 0.64 * (f - 0.5) * 2, 1.0 - 0.56 * (f - 0.5) * 2, 0.64 + 0.34 * (f - 0.5) * 2];
      };
      const tmpA = [0, 0, 0], tmpB = [0, 0, 0];
      let ne = 0;
      for (let e = 0; e < tr.edges.length && ne < TRACE_MAX * 2; e += 2) {
        const ia = tr.edges[e], ib = tr.edges[e + 1];
        const hopBirth = Math.max(0, tr.hop[ib] - 1);
        if (hopBirth > tr.t) continue;
        world(ia, tmpA, 0); world(ib, tmpB, 0);
        const cA = layCol(ia), cB = layCol(ib);
        const o = ne * TRACE_SEG;
        traceTubeData[o] = tmpA[0]; traceTubeData[o + 1] = tmpA[1]; traceTubeData[o + 2] = tmpA[2];
        traceTubeData[o + 3] = tmpB[0]; traceTubeData[o + 4] = tmpB[1]; traceTubeData[o + 5] = tmpB[2];
        traceTubeData[o + 6] = cA[0]; traceTubeData[o + 7] = cA[1]; traceTubeData[o + 8] = cA[2];
        traceTubeData[o + 9] = cB[0]; traceTubeData[o + 10] = cB[1]; traceTubeData[o + 11] = cB[2];
        traceTubeData[o + 12] = hopBirth; traceTubeData[o + 13] = ((ia * 0.6180339 + ib * 0.381966) % 1);
        ne++;
      }
      if (ne > 0) {
        gl.enable(gl.DEPTH_TEST); gl.depthMask(false); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
        gl.bindVertexArray(traceTubeVao); gl.bindBuffer(gl.ARRAY_BUFFER, traceTubeBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, traceTubeData.subarray(0, ne * TRACE_SEG));
        const tu = traceTubeProg.u; gl.useProgram(traceTubeProg.p);
        gl.uniformMatrix4fv(tu.uVP, false, VP); gl.uniform2f(tu.uRes, W, H);
        gl.uniform1f(tu.uTime, flowT); gl.uniform1f(tu.uTraceT, tr.t); gl.uniform1f(tu.uPx, dpr); gl.uniform1f(tu.uPull, tr.pull);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, ne);
        gl.depthMask(true); gl.disable(gl.DEPTH_TEST);
      }
      world(ui.sel, mark, 0);
      gl.bindVertexArray(markVao); gl.bindBuffer(gl.ARRAY_BUFFER, markBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, mark, 0, 3);
      gl.useProgram(markProg.p); gl.uniformMatrix4fv(markProg.u.uVP, false, VP);
      gl.uniform3f(markProg.u.uCol, 0.45, 1.35, 0.92); gl.uniform1f(markProg.u.uSize, 26 * dpr); gl.drawArrays(gl.POINTS, 0, 1);
    }

    gl.bindVertexArray(null); gl.disable(gl.BLEND);
    gl.bindTexture(gl.TEXTURE_2D, dst.tex);
    gl.useProgram(bloomPrepProg.p); gl.uniform1i(bloomPrepProg.u.uTex, 0); gl.uniform1f(bloomPrepProg.u.uKnee, 0.38);
    quad(bloomPrepProg, bl[0].fbo, bl[0].w, bl[0].h);
    gl.useProgram(blurProg.p); gl.uniform1i(blurProg.u.uTex, 0);
    for (let pass = 0; pass < 2; pass++) {
      gl.bindTexture(gl.TEXTURE_2D, bl[0].tex); gl.uniform2f(blurProg.u.uDir, (1 + pass) / bl[0].w, 0); quad(blurProg, bl[1].fbo, bl[1].w, bl[1].h);
      gl.bindTexture(gl.TEXTURE_2D, bl[1].tex); gl.uniform2f(blurProg.u.uDir, 0, (1 + pass) / bl[0].h); quad(blurProg, bl[0].fbo, bl[0].w, bl[0].h);
    }
    gl.useProgram(finalProg.p);
    gl.uniform1i(finalProg.u.uTex, 0); gl.uniform1i(finalProg.u.uBloom, 1);
    gl.uniform1f(finalProg.u.uGlow, +$('glow').value * 0.24 * (1 - 0.45 * sm));
    gl.uniform1f(finalProg.u.uChroma, +$('chroma').value * (0.40 + 0.85 * sm));
    gl.uniform2f(finalProg.u.uTexel, 1 / W, 1 / H);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, bl[0].tex);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, dst.tex);
    quad(finalProg, null, W, H);
  }

  // ---------- Init ----------
  resize(); refreshStatic(); refreshThreshold(); syncColorLegend();
  if (Q.has('zoom')) cam.dist = cam.base / +Q.get('zoom');
  if (Q.has('yaw')) cam.yaw = +Q.get('yaw');
  if (Q.has('pitch')) cam.pitch = +Q.get('pitch');
  $('strands-tier').querySelectorAll('button').forEach(x => x.classList.toggle('on', x.dataset.t === ui.strandsTier));
  setView(activeView);
  if (activeView === 2) { sm = 1; st.build = Q.has('build') ? +Q.get('build') : 1.2; setKey(!Q.has('nokey')); }
  if (activeView === 1) vm = 1;
  if (activeView === 3) jm = 1;
  if (Q.has('shape')) { shape = +Q.get('shape'); $('shape').value = shape; }
  if (Q.has('ex')) { setExpand(+Q.get('ex')); ex = exT; }
  $('dissect-mode').querySelectorAll('button').forEach(x => x.classList.toggle('on', x.dataset.m === ui.dissectMode));
  syncSplitTags();
  if (Q.has('warm')) {
    for (let i = 0; i < N; i++) S.a[i] = target_a[i];
    physics(+Q.get('warm'));
    for (let i = 0; i < 40; i++) { if (!Q.has('nospin')) spinIslands(0.016); advance(1, !Q.has('nospin')); draw(); }
  }
  if (Q.has('sel')) { select(+Q.get('sel')); tr.t = 9; for (const j of tr.list) lit[j] = 1; tr.focus = 0.55; if (Q.has('pull')) { tr.pullT = tr.pull = 1; tr.focus = 0.95; select(ui.sel); } }
  if (Q.has('keys')) for (const ch of Q.get('keys')) window.dispatchEvent(new KeyboardEvent('keydown', { key: ch === '^' ? 'ArrowUp' : ch }));
  const taskCache = new Map();
  taskCache.set(Q.get('bundle') || 'viewer_bundle.json', { scores: D.scores, raw: D.raw, manifest: D.manifest, hue: D.hue, overlay: D.overlay });
  async function switchTaskInPlace(file) {
    if (!file) return false;
    let entry = taskCache.get(file);
    if (!entry) {
      const resp = await fetch(file, { cache: 'no-store' });
      if (!resp.ok) return false;
      const d = PV.decode(await resp.json());
      if (d.n !== N || d.manifest.model_id !== man.model_id) return false;
      entry = { scores: d.scores, raw: d.raw, manifest: d.manifest, hue: d.hue, overlay: d.overlay };
      taskCache.set(file, entry);
    }
    D.scores = entry.scores; D.raw = entry.raw; D.manifest = entry.manifest; D.hue = entry.hue; D.overlay = entry.overlay;
    if (!D.scores[ui.metric]) ui.metric = Object.keys(D.scores)[0];
    $('task').value = file;
    const smod = (D.manifest.model_id || '').split('/').pop();
    $('brand-pill').innerHTML = `<b>${esc(smod)}</b> · ${esc(taskName(D))} · ${(D.manifest.total_params / 1e6).toFixed(0)}M`;
    $('title').textContent = D.manifest.model_id + ' · ' + taskName(D) + ' · ' + (D.manifest.total_params / 1e6).toFixed(0) + 'M params' + (floatOK ? '' : ' (8-bit)');
    st.key = ''; st.dirty = true; jp.dirty = true; lastBreakdown = null; lastJepa = null;
    refreshStatic(); refreshThreshold(); if (ui.sel >= 0) select(ui.sel);
    flash('task: ' + taskName(D));
    return true;
  }

  function getHeroLandmarks() {
    const out = { field: {} };
    if (st.canopyCurves && st.canopyCurves.length) {
      // Pick the cleanest active outer canopy curve with an illuminated hub & child cube beneath it
      const c = st.canopyCurves.find(x => x.on && x.hub && x.hub.pick && x.hub.pick.length) || st.canopyCurves[0];
      const h = c.hub;
      let cubePos = h ? [...h.p] : [...c.elbow];
      if (h && h.pick && h.pick.length) {
        const cid = h.pick[0];
        cubePos = [st.pos[cid * 3], st.pos[cid * 3 + 1], st.pos[cid * 3 + 2]];
      }
      out.canopy = { apex: c.apex, ctrl: c.ctrl, elbow: c.elbow, dropEnd: c.dropEnd, ang: c.ang, hubPos: h ? [...h.p] : [...c.ctrl], cubePos };
    }
    for (const l of [0, 8, 12, 15, 19, 20, 21, 23]) {
      const fc = [((FIELD_ROWS - 1) / 2 - ((l / FIELD_COLS) | 0)) * FIELD_P, ST_FLOOR, ((FIELD_COLS - 1) / 2 - (l % FIELD_COLS)) * FIELD_P];
      out.field['L' + l] = fc;
    }
    return out;
  }

  window.PVAPP = {
    D, S, ui, cam, st, tr,
    setView, setStrandsTier, setTau, setExpand, setZen, setKey, setCompare, loadCompare,
    select, setShape, setPull, syncPanels, switchTaskInPlace, getHeroLandmarks,
    setFloor: v => { ui.floor = Math.max(0, Math.min(1, v)); $('floor').value = ui.floor; refreshThreshold(); if (ui.sel >= 0) select(ui.sel); },
    setModebarPeek: on => { $('dissect-bar').classList.toggle('peek', !!on); $('strands-bar').classList.toggle('peek', !!on); },
    projectNode: id => { const tmp = [0, 0, 0]; world(id, tmp, 0); const q = project(tmp[0], tmp[1], tmp[2]); return q ? [q[0], q[1], q[2]] : null; },
    nodeWorld: id => { const tmp = [0, 0, 0]; world(id, tmp, 0); return tmp; },
    setMetric: m => { if (!D.scores[m]) return; ui.metric = m; paintSegs(); rethink(); },
    setMode: m => { ui.mode = m; paintSegs(); rethink(); },
    triggerSweep, triggerStrandsForwardPass,
    setDissectMode: m => { ui.dissectMode = m; $('dissect-mode').querySelectorAll('button').forEach(x => x.classList.toggle('on', x.dataset.m === m)); syncSplitTags(); },
    setColorMode: m => { ui.colorMode = m; $('colormode').value = m; st.dirty = true; syncColorLegend(); },
    snapMorphs: () => { vm = vmT; sm = smT; jm = jmT; ex = exT; },
    stepFrame: (dt, opts) => {
      if (opts && opts.freeze) { draw(); return; }
      vm += (vmT - vm) * Math.min(1, dt * 3.2); if (Math.abs(vmT - vm) < 1e-3) vm = vmT;
      sm += (smT - sm) * Math.min(1, dt * 3.2); if (Math.abs(smT - sm) < 1e-3) sm = smT;
      jm += (jmT - jm) * Math.min(1, dt * 3.2); if (Math.abs(jmT - jm) < 1e-3) jm = jmT;
      ex += (exT - ex) * Math.min(1, dt * 3.8); if (Math.abs(exT - ex) < 1e-4) ex = exT;
      tr.t += dt * 3.0; tr.pull += (tr.pullT - tr.pull) * Math.min(1, dt * 3.0);
      tr.focus += ((ui.sel < 0 ? 0 : 0.55 + 0.4 * tr.pull) - tr.focus) * Math.min(1, dt * 4);
      for (const j of tr.list) lit[j] += ((tr.hop[j] <= tr.t ? 1 : 0) - lit[j]) * 0.22;
      if (sweep.on) { sweep.phase += dt * 0.44; if (sweep.phase > 1.38) sweep.on = false; }
      if (st.pulseOn) { st.pulseY += dt * 1.05; if (st.pulseY > ST_TOP + 0.65) st.pulseOn = false; }
      if (smT) st.build = Math.min(1.2, st.build + dt / 4.2);
      cam.sway += dt; spinIslands(dt); advance(1, true); draw();
    },
  };
  if (!Q.has('cinema')) requestAnimationFrame(frame);
  else draw();
})();
