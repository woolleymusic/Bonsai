// Force field and keep-mask logic. Mirrors prune_viz/sim_export.py line for line;
// tests/parity.py checks the two agree. No rendering in here, so it also runs in node.
(function (root) {
  'use strict';
  const MODULES = ['mlp', 'attn_head'];

  function bytes(b64) {
    if (typeof Buffer !== 'undefined') { const b = Buffer.from(b64, 'base64'); return new Uint8Array(b.buffer, b.byteOffset, b.length).slice().buffer; }
    const s = atob(b64), u = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
    return u.buffer;
  }

  function decode(bundle) {
    const d = { n: bundle.n, k: bundle.k, manifest: bundle.manifest, phys: bundle.phys };
    d.pos = new Float32Array(bytes(bundle.pos));
    d.home = bundle.home ? new Float32Array(bytes(bundle.home)) : d.pos;
    d.layer = new Int32Array(bytes(bundle.layer));
    d.module = new Uint8Array(bytes(bundle.module));
    d.orig = new Int32Array(bytes(bundle.orig));
    d.params = new Float32Array(bytes(bundle.params));
    d.nbr = new Int32Array(bytes(bundle.nbr));
    d.sim = new Float32Array(bytes(bundle.sim));
    d.hue = new Float32Array(bytes(bundle.hue));
    if (bundle.island) {
      d.island = new Int32Array(bytes(bundle.island));
      d.islandCentre = new Float32Array(bytes(bundle.island_centre));
      d.islandRing = new Float32Array(bytes(bundle.island_ring));
    }
    d.scores = {}; d.raw = {};
    for (const m in bundle.scores) {
      d.scores[m] = {};
      for (const mode in bundle.scores[m]) d.scores[m][mode] = new Float32Array(bytes(bundle.scores[m][mode]));
      d.raw[m] = new Float32Array(bytes(bundle.raw[m]));
    }
    if (bundle.overlay) {
      d.overlay = { pruned: new Uint8Array(bytes(bundle.overlay.pruned)), delta: {}, stability: {} };
      for (const m in bundle.overlay.delta) {
        d.overlay.delta[m] = new Float32Array(bytes(bundle.overlay.delta[m]));
        d.overlay.stability[m] = new Float32Array(bytes(bundle.overlay.stability[m]));
      }
    }
    // (layer, module) groups, in the same order sim_export.group_thresholds walks them
    const map = new Map();
    for (let i = 0; i < d.n; i++) {
      const key = d.layer[i] * 2 + d.module[i];
      if (!map.has(key)) map.set(key, []);
      map.get(key).push(i);
    }
    d.groups = [...map.keys()].sort((a, b) => a - b).map(key => ({ layer: key >> 1, module: key & 1, idx: Int32Array.from(map.get(key)) }));
    d.nLayers = d.manifest.current_dims.n_layers;
    d._sorted = {};
    return d;
  }

  function particleId(layer, module, orig) {
    return 'L' + String(layer).padStart(3, '0') + (module ? '.attn.' : '.mlp.') + String(orig).padStart(6, '0');
  }

  // Per-particle threshold after the per-layer safety floor.
  // When tauAttn is null/undefined, attention groups with <= 2 KV heads per layer are
  // protected (gtau = 0) so a single slider cannot wipe out half of all attention heads.
  function groupThresholds(d, metric, mode, tau, minKeep, tauAttn) {
    const score = d.scores[metric][mode], key = metric + '/' + mode;
    if (!d._sorted[key]) d._sorted[key] = d.groups.map(g => Float32Array.from(g.idx, i => score[i]).sort().reverse());
    const sorted = d._sorted[key];
    const thr = new Float64Array(d.n), floorHit = [], stats = [];
    for (let gi = 0; gi < d.groups.length; gi++) {
      const g = d.groups[gi], s = sorted[gi], n = s.length;
      const attnProtected = g.module === 1 && tauAttn == null && n <= 2;
      const gtau = g.module === 1 ? (tauAttn != null ? tauAttn : n <= 2 ? 0 : tau) : tau;
      const need = Math.max(1, Math.ceil(minKeep * n - 1e-9));
      let lo = 0, hi = n;                       // count of scores >= gtau (s is descending)
      while (lo < hi) { const mid = (lo + hi) >> 1; if (s[mid] >= gtau) lo = mid + 1; else hi = mid; }
      let t = gtau, kept = lo, onFloor = false;
      if (lo < need) { t = s[need - 1]; kept = need; onFloor = true; floorHit.push([g.layer, MODULES[g.module]]); }
      for (let j = 0; j < g.idx.length; j++) thr[g.idx[j]] = t;
      stats.push({ layer: g.layer, module: g.module, n, kept, onFloor, attnProtected, gtau });
    }
    return { thr, floorHit, stats };
  }

  function keepMask(d, metric, mode, tau, minKeep, tauAttn) {
    const score = d.scores[metric][mode];
    const { thr, floorHit } = groupThresholds(d, metric, mode, tau, minKeep, tauAttn);
    const layers = {}, ids = [];
    let removed = 0, kept = 0;
    for (let l = 0; l < d.nLayers; l++) layers[String(l)] = {};
    for (const g of d.groups) layers[String(g.layer)][g.module ? 'attn' : 'mlp'] = [];
    for (let i = 0; i < d.n; i++) {
      if (score[i] >= thr[i]) {
        kept++; ids.push(particleId(d.layer[i], d.module[i], d.orig[i]));
        layers[String(d.layer[i])][d.module[i] ? 'attn' : 'mlp'].push(d.orig[i]);
      } else removed += d.params[i];
    }
    for (const l in layers) for (const m in layers[l]) layers[l][m].sort((a, b) => a - b);
    return {
      schema_version: d.manifest.schema_version, run_id: d.manifest.run_id, tau,
      tau_attn: tauAttn == null ? null : tauAttn, metric, threshold_mode: mode,
      min_keep_per_layer: minKeep, kept_count: kept, total_count: d.n,
      projected_param_reduction: removed / d.manifest.total_params, floor_hit: floorHit,
      kept_particle_ids: ids, layers,
    };
  }

  function negIndex(i, step, m, n) {
    let x = (i ^ Math.imul(step, 0x9E3779B1) ^ Math.imul(m, 0x85EBCA6B)) >>> 0;
    x = Math.imul(x ^ (x >>> 16), 0x7FEB352D) >>> 0;
    x = Math.imul(x ^ (x >>> 15), 0x846CA68B) >>> 0;
    x = (x ^ (x >>> 16)) >>> 0;
    return x % n;
  }

  function activation(score, thr, T, out) {
    for (let i = 0; i < out.length; i++) out[i] = 1.0 / (1.0 + Math.exp(-(score[i] - thr[i]) / T));
    return out;
  }

  // state: { n, k, p, v, f (Float64Array 3n), a (Float64Array n), p0, nbr (Int32Array), sim }
  function simStep(st, tau, step, cohesion, P) {
    const { n, k, p, v, f, a, p0, nbr, sim, cx, cy, rr } = st;
    const kA = P.kA * (1.0 + 2.0 * tau), rest = P.rest0 * (1.0 - 0.6 * tau);
    const r2max = P.rep_range * P.rep_range, kH = P.kH * (1.0 - 0.7 * tau);
    const zs = cohesion ? 0.0 : 1.0;   // with layer cohesion on, links pull within the layer plane only
    const d0 = P.d0, kR = P.kR, eps = P.rep_eps, neg = P.neg, kD = P.kD, kS = P.kS, kL = P.kL;
    for (let i = 0; i < n; i++) {
      const i3 = i * 3, px = p[i3], py = p[i3 + 1], pz = p[i3 + 2], ai = a[i];
      let fx = 0, fy = 0, fz = 0;
      for (let kk = 0; kk < k; kk++) {
        const j = nbr[i * k + kk], j3 = j * 3;
        const w = ai * a[j] * Math.max(sim[i * k + kk], 0.0);
        const dx = p[j3] - px, dy = p[j3 + 1] - py, dz = p[j3 + 2] - pz;
        const dist = Math.sqrt(dx * dx + dy * dy + dz * dz + 1e-12);
        const c = kA * w * (dist - rest) / (dist + d0);
        fx += c * dx; fy += c * dy; fz += zs * c * dz;
      }
      for (let m = 0; m < neg; m++) {
        const j = negIndex(i, step, m, n), j3 = j * 3;
        const dx = px - p[j3], dy = py - p[j3 + 1], dz = pz - p[j3 + 2];
        const r2 = dx * dx + dy * dy + dz * dz;
        const c = kR * ai * a[j] / ((r2 + eps) * (1.0 + r2 / r2max));
        fx += c * dx; fy += c * dy; fz += c * dz;
      }
      const b = 1.0 - ai, qx = p0[i3], qy = p0[i3 + 1], qz = p0[i3 + 2];
      const ox = cx[i], oy = cy[i], ux = qx - ox, uy = qy - oy;
      const r0 = Math.sqrt(ux * ux + uy * uy + 1e-12);
      const tr = rr[i] * (0.88 + 0.24 * ((i * 0.6180339887498949) % 1.0));
      fx += kD * b * (ox + ux / r0 * tr - px) - kS * b * (py - oy);
      fy += kD * b * (oy + uy / r0 * tr - py) + kS * b * (px - ox);
      fz += kD * b * (qz - pz);
      const h = kH * ai;
      fx += h * (qx - px); fy += h * (qy - py); fz += h * (qz - pz);
      if (cohesion) fz += kL * ai * (qz - pz);
      f[i3] = fx; f[i3 + 1] = fy; f[i3 + 2] = fz;
    }
    const dt = P.dt, damp = P.damp;
    for (let i = 0; i < 3 * n; i++) { v[i] = (v[i] + dt * f[i]) * damp; p[i] = p[i] + dt * v[i]; }
  }

  function makeState(d) {
    const n = d.n;
    // where cut particles drift: out from their island's centre to its membrane ring
    const cx = new Float64Array(n), cy = new Float64Array(n), rr = new Float64Array(n).fill(d.phys.drift_r);
    if (d.island) for (let i = 0; i < n; i++) { const c = d.island[i]; cx[i] = d.islandCentre[c * 2]; cy[i] = d.islandCentre[c * 2 + 1]; rr[i] = d.islandRing[c]; }
    return { n, k: d.k, p: Float64Array.from(d.pos), v: new Float64Array(3 * n), f: new Float64Array(3 * n),
             a: new Float64Array(n).fill(1), p0: Float64Array.from(d.home), nbr: d.nbr, sim: d.sim, cx, cy, rr };
  }

  const api = { decode, particleId, groupThresholds, keepMask, negIndex, activation, simStep, makeState, MODULES };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.PV = api;
})(typeof self !== 'undefined' ? self : this);
