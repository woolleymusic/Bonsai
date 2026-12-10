// Analytics engine for prune-viz: real bundle geometry, CleanJepa spectral health,
// small-card VRAM budgets, and Data x Model interaction metrics. Runs in browser & Node.
(function (root) {
  'use strict';

  // Exact symmetric Jacobi eigensolver for small matrices (d <= 32, runs in <1ms).
  function symEigenvalues(mat, d) {
    const A = new Float64Array(mat);
    for (let iter = 0; iter < 40 * d; iter++) {
      let p = 0, q = 1, maxOff = 0;
      for (let i = 0; i < d; i++) {
        for (let j = i + 1; j < d; j++) {
          const v = Math.abs(A[i * d + j]);
          if (v > maxOff) { maxOff = v; p = i; q = j; }
        }
      }
      if (maxOff < 1e-10) break;
      const app = A[p * d + p], aqq = A[q * d + q], apq = A[p * d + q];
      const tau = (aqq - app) / (2 * apq);
      const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
      const c = 1 / Math.sqrt(1 + t * t), s = t * c;
      A[p * d + p] = app - t * apq;
      A[q * d + q] = aqq + t * apq;
      A[p * d + q] = A[q * d + p] = 0;
      for (let r = 0; r < d; r++) {
        if (r === p || r === q) continue;
        const arp = A[r * d + p], arq = A[r * d + q];
        A[r * d + p] = A[p * d + r] = c * arp - s * arq;
        A[r * d + q] = A[q * d + r] = s * arp + c * arq;
      }
    }
    const eigs = new Float64Array(d);
    for (let i = 0; i < d; i++) eigs[i] = Math.max(0, A[i * d + i]);
    eigs.sort((a, b) => b - a);
    return eigs;
  }

  // Model parameter & layer breakdown directly from bundle arrays.
  function modelBreakdown(D, keptMask, score, thrInfo) {
    const L = D.nLayers, N = D.n, K = D.k;
    const layers = Array.from({ length: L }, (_, l) => ({
      l, mlpKept: 0, mlpTotal: 0, attnKept: 0, attnTotal: 0,
      keptParams: 0, cutParams: 0, sumScore: 0, keptScoreSum: 0,
      onFloor: false, attnProtected: false, hist: new Uint16Array(10),
    }));
    let mlpKeptP = 0, mlpCutP = 0, attnKeptP = 0, attnCutP = 0;
    let mlpKeptN = 0, mlpTotalN = 0, attnKeptN = 0, attnTotalN = 0;
    for (let i = 0; i < N; i++) {
      const l = D.layer[i], st = layers[l], p = D.params[i], k = keptMask[i] === 1, s = score[i];
      st.sumScore += s;
      const bin = Math.min(9, Math.max(0, Math.floor(s * 10)));
      st.hist[bin]++;
      if (k) { st.keptParams += p; st.keptScoreSum += s; } else st.cutParams += p;
      if (D.module[i] === 1) {
        st.attnTotal++; attnTotalN++;
        if (k) { st.attnKept++; attnKeptN++; attnKeptP += p; } else attnCutP += p;
      } else {
        st.mlpTotal++; mlpTotalN++;
        if (k) { st.mlpKept++; mlpKeptN++; mlpKeptP += p; } else mlpCutP += p;
      }
    }
    if (thrInfo && thrInfo.stats) {
      for (const s of thrInfo.stats) {
        if (s.module === 0 && s.onFloor) layers[s.layer].onFloor = true;
        if (s.module === 1 && s.attnProtected) layers[s.layer].attnProtected = true;
      }
    }
    for (const st of layers) {
      const tot = st.mlpTotal + st.attnTotal;
      st.meanScore = tot ? st.sumScore / tot : 0;
      const kept = st.mlpKept + st.attnKept;
      st.keptFrac = tot ? kept / tot : 0;
      st.mlpFrac = st.mlpTotal ? st.mlpKept / st.mlpTotal : 0;
      st.attnFrac = st.attnTotal ? st.attnKept / st.attnTotal : 0;
      st.keptMeanScore = kept ? st.keptScoreSum / kept : 0;
    }
    const prunableTotal = mlpKeptP + mlpCutP + attnKeptP + attnCutP;
    const totalParams = D.manifest.total_params || prunableTotal;
    const fixedParams = Math.max(0, totalParams - prunableTotal);
    const removedParams = mlpCutP + attnCutP;
    const remainingParams = Math.max(1, totalParams - removedParams);

    // Inter-layer co-activation bridge matrix (how strongly kept groups in layer A co-fire with layer B)
    const bridges = new Float32Array(L * L);
    let maxBridge = 0;
    for (let i = 0; i < N; i++) {
      if (!keptMask[i]) continue;
      const la = D.layer[i];
      for (let kk = 0; kk < K; kk++) {
        const j = D.nbr[i * K + kk];
        if (!keptMask[j]) continue;
        const lb = D.layer[j];
        if (la === lb) continue;
        const w = D.sim[i * K + kk];
        if (w <= 0) continue;
        const idx = la < lb ? la * L + lb : lb * L + la;
        bridges[idx] += w;
        if (bridges[idx] > maxBridge) maxBridge = bridges[idx];
      }
    }
    const topBridges = [];
    for (let a = 0; a < L; a++) {
      for (let b = a + 1; b < L; b++) {
        const w = bridges[a * L + b];
        if (w > 0) topBridges.push({ a, b, w, norm: maxBridge ? w / maxBridge : 0 });
      }
    }
    topBridges.sort((x, y) => y.w - x.w);

    return {
      totalParams, remainingParams, removedParams, fixedParams,
      reductionFrac: totalParams ? removedParams / totalParams : 0,
      mlp: { keptParams: mlpKeptP, cutParams: mlpCutP, totalParams: mlpKeptP + mlpCutP, kept: mlpKeptN, total: mlpTotalN },
      attn: { keptParams: attnKeptP, cutParams: attnCutP, totalParams: attnKeptP + attnCutP, kept: attnKeptN, total: attnTotalN },
      layers, topBridges: topBridges.slice(0, 36), maxBridge,
    };
  }

  // Real CleanJepa-style spectral geometry computed from the kept layer x island activation profile.
  // Mirrors cleanjepa/evaluation.py (Roy & Vetterli spectral effective rank, top-k energy, isotropy).
  function jepaGeometry(D, keptMask, score) {
    const L = D.nLayers, N = D.n;
    const nIsl = D.islandRing ? D.islandRing.length : 12;
    // Build (L x nIsl) kept activation energy matrix M and baseline full matrix M0
    const M = new Float64Array(L * nIsl);
    const M0 = new Float64Array(L * nIsl);
    const islActive = new Float64Array(nIsl);
    const islTotal = new Float64Array(nIsl);
    for (let i = 0; i < N; i++) {
      const l = D.layer[i];
      const c = D.island ? D.island[i] : (i % nIsl);
      const s = Math.max(0, score[i]);
      M0[l * nIsl + c] += s;
      islTotal[c] += 1;
      if (keptMask[i]) {
        M[l * nIsl + c] += s;
        islActive[c] += 1;
      }
    }
    function analyzeMatrix(mat) {
      // Center columns (islands) across rows (layers), compute L x L Gram covariance
      const mean = new Float64Array(nIsl);
      for (let l = 0; l < L; l++) for (let c = 0; c < nIsl; c++) mean[c] += mat[l * nIsl + c] / L;
      const centered = new Float64Array(L * nIsl);
      let stdSum = 0, minStd = 1e9, activeDims = 0;
      for (let c = 0; c < nIsl; c++) {
        let v = 0;
        for (let l = 0; l < L; l++) {
          const d = mat[l * nIsl + c] - mean[c];
          centered[l * nIsl + c] = d;
          v += d * d;
        }
        const sd = Math.sqrt(v / L);
        stdSum += sd;
        if (sd < minStd) minStd = sd;
        if (sd > 1e-4) activeDims++;
      }
      const G = new Float64Array(L * L);
      for (let a = 0; a < L; a++) {
        for (let b = a; b < L; b++) {
          let sum = 0;
          const oa = a * nIsl, ob = b * nIsl;
          for (let c = 0; c < nIsl; c++) sum += centered[oa + c] * centered[ob + c];
          G[a * L + b] = G[b * L + a] = sum / Math.max(1, nIsl);
        }
      }
      const eigs = symEigenvalues(G, L);
      let total = 0;
      for (let i = 0; i < L; i++) total += eigs[i];
      let effRank = 1, top1 = 0, top5 = 0, isotropy = 0;
      const shares = new Float32Array(L);
      if (total > 1e-12) {
        let ent = 0;
        for (let i = 0; i < L; i++) {
          const p = eigs[i] / total;
          shares[i] = p;
          if (p > 1e-12) ent -= p * Math.log(p);
        }
        effRank = Math.exp(ent);
        top1 = shares[0];
        for (let i = 0; i < Math.min(5, L); i++) top5 += shares[i];
        const nz = eigs.filter(v => v > 1e-10);
        isotropy = nz.length > 1 ? Math.sqrt(nz[nz.length - 1] / eigs[0]) : 0;
      }
      // Effective isotropy in [0, 1]: normalized effective rank (effRank / maxRank)
      const maxRank = Math.min(L, nIsl);
      const rankRatio = maxRank > 1 ? (effRank - 1) / (maxRank - 1) : 1;
      return {
        effRank, maxRank, rankRatio, top1, top5, isotropy,
        meanStd: stdSum / nIsl, minStd: minStd === 1e9 ? 0 : minStd,
        activeDims, totalDims: nIsl, shares, eigs,
      };
    }

    const now = analyzeMatrix(M);
    const base = analyzeMatrix(M0);
    // Cosine alignment & relative latent drift between unpruned M0 and pruned M per layer
    const layerDrift = new Float32Array(L);
    let meanCos = 0, deadIslands = 0;
    for (let c = 0; c < nIsl; c++) if (islActive[c] < 1) deadIslands++;
    for (let l = 0; l < L; l++) {
      let dot = 0, na = 0, nb = 0;
      for (let c = 0; c < nIsl; c++) {
        const a = M0[l * nIsl + c], b = M[l * nIsl + c];
        dot += a * b; na += a * a; nb += b * b;
      }
      const cos = (na > 1e-12 && nb > 1e-12) ? dot / Math.sqrt(na * nb) : 0;
      layerDrift[l] = 1 - Math.max(0, Math.min(1, cos));
      meanCos += cos / L;
    }
    const collapseRisk = Math.max(0, Math.min(1,
      0.45 * (1 - now.effRank / Math.max(1, base.effRank)) +
      0.35 * (1 - meanCos) +
      0.20 * (deadIslands / Math.max(1, nIsl))
    ));
    return {
      now, base, layerDrift, meanCos, deadIslands, nIsl, collapseRisk,
      islFrac: Array.from({ length: nIsl }, (_, c) => islTotal[c] ? islActive[c] / islTotal[c] : 0),
    };
  }

  // Small-card VRAM & throughput budget estimator.
  // Scales cleanly from the loaded model or optional target model size (0.5B, 1.5B, 3B, 7B, 14B)
  // so learners can see how the current pruning sparsity unlocks small consumer cards.
  function smallCardBudgets(D, breakdown, opts) {
    const o = Object.assign({ quant: 'bf16', ctx: 4096, gradCkpt: true, scaleB: 0 }, opts || {});
    const actualParams = breakdown.totalParams;
    const scaleFactor = o.scaleB > 0 ? (o.scaleB * 1e9) / actualParams : 1;
    const origP = actualParams * scaleFactor;
    const prunedP = breakdown.remainingParams * scaleFactor;
    const bytesPerParam = o.quant === 'int4' ? 0.56 : o.quant === 'int8' ? 1.05 : 2.0; // includes quant group scales
    const ld = D.manifest.current_dims || D.manifest.layer_dims || { n_layers: D.nLayers, kv_heads: 2, head_dim: 64, hidden: 896 };
    const kvScale = Math.pow(scaleFactor, 0.5);
    const attnKeepRatio = breakdown.attn.total ? breakdown.attn.kept / breakdown.attn.total : 1;
    // KV cache (FP16 K+V) for batch=1, seq=ctx
    const kvBytesBase = 2 * ld.n_layers * (ld.kv_heads * kvScale) * ld.head_dim * o.ctx * 2;
    const kvBytesPruned = kvBytesBase * Math.max(0.2, attnKeepRatio);
    const runtimeGB = 0.55; // CUDA / MPS context + scratch workspace
    const weightsOrigGB = origP * bytesPerParam / 1e9;
    const weightsPrunedGB = prunedP * bytesPerParam / 1e9;
    const kvOrigGB = kvBytesBase / 1e9;
    const kvPrunedGB = kvBytesPruned / 1e9;
    const inferOrigGB = weightsOrigGB + kvOrigGB + runtimeGB;
    const inferPrunedGB = weightsPrunedGB + kvPrunedGB + runtimeGB;
    // Small-card recovery / LoRA + CleanJepa Muon/BF16 overhead (with activation checkpointing)
    const loraFactor = o.quant === 'int4' ? 0.16 : 0.24; // QLoRA / LoRA + optimizer states
    const actGB = (o.gradCkpt ? 0.45 : 1.85) * Math.pow(scaleFactor, 0.45) * (o.ctx / 4096);
    const tuneOrigGB = weightsOrigGB + origP * 2 * loraFactor / 1e9 + actGB + runtimeGB;
    const tunePrunedGB = weightsPrunedGB + prunedP * 2 * loraFactor / 1e9 + actGB * (1 - 0.5 * breakdown.reductionFrac) + runtimeGB;

    const cards = [
      { name: 'RTX 4060 / M1-16', vram: 8, tier: 'entry' },
      { name: 'RTX 3060 / 4070', vram: 12, tier: 'mid' },
      { name: 'RTX 4080 / 5070Ti', vram: 16, tier: 'pro' },
      { name: 'RTX 3090 / 4090', vram: 24, tier: 'workstation' },
    ].map(c => ({
      name: c.name, vram: c.vram, tier: c.tier,
      inferOrigFits: inferOrigGB <= c.vram * 0.92,
      inferPrunedFits: inferPrunedGB <= c.vram * 0.92,
      tunePrunedFits: tunePrunedGB <= c.vram * 0.92,
      utilInfer: Math.min(1.4, inferPrunedGB / c.vram),
      utilTune: Math.min(1.4, tunePrunedGB / c.vram),
    }));
    const speedupEst = 1 / Math.max(0.25, 1 - 0.82 * breakdown.reductionFrac);
    return {
      origP, prunedP, scaleFactor, quant: o.quant, ctx: o.ctx,
      weightsOrigGB, weightsPrunedGB, kvOrigGB, kvPrunedGB,
      inferOrigGB, inferPrunedGB, tuneOrigGB, tunePrunedGB,
      savedGB: Math.max(0, inferOrigGB - inferPrunedGB),
      speedupEst, cards,
    };
  }

  // Real correlation & sampled scatter comparing data-blind Magnitude vs data-driven Wanda / Taylor
  function metricAgreement(D, keptMask, metricA, metricB, sampleCount) {
    const aKey = D.scores[metricA] ? metricA : Object.keys(D.scores)[0];
    const bKey = D.scores[metricB] ? metricB : Object.keys(D.scores)[0];
    const a = D.scores[aKey].layer_rank, b = D.scores[bKey].layer_rank;
    const N = D.n;
    let ma = 0, mb = 0;
    for (let i = 0; i < N; i++) { ma += a[i]; mb += b[i]; }
    ma /= N; mb /= N;
    let cov = 0, va = 0, vb = 0, agreeTop = 0, topA = 0, flipCount = 0;
    for (let i = 0; i < N; i++) {
      const da = a[i] - ma, db = b[i] - mb;
      cov += da * db; va += da * da; vb += db * db;
      const hiA = a[i] >= 0.7, hiB = b[i] >= 0.7;
      if (hiA) { topA++; if (hiB) agreeTop++; }
      if ((a[i] >= 0.5) !== (b[i] >= 0.5)) flipCount++;
    }
    const corr = (va > 1e-12 && vb > 1e-12) ? cov / Math.sqrt(va * vb) : 1;
    const step = Math.max(1, Math.floor(N / (sampleCount || 360)));
    const pts = [];
    for (let i = 0; i < N && pts.length < (sampleCount || 360); i += step) {
      pts.push({ x: a[i], y: b[i], l: D.layer[i], mod: D.module[i], kept: keptMask[i] === 1, i });
    }
    return {
      metricA: aKey, metricB: bKey, corr,
      topOverlap: topA ? agreeTop / topA : 1,
      flipRate: flipCount / Math.max(1, N),
      pts,
    };
  }

  // Parse optional real CleanJepa eval_health.py (cleanjepa.result/v1) JSON report
  function parseCleanJepaHealth(raw) {
    if (!raw || typeof raw !== 'object') return null;
    const metrics = raw.metrics || raw;
    const pick = k => (typeof metrics[k] === 'number' ? metrics[k] : null);
    const effRank = pick('geometry/effective_rank') ?? pick('effective_rank');
    const isotropy = pick('geometry/isotropy') ?? pick('isotropy');
    const embStd = pick('geometry/emb_std') ?? pick('emb_std');
    const minStd = pick('geometry/emb_min_std') ?? pick('emb_min_std');
    const top1 = pick('geometry/top1_energy') ?? pick('top1_energy');
    const top10 = pick('geometry/top10_energy') ?? pick('top10_energy');
    const noiseCos = pick('noise/cosine') ?? pick('cosine');
    const randRank = pick('random/geometry/effective_rank');
    if (effRank == null && isotropy == null && embStd == null) return null;
    return {
      source: raw.schema || raw.recipe || 'cleanjepa.result/v1',
      model: raw.ckpt || raw.model || 'CleanJepa checkpoint',
      effRank, isotropy, embStd, minStd, top1, top10, noiseCos, randRank,
    };
  }

  const api = { symEigenvalues, modelBreakdown, jepaGeometry, smallCardBudgets, metricAgreement, parseCleanJepaHealth };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.PVA = api;
})(typeof self !== 'undefined' ? self : this);
