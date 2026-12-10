"""Keep-mask logic, the reference force field, overlay diff and the viewer bundle.

The force field here is the reference. viewer/core.js mirrors it line for line
and tests/parity.py checks the two agree.
"""
import base64
import math

import numpy as np

from . import schema

# Force-field constants. core.js carries the same table.
PHYS = dict(dt=0.016, damp=0.90, kA=1.4, rest0=0.035, kR=0.0016, rep_range=0.25, rep_eps=1e-4, neg=4,
            kD=2.2, kS=0.9, drift_r=1.75, kL=3.0, kH=8.0, T=0.03, d0=0.15)


# ---------- keep mask ----------

def group_thresholds(score, layer, module, tau, min_keep, tau_attn=None):
    """Per-particle effective threshold after the per-layer safety floor.
    Within each (layer, module) group at least ceil(min_keep * n) particles stay.

    When tau_attn is None, attention groups with <= 2 KV head groups per layer are
    protected (gtau = 0.0) so a single shared slider cannot wipe out 50% of all
    attention heads across every layer in one step. Pass an explicit float tau_attn
    to cut low-KV attention deliberately.
    """
    thr = np.full(len(score), tau, dtype=np.float64)
    floor_hit = []
    for li in np.unique(layer):
        for m in schema.MODULES:
            sel = np.where((layer == li) & (module == m))[0]
            if len(sel) == 0:
                continue
            if m == "attn_head":
                gtau = float(tau_attn) if tau_attn is not None else (0.0 if len(sel) <= 2 else float(tau))
            else:
                gtau = float(tau)
            need = max(1, math.ceil(min_keep * len(sel) - 1e-9))
            s = np.sort(score[sel])[::-1]
            if (s >= gtau).sum() < need:
                thr[sel] = s[need - 1]
                floor_hit.append([int(li), m])
            else:
                thr[sel] = gtau
    return thr, floor_hit


def keep_mask_from_run(arrays, manifest, tau, min_keep, metric="wanda", mode="layer_rank", tau_attn=None):
    key = ("score_norm_" if mode == "layer_rank" else "score_gnorm_") + metric
    score, layer, module = arrays[key].astype(np.float64), arrays["layer_idx"], arrays["module_type"]
    thr, floor_hit = group_thresholds(score, layer, module, tau, min_keep, tau_attn=tau_attn)
    kept = score >= thr
    layers = {}
    for li in range(manifest["current_dims"]["n_layers"]):
        layers[str(li)] = {}
        for m, k in (("mlp", "mlp"), ("attn_head", "attn")):
            sel = kept & (layer == li) & (module == m)
            if ((layer == li) & (module == m)).any():
                layers[str(li)][k] = sorted(int(x) for x in arrays["orig_channel_idx"][sel])
    removed = int(arrays["param_count"][~kept].sum())
    return {
        "schema_version": schema.SCHEMA_VERSION, "run_id": manifest["run_id"], "tau": float(tau),
        "tau_attn": None if tau_attn is None else float(tau_attn),
        "metric": metric, "threshold_mode": mode, "min_keep_per_layer": float(min_keep),
        "kept_count": int(kept.sum()), "total_count": int(len(kept)),
        "projected_param_reduction": removed / manifest["total_params"],
        "floor_hit": floor_hit,
        "kept_particle_ids": [str(x) for x in arrays["particle_id"][kept]],
        "layers": layers,
    }


# ---------- reference force field ----------

def neg_index(i, step, m, n):
    """Deterministic negative sample partner. Same integer hash as core.js."""
    M = np.uint64(0xFFFFFFFF)
    x = (i.astype(np.uint64) ^ np.uint64((step * 0x9E3779B1) & 0xFFFFFFFF) ^ np.uint64((m * 0x85EBCA6B) & 0xFFFFFFFF)) & M
    x = ((x ^ (x >> np.uint64(16))) * np.uint64(0x7FEB352D)) & M
    x = ((x ^ (x >> np.uint64(15))) * np.uint64(0x846CA68B)) & M
    x = x ^ (x >> np.uint64(16))
    return (x % np.uint64(n)).astype(np.int64)


def activation(score, thr, T):
    return 1.0 / (1.0 + np.exp(-(score - thr) / T))


def sim_step(p, v, a, p0, nbr, sim, tau, step, cohesion=True, P=PHYS, centre=None, ring=None):
    """One damped Euler step. p, v, p0: (N,3) float64. a: (N,) activation.
    centre (N,2) and ring (N,) say where cut particles drift: out from their
    island's centre to its membrane ring. Left out, they drift from the layer
    axis to one shared ring of radius drift_r."""
    n = len(p)
    idx = np.arange(n)
    f = np.zeros_like(p)
    kA = P["kA"] * (1.0 + 2.0 * tau)
    rest = P["rest0"] * (1.0 - 0.6 * tau)
    zs = 0.0 if cohesion else 1.0  # with layer cohesion on, links pull within the layer plane only
    for kk in range(nbr.shape[1]):
        j = nbr[:, kk]
        w = a * a[j] * np.maximum(sim[:, kk], 0.0)
        d = p[j] - p
        dist = np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2] + 1e-12)
        c = kA * w * (dist - rest) / (dist + P["d0"])
        f[:, 0] += c * d[:, 0]
        f[:, 1] += c * d[:, 1]
        f[:, 2] += zs * c * d[:, 2]
    r2max = P["rep_range"] * P["rep_range"]
    for m in range(P["neg"]):
        j = neg_index(idx, step, m, n)
        d = p - p[j]
        r2 = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]
        c = P["kR"] * a * a[j] / ((r2 + P["rep_eps"]) * (1.0 + r2 / r2max))
        f += c[:, None] * d
    b = 1.0 - a
    cx = centre[:, 0] if centre is not None else np.zeros(n)
    cy = centre[:, 1] if centre is not None else np.zeros(n)
    rr = ring if ring is not None else np.full(n, P["drift_r"])
    ux, uy = p0[:, 0] - cx, p0[:, 1] - cy
    r0 = np.sqrt(ux * ux + uy * uy + 1e-12)
    jit = 0.88 + 0.24 * ((idx * 0.6180339887498949) % 1.0)
    tr = rr * jit
    f[:, 0] += P["kD"] * b * (cx + ux / r0 * tr - p[:, 0]) - P["kS"] * b * (p[:, 1] - cy)
    f[:, 1] += P["kD"] * b * (cy + uy / r0 * tr - p[:, 1]) + P["kS"] * b * (p[:, 0] - cx)
    f[:, 2] += P["kD"] * b * (p0[:, 2] - p[:, 2])
    kH = P["kH"] * (1.0 - 0.7 * tau)
    f += (kH * a)[:, None] * (p0 - p)
    if cohesion:
        f[:, 2] += P["kL"] * a * (p0[:, 2] - p[:, 2])
    v = (v + P["dt"] * f) * P["damp"]
    p = p + P["dt"] * v
    return p, v


# ---------- overlay ----------

def build_overlay(pre, pre_manifest, post, post_manifest):
    if post_manifest.get("parent_run_id") != pre_manifest["run_id"]:
        raise ValueError("post run was not extracted against this pre run")
    pos_of = {pid: i for i, pid in enumerate(pre["particle_id"])}
    try:
        at = np.array([pos_of[pid] for pid in post["particle_id"]], dtype=np.int64)
    except KeyError as e:
        raise ValueError(f"post particle {e} does not exist in the pre run")
    N = len(pre["particle_id"])
    out = {"particle_id": pre["particle_id"], "pruned_mask": np.ones(N, dtype=bool)}
    out["pruned_mask"][at] = False
    for metric in schema.METRICS:
        # Spec delta: post rank among survivors minus pre rank among everyone.
        raw = np.zeros(N, np.float32)
        raw[at] = post[f"score_norm_{metric}"] - pre[f"score_norm_{metric}"][at]
        out[f"delta_score_raw_{metric}"] = raw
        # Fair delta: pre is re-ranked among survivors only, so the survivors'
        # deltas centre on zero instead of all reading as weakened.
        fair = np.zeros(N, np.float32)
        for li in np.unique(post["layer_idx"]):
            for m in schema.MODULES:
                sel = np.where((post["layer_idx"] == li) & (post["module_type"] == m))[0]
                if len(sel):
                    fair[at[sel]] = post[f"score_norm_{metric}"][sel] - schema.rank_norm(pre[f"score_{metric}"][at[sel]])
        out[f"delta_score_{metric}"] = fair
        out[f"rank_shift_{metric}"] = fair
        ratio = np.zeros(N, np.float32)
        ratio[at] = post[f"score_{metric}"] / np.maximum(pre[f"score_{metric}"][at], 1e-20)
        out[f"stability_ratio_{metric}"] = ratio
    return out


# ---------- viewer bundle ----------

def _b64(arr, dtype):
    return base64.b64encode(np.ascontiguousarray(arr, dtype=dtype).tobytes()).decode("ascii")


def link_strength(neighbor_sim, neighbor_idx, manifest):
    """Link strength for the force field: cosine similarity above the sketch's
    own noise floor (about 4 / sqrt(sketch_dim) for the best of N random pairs),
    scaled down for hub targets so a channel that is everyone's neighbour does
    not drag the whole field into one point."""
    floor = min(0.9, 4.0 / math.sqrt(manifest.get("sketch_dim", 1024)))
    w = np.clip((neighbor_sim.astype(np.float32) - floor) / (1.0 - floor), 0.0, 1.0)
    indeg = np.bincount(neighbor_idx.ravel(), minlength=len(neighbor_idx)).astype(np.float32)
    k = neighbor_idx.shape[1]
    return (w / np.sqrt(np.maximum(indeg[neighbor_idx] / k, 1.0))).astype(np.float32)


CORE, RING = 0.58, 0.90   # share of an island's cell radius used by the core and by the membrane ring


def cluster_layout(e32, nbr, w, z, clusters=None, seed=0):
    """Co-activation islands. Spherical k-means on the co-activation sketch
    groups channels that fire together; each group becomes one island on a map
    shared by every layer, so an island that spans layers reads as a column
    along the layer axis. Similar islands sit near each other (classical MDS of
    the centroids, then pushed apart until they stop overlapping). Inside an
    island the most typical members sit in the middle.

    Each island owns a round cell: survivors fill the core (CORE of the cell
    radius) and cut particles drift out to a membrane ring near the cell edge,
    so neighbouring membranes meet and read as foam.

    Returns home (N,3), hue (N,), island id (N,), stats. Deterministic.
    """
    rng = np.random.default_rng(seed)
    x = e32.astype(np.float64)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    n = len(x)
    K = int(clusters or np.clip(round(math.sqrt(n) / 3), 6, 96))
    K = max(1, min(K, n))
    cent = [x[rng.integers(n)]]
    d2 = np.full(n, np.inf)
    for _ in range(K - 1):  # k-means++ seeding
        d2 = np.minimum(d2, 1.0 - x @ cent[-1])
        prob = np.maximum(d2, 0) ** 2
        cent.append(x[rng.choice(n, p=prob / prob.sum())] if prob.sum() > 0 else x[rng.integers(n)])
    c = np.array(cent)
    for _ in range(30):
        cid = (x @ c.T).argmax(1)
        for j in range(K):
            m = cid == j
            if m.any():
                v = x[m].sum(0)
                c[j] = v / max(np.linalg.norm(v), 1e-12)
    cid = (x @ c.T).argmax(1)
    size = np.bincount(cid, minlength=K).astype(np.float64)
    rad = 0.93 * np.sqrt(np.maximum(size, 1) / n)        # island radius, area proportional to members
    # island centres: classical MDS on centroid distance, then relax overlaps
    dist = np.sqrt(np.maximum(2 - 2 * (c @ c.T), 0))
    J = np.eye(K) - 1.0 / K
    val, vec = np.linalg.eigh(-0.5 * J @ (dist ** 2) @ J)
    ctr = vec[:, -2:] * np.sqrt(np.maximum(val[-2:], 1e-12)) if K > 2 else rng.normal(size=(K, 2))
    ctr = ctr / max(float(np.abs(ctr).max()), 1e-9) * 0.6
    for _ in range(600):
        d = ctr[:, None] - ctr[None]
        r = np.sqrt((d * d).sum(2)) + np.eye(K)
        push = np.maximum(rad[:, None] + rad[None] + 0.035 - r, 0) * (1 - np.eye(K))
        ctr += ((push / r)[:, :, None] * d).sum(1) * 0.25 - ctr * 0.012
    home = np.zeros((n, 3), np.float32)
    hue = np.zeros(n, np.float32)
    order = np.argsort(np.arctan2(ctr[:, 1], ctr[:, 0]))
    slot = np.empty(K, int)
    slot[order] = np.arange(K)
    for j in range(K):
        idx = np.where(cid == j)[0]
        if not len(idx):
            continue
        res = x[idx] - c[j]
        _, _, vt = np.linalg.svd(res - res.mean(0), full_matrices=False) if len(idx) > 2 else (0, 0, np.eye(x.shape[1])[:2])
        loc = res @ vt[:2].T
        ang = np.arctan2(loc[:, 1], loc[:, 0])
        typical = np.argsort(np.argsort(-(x[idx] @ c[j])))   # 0 = closest to the island's centre of mass
        rr = CORE * rad[j] * ((typical + 0.5) / len(idx)) ** 0.7   # denser toward the middle
        home[idx, 0] = ctr[j, 0] + rr * np.cos(ang)
        home[idx, 1] = ctr[j, 1] + rr * np.sin(ang)
        hue[idx] = (slot[j] * 0.6180339887 + 0.035 * np.sin(ang)) % 1.0
    scale = 1.25 / max(float(np.percentile(np.sqrt((home[:, :2] ** 2).sum(1)), 99)), 1e-9)
    home[:, :2] *= scale
    home[:, 2] = z
    inside = float((w * (cid[nbr] == cid[:, None])).sum() / max(float(w.sum()), 1e-12))
    chance = float(((size / n) ** 2).sum())
    stats = {"islands": K, "link_weight_inside_islands": inside, "expected_by_chance": chance,
             "largest_island": int(size.max()), "smallest_island": int(size.min()),
             "centre": (ctr * scale).astype(np.float32), "cell": (rad * scale).astype(np.float32)}
    return home, hue, cid.astype(np.int32), stats


def build_bundle(arrays, manifest, overlay=None, clusters=None):
    N = len(arrays["layer_idx"])
    nbr = arrays["neighbor_idx"]
    sim = link_strength(arrays["neighbor_sim"], nbr, manifest)
    home, hue, cid, stats = cluster_layout(arrays["embed_32d"], nbr, sim, arrays["init_pos"][:, 2], clusters)
    b = {
        "schema_version": schema.SCHEMA_VERSION, "manifest": manifest, "n": N, "k": int(nbr.shape[1]),
        "islands": {k: v for k, v in stats.items() if k not in ("centre", "cell")},
        "island": _b64(cid, np.int32), "island_centre": _b64(stats["centre"], np.float32),
        "island_ring": _b64(stats["cell"] * RING, np.float32),
        "phys": PHYS,
        "pos": _b64(arrays["init_pos"], np.float32),
        "home": _b64(home, np.float32),
        "layer": _b64(arrays["layer_idx"], np.int32),
        "module": _b64(arrays["module_type"] == "attn_head", np.uint8),
        "orig": _b64(arrays["orig_channel_idx"], np.int32),
        "params": _b64(arrays["param_count"], np.float32),
        "nbr": _b64(nbr, np.int32), "sim": _b64(sim, np.float32),
        "hue": _b64(hue, np.float32),
        "scores": {}, "raw": {},
    }
    for metric in schema.METRICS:
        if metric == "grad" and not manifest.get("with_grads"):
            continue
        b["scores"][metric] = {"layer_rank": _b64(arrays[f"score_norm_{metric}"], np.float32),
                               "global_score": _b64(arrays[f"score_gnorm_{metric}"], np.float32)}
        b["raw"][metric] = _b64(arrays[f"score_{metric}"], np.float32)
    if overlay is not None:
        b["overlay"] = {"pruned": _b64(overlay["pruned_mask"], np.uint8), "delta": {}, "stability": {}}
        for metric in b["scores"]:
            b["overlay"]["delta"][metric] = _b64(overlay[f"delta_score_{metric}"], np.float32)
            b["overlay"]["stability"][metric] = _b64(overlay[f"stability_ratio_{metric}"], np.float32)
    return b
