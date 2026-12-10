"""JS core.js against the Python reference: keep mask and force field. Run: python tests/parity.py"""
import json, os, subprocess, sys, tempfile
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from prune_viz import schema, sim_export

rng = np.random.default_rng(3)
L, n_mlp, n_att, k = 5, 300, 2, 8
layer = np.repeat(np.arange(L), n_mlp + n_att).astype(np.int32)
module = np.tile(np.array(["mlp"] * n_mlp + ["attn_head"] * n_att), L)
orig = np.tile(np.concatenate([np.arange(n_mlp), np.arange(n_att)]), L).astype(np.int32)
N = len(layer)
A = {"layer_idx": layer, "module_type": module, "channel_idx": orig, "orig_channel_idx": orig,
     "particle_id": np.array([schema.particle_id(l, m, o) for l, m, o in zip(layer, module, orig)]),
     "param_count": np.where(module == "mlp", 3 * 64, 500).astype(np.int64),
     "embed_32d": rng.standard_normal((N, 32)).astype(np.float16),
     "neighbor_idx": rng.integers(0, N, (N, k)).astype(np.int32),
     "neighbor_sim": rng.uniform(-0.2, 1, (N, k)).astype(np.float16),
     "init_pos": np.concatenate([schema.init_pos(l, m, orig[(layer == l) & (module == m)], n_mlp if m == "mlp" else n_att, L)
                                 for l in range(L) for m in schema.MODULES])}
for metric in schema.METRICS:
    raw = rng.lognormal(size=N).astype(np.float32)
    A[f"score_{metric}"] = raw
    A[f"score_norm_{metric}"] = np.concatenate([schema.rank_norm(raw[(layer == l) & (module == m)]) for l in range(L) for m in schema.MODULES])
    g = np.zeros(N, np.float32)
    for m in schema.MODULES: g[module == m] = schema.rank_norm(raw[module == m])
    A[f"score_gnorm_{metric}"] = g
man = {"schema_version": schema.SCHEMA_VERSION, "run_id": "parity", "with_grads": True, "total_params": 10_000_000,
       "current_dims": {"n_layers": L}}
tau, min_keep, steps = 0.62, 0.3, 60
tmp = tempfile.mkdtemp()
json.dump(sim_export.build_bundle(A, man), open(f"{tmp}/b.json", "w"))
js = json.loads(subprocess.run(["node", f"{ROOT}/tests/parity.js", f"{tmp}/b.json", str(tau), str(min_keep), str(steps)],
                               capture_output=True, text=True, check=True).stdout)
ok = True
for mode in ("layer_rank", "global_score"):
    for suffix, tau_attn in (("", None), ("_attn", 0.45)):
        py = sim_export.keep_mask_from_run(A, man, tau, min_keep, "wanda", mode, tau_attn=tau_attn)
        got = js["modes"][mode + suffix]
        same = (py["kept_particle_ids"] == got["kept"] and py["layers"] == got["layers"]
                and py["floor_hit"] == got["floor"] and abs(py["projected_param_reduction"] - got["reduction"]) < 1e-12)
        ok &= same
        print(f"{'PASS' if same else 'FAIL'}  keep mask parity ({mode}{suffix}): {py['kept_count']} kept, {len(py['floor_hit'])} groups on the floor")
score = A["score_norm_wanda"].astype(np.float64)
thr, _ = sim_export.group_thresholds(score, layer, module, tau, min_keep)
a = sim_export.activation(score, thr, sim_export.PHYS["T"])
link = sim_export.link_strength(A["neighbor_sim"], A["neighbor_idx"], man)
home, _, cid, st = sim_export.cluster_layout(A["embed_32d"], A["neighbor_idx"], link, A["init_pos"][:, 2])
p0 = home.astype(np.float64)
centre, ring = st["centre"][cid].astype(np.float64), (st["cell"] * sim_export.RING).astype(np.float32)[cid].astype(np.float64)
p, v = A["init_pos"].astype(np.float64), np.zeros_like(p0)
for s in range(steps):
    p, v = sim_export.sim_step(p, v, a, p0, A["neighbor_idx"], link.astype(np.float64), tau, s, centre=centre, ring=ring)
err = float(np.abs(p.reshape(-1) - np.array(js["p"])).max())
moved = float(np.abs(p - A["init_pos"]).max())
good = err < 1e-9 and moved > 0.05
ok &= good
print(f"{'PASS' if good else 'FAIL'}  force field parity after {steps} steps: max abs diff {err:.1e} (particles moved up to {moved:.2f})")
sys.exit(0 if ok else 1)
