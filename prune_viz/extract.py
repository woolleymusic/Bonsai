"""Model-agnostic hooks: importance scores, co-activation sketches, kNN graph, layout.

A particle is one group of MLP intermediate channels, or one KV head group
(one KV head plus the Q heads that read from it). Everything is accumulated at
particle level so memory stays bounded by max_particles, whatever the model size.
"""
import time

import numpy as np
import torch

from . import schema
from .calibrate import build_calibration
from .models import decoder_layers, describe, load_model


def choose_group_size(n_layers, intermediate, attn_particles, max_particles):
    budget = max(max_particles - attn_particles, n_layers)
    for g in range(1, intermediate + 1):
        if intermediate % g == 0 and n_layers * intermediate // g <= budget:
            return g
    return intermediate


def knn_cosine(emb, k, device="cpu", chunk=4096):
    """Top-k cosine neighbours without ever building the N x N matrix."""
    x = torch.as_tensor(emb, dtype=torch.float32, device=device)
    x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)
    n = x.shape[0]
    k = min(k, n - 1)
    idx = torch.empty((n, k), dtype=torch.int32)
    sim = torch.empty((n, k), dtype=torch.float32)
    for s in range(0, n, chunk):
        c = x[s:s + chunk] @ x.T
        c[torch.arange(c.shape[0]), torch.arange(s, s + c.shape[0])] = -2.0
        v, i = c.topk(k, dim=1)
        idx[s:s + chunk], sim[s:s + chunk] = i.cpu().to(torch.int32), v.cpu()
    return idx.numpy(), sim.numpy()


class _Acc:
    def __init__(self, layers, info, g, sketch, want_mlp, want_attn, with_grads):
        L, I = info["n_layers"], info["intermediate"]
        self.g, self.n_mlp = g, I // g
        self.kv, self.gw = info["kv_heads"], info["q_per_kv"] * info["head_dim"]
        self.with_grads = with_grads
        z = lambda dev, *s: torch.zeros(*s, dtype=torch.float32, device=dev)
        mlp_devs = [layer.mlp.down_proj.weight.device for layer in layers]
        att_devs = [layer.self_attn.o_proj.weight.device for layer in layers]
        self.mlp_sq = [z(d, I) for d in mlp_devs] if want_mlp else None
        self.mlp_emb = [z(d, self.n_mlp, sketch) for d in mlp_devs] if want_mlp else None
        self.mlp_sum = [z(d, self.n_mlp) for d in mlp_devs] if want_mlp else None
        self.mlp_tay = [z(d, self.n_mlp) for d in mlp_devs] if (want_mlp and with_grads) else None
        self.att_sq = [z(d, self.kv * self.gw) for d in att_devs] if want_attn else None
        self.att_emb = [z(d, self.kv, sketch) for d in att_devs] if want_attn else None
        self.att_sum = [z(d, self.kv) for d in att_devs] if want_attn else None
        self.att_tay = [z(d, self.kv) for d in att_devs] if (want_attn and with_grads) else None
        self.sum_r = torch.zeros(sketch, dtype=torch.float32)
        self.tokens = 0
        self.n_samples = 0
        self._sel_cpu = None
        self._R_cpu = None
        self._sel_dev = {}
        self._R_dev = {}

    def begin_sample(self, sel_cpu, R_cpu):
        self._sel_cpu = sel_cpu
        self._R_cpu = R_cpu
        self._sel_dev.clear()
        self._R_dev.clear()
        self.sum_r += R_cpu.sum(0)
        self.tokens += int(sel_cpu.sum())
        self.n_samples += 1

    def _sel_on(self, dev):
        s = self._sel_dev.get(dev)
        if s is None:
            s = self._sel_cpu.to(dev)
            self._sel_dev[dev] = s
        return s

    def _R_on(self, dev):
        r = self._R_dev.get(dev)
        if r is None:
            r = self._R_cpu.to(dev)
            self._R_dev[dev] = r
        return r

    def mlp_hook(self, li):
        def fn(mod, inp):
            h = inp[0]
            sel = self._sel_on(h.device)
            x = h.detach()[0][sel].float()
            sq = x * x
            self.mlp_sq[li] += sq.sum(0)
            tr = sq.view(sq.shape[0], self.n_mlp, self.g).sum(-1).sqrt()
            self.mlp_emb[li] += tr.T @ self._R_on(h.device)
            self.mlp_sum[li] += tr.sum(0)
            if self.with_grads and h.requires_grad:
                # Per-sample empirical Fisher of first-order channel-group removal:
                # sum_s (sum_{all t, j in G} h_{t,j} * dL_s/dh_{t,j})^2.
                # Note: labels already mask prompt loss to -100, so autograd gives non-zero grad_h
                # at prompt positions only insofar as they feed target predictions via attention.
                h_full = h.detach()[0].float().view(h.shape[1], self.n_mlp, self.g)
                def bwd(grad_h, _h=h_full, _li=li):
                    g_act = grad_h.detach()[0].float().view(_h.shape)
                    d = (_h * g_act).sum(dim=(0, 2))
                    self.mlp_tay[_li] += d * d
                h.register_hook(bwd)
        return fn

    def att_hook(self, li):
        def fn(mod, inp):
            h = inp[0]
            sel = self._sel_on(h.device)
            x = h.detach()[0][sel].float()
            sq = x * x
            self.att_sq[li] += sq.sum(0)
            tr = sq.view(sq.shape[0], self.kv, self.gw).sum(-1).sqrt()
            self.att_emb[li] += tr.T @ self._R_on(h.device)
            self.att_sum[li] += tr.sum(0)
            if self.with_grads and h.requires_grad:
                h_full = h.detach()[0].float().view(h.shape[1], self.kv, self.gw)
                def bwd(grad_h, _h=h_full, _li=li):
                    g_act = grad_h.detach()[0].float().view(_h.shape)
                    d = (_h * g_act).sum(dim=(0, 2))
                    self.att_tay[_li] += d * d
                h.register_hook(bwd)
        return fn


def _rows(w, n, width):
    """Sum a per-row quantity into n contiguous groups of `width` rows."""
    return w.view(n, width).sum(1)


def _score_layer(layer, li, acc, want_mlp, want_attn):
    """Raw wanda / magnitude / taylor per particle for one layer, plus param counts."""
    out = {}
    f = lambda m: m.weight.detach().float()
    tok_denom = float(max(acc.tokens, 1))
    samp_denom = float(max(acc.n_samples, 1))
    if want_mlp:
        m, n, g = layer.mlp, acc.n_mlp, acc.g
        wg, wu, wd = f(m.gate_proj), f(m.up_proj), f(m.down_proj)
        col = (wd * wd).sum(0)
        wanda = _rows(col * (acc.mlp_sq[li] / tok_denom), n, g).sqrt()
        mag = _rows((wg * wg).sum(1) + (wu * wu).sum(1) + col, n, g).sqrt()
        if acc.with_grads:
            grad = (acc.mlp_tay[li] / tok_denom).sqrt()
        else:
            grad = torch.zeros(n)
        hidden = wd.shape[0]
        per = g * 3 * hidden + g * sum(1 for p in (m.gate_proj, m.up_proj) if p.bias is not None)
        out["mlp"] = (wanda, mag, grad, per)
    if want_attn:
        a, kv, gw = layer.self_attn, acc.kv, acc.gw
        wq, wk, wv, wo = f(a.q_proj), f(a.k_proj), f(a.v_proj), f(a.o_proj)
        hd = wk.shape[0] // kv
        col = (wo * wo).sum(0)
        wanda = _rows(col * (acc.att_sq[li] / tok_denom), kv, gw).sqrt()
        mag = (_rows((wq * wq).sum(1), kv, gw) + _rows((wk * wk).sum(1), kv, hd)
               + _rows((wv * wv).sum(1), kv, hd) + _rows(col, kv, gw)).sqrt()
        if acc.with_grads:
            grad = (acc.att_tay[li] / tok_denom).sqrt()
        else:
            grad = torch.zeros(kv)
        hidden = wo.shape[0]
        per = 2 * gw * hidden + 2 * hd * hidden
        per += (gw if a.q_proj.bias is not None else 0) + sum(hd for p in (a.k_proj, a.v_proj) if p.bias is not None)
        out["attn_head"] = (wanda, mag, grad, per)
    return out


def run_extract(spec, out_dir, stage="pre_prune", parent=None, channel_map=None, model_path=None,
                keep_mask_ref=None, log=print):
    sc = spec["scoring"]
    model, tok, dev = load_model(spec["model_id"], spec["device"], spec["dtype"], model_path)
    info = describe(model)
    samples, fingerprint = build_calibration(spec, tok, split="calib")
    L = info["n_layers"]
    want_mlp = sc["granularity"] in ("mlp_channel", "mlp_and_attn")
    want_attn = sc["granularity"] in ("attn_head", "mlp_and_attn")

    parent_manifest = None
    if stage == "post_ft":
        if not (parent and channel_map):
            raise ValueError("post_ft extraction needs --parent and --channel-map")
        parent_manifest = schema.read_json(f"{parent}/manifest.json")
        cmap = schema.read_json(channel_map)
        if parent_manifest["calibration_fingerprint"] != fingerprint:
            raise ValueError("calibration fingerprint differs from the parent run; pre and post would not be comparable")
        g = parent_manifest["group_sizes"]["mlp"]
        orig_dims = parent_manifest["layer_dims"]
    else:
        g = choose_group_size(L, info["intermediate"], L * info["kv_heads"] if want_attn else 0, sc["max_particles"]) if want_mlp else 1
        cmap = None
        orig_dims = {"n_layers": L, "hidden": info["hidden"], "intermediate": info["intermediate"],
                     "heads": info["heads"], "kv_heads": info["kv_heads"], "head_dim": info["head_dim"]}
    if info["intermediate"] % g:
        raise ValueError(f"intermediate size {info['intermediate']} is not divisible by group size {g}")

    with_grads = bool(sc["with_grads"])
    layers = decoder_layers(model)
    acc = _Acc(layers, info, g, sc["sketch_dim"], want_mlp, want_attn, with_grads)
    hooks = []
    # Never allocate weight gradients during extraction; enable grad only on the input embeddings when needed.
    for p in model.parameters():
        p.requires_grad_(False)
    if with_grads:
        emb_mod = model.get_input_embeddings()
        hooks.append(emb_mod.register_forward_hook(lambda m, inp, out: out.requires_grad_(True)))
    for li, layer in enumerate(layers):
        if want_mlp:
            hooks.append(layer.mlp.down_proj.register_forward_pre_hook(acc.mlp_hook(li)))
        if want_attn:
            hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(acc.att_hook(li)))

    t0 = time.time()
    seed = spec["calibration"]["seed"]
    for si, s in enumerate(samples):
        ids = s["input_ids"].unsqueeze(0).to(dev)
        # Align hooks with causal next-token prediction: position t predicts token t+1.
        pred_mask = torch.zeros_like(s["focus"])
        pred_mask[:-1] = s["focus"][1:]
        if not pred_mask.any():
            pred_mask = s["focus"]
        n_sel = int(pred_mask.sum())
        gen = torch.Generator().manual_seed(seed * 100003 + s["record"])
        R_cpu = torch.randn(n_sel, sc["sketch_dim"], generator=gen)
        acc.begin_sample(pred_mask, R_cpu)
        if with_grads:
            labels = ids.clone()
            labels[0, ~s["focus"].to(dev)] = -100
            n_pred = int((labels[0, 1:] != -100).sum())
            if n_pred > 0:
                # Scale mean loss by token count so d = sum_{t, j} h * dL_s/dh weights every target token equally.
                loss = model(input_ids=ids, labels=labels).loss.float() * float(n_pred)
                loss.backward()
        else:
            with torch.no_grad():
                model(input_ids=ids)
        if (si + 1) % 16 == 0 or si + 1 == len(samples):
            log(f"  calibration {si + 1}/{len(samples)}  ({time.time() - t0:.1f}s)")
    for h in hooks:
        h.remove()

    cols = {k: [] for k in ("layer", "module", "chan", "orig", "wanda", "mag", "grad", "params", "emb", "pos")}
    for li, layer in enumerate(layers):
        res = _score_layer(layer, li, acc, want_mlp, want_attn)
        for module in schema.MODULES:
            if module not in res:
                continue
            wanda, mag, grad, per = res[module]
            n = len(wanda)
            chan = np.arange(n, dtype=np.int32)
            key = "mlp" if module == "mlp" else "attn"
            if cmap is not None:
                orig = np.asarray(cmap["layers"][str(li)][key], dtype=np.int32)
                if len(orig) != n:
                    raise ValueError(f"channel map layer {li} {key}: {len(orig)} entries but the model has {n}")
            else:
                orig = chan
            n_orig = orig_dims["intermediate"] // g if module == "mlp" else orig_dims["kv_heads"]
            emb, tot = (acc.mlp_emb, acc.mlp_sum) if module == "mlp" else (acc.att_emb, acc.att_sum)
            sum_r = acc.sum_r.to(emb[li].device)
            centred = emb[li] - torch.outer(tot[li] / max(acc.tokens, 1), sum_r)
            cols["layer"].append(np.full(n, li, dtype=np.int32))
            cols["module"].append(np.full(n, module))
            cols["chan"].append(chan)
            cols["orig"].append(orig)
            cols["wanda"].append(wanda.cpu().numpy())
            cols["mag"].append(mag.cpu().numpy())
            cols["grad"].append(grad.cpu().numpy())
            cols["params"].append(np.full(n, per, dtype=np.int64))
            cols["emb"].append(centred.cpu().numpy())
            cols["pos"].append(schema.init_pos(li, module, orig, n_orig, orig_dims["n_layers"]))
    A = {k: np.concatenate(v) for k, v in cols.items()}
    N = len(A["layer"])
    log(f"  {N} particles (mlp group size {g}), {acc.tokens} calibration tokens")

    arrays = {
        "particle_id": np.array([schema.particle_id(l, m, o) for l, m, o in zip(A["layer"], A["module"], A["orig"])]),
        "layer_idx": A["layer"], "module_type": A["module"], "channel_idx": A["chan"], "orig_channel_idx": A["orig"],
        "init_pos": A["pos"], "param_count": A["params"],
    }
    for metric in schema.METRICS:
        raw = A[metric].astype(np.float32)
        norm, gnorm = np.zeros(N, np.float32), np.zeros(N, np.float32)
        for module in schema.MODULES:
            mm = A["module"] == module
            if not mm.any():
                continue
            gnorm[mm] = schema.rank_norm(raw[mm])
            for li in range(L):
                sel = mm & (A["layer"] == li)
                norm[sel] = schema.rank_norm(raw[sel])
        arrays[f"score_{metric}"], arrays[f"score_norm_{metric}"], arrays[f"score_gnorm_{metric}"] = raw, norm, gnorm

    # Neighbours come from the wide sketch (less projection noise), the stored 32D is its PCA.
    emb = A["emb"].astype(np.float32)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    t0 = time.time()
    arrays["neighbor_idx"], sim = knn_cosine(emb, sc["knn_k"], "cpu" if dev == "cpu" else dev)
    arrays["neighbor_sim"] = sim.astype(np.float16)
    log(f"  kNN k={sc['knn_k']} over {N} particles in {time.time() - t0:.2f}s")
    q = min(32, emb.shape[1], N)
    _, _, vt = np.linalg.svd(emb - emb.mean(0), full_matrices=False) if N <= 4096 else \
        torch.linalg.svd(torch.from_numpy(emb - emb.mean(0)), full_matrices=False)
    vt = np.asarray(vt)[:q]
    e32 = np.zeros((N, 32), np.float32)
    e32[:, :q] = (emb - emb.mean(0)) @ vt.T
    arrays["embed_32d"] = e32.astype(np.float16)

    counts = {m: int((A["module"] == m).sum()) for m in schema.MODULES}
    manifest = {
        "schema_version": schema.SCHEMA_VERSION,
        "run_id": f"{spec['task_name']}-{stage}-{fingerprint[:8]}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}",
        "stage": stage,
        "parent_run_id": parent_manifest["run_id"] if parent_manifest else None,
        "keep_mask_ref": keep_mask_ref,
        "task_name": spec["task_name"],
        "model_id": spec["model_id"],
        "model_path": model_path,
        "calibration_fingerprint": fingerprint,
        "calibration": {k: spec["calibration"][k] for k in ("format", "max_samples", "max_seq_len", "seed", "mask_prompt")},
        "calibration_samples": len(samples),
        "calibration_tokens": acc.tokens,
        "layer_dims": orig_dims,
        "current_dims": {"n_layers": L, "hidden": info["hidden"], "intermediate": info["intermediate"],
                         "heads": info["heads"], "kv_heads": info["kv_heads"], "head_dim": info["head_dim"]},
        "group_sizes": {"mlp": g, "attn": 1},
        "particle_counts": {**counts, "total": N},
        "granularity": sc["granularity"],
        "with_grads": with_grads,
        "sketch_dim": sc["sketch_dim"],
        "knn_k": int(arrays["neighbor_idx"].shape[1]),
        "total_params": info["total_params"],
        "layer_spacing": schema.LAYER_SPACING,
        "pruning_defaults": spec["pruning"],
        "created_utc": schema.utc_now(),
    }
    schema.save_run(out_dir, arrays, manifest)
    log(f"  wrote {out_dir}/prune_run.npz and manifest.json")
    return arrays, manifest, (model, acc)
