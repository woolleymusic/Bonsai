"""Structured cut into a valid smaller HF checkpoint, plus recovery fine-tune."""
import copy
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from . import schema
from .calibrate import build_calibration
from .models import ATTN_PROJ, MLP_PROJ, decoder_layers, describe, load_model


def effective_keep(keep_mask, arrays, manifest, min_keep, allow_equalise=False, align_mlp=None):
    """Turn a keep mask into uniform per-layer keep lists in CURRENT channel indices.

    HF dense configs carry one intermediate_size and one head count for every layer,
    so each module type must keep the same count K in every layer. If keep_mask has
    unequal per-layer counts (e.g. from global_score mode), this raises ValueError
    unless allow_equalise=True, because equalising replaces the cross-layer allocation
    with uniform per-layer top-K (equivalent to layer_rank).

    Optional align_mlp (e.g. 64 or 128) snaps kept MLP intermediate_size (K * g)
    to a multiple of align_mlp for local quantization / inference runtimes.
    """
    metric = keep_mask.get("metric", "wanda")
    score = arrays[f"score_{metric}"]
    layer, module = arrays["layer_idx"], arrays["module_type"]
    L = manifest["current_dims"]["n_layers"]
    mlp_g = manifest["group_sizes"]["mlp"]
    eff = {"orig": {}, "current": {}, "changed_layers": [], "overridden_particles": 0}
    for m, key in (("mlp", "mlp"), ("attn_head", "attn")):
        if not (module == m).any():
            continue
        n = int(((module == m) & (layer == 0)).sum())
        counts = [len(keep_mask["layers"][str(li)].get(key, [])) for li in range(L)]
        if len(set(counts)) > 1 and not allow_equalise:
            raise ValueError(
                f"keep_mask ({keep_mask.get('threshold_mode')}) asks for unequal {key} counts across layers "
                f"(min={min(counts)}, max={max(counts)}), which uniform HF configs cannot represent. "
                f"Equalising would flatten this to uniform per-layer top-K (layer_rank). "
                f"Use threshold_mode='layer_rank' or pass --allow-equalise explicitly."
            )
        floor_k = max(math.ceil(min_keep * n - 1e-9), 1)
        K = max(int(round(sum(counts) / L)), floor_k)
        if m == "mlp" and align_mlp and align_mlp > mlp_g and align_mlp % mlp_g == 0:
            step = align_mlp // mlp_g
            snapped = int(round(K / step)) * step
            if snapped < floor_k:
                snapped = math.ceil(floor_k / step) * step
            K = min(max(snapped, step), (n // step) * step) if n >= step else K
        for li in range(L):
            sel = np.where((layer == li) & (module == m))[0]
            asked = set(keep_mask["layers"][str(li)].get(key, []))
            if len(asked) == K:
                pick = [i for i in sel if int(arrays["orig_channel_idx"][i]) in asked]
            else:
                order = sorted(sel, key=lambda i: (int(arrays["orig_channel_idx"][i]) in asked, score[i]), reverse=True)
                pick = order[:K]
                eff["changed_layers"].append([li, key, len(asked), K])
            pick = sorted(pick, key=lambda i: int(arrays["channel_idx"][i]))
            picked_orig = [int(arrays["orig_channel_idx"][i]) for i in pick]
            eff["overridden_particles"] += len(set(picked_orig) ^ asked)
            eff["orig"].setdefault(str(li), {})[key] = picked_orig
            eff["current"].setdefault(str(li), {})[key] = [int(arrays["channel_idx"][i]) for i in pick]
    return eff


def _index(groups, width, device):
    g = torch.as_tensor(groups, dtype=torch.long, device=device)
    return (g[:, None] * width + torch.arange(width, device=device)[None, :]).reshape(-1)


def slice_model(model, current_keep, g):
    """Build a smaller model of the same class holding only the kept channels."""
    info = describe(model)
    names = {id(m): n for n, m in model.named_modules()}
    state = {k: v for k, v in model.state_dict().items()}
    hd, qper = info["head_dim"], info["q_per_kv"]
    new_inter, new_kv = info["intermediate"], info["kv_heads"]
    for li, layer in enumerate(decoder_layers(model)):
        keep = current_keep[str(li)]
        if "mlp" in keep:
            idx = _index(keep["mlp"], g, "cpu")
            new_inter = len(idx)
            for pn in MLP_PROJ:
                base = names[id(getattr(layer.mlp, pn))]
                w = state[base + ".weight"]
                dev_idx = idx.to(w.device)
                if pn == "down_proj":
                    state[base + ".weight"] = w[:, dev_idx].clone()
                else:
                    state[base + ".weight"] = w[dev_idx].clone()
                    if base + ".bias" in state:
                        state[base + ".bias"] = state[base + ".bias"][dev_idx].clone()
        if "attn" in keep:
            new_kv = len(keep["attn"])
            q_idx, kv_idx = _index(keep["attn"], qper * hd, "cpu"), _index(keep["attn"], hd, "cpu")
            for pn in ATTN_PROJ:
                base = names[id(getattr(layer.self_attn, pn))]
                w = state[base + ".weight"]
                if pn == "o_proj":
                    state[base + ".weight"] = w[:, q_idx.to(w.device)].clone()
                else:
                    idx = (q_idx if pn == "q_proj" else kv_idx).to(w.device)
                    state[base + ".weight"] = w[idx].clone()
                    if base + ".bias" in state:
                        state[base + ".bias"] = state[base + ".bias"][idx].clone()
    cfg = copy.deepcopy(model.config)
    cfg.intermediate_size = new_inter
    cfg.num_key_value_heads = new_kv
    cfg.num_attention_heads = new_kv * qper
    cfg.head_dim = hd  # hidden_size // heads no longer gives the head width
    p0 = next(model.parameters())
    new = type(model)(cfg).to(p0.device, p0.dtype)
    missing, unexpected = new.load_state_dict(state, strict=False)
    bad = [k for k in list(missing) + list(unexpected) if "lm_head" not in k]
    if bad:
        raise RuntimeError(f"pruned state dict does not fit the new config: {bad[:5]}")
    new.eval()
    return new


def masked_copy_logits(model, current_keep, g, ids):
    """Logits of the ORIGINAL model with the cut channels zeroed at their output.
    The sliced model must reproduce these exactly; that is the correctness check."""
    info = describe(model)
    hd, qper = info["head_dim"], info["q_per_kv"]
    saved = []
    with torch.no_grad():
        for li, layer in enumerate(decoder_layers(model)):
            keep = current_keep[str(li)]
            for key, lin, width in (("mlp", layer.mlp.down_proj, g), ("attn", layer.self_attn.o_proj, qper * hd)):
                if key in keep:
                    saved.append((lin, lin.weight.detach().clone()))
                    mask = torch.zeros(lin.in_features, dtype=torch.bool, device=lin.weight.device)
                    mask[_index(keep[key], width, lin.weight.device)] = True
                    lin.weight[:, ~mask] = 0
        out = model(input_ids=ids).logits.float().clone()
        for lin, w in saved:
            lin.weight.copy_(w)
    return out


def run_prune(spec, run_dir, keep_mask_path, out_dir, allow_equalise=False, align_mlp=None, log=print):
    arrays, manifest = schema.load_run(run_dir)
    keep_mask = schema.read_json(keep_mask_path)
    if keep_mask["run_id"] != manifest["run_id"]:
        raise ValueError("keep mask was exported from a different run")
    if not manifest.get("model_path") and spec["model_id"] != manifest["model_id"]:
        raise ValueError(f"spec model_id ({spec['model_id']}) does not match run manifest ({manifest['model_id']})")
    min_keep = float(keep_mask["min_keep_per_layer"]) if "min_keep_per_layer" in keep_mask else spec["pruning"]["min_keep_per_layer"]
    align = align_mlp if align_mlp is not None else spec["pruning"].get("align_mlp")
    eff = effective_keep(keep_mask, arrays, manifest, min_keep, allow_equalise=allow_equalise, align_mlp=align)
    g = manifest["group_sizes"]["mlp"]
    model, tok, dev = load_model(spec["model_id"], spec["device"], spec["dtype"], manifest.get("model_path"))
    before = sum(p.numel() for p in model.parameters())
    samples, _ = build_calibration(spec, tok, split="calib")
    ids = samples[0]["input_ids"][:64].unsqueeze(0).to(dev)
    ref = masked_copy_logits(model, eff["current"], g, ids)
    pruned = slice_model(model, eff["current"], g)
    with torch.no_grad():
        got = pruned(input_ids=ids).logits.float()
    diff = float((got - ref).abs().max())
    tol = 2e-2 if spec["dtype"] in ("float16", "bfloat16") else 1e-3
    if not math.isfinite(diff) or diff > tol:
        raise RuntimeError(f"sliced model logits diverged from masked original: max diff {diff:.3e} > {tol:.1e}")
    after = sum(p.numel() for p in pruned.parameters())
    mdir = os.path.join(out_dir, "model")
    os.makedirs(mdir, exist_ok=True)
    pruned.save_pretrained(mdir)
    tok.save_pretrained(mdir)
    schema.write_json(os.path.join(out_dir, "parent_channel_map.json"), {
        "schema_version": schema.SCHEMA_VERSION, "parent_run_id": manifest["run_id"],
        "group_sizes": manifest["group_sizes"], "layers": eff["orig"]})
    kept_ids = set()
    for li, d in eff["orig"].items():
        for key, lst in d.items():
            kept_ids.update(schema.particle_id(int(li), "mlp" if key == "mlp" else "attn_head", o) for o in lst)
    schema.write_json(os.path.join(out_dir, "keep_mask_effective.json"), {
        **{k: keep_mask[k] for k in ("schema_version", "run_id", "tau", "metric", "threshold_mode")},
        "tau_attn": keep_mask.get("tau_attn"),
        "min_keep_per_layer": min_keep, "align_mlp": align,
        "equalised_layers": eff["changed_layers"], "overridden_particles": eff["overridden_particles"],
        "kept_count": len(kept_ids), "kept_particle_ids": sorted(kept_ids), "layers": eff["orig"],
        "head_dim": manifest["current_dims"]["head_dim"]})
    report = {"params_before": before, "params_after": after, "param_reduction": 1 - after / before,
              "max_logit_diff_vs_masked_original": diff, "equalised_layers": len(eff["changed_layers"]),
              "overridden_particles": eff["overridden_particles"], "align_mlp": align,
              "intermediate_size": pruned.config.intermediate_size,
              "num_attention_heads": pruned.config.num_attention_heads,
              "num_key_value_heads": pruned.config.num_key_value_heads,
              "head_dim": pruned.config.head_dim}
    schema.write_json(os.path.join(out_dir, "prune_report.json"), report)
    log(f"  {before:,} -> {after:,} params ({report['param_reduction']:.1%} smaller), "
        f"max logit diff vs masked original {diff:.2e}")
    if eff["overridden_particles"]:
        log(f"  note: {len(eff['changed_layers'])} layer-groups adjusted ({eff['overridden_particles']} particles differed from input mask)")
    if pruned.config.num_attention_heads * pruned.config.head_dim != manifest["current_dims"]["hidden"]:
        log(f"  note: num_attention_heads * head_dim ({pruned.config.num_attention_heads}*{pruned.config.head_dim}) != hidden_size ({manifest['current_dims']['hidden']}); requires loaders that respect config.head_dim")
    return report


# ---------- recovery ----------

class LoRALinear(torch.nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        dev = base.weight.device
        self.A = torch.nn.Parameter(torch.empty(r, base.in_features, device=dev))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=dev))
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x.to(self.A.dtype), self.A), self.B).to(x.dtype) * self.scale

    def merged(self):
        with torch.no_grad():
            self.base.weight += (self.B @ self.A).to(self.base.weight.dtype) * self.scale
        return self.base


def eval_loss(model, samples, dev):
    tot, n = 0.0, 0
    with torch.no_grad():
        for s in samples:
            ids = s["input_ids"].unsqueeze(0).to(dev)
            logits = model(input_ids=ids).logits.float()[0, :-1]
            tgt, focus = ids[0, 1:], s["focus"][1:].to(dev)
            if focus.any():
                tot += float(F.cross_entropy(logits[focus], tgt[focus], reduction="sum"))
                n += int(focus.sum())
    return tot / max(n, 1)


def split_holdout(samples, frac):
    k = max(1, int(round(len(samples) * frac))) if len(samples) > 4 and frac > 0 else 0
    return (samples[:-k], samples[-k:]) if k else (samples, samples)


def run_recover(spec, model_path, out_dir, log=print):
    rc = spec["recovery"]
    method = rc["method"] if rc["enabled"] else "none"
    if method not in ("none", "lora", "full_ft"):
        raise ValueError(f"recovery.method must be 'lora', 'full_ft', or 'none', got {method!r}")
    # Respect spec['dtype'] for LoRA/eval so 7B+ models do not OOM in float32; keep fp16 full_ft in float32 master weights.
    load_dtype = "float32" if (method == "full_ft" and spec["dtype"] == "float16") else spec["dtype"]
    model, tok, dev = load_model(spec["model_id"], spec["device"], load_dtype, model_path)
    train, _ = build_calibration(spec, tok, split="calib")
    held, _ = build_calibration(spec, tok, split="holdout")
    held_separate = not ({s["record"] for s in train} & {s["record"] for s in held}) if not spec["calibration"].get("eval_path") else True
    loss0 = eval_loss(model, held, dev)
    curve = []
    if method != "none":
        for p in model.parameters():
            p.requires_grad_(method == "full_ft")
        wrapped = []
        if method == "lora":
            for layer in decoder_layers(model):
                for owner, names in ((layer.mlp, MLP_PROJ), (layer.self_attn, ATTN_PROJ)):
                    for n in names:
                        w = LoRALinear(getattr(owner, n), rc["lora_r"], rc["lora_alpha"])
                        setattr(owner, n, w)
                        wrapped.append((owner, n, w))
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=rc["lr"], weight_decay=0.0)
        total_steps = max(1, int(rc["steps"]))
        warmup = max(1, total_steps // 10)
        def lr_mult(st):
            if st < warmup:
                return float(st + 1) / float(warmup)
            prog = (st - warmup) / float(max(1, total_steps - warmup))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)
        grad_accum = max(1, min(int(rc.get("grad_accum", 4)), len(train)))
        rng = random.Random(spec["calibration"]["seed"])
        model.train()
        order = []
        for step in range(total_steps):
            opt.zero_grad()
            step_loss = 0.0
            for _ in range(grad_accum):
                if not order:
                    order = list(range(len(train)))
                    rng.shuffle(order)
                s = train[order.pop()]
                ids = s["input_ids"].unsqueeze(0).to(dev)
                labels = ids.clone()
                labels[0, ~s["focus"].to(dev)] = -100
                loss = model(input_ids=ids, labels=labels).loss
                (loss / grad_accum).backward()
                step_loss += loss.item() / grad_accum
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            curve.append(step_loss)
            if (step + 1) % 25 == 0 or step + 1 == total_steps:
                log(f"  step {step + 1}/{total_steps}  loss {sum(curve[-25:]) / len(curve[-25:]):.4f}")
        for owner, n, w in wrapped:
            setattr(owner, n, w.merged())
        model.eval()
    loss1 = eval_loss(model, held, dev)
    mdir = os.path.join(out_dir, "model")
    os.makedirs(mdir, exist_ok=True)
    model.save_pretrained(mdir)
    tok.save_pretrained(mdir)
    report = {"method": method, "steps": rc["steps"] if method != "none" else 0, "dtype": load_dtype,
              "grad_accum": rc.get("grad_accum", 4) if method != "none" else 0,
              "train_samples": len(train), "heldout_samples": len(held), "heldout_is_separate": held_separate,
              "heldout_loss_before": loss0, "heldout_loss_after": loss1, "train_loss_curve": curve}
    schema.write_json(os.path.join(out_dir, "recover_report.json"), report)
    log(f"  held-out loss {loss0:.4f} -> {loss1:.4f} ({method}, dtype={load_dtype})")
    return report
