"""End-to-end smoke test on a synthetic 4-layer Qwen2 model. Run: python tests/smoke.py"""
import json, os, shutil, sys, tempfile, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prune_viz import schema, sim_export
from prune_viz.calibrate import load_spec, build_calibration
from prune_viz.extract import run_extract, knn_cosine
from prune_viz.models import load_model, describe, decoder_layers, UnsupportedArchitecture
from prune_viz.prune_and_ft import run_prune, run_recover

results = []
def check(name, ok, detail=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

tmp = tempfile.mkdtemp(prefix="pv_smoke_")
quiet = lambda *a, **k: None
try:
    rng = np.random.default_rng(0)
    words = "alpha beta gamma delta render node graph prune layer weight tensor loop mask keep".split()
    with open(f"{tmp}/c.jsonl", "w") as f:
        for i in range(40):
            f.write(json.dumps({"input": " ".join(rng.choice(words, 12)), "output": " ".join(rng.choice(words, 20))}) + "\n")
    spec_path = f"{tmp}/spec.json"
    json.dump({"task_name": "smoke", "model_id": "synthetic:qwen2-tiny", "device": "cpu", "dtype": "float32",
               "calibration": {"path": "c.jsonl", "format": "input_output", "max_samples": 24, "max_seq_len": 96, "seed": 7},
               "scoring": {"with_grads": True, "max_particles": 300, "knn_k": 8, "sketch_dim": 64},
               "pruning": {"min_keep_per_layer": 0.25},
               "recovery": {"method": "lora", "steps": 30, "lr": 1e-3, "lora_r": 4}}, open(spec_path, "w"))
    spec = load_spec(spec_path)

    # 1 determinism and strict holdout separation
    _, tok, _ = load_model(spec["model_id"], "cpu")
    s1, f1 = build_calibration(spec, tok, split="calib"); s2, f2 = build_calibration(spec, tok, split="calib")
    sh, _ = build_calibration(spec, tok, split="holdout")
    check("calibration is deterministic", f1 == f2 and all(torch.equal(a["input_ids"], b["input_ids"]) for a, b in zip(s1, s2)), f1[:12])
    check("strict holdout has zero calibration leakage", len(sh) > 0 and not ({s["record"] for s in s1} & {s["record"] for s in sh}),
          f"calib={len(s1)} holdout={len(sh)}")
    check("target-token focus mask", all(0 < int(s["focus"].sum()) < len(s["focus"]) for s in s1))

    # 2 extract
    arrays, man, (model, acc) = run_extract(spec, f"{tmp}/pre", log=quiet)
    N = len(arrays["particle_id"])
    check("schema arrays and shapes", arrays["embed_32d"].shape == (N, 32) and arrays["neighbor_idx"].shape == (N, 8)
          and arrays["init_pos"].shape == (N, 3) and arrays["embed_32d"].dtype == np.float16, f"N={N} g={man['group_sizes']['mlp']}")
    check("particle budget respected", N <= 300 and len(set(arrays["particle_id"])) == N)

    # 3 wanda vs direct recompute (causal-shifted hook alignment & per-token RMS)
    g = man["group_sizes"]["mlp"]; layer = decoder_layers(model)[1]; caught = []
    h = layer.mlp.down_proj.register_forward_pre_hook(lambda m, i: caught.append(i[0].detach()[0]))
    sq = torch.zeros(layer.mlp.down_proj.in_features, dtype=torch.float64)
    tot_tok = 0
    with torch.no_grad():
        for s in s1:
            pm = torch.zeros_like(s["focus"]); pm[:-1] = s["focus"][1:]
            if not pm.any(): pm = s["focus"]
            model(input_ids=s["input_ids"].unsqueeze(0)); sq += (caught.pop()[pm].double() ** 2).sum(0)
            tot_tok += int(pm.sum())
    h.remove()
    wd = layer.mlp.down_proj.weight.detach().double()
    direct = ((wd ** 2).sum(0) * (sq / tot_tok)).view(-1, g).sum(1).sqrt().numpy()
    sel = (arrays["layer_idx"] == 1) & (arrays["module_type"] == "mlp")
    err = np.abs(arrays["score_wanda"][sel] - direct).max() / direct.max()
    check("wanda matches direct recompute", err < 1e-5, f"rel err {err:.1e}")

    # 3b behavioral Taylor check: correlates with true per-sample leave-one-group-out loss RMS delta
    base_losses = []
    with torch.no_grad():
        for s in s1:
            ids = s["input_ids"].unsqueeze(0); lab = ids.clone(); lab[0, ~s["focus"]] = -100
            n_pred = int((lab[0, 1:] != -100).sum())
            base_losses.append(float(model(input_ids=ids, labels=lab).loss) * n_pred)
    l0 = decoder_layers(model)[0]; w0 = l0.mlp.down_proj.weight.detach().clone()
    emp = []
    n_g = l0.mlp.down_proj.in_features // g
    with torch.no_grad():
        for gi in range(0, n_g, 4):
            l0.mlp.down_proj.weight[:, gi * g:(gi + 1) * g] = 0
            ds = []
            for si, s in enumerate(s1):
                ids = s["input_ids"].unsqueeze(0); lab = ids.clone(); lab[0, ~s["focus"]] = -100
                n_pred = int((lab[0, 1:] != -100).sum())
                ds.append(float(model(input_ids=ids, labels=lab).loss) * n_pred - base_losses[si])
            l0.mlp.down_proj.weight.copy_(w0)
            emp.append(np.sqrt(np.mean(np.square(ds))))
    sel0 = (arrays["layer_idx"] == 0) & (arrays["module_type"] == "mlp")
    tay0 = arrays["score_grad"][sel0][::4]
    r_tay = float(np.corrcoef(np.argsort(np.argsort(tay0)), np.argsort(np.argsort(emp)))[0, 1])
    check("taylor predicts true leave-one-group-out loss delta", arrays["score_grad"].max() > 0 and r_tay > 0.90, f"spearman {r_tay:.3f}")
    check("extraction allocates zero parameter gradients", all(p.grad is None for p in model.parameters()))
    ok = all(abs(np.sort(arrays["score_norm_wanda"][(arrays["layer_idx"] == l) & (arrays["module_type"] == "mlp")])[0] - 0.5 / sel.sum()) < 1e-6 for l in range(4))
    check("rank normalisation in (0,1) per layer", ok and arrays["score_gnorm_wanda"].min() > 0 and arrays["score_gnorm_wanda"].max() < 1)

    # 4 keep mask + floor + 2-KV-head GQA protection
    mask = sim_export.keep_mask_from_run(arrays, man, 0.45, 0.25, "wanda", "layer_rank")
    schema.write_json(f"{tmp}/keep.json", mask)
    hard = sim_export.keep_mask_from_run(arrays, man, 0.99, 0.25, "wanda", "global_score")
    floor_ok = all(len(v["mlp"]) >= int(np.ceil(0.25 * sel.sum())) and len(v["attn"]) >= 1 for v in hard["layers"].values())
    check("safety floor holds at tau=0.99", floor_ok, f"{len(hard['floor_hit'])} groups on the floor")

    spec_2kv = json.loads(json.dumps(spec)); spec_2kv["model_id"] = "synthetic:qwen2-2kv"
    a2, m2_man, _ = run_extract(spec_2kv, f"{tmp}/pre2kv", log=quiet)
    km_prot = sim_export.keep_mask_from_run(a2, m2_man, 0.41, 0.20, "wanda", "layer_rank")
    km_cut = sim_export.keep_mask_from_run(a2, m2_man, 0.41, 0.20, "wanda", "layer_rank", tau_attn=0.41)
    check("2-KV-head GQA protected by default, cuttable with tau_attn",
          all(len(v["attn"]) == 2 for v in km_prot["layers"].values()) and all(len(v["attn"]) == 1 for v in km_cut["layers"].values()))

    # 5 prune + alignment + global_score guard + viewer floor honoured
    rep = run_prune(spec, f"{tmp}/pre", f"{tmp}/keep.json", f"{tmp}/pruned", log=quiet)
    check("pruned model equals masked original", rep["max_logit_diff_vs_masked_original"] < 1e-4,
          f"{rep['param_reduction']:.1%} smaller, max logit diff {rep['max_logit_diff_vs_masked_original']:.1e}")
    rep_al = run_prune(spec, f"{tmp}/pre", f"{tmp}/keep.json", f"{tmp}/pruned_al", align_mlp=16, log=quiet)
    check("align_mlp produces aligned intermediate_size", rep_al["intermediate_size"] % 16 == 0, f"intermediate={rep_al['intermediate_size']}")
    m2, _, _ = load_model(spec["model_id"], "cpu", model_path=f"{tmp}/pruned/model")
    d2 = describe(m2)
    check("pruned checkpoint reloads from disk", d2["intermediate"] == rep["intermediate_size"] and d2["kv_heads"] == rep["num_key_value_heads"],
          f"intermediate {d2['intermediate']}, heads {d2['heads']}/{d2['kv_heads']}, head_dim {d2['head_dim']}")
    schema.write_json(f"{tmp}/keep_g.json", sim_export.keep_mask_from_run(arrays, man, 0.5, 0.25, "wanda", "global_score"))
    refused = False
    try:
        run_prune(spec, f"{tmp}/pre", f"{tmp}/keep_g.json", f"{tmp}/pruned_g_fail", log=quiet)
    except ValueError:
        refused = True
    repg = run_prune(spec, f"{tmp}/pre", f"{tmp}/keep_g.json", f"{tmp}/pruned_g", allow_equalise=True, log=quiet)
    check("global_score refused without allow_equalise, works with opt-in",
          refused and repg["max_logit_diff_vs_masked_original"] < 1e-4 and repg["overridden_particles"] > 0,
          f"{repg['equalised_layers']} layers, {repg['overridden_particles']} overridden")

    # 6 recover + post extract + overlay
    rr = run_recover(spec, f"{tmp}/pruned/model", f"{tmp}/rec", log=quiet)
    check("LoRA recovery lowers held-out loss", rr["heldout_loss_after"] < rr["heldout_loss_before"], f"{rr['heldout_loss_before']:.3f} -> {rr['heldout_loss_after']:.3f}")
    post, pman, _ = run_extract(spec, f"{tmp}/post", stage="post_ft", parent=f"{tmp}/pre", channel_map=f"{tmp}/pruned/parent_channel_map.json",
                                model_path=f"{tmp}/rec/model", keep_mask_ref=f"{tmp}/keep.json", log=quiet)
    eff = schema.read_json(f"{tmp}/pruned/keep_mask_effective.json")
    pos_of = {p: i for i, p in enumerate(arrays["particle_id"])}
    same_pos = all(np.allclose(post["init_pos"][i], arrays["init_pos"][pos_of[p]]) for i, p in enumerate(post["particle_id"]))
    check("post-FT particle ids align 1:1", set(post["particle_id"]) == set(eff["kept_particle_ids"]) and same_pos, f"{len(post['particle_id'])} survivors")
    ov = sim_export.build_overlay(arrays, man, post, pman)
    check("overlay diff", int((~ov["pruned_mask"]).sum()) == len(post["particle_id"]) and abs(float(ov["delta_score_wanda"][~ov["pruned_mask"]].mean())) < 1e-6)
    b = sim_export.build_bundle(arrays, man, ov)
    json.dump(b, open(f"{tmp}/bundle.json", "w"))
    check("viewer bundle builds", b["n"] == N and "overlay" in b, f"{os.path.getsize(f'{tmp}/bundle.json') / 1e3:.0f} kB")

    # 7 guardrail
    class Fake(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.config = type("C", (), {"num_attention_heads": 2})(); s.model = torch.nn.Module()
            blk = torch.nn.Module(); blk.mlp = torch.nn.Module(); blk.mlp.fc1 = torch.nn.Linear(4, 4); blk.self_attn = torch.nn.Module()
            s.model.layers = torch.nn.ModuleList([blk])
    try:
        describe(Fake()); check("unsupported architecture rejected", False)
    except UnsupportedArchitecture as e:
        check("unsupported architecture rejected", True, str(e)[:60])

    # 8 kNN at scale, force field stays bounded
    t = time.time(); knn_cosine(np.random.default_rng(1).standard_normal((50000, 32)).astype(np.float32), 8); dt = time.time() - t
    check("50k kNN chunked", dt < 60, f"{dt:.2f}s on cpu")
    p0 = arrays["init_pos"].astype(np.float64); p, v = p0.copy(), np.zeros_like(p0)
    thr, _ = sim_export.group_thresholds(arrays["score_norm_wanda"].astype(np.float64), arrays["layer_idx"], arrays["module_type"], 0.5, 0.25)
    a = sim_export.activation(arrays["score_norm_wanda"].astype(np.float64), thr, 0.03)
    for st in range(400):
        p, v = sim_export.sim_step(p, v, a, p0, arrays["neighbor_idx"], sim_export.link_strength(arrays["neighbor_sim"], arrays["neighbor_idx"], man).astype(np.float64), 0.5, st)
    check("force field bounded after 400 steps", np.isfinite(p).all() and np.abs(p[:, :2]).max() < 3, f"max radius {np.sqrt((p[:, :2] ** 2).sum(1)).max():.2f}")
finally:
    if "--keep" in sys.argv: print("kept", tmp)
    else: shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
