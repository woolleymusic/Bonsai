"""python -m prune_viz <command>"""
import argparse
import functools
import http.server
import json
import os
import sys

import numpy as np

from . import schema, sim_export
from .calibrate import load_spec

VIEWER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "viewer")


def cmd_extract(a):
    from .extract import run_extract
    run_extract(load_spec(a.spec), a.out, stage=a.stage, parent=a.parent, channel_map=a.channel_map,
                model_path=a.model_path, keep_mask_ref=a.keep_mask_ref)


def cmd_bundle(a):
    arrays, manifest = schema.load_run(a.run)
    overlay = None
    if a.overlay:
        with np.load(os.path.join(a.overlay, "overlay_diff.npz")) as z:
            overlay = {k: z[k] for k in z.files}
    bundle = sim_export.build_bundle(arrays, manifest, overlay, a.clusters)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(bundle, f)
    st = bundle["islands"]
    print(f"  wrote {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB, {bundle['n']} particles)")
    print(f"  {st['islands']} co-activation islands hold {st['link_weight_inside_islands']:.0%} of link weight "
          f"({st['expected_by_chance']:.0%} expected by chance)")


_RECORD = {}


def cmd_serve(a):
    class Fresh(http.server.SimpleHTTPRequestHandler):
        def end_headers(self):  # a rebuilt bundle or viewer must never be served from the browser cache
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def log_message(self, *args):
            pass

        def do_GET(self):  # the record: every bundle in the viewer folder, newest first
            if self.path.split("?")[0] != "/bundles.json":
                return super().do_GET()
            import json, os, glob
            rows = []
            for f in glob.glob(os.path.join(a.dir or VIEWER, "*.json")):
                mt = os.path.getmtime(f)
                cached = _RECORD.get(f)
                if cached is None or cached[0] != mt:
                    try:
                        with open(f) as fh:
                            b = json.load(fh)
                        m = b["manifest"]
                        rec = {"file": os.path.basename(f), "task": m.get("task_name"), "model": m.get("model_id"),
                               "particles": b["n"], "metrics": list(b["scores"]), "overlay": bool(b.get("overlay")),
                               "modified": mt}
                    except Exception:
                        rec = None
                    _RECORD[f] = (mt, rec)
                if _RECORD[f][1]:
                    rows.append(_RECORD[f][1])
            body = json.dumps(sorted(rows, key=lambda r: -r["modified"])).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    handler = functools.partial(Fresh, directory=a.dir or VIEWER)
    with http.server.ThreadingHTTPServer(("127.0.0.1", a.port), handler) as srv:
        print(f"  viewer at http://127.0.0.1:{a.port}/  (this machine only, Ctrl-C to stop)")
        srv.serve_forever()


def cmd_keep_mask(a):
    arrays, manifest = schema.load_run(a.run)
    spec = load_spec(a.spec) if a.spec else None
    metric = a.metric or (spec["scoring"]["metric"] if spec else "wanda")
    mode = a.mode or (spec["pruning"]["threshold_mode"] if spec else "layer_rank")
    min_keep = a.min_keep if a.min_keep is not None else (spec["pruning"]["min_keep_per_layer"] if spec else 0.20)
    tau_attn = a.tau_attn if a.tau_attn is not None else (spec["pruning"].get("tau_attn") if spec else None)
    mask = sim_export.keep_mask_from_run(arrays, manifest, a.tau, min_keep, metric, mode, tau_attn=tau_attn)
    schema.write_json(a.out, mask)
    print(f"  kept {mask['kept_count']}/{mask['total_count']} particles, projected "
          f"{mask['projected_param_reduction']:.1%} fewer parameters, floor hit in {len(mask['floor_hit'])} groups")


def cmd_prune(a):
    from .prune_and_ft import run_prune
    run_prune(load_spec(a.spec), a.run, a.keep_mask, a.out,
              allow_equalise=a.allow_equalise, align_mlp=a.align_mlp)


def cmd_recover(a):
    from .prune_and_ft import run_recover
    run_recover(load_spec(a.spec), a.model, a.out)


def cmd_overlay(a):
    pre, pm = schema.load_run(a.pre)
    post, qm = schema.load_run(a.post)
    ov = sim_export.build_overlay(pre, pm, post, qm)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "overlay_diff.npz"), **ov)
    print(f"  {int((~ov['pruned_mask']).sum())} survivors matched to original particle ids, "
          f"{int(ov['pruned_mask'].sum())} cut")


def cmd_eval(a):
    from .calibrate import build_calibration
    from .models import load_model
    from .prune_and_ft import eval_loss
    spec = load_spec(a.spec)
    model, tok, dev = load_model(spec["model_id"], spec["device"], spec["dtype"], a.model_path)
    held, _ = build_calibration(spec, tok, split="holdout")
    loss = eval_loss(model, held, dev)
    print(json.dumps({"heldout_samples": len(held), "loss": loss, "perplexity": float(np.exp(loss)),
                      "params": sum(p.numel() for p in model.parameters())}))


def main(argv=None):
    p = argparse.ArgumentParser(prog="prune_viz")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("extract"); s.set_defaults(fn=cmd_extract)
    s.add_argument("--spec", required=True); s.add_argument("--out", required=True)
    s.add_argument("--stage", default="pre_prune", choices=["pre_prune", "post_ft"])
    s.add_argument("--parent"); s.add_argument("--channel-map"); s.add_argument("--model-path")
    s.add_argument("--keep-mask-ref")
    s = sub.add_parser("viewer-bundle"); s.set_defaults(fn=cmd_bundle)
    s.add_argument("--run", required=True); s.add_argument("--overlay")
    s.add_argument("--clusters", type=int, help="number of co-activation islands (default: from particle count)")
    s.add_argument("--out", default=os.path.join(VIEWER, "viewer_bundle.json"))
    s = sub.add_parser("serve"); s.set_defaults(fn=cmd_serve)
    s.add_argument("--port", type=int, default=8791); s.add_argument("--dir")
    s = sub.add_parser("keep-mask"); s.set_defaults(fn=cmd_keep_mask)
    s.add_argument("--run", required=True); s.add_argument("--tau", type=float, required=True)
    s.add_argument("--spec", help="optional task spec to inherit metric, mode, min_keep, and tau_attn")
    s.add_argument("--tau-attn", type=float, default=None, help="explicit attention threshold (default: protect <=2 KV heads)")
    s.add_argument("--min-keep", type=float, default=None); s.add_argument("--metric", default=None)
    s.add_argument("--mode", default=None, choices=["layer_rank", "global_score"])
    s.add_argument("--out", required=True)
    s = sub.add_parser("prune"); s.set_defaults(fn=cmd_prune)
    s.add_argument("--spec", required=True); s.add_argument("--run", required=True)
    s.add_argument("--keep-mask", required=True); s.add_argument("--out", required=True)
    s.add_argument("--allow-equalise", action="store_true", help="allow flattening unequal global_score masks to uniform per-layer widths")
    s.add_argument("--align-mlp", type=int, default=None, help="align kept MLP intermediate_size to a multiple of N (e.g. 64 or 128)")
    s = sub.add_parser("recover"); s.set_defaults(fn=cmd_recover)
    s.add_argument("--spec", required=True); s.add_argument("--model", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("overlay"); s.set_defaults(fn=cmd_overlay)
    s.add_argument("--pre", required=True); s.add_argument("--post", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("eval"); s.set_defaults(fn=cmd_eval)
    s.add_argument("--spec", required=True); s.add_argument("--model-path")
    a = p.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)  # progress lines show up live through a pipe
    a.fn(a)


if __name__ == "__main__":
    main()
