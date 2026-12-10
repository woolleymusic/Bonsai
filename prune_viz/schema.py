"""Artifact contract shared by every stage. Nothing here knows about a task or a model family."""
import json
import os
import time

import numpy as np

SCHEMA_VERSION = "1.0"
METRICS = ("wanda", "mag", "grad")
MODULES = ("mlp", "attn_head")
GOLDEN = 2.399963229728653
LAYER_SPACING = 0.30

RUN_ARRAYS = [
    "particle_id", "layer_idx", "module_type", "channel_idx", "orig_channel_idx",
    "score_wanda", "score_mag", "score_grad",
    "score_norm_wanda", "score_norm_mag", "score_norm_grad",
    "score_gnorm_wanda", "score_gnorm_mag", "score_gnorm_grad",
    "embed_32d", "neighbor_idx", "neighbor_sim", "init_pos",
    "param_count",  # extra: parameters removed if this particle is cut
]


def particle_id(layer, module, orig_channel):
    tag = "mlp" if module == "mlp" else "attn"
    return f"L{int(layer):03d}.{tag}.{int(orig_channel):06d}"


def init_pos(layer, module, orig_idx, n_orig, n_layers):
    """Layer-ring start position. Depends only on original indices, so every
    prune generation of the same parent model lands on the same spot."""
    orig_idx = np.asarray(orig_idx, dtype=np.float64)
    if module == "mlp":
        r = np.sqrt(0.2 + 0.8 * (orig_idx + 0.5) / n_orig)
        th = orig_idx * GOLDEN + layer * 0.5
    else:
        r = np.full_like(orig_idx, 0.25)
        th = 2 * np.pi * orig_idx / max(n_orig, 1) + layer * 0.5
    z = (layer - (n_layers - 1) / 2.0) * LAYER_SPACING
    return np.stack([r * np.cos(th), r * np.sin(th), np.full_like(orig_idx, z)], 1).astype(np.float32)


def rank_norm(x):
    """Rank-normalise to (0, 1): (rank + 0.5) / n, ties broken by position."""
    x = np.asarray(x)
    n = len(x)
    out = np.empty(n, dtype=np.float32)
    out[np.argsort(x, kind="stable")] = (np.arange(n) + 0.5) / max(n, 1)
    return out


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def save_run(out_dir, arrays, manifest):
    os.makedirs(out_dir, exist_ok=True)
    missing = [k for k in RUN_ARRAYS if k not in arrays]
    if missing:
        raise ValueError(f"run is missing arrays: {missing}")
    np.savez_compressed(os.path.join(out_dir, "prune_run.npz"), **arrays)
    write_json(os.path.join(out_dir, "manifest.json"), manifest)


def load_run(run_dir):
    with np.load(os.path.join(run_dir, "prune_run.npz"), allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    manifest = read_json(os.path.join(run_dir, "manifest.json"))
    if manifest.get("schema_version", "").split(".")[0] != SCHEMA_VERSION.split(".")[0]:
        raise ValueError(f"{run_dir}: schema {manifest.get('schema_version')} does not match {SCHEMA_VERSION}")
    return arrays, manifest


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def read_json(path):
    with open(path) as f:
        return json.load(f)
