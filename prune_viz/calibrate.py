"""Task adapter: task_spec in, deterministic token samples out."""
import copy
import hashlib
import json
import os
import random

import torch

DEFAULTS = {
    "task_name": "task",
    "model_id": None,
    "device": "auto",
    "dtype": "float32",
    "calibration": {"path": None, "eval_path": None, "format": "plain_text", "max_samples": 128, "max_seq_len": 512,
                    "seed": 42, "mask_prompt": True, "holdout": None},
    "scoring": {"metric": "wanda", "with_grads": False, "granularity": "mlp_and_attn",
                "max_particles": 32000, "knn_k": 8, "layer_norm_scores": True, "sketch_dim": 1024},
    "pruning": {"threshold_mode": "layer_rank", "min_keep_per_layer": 0.20, "target_sparsity": 0.30,
                "tau_attn": None, "align_mlp": None},
    "recovery": {"enabled": True, "method": "lora", "steps": 200, "lr": 2.0e-4, "lora_r": 16,
                 "lora_alpha": 32, "holdout": 0.1, "grad_accum": 4},
}
FORMATS = ("plain_text", "chat_messages", "input_output")


def load_spec(path):
    with open(path) as f:
        if path.endswith((".yaml", ".yml")):
            import yaml
            user = yaml.safe_load(f)
        else:
            user = json.load(f)
    spec = copy.deepcopy(DEFAULTS)
    for k, v in (user or {}).items():
        if isinstance(v, dict) and isinstance(spec.get(k), dict):
            unknown = set(v) - set(spec[k])
            if unknown:
                raise ValueError(f"task_spec: unknown keys in '{k}': {sorted(unknown)}")
            spec[k].update(v)
        elif k in spec:
            spec[k] = v
        else:
            raise ValueError(f"task_spec: unknown key '{k}'")
    if not spec["model_id"]:
        raise ValueError("task_spec: model_id is required")
    c = spec["calibration"]
    if c["format"] not in FORMATS:
        raise ValueError(f"task_spec: calibration.format must be one of {FORMATS}")
    if not c["path"]:
        raise ValueError("task_spec: calibration.path is required")
    if not os.path.isabs(c["path"]):
        c["path"] = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), c["path"]))
    if not os.path.exists(c["path"]):
        raise FileNotFoundError(f"task_spec: calibration file not found: {c['path']}")
    if c.get("eval_path"):
        if not os.path.isabs(c["eval_path"]):
            c["eval_path"] = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), c["eval_path"]))
        if not os.path.exists(c["eval_path"]):
            raise FileNotFoundError(f"task_spec: calibration.eval_path not found: {c['eval_path']}")
    return spec


def _read_records(path, fmt):
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    if fmt == "plain_text" and not path.endswith((".jsonl", ".json")):
        parts = [p.strip() for p in raw.split("\n\n")]
        if len(parts) < 2:
            parts = [p.strip() for p in raw.splitlines()]
        return [{"text": p} for p in parts if p]
    recs = []
    for n, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}:{n}: not valid JSON ({e})")
        need = {"plain_text": ["text"], "chat_messages": ["messages"], "input_output": ["input", "output"]}[fmt]
        if any(k not in r for k in need):
            raise ValueError(f"{path}:{n}: format '{fmt}' needs keys {need}")
        recs.append(r)
    return recs


def _encode(tok, text, special):
    if hasattr(tok, "encode_plain"):
        return tok.encode_plain(text)
    return tok(text, add_special_tokens=special)["input_ids"]


def _chat(tok, messages, gen):
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=gen), False
    text = "".join(f"<{m['role']}>\n{m['content']}\n" for m in messages)
    return text + ("<assistant>\n" if gen else ""), True


def _tokenize(tok, rec, fmt, mask_prompt):
    """Returns (ids, n_prefix). Tokens before n_prefix are prompt, the rest are the target."""
    if fmt == "plain_text":
        return _encode(tok, rec["text"], True), 0
    msgs = rec["messages"] if fmt == "chat_messages" else [
        {"role": "user", "content": rec["input"]}, {"role": "assistant", "content": rec["output"]}]
    full, special = _chat(tok, msgs, False)
    ids = _encode(tok, full, special)
    n_prefix = 0
    if mask_prompt and msgs and msgs[-1]["role"] == "assistant":
        prefix, special = _chat(tok, msgs[:-1], True)
        n_prefix = len(_encode(tok, prefix, special))
    return ids, n_prefix


def _build_from_records(recs, c, tokenizer, max_samples, seed):
    rng = random.Random(seed)
    picks = rng.sample(range(len(recs)), min(max_samples, len(recs)))
    samples, skipped_trunc = [], 0
    for i in picks:
        ids, n_prefix = _tokenize(tokenizer, recs[i], c["format"], c["mask_prompt"])
        ids = ids[: c["max_seq_len"]]
        if len(ids) < 2:
            continue
        if n_prefix >= len(ids):
            skipped_trunc += 1
            continue
        focus = torch.zeros(len(ids), dtype=torch.bool)
        focus[n_prefix:] = True
        samples.append({"input_ids": torch.tensor(ids, dtype=torch.long), "focus": focus, "record": i, "n_prefix": n_prefix})
    if not samples:
        if skipped_trunc:
            raise ValueError(f"calibration produced no usable samples ({skipped_trunc} skipped because prompt exceeded max_seq_len={c['max_seq_len']})")
        raise ValueError("calibration produced no usable samples")
    return samples, skipped_trunc


def _fingerprint(samples, c, split):
    digest = hashlib.sha256()
    for s in samples:
        digest.update(hashlib.sha256(json.dumps([s["input_ids"].tolist(), s["n_prefix"]]).encode()).digest())
    digest.update(json.dumps([c["format"], c["seed"], c["max_samples"], c["max_seq_len"], c["mask_prompt"], split]).encode())
    return digest.hexdigest()


def build_calibration(spec, tokenizer, split="all"):
    """Build deterministic token samples.

    split="calib"   -> calibration/training subset (strictly disjoint from holdout)
    split="holdout" -> strictly unseen evaluation subset (never seen by extract or recovery)
    split="all"     -> full sampled set (legacy callers)
    """
    if split not in ("all", "calib", "holdout"):
        raise ValueError(f"split must be 'all', 'calib', or 'holdout', got {split!r}")
    c = spec["calibration"]
    holdout_frac = c["holdout"] if c.get("holdout") is not None else spec["recovery"]["holdout"]
    if split == "holdout" and c.get("eval_path"):
        recs = _read_records(c["eval_path"], c["format"])
        if not recs:
            raise ValueError(f"no eval records in {c['eval_path']}")
        samples, _ = _build_from_records(recs, c, tokenizer, c["max_samples"], c["seed"] + 997)
        samples.sort(key=lambda s: s["record"])
        return samples, _fingerprint(samples, c, split)
    recs = _read_records(c["path"], c["format"])
    if not recs:
        raise ValueError(f"no calibration records in {c['path']}")
    samples, _ = _build_from_records(recs, c, tokenizer, c["max_samples"], c["seed"])
    # Random deterministic partition (before sorting by record id) so holdout is never clustered at file tail.
    if split != "all" and not c.get("eval_path") and len(samples) > 4 and holdout_frac > 0:
        k = max(1, int(round(len(samples) * holdout_frac)))
        samples = samples[:-k] if split == "calib" else samples[-k:]
    samples.sort(key=lambda s: s["record"])
    return samples, _fingerprint(samples, c, split)
