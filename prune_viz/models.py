"""Model loading and architecture guardrails. Dense decoder LMs only."""
import json
import os

import torch

SYNTH_PREFIX = "synthetic:"
MLP_PROJ = ("gate_proj", "up_proj", "down_proj")
ATTN_PROJ = ("q_proj", "k_proj", "v_proj", "o_proj")


class UnsupportedArchitecture(RuntimeError):
    pass


class ByteTokenizer:
    """Stand-in tokenizer for the synthetic test model: one token per byte."""
    chat_template = None

    def encode_plain(self, text):
        return list(text.encode("utf-8"))

    def save_pretrained(self, path):
        with open(os.path.join(path, "byte_tokenizer.json"), "w") as f:
            json.dump({"type": "byte"}, f)


def pick_device(name):
    if name in ("auto", None):
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return name


def _synthetic(seed=0, kv_heads=4):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=260, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=8, num_key_value_heads=kv_heads, max_position_embeddings=512,
                      tie_word_embeddings=True)
    return Qwen2ForCausalLM(cfg)


def load_model(model_id, device="auto", dtype="float32", model_path=None):
    """Returns (model, tokenizer, device). model_path overrides model_id for pruned checkpoints."""
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src = model_path or model_id
    td = getattr(torch, dtype)
    if src.startswith(SYNTH_PREFIX):
        kv = 2 if "2kv" in src else 4
        model, tok = _synthetic(kv_heads=kv), ByteTokenizer()
    else:
        major = int(transformers.__version__.split(".", 1)[0])
        kw = {"dtype": td} if major >= 5 else {"torch_dtype": td}
        if device == "auto_map":
            kw["device_map"] = "auto"
        try:
            model = AutoModelForCausalLM.from_pretrained(src, **kw)
        except TypeError:
            alt = "torch_dtype" if "dtype" in kw else "dtype"
            kw[alt] = kw.pop("dtype" if "dtype" in kw else "torch_dtype")
            model = AutoModelForCausalLM.from_pretrained(src, **kw)
        if os.path.exists(os.path.join(src, "byte_tokenizer.json")):
            tok = ByteTokenizer()
        else:
            tok = AutoTokenizer.from_pretrained(src)
    if device == "auto_map":
        dev = str(next(model.parameters()).device)
    else:
        dev = pick_device(device)
        model = model.to(dev, td)
    model.eval()
    return model, tok, dev


def describe(model):
    """Find the decoder layers and check every projection we index into.
    Raises UnsupportedArchitecture instead of guessing."""
    base = getattr(model, "model", None) or getattr(model, "base_model", None)
    layers = getattr(base, "layers", None)
    if layers is None or len(layers) == 0:
        raise UnsupportedArchitecture("no decoder layer list at model.model.layers; only dense causal decoders are supported")
    cfg = model.config
    if any(getattr(cfg, k, None) for k in ("num_experts", "num_local_experts", "n_routed_experts", "num_experts_per_tok")):
        raise UnsupportedArchitecture("mixture-of-experts model: MLP channels are not shared across experts, refusing to index them")
    info = {"n_layers": len(layers), "hidden": None, "layers": []}
    for i, layer in enumerate(layers):
        mlp, attn = getattr(layer, "mlp", None), getattr(layer, "self_attn", None)
        for owner, names, what in ((mlp, MLP_PROJ, "mlp"), (attn, ATTN_PROJ, "self_attn")):
            for n in names:
                m = getattr(owner, n, None) if owner is not None else None
                if not isinstance(m, torch.nn.Linear):
                    hint = " (fused QKV attention is not supported)" if what == "self_attn" else " (gated MLP expected; MoE and plain fc1/fc2 MLPs are not supported)"
                    raise UnsupportedArchitecture(f"layer {i}: {what}.{n} is not an nn.Linear{hint}")
        hidden = mlp.down_proj.out_features
        inter = mlp.down_proj.in_features
        if mlp.gate_proj.out_features != inter or mlp.up_proj.out_features != inter:
            raise UnsupportedArchitecture(f"layer {i}: gate/up/down widths disagree")
        heads = getattr(cfg, "num_attention_heads")
        kv = getattr(cfg, "num_key_value_heads", None) or heads
        qo, ko = attn.q_proj.out_features, attn.k_proj.out_features
        if qo % heads or heads % kv:
            raise UnsupportedArchitecture(f"layer {i}: q_proj width {qo} does not divide into {heads} heads / {kv} kv heads")
        hd = qo // heads
        if ko != kv * hd or attn.v_proj.out_features != kv * hd or attn.o_proj.in_features != qo:
            raise UnsupportedArchitecture(f"layer {i}: k/v/o widths do not match {kv} kv heads of dim {hd}")
        for qk_name, expected_full in (("q_norm", qo), ("k_norm", ko)):
            norm = getattr(attn, qk_name, None)
            if norm is not None and getattr(norm, "weight", None) is not None:
                dim = norm.weight.shape[0]
                if dim != hd:
                    raise UnsupportedArchitecture(
                        f"layer {i}: self_attn.{qk_name} has width {dim} (expected per-head head_dim={hd}); "
                        f"cross-head QK-norm couples attention heads and cannot be cleanly head-pruned"
                    )
        info["hidden"] = hidden
        info["layers"].append({"intermediate": inter, "heads": heads, "kv_heads": kv, "head_dim": hd})
    first = info["layers"][0]
    if any(l != first for l in info["layers"]):
        raise UnsupportedArchitecture("layers have different widths; uniform-width checkpoints only")
    info.update(first)
    info["q_per_kv"] = first["heads"] // first["kv_heads"]
    info["total_params"] = sum(p.numel() for p in model.parameters())
    return info


def decoder_layers(model):
    base = getattr(model, "model", None) or getattr(model, "base_model", None)
    return base.layers
