#!/usr/bin/env python3
"""Generate the tiny Gemma 4 checkpoints used by tests/gemma4_tiny_harness.py.

numpy-only and deterministic: CI regenerates the shards from SEED and byte-identical
weights come out on every platform. The reference tokens in tests/gemma4_tiny_ref_<variant>.json
are NOT produced here: they come from transformers' own Gemma 4 code (tools/make_gemma4_ref.py,
run offline once, the modeling file pinned by SHA-256), so the engine and its oracle never
share an author.

Two variants, one for each shape Google ships Gemma 4 (and MedGemma 2) in:

  e     the E2B / E4B shape: dense, per-layer embeddings (PLE: a second embedding table with a
        row of num_layers x hidden_size_per_layer_input a token, gated into every layer's
        residual), the KV cache shared by the last num_kv_shared_layers layers (they read the
        K/V of the last earlier layer of their own attention type and own no k/v projection),
        the double-wide MLP on those shared layers (use_double_wide_mlp);
  moe   the 26B-A4B shape: every layer a dense GELU MLP beside routed experts (a router of its
        own: an unweighted RMSNorm, a scale vector and 1/sqrt(hidden), softmax, top-k
        renormalised, times a scale per expert; the experts' gate and up fused in one
        [E, 2I, H] tensor), and on the global layers keys reused as values (attention_k_eq_v)
        with their own number of KV heads.

Both have what every Gemma 4 has: sliding-window layers (a window of 6 that every case
outgrows, RoPE at 10k over the whole head) and global ones (a head twice as wide, "proportional"
RoPE: a quarter of the pairs rotated at 1M, frequencies over the whole head), an RMSNorm on every
q and k head and an unweighted one on v, attention scaled by 1 (the norms do it), four norms a
layer around the two branches, a scalar a layer, the embedding scaled by sqrt(hidden) and tied
to the head, the logits capped by final_logit_softcapping.

Every tensor is BF16 under the release's names (Gemma4ForCausalLM's: model.layers.N....,
model.embed_tokens..., no lm_head as the head is tied), two shards and an index, as Google
ships them. No tokenizer on purpose: without one the engine prints raw generated token ids.

    python3 tools/make_gemma4_tiny.py --variant e --output gemma4_tiny_e
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

SEED = {"e": 20261229, "moe": 20262154}

COMMON = {
    "vocab_size": 320,
    "hidden_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "global_head_dim": 64,
    "sliding_window": 6,
    "rms_norm_eps": 1e-6,
    "hidden_activation": "gelu_pytorch_tanh",
    "final_logit_softcapping": 30.0,
    "tie_word_embeddings": True,
    "max_position_embeddings": 4096,
    "rope_parameters": {
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.25, "rope_theta": 1000000.0},
    },
    "pad_token_id": 0,
    "eos_token_id": 1,
    "bos_token_id": 2,
    "attention_bias": False,
    "architectures": ["Gemma4ForCausalLM"],
    "model_type": "gemma4_text",
    "torch_dtype": "bfloat16",
}

VARIANTS = {
    # E4B at toy depth: the pattern ends a run with a global layer, and the shared layers start
    # right after one, as on the release (llama.cpp's reader assumes that order too)
    "e": dict(
        intermediate_size=192,
        num_hidden_layers=8,
        layer_types=["sliding_attention"] * 3 + ["full_attention"] + ["sliding_attention"] * 3 + ["full_attention"],
        hidden_size_per_layer_input=32,
        vocab_size_per_layer_input=320,
        num_kv_shared_layers=4,
        use_double_wide_mlp=True,
        attention_k_eq_v=False,
        enable_moe_block=False,
    ),
    # 26B-A4B at toy depth: five sliding layers then a global one
    "moe": dict(
        intermediate_size=128,
        num_hidden_layers=6,
        layer_types=["sliding_attention"] * 5 + ["full_attention"],
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        use_double_wide_mlp=False,
        attention_k_eq_v=True,
        num_global_key_value_heads=1,
        enable_moe_block=True,
        num_experts=16,
        top_k_experts=4,
        moe_intermediate_size=64,
    ),
}


def config_for(variant):
    cfg = dict(COMMON)
    cfg.update(VARIANTS[variant])
    return cfg


def bf16_bits(x):
    """f32 -> bf16 bit patterns, round to nearest even."""
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounding = ((bits >> 16) & 1) + np.uint32(0x7FFF)
    return ((bits + rounding) >> 16).astype(np.uint16)


def kv_shared(cfg):
    """Each layer's role in the KV sharing: None (its own K/V), or the layer it reads them from
    (transformers' kv_sharing_modes: the last non-shared layer of the same type)."""
    n, shared = cfg["num_hidden_layers"], cfg.get("num_kv_shared_layers", 0)
    first = n - shared
    src = [None] * n
    for i in range(first, n):
        same = [j for j in range(first) if cfg["layer_types"][j] == cfg["layer_types"][i]]
        src[i] = same[-1]
    return src


def build_tensors(cfg, rng):
    """{name: f32 array} in the release's order, before BF16 rounding."""
    H, V = cfg["hidden_size"], cfg["vocab_size"]
    heads, kvh, hd, ghd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["global_head_dim"]
    gkv = cfg.get("num_global_key_value_heads") or kvh
    inter, L = cfg["intermediate_size"], cfg["num_hidden_layers"]
    P = cfg.get("hidden_size_per_layer_input") or 0
    src = kv_shared(cfg)

    def normal(*shape, s=0.02):
        return (rng.standard_normal(shape) * s).astype(np.float32)

    def norm_weight(n):
        return (1.0 + normal(n, s=0.15)).astype(np.float32)

    def branch_norm(n):
        # the norm after a branch, wide: the branches outweigh the embedding in the residual
        return (2.5 * norm_weight(n)).astype(np.float32)

    t = {}
    # a narrow embedding, so the layers' branches outweigh it in the residual (the reference
    # checks the embedding alone does not predict the tokens); the final norm's weight wide, so
    # the tied head still spreads the logits apart (the reference refuses a step whose top two
    # logits are closer than float noise); EOS a zero row, never the argmax, so a run that stops
    # early shows
    embed = normal(V, H, s=0.08)
    embed[cfg["eos_token_id"]] = 0.0
    t["model.embed_tokens.weight"] = embed
    if P:
        t["model.embed_tokens_per_layer.weight"] = normal(cfg["vocab_size_per_layer_input"], L * P, s=0.5)
        t["model.per_layer_model_projection.weight"] = normal(L * P, H, s=0.1)
        t["model.per_layer_projection_norm.weight"] = norm_weight(P)
    for i in range(L):
        p = f"model.layers.{i}."
        glob = cfg["layer_types"][i] == "full_attention"
        d = ghd if glob else hd
        nkv = gkv if glob and cfg.get("attention_k_eq_v") else kvh
        k_eq_v = glob and cfg.get("attention_k_eq_v")
        t[p + "input_layernorm.weight"] = norm_weight(H)
        t[p + "self_attn.q_proj.weight"] = normal(heads * d, H, s=0.12)
        t[p + "self_attn.q_norm.weight"] = norm_weight(d)
        if src[i] is None:
            t[p + "self_attn.k_proj.weight"] = normal(nkv * d, H, s=0.12)
            if not k_eq_v:
                t[p + "self_attn.v_proj.weight"] = normal(nkv * d, H, s=0.12)
            t[p + "self_attn.k_norm.weight"] = norm_weight(d)
        t[p + "self_attn.o_proj.weight"] = normal(H, heads * d, s=0.08)
        t[p + "post_attention_layernorm.weight"] = branch_norm(H)
        t[p + "pre_feedforward_layernorm.weight"] = norm_weight(H)
        width = inter * (2 if cfg.get("use_double_wide_mlp") and src[i] is not None else 1)
        t[p + "mlp.gate_proj.weight"] = normal(width, H, s=0.1)
        t[p + "mlp.up_proj.weight"] = normal(width, H, s=0.1)
        t[p + "mlp.down_proj.weight"] = normal(H, width, s=0.08)
        if cfg.get("enable_moe_block"):
            E, I = cfg["num_experts"], cfg["moe_intermediate_size"]
            t[p + "router.scale"] = norm_weight(H)
            t[p + "router.per_expert_scale"] = (0.6 + 0.8 * rng.random(E)).astype(np.float32)
            # a router of a large amplitude: the top-k boundary clears float noise (the
            # reference checks every token's gap at every layer)
            t[p + "router.proj.weight"] = normal(E, H, s=6.0)
            t[p + "experts.gate_up_proj"] = normal(E, 2 * I, H, s=0.1)
            t[p + "experts.down_proj"] = normal(E, H, I, s=0.08)
            t[p + "pre_feedforward_layernorm_2.weight"] = norm_weight(H)
            t[p + "post_feedforward_layernorm_1.weight"] = norm_weight(H)
            t[p + "post_feedforward_layernorm_2.weight"] = norm_weight(H)
        t[p + "post_feedforward_layernorm.weight"] = branch_norm(H)
        if P:
            t[p + "per_layer_input_gate.weight"] = normal(P, H, s=0.1)
            t[p + "per_layer_projection.weight"] = normal(H, P, s=0.1)
            t[p + "post_per_layer_input_norm.weight"] = norm_weight(H)
        t[p + "layer_scalar"] = (0.6 + 0.8 * rng.random(1)).astype(np.float32)
    t["model.norm.weight"] = (10.0 * norm_weight(H)).astype(np.float32)
    return t


def write_safetensors(path, tensors):
    """Hand-rolled writer (BF16 bit patterns): keeps insertion order."""
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for name, arr in tensors.items():
        header[name] = {"dtype": "BF16", "shape": list(arr.shape),
                        "data_offsets": [offset, offset + arr.nbytes]}
        offset += arr.nbytes
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * ((-len(blob)) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)
        for arr in tensors.values():
            fh.write(np.ascontiguousarray(arr).view(np.uint8).tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--output", default=None, help="the folder (default ./gemma4_tiny_<variant>)")
    parser.add_argument("--force", action="store_true", help="overwrite existing shards")
    parser.add_argument("--seed", type=int, default=None, help="a seed other than the committed one (tuning only)")
    args = parser.parse_args()
    out = Path(args.output or f"./gemma4_tiny_{args.variant}")
    out.mkdir(parents=True, exist_ok=True)
    names = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    if any((out / s).exists() for s in names) and not args.force:
        print(f"{out} already has shards; use --force to regenerate", file=sys.stderr)
        return 1
    cfg = config_for(args.variant)
    tensors = {k: bf16_bits(v) for k, v in build_tensors(cfg, np.random.default_rng(args.seed if args.seed is not None else SEED[args.variant])).items()}
    keys = list(tensors)
    half = len(keys) // 2
    shards = [{k: tensors[k] for k in keys[:half]}, {k: tensors[k] for k in keys[half:]}]
    weight_map, total = {}, 0
    for name, shard in zip(names, shards):
        write_safetensors(out / name, shard)
        weight_map.update({k: name for k in shard})
        total += sum(a.nbytes for a in shard.values())
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}, indent=1) + "\n")
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"{out}: Gemma 4 '{args.variant}', {len(tensors)} tensors, {total / 1e6:.2f} MB BF16, "
          f"{cfg['num_hidden_layers']} layers, seed {args.seed if args.seed is not None else SEED[args.variant]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
