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

--gguf also writes model.gguf: the same weights (F32, BF16 widened exactly) as llama.cpp's
convert_hf_to_gguf.py writes Gemma 4 (conversion/gemma.py Gemma4Model: the names, the keys, the
global layers' proportional RoPE as rope_freqs, 1 then 1e30, the experts' gate and up fused), and
a 320-token SentencePiece-style tokenizer of Gemma 4's shape in its metadata, for gguf_import.
Checked against that converter's own output on these fixtures: the same keys, tensor names,
types and shapes, and the engine gives the same tokens from both.

    python3 tools/make_gemma4_tiny.py --variant e --output gemma4_tiny_e [--gguf]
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


GG_GLOBAL = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight",
             "model.embed_tokens_per_layer.weight": "per_layer_token_embd.weight",
             "model.per_layer_model_projection.weight": "per_layer_model_proj.weight",
             "model.per_layer_projection_norm.weight": "per_layer_proj_norm.weight"}
GG_LAYER = {"input_layernorm.weight": "attn_norm.weight", "post_attention_layernorm.weight": "post_attention_norm.weight",
            "pre_feedforward_layernorm.weight": "ffn_norm.weight", "post_feedforward_layernorm.weight": "post_ffw_norm.weight",
            "pre_feedforward_layernorm_2.weight": "pre_ffw_norm_2.weight",
            "post_feedforward_layernorm_1.weight": "post_ffw_norm_1.weight",
            "post_feedforward_layernorm_2.weight": "post_ffw_norm_2.weight",
            "self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
            "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
            "self_attn.q_norm.weight": "attn_q_norm.weight", "self_attn.k_norm.weight": "attn_k_norm.weight",
            "mlp.gate_proj.weight": "ffn_gate.weight", "mlp.up_proj.weight": "ffn_up.weight",
            "mlp.down_proj.weight": "ffn_down.weight", "router.proj.weight": "ffn_gate_inp.weight",
            "router.scale": "ffn_gate_inp.scale", "router.per_expert_scale": "ffn_down_exps.scale",
            "experts.gate_up_proj": "ffn_gate_up_exps.weight", "experts.down_proj": "ffn_down_exps.weight",
            "layer_scalar": "layer_output_scale.weight", "per_layer_input_gate.weight": "inp_gate.weight",
            "per_layer_projection.weight": "proj.weight", "post_per_layer_input_norm.weight": "post_norm.weight"}


def tiny_tokenizer():
    """320 tokens in Gemma 4's shape: <pad> <eos> <bos> <unk>, the 256 byte tokens, then pieces
    over characters with U+2581 for a space; the merges that build the pieces."""
    specials = ["<pad>", "<eos>", "<bos>", "<unk>"]
    letters = list("abcdefghijklmnopqrstuvwxyz")
    pieces = (["\u2581"] + letters + ["\u2581" + c for c in letters[:20]] +
              ["th", "he", "in", "er", "an", "re", "on", "at", "en", "nd", "\u2581th", "\u2581the", "es"])
    toks = specials + [f"<0x{b:02X}>" for b in range(256)] + pieces
    vocab = {t: i for i, t in enumerate(toks)}
    merges = []
    for t in pieces:
        for k in range(1, len(t)):
            if t[:k] in vocab and t[k:] in vocab:
                merges.append(f"{t[:k]} {t[k:]}")
                break
    types = [3] * 4 + [6] * 256 + [1] * len(pieces)   # CONTROL, BYTE, NORMAL
    return toks, types, merges


def gguf_bytes(kv, tensors, alignment=32):
    """A GGUF v3 file: kv [(key, type, value)], tensors [(name, ggml_type, dims, payload)], dims in
    ggml order (the row length first)."""
    def string(text):
        data = text.encode("utf-8")
        return struct.pack("<Q", len(data)) + data

    def value(vt, v):
        if vt == 8:
            return string(v)
        if vt == 7:
            return b"\x01" if v else b"\x00"
        if vt == 9:
            et, items = v
            return struct.pack("<IQ", et, len(items)) + b"".join(value(et, item) for item in items)
        return struct.pack({4: "<I", 5: "<i", 6: "<f"}[vt], v)

    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for key, vt, v in kv:
        out += string(key) + struct.pack("<I", vt) + value(vt, v)
    align = lambda n: (n + alignment - 1) // alignment * alignment
    info, offset = b"", 0
    for name, gtype, dims, payload in tensors:
        info += string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        info += struct.pack("<IQ", gtype, offset)
        offset = align(offset + len(payload))
    out += info
    out += b"\x00" * (align(len(out)) - len(out))
    for _name, _gtype, _dims, payload in tensors:
        out += payload + b"\x00" * (align(len(payload)) - len(payload))
    return out


def write_gguf(path, cfg, tensors):
    """The weights (BF16 bit patterns) as llama.cpp's converter writes Gemma 4, in F32."""
    U32, I32, F32, BOOL, STR, ARR = 4, 5, 6, 7, 8, 9
    L, types = cfg["num_hidden_layers"], cfg["layer_types"]
    src = kv_shared(cfg)
    gkv = cfg.get("num_global_key_value_heads") or cfg["num_key_value_heads"]
    kvh = [gkv if t == "full_attention" and cfg.get("attention_k_eq_v") else cfg["num_key_value_heads"] for t in types]
    ffn = [cfg["intermediate_size"] * (2 if cfg.get("use_double_wide_mlp") and src[i] is not None else 1) for i in range(L)]
    p = "gemma4."
    kv = [("general.architecture", STR, "gemma4"), ("general.type", STR, "model"), ("general.name", STR, "gemma4 tiny")]
    for k, v in (("block_count", L), ("context_length", cfg["max_position_embeddings"]),
                 ("embedding_length", cfg["hidden_size"]), ("attention.head_count", cfg["num_attention_heads"])):
        kv.append((p + k, U32, int(v)))
    kv.append((p + "feed_forward_length", ARR, (I32, ffn)) if len(set(ffn)) > 1 else (p + "feed_forward_length", U32, ffn[0]))
    kv.append((p + "attention.head_count_kv", ARR, (I32, kvh)) if len(set(kvh)) > 1 else (p + "attention.head_count_kv", U32, kvh[0]))
    rp = cfg["rope_parameters"]
    kv += [(p + "rope.freq_base", F32, float(rp["full_attention"]["rope_theta"])),
           (p + "rope.freq_base_swa", F32, float(rp["sliding_attention"]["rope_theta"])),
           (p + "attention.layer_norm_rms_epsilon", F32, float(cfg["rms_norm_eps"]))]
    if cfg.get("enable_moe_block"):
        kv += [(p + "expert_count", U32, cfg["num_experts"]), (p + "expert_used_count", U32, cfg["top_k_experts"])]
    ghd, hd = cfg["global_head_dim"], cfg["head_dim"]
    kv += [(p + "attention.key_length", U32, ghd), (p + "attention.value_length", U32, ghd),
           ("general.file_type", U32, 0),
           (p + "final_logit_softcapping", F32, float(cfg["final_logit_softcapping"])),
           (p + "attention.sliding_window", U32, cfg["sliding_window"]),
           (p + "attention.shared_kv_layers", U32, cfg.get("num_kv_shared_layers", 0)),
           (p + "embedding_length_per_layer_input", U32, cfg.get("hidden_size_per_layer_input") or 0),
           (p + "attention.sliding_window_pattern", ARR, (BOOL, [t == "sliding_attention" for t in types])),
           (p + "attention.key_length_swa", U32, hd), (p + "attention.value_length_swa", U32, hd)]
    if cfg.get("enable_moe_block"):
        kv.append((p + "expert_feed_forward_length", U32, cfg["moe_intermediate_size"]))
    kv += [(p + "rope.dimension_count", U32, ghd), (p + "rope.dimension_count_swa", U32, hd),
           ("general.quantization_version", U32, 2)]
    toks, ttypes, merges = tiny_tokenizer()
    if len(toks) != cfg["vocab_size"]:
        raise SystemExit("the tiny tokenizer does not cover the vocabulary")
    kv += [("tokenizer.ggml.model", STR, "gemma4"), ("tokenizer.ggml.tokens", ARR, (STR, toks)),
           ("tokenizer.ggml.scores", ARR, (F32, [0.0] * len(toks))), ("tokenizer.ggml.token_type", ARR, (I32, ttypes)),
           ("tokenizer.ggml.merges", ARR, (STR, merges)),
           ("tokenizer.ggml.bos_token_id", U32, cfg["bos_token_id"]), ("tokenizer.ggml.eos_token_id", U32, cfg["eos_token_id"]),
           ("tokenizer.ggml.unknown_token_id", U32, 3), ("tokenizer.ggml.padding_token_id", U32, cfg["pad_token_id"]),
           ("tokenizer.ggml.add_bos_token", BOOL, True), ("tokenizer.ggml.add_space_prefix", BOOL, False)]
    # the global layers' proportional RoPE: 1 for the rotated pairs, 1e30 for the rest
    angles = int(rp["full_attention"]["partial_rotary_factor"] * ghd // 2)
    freqs = np.array([1.0] * angles + [1e30] * (ghd // 2 - angles), dtype=np.float32)
    out = [("rope_freqs.weight", 0, [ghd // 2], freqs.tobytes())]
    for name, bits in tensors.items():
        if name in GG_GLOBAL:
            gg = GG_GLOBAL[name]
        else:
            _, _, i, rest = name.split(".", 3)
            gg = f"blk.{i}.{GG_LAYER[rest]}"
        w = (bits.astype(np.uint32) << 16).view(np.float32)
        out.append((gg, 0, list(reversed(w.shape)), np.ascontiguousarray(w).tobytes()))
    Path(path).write_bytes(gguf_bytes(kv, out))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--output", default=None, help="the folder (default ./gemma4_tiny_<variant>)")
    parser.add_argument("--force", action="store_true", help="overwrite existing shards")
    parser.add_argument("--seed", type=int, default=None, help="a seed other than the committed one (tuning only)")
    parser.add_argument("--gguf", action="store_true", help="also model.gguf, as llama.cpp's converter writes it")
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
    if args.gguf:
        write_gguf(out / "model.gguf", cfg, tensors)
    print(f"{out}: Gemma 4 '{args.variant}', {len(tensors)} tensors, {total / 1e6:.2f} MB BF16, "
          f"{cfg['num_hidden_layers']} layers, seed {args.seed if args.seed is not None else SEED[args.variant]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
