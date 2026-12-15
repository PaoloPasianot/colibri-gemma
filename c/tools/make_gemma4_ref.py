#!/usr/bin/env python3
"""Produce tests/gemma4_tiny_ref_<variant>.json for the tiny Gemma 4 fixtures from transformers' own code.

Maintainer tool, run offline once per fixture change; CI never executes it
(tests/gemma4_tiny_harness.py only reads the committed reference). The reference tokens come
from transformers' Gemma 4 (models/gemma4, the modeling and configuration files and the RoPE
and mask helpers pinned below by SHA-256), so the engine and its oracle never share an author.

- transformers loads the fixture folder itself (its config.json, the weights widened from BF16
  to f32, eager attention): every name, shape and reading of the config the engine relies on
  is the library's;
- token-level argmax must then agree wherever the logit margin exceeds float noise; the
  generator engineers wide margins and this script VERIFIES them per emitted position
  (--min-margin), and, on the MoE variant, the router's top-k boundary at every token and layer
  (--min-router-gap), refusing on violation;
- it also checks the layers matter (the embedding alone through the head must not predict the
  teacher-forced argmax) and that every sliding-window case outgrows the window.

Requires: torch (CPU is fine), numpy, and transformers 5.27.1 (models/gemma4).

    python3 tools/make_gemma4_ref.py --variant e --fixture gemma4_tiny_e
"""

import argparse
import hashlib
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

PINNED = {
    "models/gemma4/modeling_gemma4.py": "9485fcd93164ece7ec077e39c608459ad7cd02227922459f4c0516dca426f53f",
    "models/gemma4/configuration_gemma4.py": "24d9279592571e22b9d3377dede8d08dcfa78505d7ef18e26bbf344618f48c2a",
    "modeling_rope_utils.py": "5b3fbc516d1448db9d8b4bc0539377e07729b4c9c2fd58a1a7dde2a54284bcca",
    "masking_utils.py": "895d12a9c84700b7b1b9c85808630e412f3b4cd30421cd67d5c44d2dc591604a",
}

HERE = Path(__file__).resolve().parent.parent


def read_fixture(fixture):
    """{name: f32 array} across the indexed shards, BF16 widened exactly."""
    index = json.loads((fixture / "model.safetensors.index.json").read_text())
    out = {}
    for shard in sorted(set(index["weight_map"].values())):
        with open(fixture / shard, "rb") as fh:
            header_len = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(header_len))
            raw = fh.read()
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if meta["dtype"] != "BF16":
                raise SystemExit(f"{name}: {meta['dtype']}, the fixture is BF16")
            lo, hi = meta["data_offsets"]
            bits = np.frombuffer(raw, dtype=np.uint16, count=(hi - lo) // 2, offset=lo)
            out[name] = (bits.astype(np.uint32) << 16).view(np.float32).reshape(meta["shape"]).copy()
    return out


def check_pins():
    import transformers
    root = Path(transformers.__file__).resolve().parent
    files = {}
    for rel, want in PINNED.items():
        got = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"{rel}: sha256 {got}, pinned {want}: a different Gemma 4 implementation")
        files[rel] = got
    return files


def build_model(tensors, config, workdir):
    import torch
    from safetensors.numpy import save_file
    from transformers import Gemma4ForCausalLM
    cfg = dict(config)
    cfg["torch_dtype"] = "float32"
    (workdir / "config.json").write_text(json.dumps(cfg, indent=2))
    save_file(tensors, str(workdir / "model.safetensors"), metadata={"format": "pt"})
    torch.manual_seed(0)
    model, info = Gemma4ForCausalLM.from_pretrained(str(workdir), dtype=torch.float32,
                                                    attn_implementation="eager", output_loading_info=True)
    missing = [k for k in info["missing_keys"] if k != "lm_head.weight"]
    if missing or info["unexpected_keys"] or info["mismatched_keys"]:
        raise SystemExit(f"the folder did not load whole: missing {missing}, unexpected "
                         f"{info['unexpected_keys']}, mismatched {info['mismatched_keys']}")
    if model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr():
        raise SystemExit("the head is not tied to the embedding")
    return model.eval()


def check_model(model, config):
    """The library's reading of the config: the layer types, the window, the head widths and
    KV heads per type, the sharing, the RoPE tables."""
    c = model.config
    if list(c.layer_types) != config["layer_types"]:
        raise SystemExit(f"layer types {c.layer_types}")
    if c.sliding_window != config["sliding_window"]:
        raise SystemExit(f"sliding window {c.sliding_window}")
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        glob = config["layer_types"][i] == "full_attention"
        want = config["global_head_dim"] if glob else config["head_dim"]
        if attn.head_dim != want:
            raise SystemExit(f"layer {i}: head_dim {attn.head_dim}, expected {want}")
    shared = sum(1 for layer in model.model.layers if layer.self_attn.is_kv_shared_layer)
    if shared != config.get("num_kv_shared_layers", 0):
        raise SystemExit(f"{shared} KV-shared layers")
    rot = model.model.rotary_emb
    full = rot.full_attention_inv_freq.double().numpy()
    ghd = config["global_head_dim"]
    angles = int(config["rope_parameters"]["full_attention"]["partial_rotary_factor"] * ghd // 2)
    want = 1.0 / (1e6 ** (np.arange(0, 2 * angles, 2, dtype=np.float64) / ghd))
    if not np.allclose(full[:angles], want, rtol=1e-6) or np.any(full[angles:] != 0):
        raise SystemExit(f"the global layers' RoPE table {full} is not proportional")


class RouterWatch:
    """For every token at every MoE layer, the gap between the k-th and (k+1)-th router logit
    (the softmax keeps their order): a near-tie there lets float noise swap an expert. The
    logits, not the probabilities: a peaked softmax leaves the experts past the first few with
    probabilities close together however far apart their logits are, and the engine's and torch's
    sums differ in the logits, by about 1e-6."""

    def __init__(self, model):
        self.gaps = []
        for layer in model.model.layers:
            router = getattr(layer, "router", None)
            if router is not None:
                k = router.config.top_k_experts
                router.proj.register_forward_hook(lambda _m, _i, out, k=k: self.hook(out, k))

    def hook(self, logits, k):
        import torch
        top = torch.topk(logits.float(), k + 1, dim=-1).values
        self.gaps.extend((top[:, -2] - top[:, -1]).tolist())


def logits_for(model, ids):
    import torch
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids], dtype=torch.long), use_cache=False).logits[0]


def case_reference(model, prompt, max_new, min_margin):
    import torch
    sequence = list(prompt)
    margins = []
    for _ in range(max_new):
        logits = logits_for(model, sequence)[-1]
        top2 = torch.topk(logits, 2).values
        margins.append(float(top2[0] - top2[1]))
        sequence.append(int(logits.argmax()))
    full = logits_for(model, sequence)
    teacher = full.argmax(-1).tolist()
    with torch.no_grad():   # context-free control: the head on the embedding alone
        emb = model.model.embed_tokens(torch.tensor(sequence))
        alone = model.lm_head(model.model.norm(emb)).argmax(-1).tolist()
    context_free = sum(a == b for a, b in zip(alone, teacher)) / len(teacher)
    tf_top2 = torch.topk(full, 2, dim=-1).values
    tf_margins = (tf_top2[:, 0] - tf_top2[:, 1]).tolist()
    worst = min(margins + tf_margins)
    if worst < min_margin:
        raise SystemExit(f"logit margin {worst:.4f} below --min-margin {min_margin}: the fixture rides a "
                         f"near-tie; re-tune the generator instead of lowering the margin.")
    return {
        "prompt_ids": list(prompt),
        "teacher_forcing_ids": teacher,
        "greedy_full_ids": sequence,
        "greedy_new_ids": sequence[len(prompt):],
        "max_new_tokens": max_new,
        "min_logit_margin": round(worst, 4),
        "context_free_agreement": round(context_free, 4),
        # the last prompt row's logits, for a numeric check closer than the tokens
        "last_prompt_logits": [round(float(v), 5) for v in full[len(prompt) - 1]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", choices=("e", "moe"), required=True)
    parser.add_argument("--fixture", default=None, help="default ./gemma4_tiny_<variant>")
    parser.add_argument("--output", default=None, help="default tests/gemma4_tiny_ref_<variant>.json")
    parser.add_argument("--min-margin", type=float, default=0.05)
    parser.add_argument("--min-router-gap", type=float, default=1e-4,
                        help="router logits are f32 dot products over the hidden size; the engine and "
                             "torch sum them in different orders, about 1e-6 apart")
    parser.add_argument("--max-context-free", type=float, default=0.5)
    args = parser.parse_args()

    import torch
    import transformers
    fixture = Path(args.fixture or f"./gemma4_tiny_{args.variant}")
    output = Path(args.output) if args.output else HERE / "tests" / f"gemma4_tiny_ref_{args.variant}.json"
    config = json.loads((fixture / "config.json").read_text())
    files = check_pins()
    tensors = read_fixture(fixture)
    with tempfile.TemporaryDirectory(prefix="gemma4-ref-") as tmp:
        model = build_model(tensors, config, Path(tmp))
    check_model(model, config)

    eos, vocab, window = config["eos_token_id"], config["vocab_size"], config["sliding_window"]
    cases = {
        # every case outgrows the window; "long" crosses several prefill blocks of the harness
        "short": ([5, 7, 9, 11, 13, 17, 19, 23], 12),
        "window": ([(5 + i * 7) % vocab for i in range(20)], 8),
        "long": ([(5 + i * 11) % vocab for i in range(41)], 6),
    }
    watch = RouterWatch(model)
    reference = {}
    for name, (prompt, max_new) in cases.items():
        prompt = [t if t != eos else t + 1 for t in prompt]
        if len(prompt) + max_new <= window:
            raise SystemExit(f"case {name} does not outgrow the window")
        reference[name] = case_reference(model, prompt, max_new, args.min_margin)
        if eos in reference[name]["greedy_new_ids"]:
            raise SystemExit(f"case {name}: greedy emitted EOS")
        print(f"[ref] {name}: prompt {len(prompt)} -> +{max_new}, min margin "
              f"{reference[name]['min_logit_margin']}, context-free agreement "
              f"{reference[name]['context_free_agreement']}", file=sys.stderr)
        if reference[name]["context_free_agreement"] > args.max_context_free:
            raise SystemExit(f"case {name}: the embedding alone predicts "
                             f"{reference[name]['context_free_agreement']:.0%} of the teacher-forced argmax; "
                             f"the layers barely matter. Re-tune the generator.")
    router_gap = None
    if watch.gaps:
        router_gap = min(watch.gaps)
        print(f"[ref] router: {len(watch.gaps)} top-k boundaries, min gap {router_gap:.3g}", file=sys.stderr)
        if router_gap < args.min_router_gap:
            raise SystemExit(f"router top-k boundary gap {router_gap:.3g} below --min-router-gap "
                             f"{args.min_router_gap}: float noise could swap an expert. Re-tune the generator.")
    ref = {
        "schema_version": 1,
        "source": "transformers-gemma4",
        "variant": args.variant,
        "transformers_version": transformers.__version__,
        "transformers_files": files,
        "torch_version": torch.__version__,
        "min_router_gap": None if router_gap is None else round(router_gap, 6),
        "engine_env": {"GEMMA4_DENSE_BITS": "32", "COLI_TEMP": "0"},
        "cases": reference,
    }
    output.write_text(json.dumps(ref, indent=1) + "\n")
    print(f"[ref] wrote {output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
