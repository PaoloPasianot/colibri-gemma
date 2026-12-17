/* gemma4.c -- Google Gemma 4 (and MedGemma 2, which is Gemma 4 underneath), the text model.
 *
 * The checkpoint is read as it is: Google's safetensors (Gemma4ForCausalLM's names,
 * model.layers.N..., or the multimodal release's model.language_model.layers.N...), BF16, F16
 * or F32, or a GGUF through tools/gguf_import.py (st_gguf.h lists its tensors under those
 * names, its blocks kept as the file has them).
 *
 * What makes Gemma 4 Gemma 4, each mirroring transformers' models/gemma4/modeling_gemma4.py:
 *   layers      "sliding_attention" (a window of sliding_window keys, itself included) and
 *               "full_attention" ones, five to one on the releases, the last always full
 *   heads       a global layer's head is wider (global_head_dim, 512 on the releases against
 *               256) and may have its own number of KV heads (num_global_key_value_heads);
 *               with attention_k_eq_v (26B, 31B) a global layer has no v_proj: its values are
 *               its keys' projection, before the key norm
 *   attention   an RMSNorm (weighted) on every q and k head, an unweighted one on every v head,
 *               the scores scaled by 1 (the norms do it)
 *   RoPE        rotate_half pairs (j, j + hd/2); the sliding layers at rope_theta 10k over the
 *               whole head, the global ones "proportional": the first partial_rotary_factor *
 *               hd / 2 pairs at 1M with the exponent over the whole head, the rest unrotated
 *   sandwich    four norms a layer: before and after attention, before and after the MLP
 *   MLP         GELU (tanh) gated: down(gelu(gate x) * up x); twice as wide on the KV-shared
 *               layers with use_double_wide_mlp (E2B)
 *   MoE         (26B-A4B) the dense MLP of every layer beside routed experts, each branch with
 *               its own norms: the router reads the attention's residual through an unweighted
 *               RMSNorm, times a scale vector and 1/sqrt(hidden), softmax over the experts, the
 *               top-k renormalised and times a scale per expert; gate and up of an expert fused
 *               [2I, H]
 *   KV sharing  (E2B, E4B) the last num_kv_shared_layers layers own no k/v projection: they
 *               read the K/V of the last earlier layer of their own type
 *   PLE         (E2B, E4B) per-layer embeddings: a second table, a row of layers x P a token,
 *               added to a projection of the embedding; each layer gates its slice into the
 *               residual after the MLP
 *   the rest    a scalar a layer on its output, the embedding times sqrt(hidden) and tied to
 *               the head, the logits capped: cap * tanh(x / cap)
 *
 * Held to transformers' own code through tools/make_gemma4_ref.py (the modeling file pinned
 * by SHA-256) on the tiny fixtures of tools/make_gemma4_tiny.py (tests/gemma4_tiny_harness.py).
 *
 * By hand: gemma4 <model dir> [--ids "1 2 3" | --prompt TEXT] [--ngen N] [experts a layer]
 *   GEMMA4_DENSE_BITS  0: the matrices as the checkpoint has them (the default; a GGUF's blocks
 *                      always are), 8: int8 rows, 32: f32 (the oracle's)
 *   GEMMA4_CTX         the context (default 8192)
 *   GEMMA4_CHUNK       the rows a prefill block (default 256)
 *   GEMMA4_LOGITS      a file: every prompt row's logits, f32 [n][vocab] (teacher forcing)
 *   GEMMA4_EXPERT_CACHE  the routed experts a layer keeps in RAM (26B-A4B); unset, as many as fit in
 *                      the RAM the dense part leaves less GEMMA4_RESERVE_GB (1.5): the rest are read
 *                      from the file when the router picks them, the least recently used giving way
 *   GEMMA4_EXPERT_DROP 1: an expert read leaves the page cache (a small machine measured on a big one)
 *   SERVE=1            the gateway's protocol on stdin/stdout (coli serve), CTX the context
 *   GEMMA4_RING_SPARE  rows a sliding layer keeps past window + chunk (512): how far back into the
 *                      previous turn a served prompt can diverge and still reuse the state
 *   GEMMA4_DECODE_THREADS  the threads that write a token, one at a time (default all; served, the
 *                      engine compares fewer, in blocks of tokens, and keeps the fastest: team_tune)
 *   GEMMA4_THINK_BUDGET  served: the reasoning tokens a turn may write before the engine closes the
 *                      thought for the model (512; 0: no limit)
 *   GEMMA4_KV_DIR      served: a directory for the state at the end of a prompt's system turn
 *                      (an agent's instructions and tools), written once and read back when a later
 *                      prompt begins with the same turn, so a new session does not read it again;
 *                      only a system turn, the newest four kept (kv_snap_save)
 *   GEMMA4_ROWS16      0: a GGUF's matrices as the file has them; by default interleaved by 16 rows
 *                      where the type has that form and the build its kernels (x86-64 with AVX2,
 *                      AArch64 with the dot product): decode about twice as fast
 *   GEMMA4_PROFILE     1: where a prompt's time goes, on stderr after each prompt
 *   Served (SERVE=1), a line a request on stderr: the prompt's tokens, how many came from the
 *   previous request's state, the times to read it and to generate (counts and times, no text).
 *
 * MedGemma 2 E4B (Unsloth's UD-Q4_K_XL) on a 4-core Xeon at 2.1 GHz: a 1,394-token prompt (goose's
 * instructions and tools) read at 52 tok/s, llama.cpp's speed there; decode 8 tok/s (llama.cpp 4.7).
 * Perplexity on an Italian clinical text 8.80 (llama.cpp 8.80).
 *
 * MedGemma 2 26B-A4B (Unsloth's UD-Q4_K_XL, 17 GB, 14.4 GB of it routed experts) on a 4-core Xeon
 * with the experts read from the file (GEMMA4_EXPERT_DROP=1, cold): 16 experts a layer, 4.3 GB of
 * RSS, 1.76 tok/s; 32, 6.0 GB, 2.24 tok/s; 64, 9.3 GB, 3.31 tok/s; the same answer from each.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <errno.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <dirent.h>
#include <utime.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "cpu_check.h"
#include "cli_args.h"
#include "compat.h"
#include "json.h"
#define ST_GGUF   /* a gguf_import folder reads as the checkpoint (st_gguf.h) */
#include "st.h"
#include "quant.h"
#include "ggml_quants.h"
#include "ggml_view.h"
#include "omp_tune.h"
#include "tok.h"
#include "stop_ids.h"
#include "kv_prefix.h"
#include "serve_codec.h"
#include "serve_poll.h"

#define G4_MAX_LAYERS 128
#define G4_MAX_TOPK 16
#define G4_MAX_HEAD 1024

/* ------------------------------------------------------------------ utils ---- */

static double now_s(void) { return compat_now_s(); }
static double rss_gb(void) { return compat_rss_gb(); }

static void *xmalloc(size_t bytes, const char *what) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) { fprintf(stderr, "[gemma4] out of memory allocating %s (%zu bytes)\n", what, bytes); exit(1); }
    return p;
}
static void *xcalloc(size_t n, size_t size, const char *what) {
    void *p = calloc(n ? n : 1, size ? size : 1);
    if (!p) { fprintf(stderr, "[gemma4] out of memory allocating %s\n", what); exit(1); }
    return p;
}
static int env_int(const char *name, int fallback) {
    const char *v = getenv(name);
    return (v && *v) ? atoi(v) : fallback;
}

/* torch's gelu(approximate="tanh") in float32: 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))) */
static inline float gelu_tanh(float x) {
    const float k_beta = 0.7978845608028654f, k_kappa = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(k_beta * (x + k_kappa * x * x * x)));
}

/* ---------------------------------------------------------------- config ---- */

typedef struct {
    int vocab, hidden, n_layers, heads, inter, window, max_positions;
    float eps, softcap;
    float theta_swa, theta_full, full_factor;   /* full_factor: RoPE "factor" (inv_freq / factor) */
    int full_proportional;                      /* the global layers' RoPE: 1 proportional, 0 default */
    float full_partial;                         /* partial_rotary_factor of the global layers */
    int tied;
    /* per layer */
    int global[G4_MAX_LAYERS];   /* 1: full attention */
    int hd[G4_MAX_LAYERS];       /* head dim */
    int kvh[G4_MAX_LAYERS];      /* KV heads */
    int k_eq_v[G4_MAX_LAYERS];   /* values are the keys' projection (no v_proj) */
    int src[G4_MAX_LAYERS];      /* the layer whose K/V this one reads: itself, or a producer */
    int ffn[G4_MAX_LAYERS];      /* the dense MLP's width */
    /* per-layer embeddings */
    int ple, ple_vocab;          /* ple: hidden_size_per_layer_input, 0 for none */
    /* MoE */
    int moe, n_experts, topk, moe_inter;
    char prefix[64];             /* the text model's tensor names start with this */
} Cfg;

static double jnum(jval *o, const char *key, double fallback) {
    jval *v = o ? json_get(o, key) : NULL;
    return (v && v->t == J_NUM) ? v->num : fallback;
}
static int jbool(jval *o, const char *key, int fallback) {
    jval *v = o ? json_get(o, key) : NULL;
    return v && v->t == J_BOOL ? v->boolean : fallback;
}
static char *read_text(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); long size = ftell(f); fseek(f, 0, SEEK_SET);
    if (size < 0 || size > (64l << 20)) { fclose(f); return NULL; }
    char *text = xmalloc((size_t)size + 1, path);
    if (fread(text, 1, (size_t)size, f) != (size_t)size) { fclose(f); free(text); return NULL; }
    text[size] = 0; fclose(f);
    return text;
}
static void die_cfg(const char *what) {
    fprintf(stderr, "[gemma4] config.json: %s -- refusing\n", what);
    exit(1);
}

/* The text model's config: the file's root (model_type gemma4_text), or its text_config (the
 * multimodal release, model_type gemma4). Read as Gemma4TextConfig.__post_init__ reads it. */
static void load_cfg(Cfg *c, const char *dir) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/config.json", dir);
    char *text = read_text(path);
    if (!text) { fprintf(stderr, "[gemma4] cannot read %s\n", path); exit(1); }
    char *arena = NULL;
    jval *root = json_parse(text, &arena);
    if (!root) die_cfg("not JSON");
    jval *mt = json_get(root, "model_type");
    if (!mt || mt->t != J_STR) die_cfg("no model_type");
    jval *tc = root;
    if (!strcmp(mt->str, "gemma4")) {
        tc = json_get(root, "text_config");
        if (!tc || tc->t != J_OBJ) die_cfg("model_type gemma4 without a text_config");
    } else if (strcmp(mt->str, "gemma4_text")) die_cfg("model_type is neither gemma4 nor gemma4_text");
    memset(c, 0, sizeof(*c));
    c->vocab = (int)jnum(tc, "vocab_size", 262144);
    c->hidden = (int)jnum(tc, "hidden_size", 0);
    c->n_layers = (int)jnum(tc, "num_hidden_layers", 0);
    c->heads = (int)jnum(tc, "num_attention_heads", 0);
    c->inter = (int)jnum(tc, "intermediate_size", 0);
    c->window = (int)jnum(tc, "sliding_window", 512);
    c->max_positions = (int)jnum(tc, "max_position_embeddings", 131072);
    c->eps = (float)jnum(tc, "rms_norm_eps", 1e-6);
    c->softcap = (float)jnum(tc, "final_logit_softcapping", 0.0);
    c->tied = jbool(tc, "tie_word_embeddings", jbool(root, "tie_word_embeddings", 1));
    const int base_hd = (int)jnum(tc, "head_dim", 256), base_kvh = (int)jnum(tc, "num_key_value_heads", 0);
    const int k_eq_v = jbool(tc, "attention_k_eq_v", 0);
    jval *act = json_get(tc, "hidden_activation");
    if (act && act->t == J_STR && strcmp(act->str, "gelu_pytorch_tanh")) die_cfg("hidden_activation is not gelu_pytorch_tanh");
    jval *bidi = json_get(tc, "use_bidirectional_attention");
    if (bidi && bidi->t == J_STR && !strcmp(bidi->str, "all")) die_cfg("use_bidirectional_attention \"all\" (an encoder, not a chat model)");
    if (c->n_layers < 1 || c->n_layers > G4_MAX_LAYERS) die_cfg("num_hidden_layers out of range");
    /* the layer types: the list, or five sliding to one full (sliding_window_pattern 6); the last full */
    jval *lt = json_get(tc, "layer_types");
    for (int i = 0; i < c->n_layers; i++) c->global[i] = (i + 1) % 6 == 0;
    if (lt && lt->t == J_ARR) {
        if (lt->len != c->n_layers) die_cfg("layer_types must list every layer");
        for (int i = 0; i < c->n_layers; i++) {
            jval *v = lt->kids[i];
            if (!v || v->t != J_STR) die_cfg("layer_types holds a non-string");
            if (!strcmp(v->str, "full_attention")) c->global[i] = 1;
            else if (!strcmp(v->str, "sliding_attention")) c->global[i] = 0;
            else die_cfg("layer_types: unknown attention");
        }
    }
    c->global[c->n_layers - 1] = 1;   /* transformers forces it */
    /* a global layer's head and KV heads: per_layer_config when the file has it (a config
     * transformers wrote), else global_head_dim (512 when absent) and num_global_key_value_heads,
     * the latter only with attention_k_eq_v */
    const int ghd = (int)jnum(tc, "global_head_dim", 512);
    const int gkvh_cfg = (int)jnum(tc, "num_global_key_value_heads", 0);
    jval *plc = json_get(tc, "per_layer_config");
    for (int i = 0; i < c->n_layers; i++) {
        c->hd[i] = base_hd; c->kvh[i] = base_kvh;
        c->k_eq_v[i] = k_eq_v && c->global[i];
        if (plc && plc->t == J_OBJ) {
            char key[16]; snprintf(key, sizeof(key), "%d", i);
            jval *e = json_get(plc, key);
            if (e && e->t == J_OBJ) {
                c->hd[i] = (int)jnum(e, "head_dim", c->hd[i]);
                c->kvh[i] = (int)jnum(e, "num_key_value_heads", c->kvh[i]);
            }
        } else if (c->global[i]) {
            c->hd[i] = ghd;
            if (k_eq_v && gkvh_cfg > 0) c->kvh[i] = gkvh_cfg;
        }
    }
    /* RoPE by layer type */
    c->theta_swa = 10000.0f; c->theta_full = 1000000.0f; c->full_partial = 0.25f; c->full_proportional = 1;
    c->full_factor = 1.0f;
    jval *rp = json_get(tc, "rope_parameters");
    if (rp && rp->t == J_OBJ) {
        jval *sw = json_get(rp, "sliding_attention"), *fu = json_get(rp, "full_attention");
        if (sw && sw->t == J_OBJ) {
            c->theta_swa = (float)jnum(sw, "rope_theta", c->theta_swa);
            jval *ty = json_get(sw, "rope_type");
            if (ty && ty->t == J_STR && strcmp(ty->str, "default")) die_cfg("sliding layers' rope_type is not default");
        }
        if (fu && fu->t == J_OBJ) {
            c->theta_full = (float)jnum(fu, "rope_theta", c->theta_full);
            jval *ty = json_get(fu, "rope_type");
            if (ty && ty->t == J_STR) {
                if (!strcmp(ty->str, "proportional")) c->full_proportional = 1;
                else if (!strcmp(ty->str, "default")) c->full_proportional = 0;
                else die_cfg("global layers' rope_type is neither proportional nor default");
            }
            c->full_partial = (float)jnum(fu, "partial_rotary_factor", c->full_proportional ? 1.0 : 1.0);
            c->full_factor = (float)jnum(fu, "factor", 1.0);
        }
    }
    /* KV sharing: layers [first, L) read the last earlier layer of their own type */
    const int shared = (int)jnum(tc, "num_kv_shared_layers", 0);
    const int first = c->n_layers - shared;
    if (shared < 0 || first < 1) die_cfg("num_kv_shared_layers out of range");
    for (int i = 0; i < c->n_layers; i++) {
        c->src[i] = i;
        if (i < first) continue;
        int s = -1;
        for (int j = 0; j < first; j++) if (c->global[j] == c->global[i]) s = j;
        if (s < 0) die_cfg("a KV-shared layer whose type no earlier layer has");
        c->src[i] = s;
    }
    const int double_wide = jbool(tc, "use_double_wide_mlp", 0);
    for (int i = 0; i < c->n_layers; i++) c->ffn[i] = c->inter * (double_wide && c->src[i] != i ? 2 : 1);
    c->ple = (int)jnum(tc, "hidden_size_per_layer_input", 0);
    c->ple_vocab = (int)jnum(tc, "vocab_size_per_layer_input", c->vocab);
    c->moe = jbool(tc, "enable_moe_block", 0);
    if (c->moe) {
        c->n_experts = (int)jnum(tc, "num_experts", 0);
        c->topk = (int)jnum(tc, "top_k_experts", 0);
        c->moe_inter = (int)jnum(tc, "moe_intermediate_size", 0);
    }
    /* Everything below sizes a buffer or indexes one: refuse a config that would overflow one. */
    if (c->vocab < 2 || c->vocab > (1 << 22)) die_cfg("vocab_size out of range");
    if (c->hidden < 8 || c->hidden > 65536) die_cfg("hidden_size out of range");
    if (c->heads < 1 || c->heads > 1024) die_cfg("num_attention_heads out of range");
    if (c->inter < 1 || c->inter > (1 << 20)) die_cfg("intermediate_size out of range");
    for (int i = 0; i < c->n_layers; i++) {
        if (c->hd[i] < 2 || c->hd[i] % 2 || c->hd[i] > G4_MAX_HEAD) die_cfg("a head dim out of range");
        if (c->kvh[i] < 1 || c->heads % c->kvh[i]) die_cfg("attention heads must be a multiple of the KV heads");
        if (c->heads / c->kvh[i] > 64) die_cfg("more than 64 query heads a KV head");
        if (c->src[i] != i && (c->hd[c->src[i]] != c->hd[i] || c->kvh[c->src[i]] != c->kvh[i]))
            die_cfg("a KV-shared layer whose heads differ from its producer's");
    }
    if (c->window < 1 || c->window > (1 << 20)) die_cfg("sliding_window out of range");
    if (!(c->eps > 0) || !(c->eps < 1)) die_cfg("rms_norm_eps out of range");
    if (!(c->theta_swa > 0) || !(c->theta_full > 0) || !(c->full_factor > 0)) die_cfg("rope_theta out of range");
    if (!(c->full_partial > 0) || c->full_partial > 1) die_cfg("partial_rotary_factor out of range");
    if (c->softcap < 0) die_cfg("final_logit_softcapping out of range");
    if (c->ple < 0 || c->ple > 65536 || (c->ple && (c->ple_vocab < 1 || c->ple_vocab > (1 << 22)))) die_cfg("the per-layer embeddings out of range");
    if (c->moe) {
        if (c->n_experts < 1 || c->n_experts > 4096) die_cfg("num_experts out of range");
        if (c->topk < 1 || c->topk > G4_MAX_TOPK || c->topk > c->n_experts) die_cfg("top_k_experts out of range");
        if (c->moe_inter < 1 || c->moe_inter > 65536) die_cfg("moe_intermediate_size out of range");
    }
    if (c->max_positions < 1) c->max_positions = 131072;
    json_free(root); free(arena); free(text);
}

/* ----------------------------------------------------------- dense weights ---- */

/* A matrix [O, I]: the checkpoint's BF16 (GEMMA4_DENSE_BITS=0, the default), int8 per row (8),
 * f32 (32, the oracle's), or a GGUF's blocks as the file has them. */
enum { DW_F32 = 0, DW_BF16 = 1, DW_I8 = 3, DW_GQ = 4 };
typedef struct {
    int fmt, O, I, gqt;   /* gqt: a GGUF's ggml type (DW_GQ) */
    void *w;              /* f32 / bf16 / int8 / blocks */
    float *s;             /* I8: [O] */
} DW;
static int g_dense_bits = 0;

/* GEMMA4_PROFILE=1: where a prompt's time goes, printed at the end (stderr) */
enum { PF_PROJ, PF_MLP, PF_PLE, PF_HEAD, PF_MOE, PF_ATTN, PF_ALL, PF_N };
static const char *const PF_NAME[PF_N] = { "attention projections", "MLP", "per-layer inputs", "head",
                                           "experts", "attention (scores, values)", "all" };
static double g_pf[PF_N + 1];   /* the last: time already counted by a caller */
static int g_pf_on = -1, g_pf_cat = PF_PROJ;
static int pf_on(void) { if (g_pf_on < 0) { const char *e = getenv("GEMMA4_PROFILE"); g_pf_on = e && *e && *e != '0'; } return g_pf_on; }
static void pf_report(const char *what) {
    if (!pf_on() || g_pf[PF_ALL] <= 0) return;
    fprintf(stderr, "[profile] %s\n", what);
    double known = 0;
    for (int i = 0; i < PF_ALL; i++) known += g_pf[i];
    for (int i = 0; i < PF_ALL; i++)
        fprintf(stderr, "[profile] %-28s %7.2f s  %5.1f%%\n", PF_NAME[i], g_pf[i], 100 * g_pf[i] / g_pf[PF_ALL]);
    fprintf(stderr, "[profile] %-28s %7.2f s  %5.1f%%\n", "the rest (norms, rope, ...)", g_pf[PF_ALL] - known,
            100 * (g_pf[PF_ALL] - known) / g_pf[PF_ALL]);
    fprintf(stderr, "[profile] %-28s %7.2f s\n", "all", g_pf[PF_ALL]);
}

/* Four queries against one key row: dot_f32_lanes' lanes and halving tree for each, so the same
 * bits as four calls to it (as matmul_f32.h's dot_f32_lanes_x2 for two). */
static inline void dot4_lanes(float out[4], const float *x0, const float *x1, const float *x2, const float *x3,
                              const float *w, int I) {
    float a0[MATMUL_F32_LANES] = {0}, a1[MATMUL_F32_LANES] = {0}, a2[MATMUL_F32_LANES] = {0}, a3[MATMUL_F32_LANES] = {0};
    int i = 0;
    for (; i + MATMUL_F32_LANES <= I; i += MATMUL_F32_LANES)
        for (int j = 0; j < MATMUL_F32_LANES; j++) {
            const float wv = w[i + j];
            a0[j] = MATMUL_F32_MADD(a0[j], x0[i + j], wv);
            a1[j] = MATMUL_F32_MADD(a1[j], x1[i + j], wv);
            a2[j] = MATMUL_F32_MADD(a2[j], x2[i + j], wv);
            a3[j] = MATMUL_F32_MADD(a3[j], x3[i + j], wv);
        }
    for (int j = 0; i + j < I; j++) {
        const float wv = w[i + j];
        a0[j] = MATMUL_F32_MADD(a0[j], x0[i + j], wv);
        a1[j] = MATMUL_F32_MADD(a1[j], x1[i + j], wv);
        a2[j] = MATMUL_F32_MADD(a2[j], x2[i + j], wv);
        a3[j] = MATMUL_F32_MADD(a3[j], x3[i + j], wv);
    }
    for (int h = MATMUL_F32_LANES / 2; h > 0; h >>= 1)
        for (int j = 0; j < h; j++) { a0[j] += a0[j + h]; a1[j] += a1[j + h]; a2[j] += a2[j + h]; a3[j] += a3[j + h]; }
    out[0] = a0[0]; out[1] = a1[0]; out[2] = a2[0]; out[3] = a3[0];
}

/* y[s*O + o] = W[o,:] . x[s,:] on float or BF16 rows (widened, exact). Blocks of MR_SB activation
 * rows stay in cache while every weight row passes once a block; each dot is dot_f32_lanes'
 * (dot4_lanes gives its bits), so a row's result does not depend on S or the block. */
static void matmul_rows(float *y, const float *x, const void *W, int bf16, int S, int I, int O) {
    enum { MR_SB = 32 };
    #pragma omp parallel
    {
        float *wf = bf16 ? xmalloc((size_t)I * sizeof(float), "widened row") : NULL;
        for (int s0 = 0; s0 < S; s0 += MR_SB) {
            const int s1 = s0 + MR_SB < S ? s0 + MR_SB : S;
            #pragma omp for schedule(static)
            for (int o = 0; o < O; o++) {
                const float *w;
                if (bf16) { bf16_to_f32_bulk((const uint16_t *)W + (int64_t)o * I, wf, I); w = wf; }
                else w = (const float *)W + (int64_t)o * I;
                int s = s0;
                for (; s + 4 <= s1; s += 4) {
                    float r[4];
                    dot4_lanes(r, x + (int64_t)s * I, x + (int64_t)(s + 1) * I, x + (int64_t)(s + 2) * I,
                               x + (int64_t)(s + 3) * I, w, I);
                    for (int e = 0; e < 4; e++) y[(int64_t)(s + e) * O + o] = r[e];
                }
                for (; s < s1; s++) y[(int64_t)s * O + o] = dot_f32_lanes(x + (int64_t)s * I, w, I);
            }
        }
        free(wf);
    }
}

/* a GGUF matrix read by the integer kernels: its activations quantized once (coli_ggml_act, a buffer
 * each thread keeps) may serve every such matrix that reads the same rows */
static int dw_int(const DW *d) { return d->fmt == DW_GQ && gq_int_ok(d->gqt, d->I) && gq_row_bytes(d->gqt, d->I) > 0; }

static void dw_matmul_raw(float *y, const float *x, int S, const DW *d) {
    switch (d->fmt) {
    case DW_F32:  matmul_rows(y, x, d->w, 0, S, d->I, d->O); break;
    case DW_BF16: matmul_rows(y, x, d->w, 1, S, d->I, d->O); break;
    case DW_I8:   matmul_q(y, x, (const int8_t *)d->w, d->s, S, d->I, d->O); break;
    case DW_GQ: {
        gq_act *a = dw_int(d) ? coli_ggml_act(x, S, d->I) : NULL;
        if (a) { gq_matmul_act(y, a, (const uint8_t *)d->w, d->gqt, d->O); break; }
        if (gq_matmul(y, x, (const uint8_t *)d->w, d->gqt, S, d->I, d->O) < 0) {
            fprintf(stderr, "[gemma4] a %s matrix has no CPU form here\n", gq_type_name(d->gqt)); exit(1);
        }
        break; }
    }
}

static void dw_matmul(float *y, const float *x, int S, const DW *d) {
    if (!pf_on()) { dw_matmul_raw(y, x, S, d); return; }
    const double t0 = compat_now_s();
    dw_matmul_raw(y, x, S, d);
    g_pf[g_pf_cat] += compat_now_s() - t0;
}

/* up to three matrices on the same rows x (q, k and v; gate and up): the activations quantized once
 * for all of them, and two of the same height in one parallel region (gq_matmul2_act). Every output
 * the bits dw_matmul gives it: the same codes and scales, the same kernels. */
static void dw_matmul_same(float *const *y, const DW *const *d, int nd, const float *x, int S) {
    int ok = 1;
    for (int i = 0; i < nd; i++) ok &= dw_int(d[i]) && d[i]->I == d[0]->I;
    gq_act *a = ok ? coli_ggml_act(x, S, d[0]->I) : NULL;
    if (!a) { for (int i = 0; i < nd; i++) dw_matmul(y[i], x, S, d[i]); return; }
    const double t0 = pf_on() ? compat_now_s() : 0;
    if (nd == 2 && d[0]->O == d[1]->O)
        gq_matmul2_act(y[0], (const uint8_t *)d[0]->w, d[0]->gqt, y[1], (const uint8_t *)d[1]->w, d[1]->gqt, a, d[0]->O);
    else
        for (int i = 0; i < nd; i++) gq_matmul_act(y[i], a, (const uint8_t *)d[i]->w, d[i]->gqt, d[i]->O);
    if (pf_on()) g_pf[g_pf_cat] += compat_now_s() - t0;
}

static void dw_free(DW *d) { free(d->w); free(d->s); memset(d, 0, sizeof(*d)); }

/* f32 rows [O, I] into the configured form; takes ownership */
static void dw_from_f32(DW *d, float *w, int O, int I) {
    d->O = O; d->I = I; d->s = NULL;
    if (g_dense_bits == 8) {
        d->fmt = DW_I8;
        d->w = xmalloc((size_t)O * I, "int8 weights");
        d->s = xmalloc((size_t)O * sizeof(float), "int8 scales");
        quantize_rows(w, (int8_t *)d->w, d->s, O, I, 8);
        free(w);
    } else { d->fmt = DW_F32; d->w = w; }
}

static st_tensor *need_shape(shards *S, const char *name, int rank, const int64_t *shape) {
    st_tensor *t = st_find(S, name);
    if (!t) st_die_missing(S, name);
    int ok = t->rank == rank;
    for (int k = 0; ok && k < rank; k++) ok = t->shape[k] == shape[k];
    if (!ok) {
        fprintf(stderr, "[gemma4] %s: rank %d [", name, t->rank);
        for (int k = 0; k < t->rank; k++) fprintf(stderr, "%s%lld", k ? ", " : "", (long long)t->shape[k]);
        fprintf(stderr, "], expected [");
        for (int k = 0; k < rank; k++) fprintf(stderr, "%s%lld", k ? ", " : "", (long long)shape[k]);
        fprintf(stderr, "] -- refusing (untrusted container)\n");
        exit(1);
    }
    return t;
}

/* A matrix [O, I] at element `off` of tensor `name` (a whole 2-D tensor, or one expert's slice
 * of a 3-D one): a GGUF's blocks kept as they are; BF16 kept (GEMMA4_DENSE_BITS=0) or widened;
 * F16 and F32 into the configured form. */
/* bytes of the quantized matrices as the file's rows and interleaved by 16 (the banner says which) */
static int64_t g_rows_file, g_rows_r16;
static const char *r16_kernels(void) {
#if defined(GQ_VNNI512)
    return "AVX-512";
#elif defined(GQ_R16_AVX2)
    return "AVX2";
#elif defined(GQ_R16_NEON)
    return "NEON";
#else
    return "none";
#endif
}
static void dw_load_at(DW *d, shards *S, const char *name, int64_t off, int O, int I) {
    memset(d, 0, sizeof(*d));
    st_tensor *t = st_find(S, name);
    if (!t) st_die_missing(S, name);
    const int64_t n = (int64_t)O * I;
    if (off < 0 || off > t->numel || n > t->numel - off) {
        fprintf(stderr, "[gemma4] %s: [%d, %d] at %lld is outside the tensor -- refusing\n", name, O, I, (long long)off); exit(1);
    }
    d->O = O; d->I = I;
    if (st_is_ggml(t->dtype)) {   /* a GGUF's blocks, kept as the file has them */
        const int gt = st_ggml_type(t->dtype);
        const int64_t rb = gq_row_bytes(gt, I);
        if (rb <= 0 || off % I || t->shape[t->rank - 1] != I) {
            fprintf(stderr, "[gemma4] %s: %s rows of %d are not whole blocks -- refusing\n", name, gq_type_name(gt), I); exit(1);
        }
        const int64_t row0 = off / I, bytes = rb * O;
        if ((row0 + O) * rb > t->nbytes) { fprintf(stderr, "[gemma4] %s: short of blocks -- refusing\n", name); exit(1); }
        /* held interleaved by 16 rows where the type has that form and the build its kernels
         * (coli_ggml_held_type; GEMMA4_ROWS16=0 keeps the file's rows): a prompt's rows then go
         * through the R16 kernels, the same bits as the file rows' prompt kernels */
        const int held = coli_ggml_held_type(gt, O, I, "GEMMA4_ROWS16");
        d->fmt = DW_GQ; d->gqt = held;
        __atomic_fetch_add(held == gt ? &g_rows_file : &g_rows_r16, bytes, __ATOMIC_RELAXED);
        if (held == gt) {
            d->w = xmalloc((size_t)bytes, name);
            st_pread_full(t->fd, d->w, bytes, t->off + row0 * rb, "pread blocks");
        } else {
            uint8_t *raw = xmalloc((size_t)bytes, name);
            st_pread_full(t->fd, raw, bytes, t->off + row0 * rb, "pread blocks");
            d->w = xmalloc((size_t)(gq_row_bytes(held, I) * O), name);
            gq_r16_pack(held, d->w, raw, O, I);
            free(raw);
        }
        return;
    }
    if (t->dtype == 0 && g_dense_bits == 0) {   /* BF16 as it is */
        if (t->nbytes != t->numel * 2) { fprintf(stderr, "[gemma4] %s: bytes and shape disagree -- refusing\n", name); exit(1); }
        d->fmt = DW_BF16;
        d->w = xmalloc((size_t)n * 2, name);
        st_pread_full(t->fd, d->w, n * 2, t->off + off * 2, "pread bf16");
        return;
    }
    float *w = xmalloc((size_t)n * sizeof(float), name);
    st_read_slice_f32(S, name, off, n, w, 0);
    if (g_dense_bits == 0 || g_dense_bits == 32) { d->fmt = DW_F32; d->w = w; return; }
    dw_from_f32(d, w, O, I);
}
static void dw_load(DW *d, shards *S, const char *name, int O, int I) {
    st_tensor *t = st_find(S, name);
    if (!t) st_die_missing(S, name);
    if (t->numel != (int64_t)O * I) {
        int64_t sh[2] = {O, I};
        need_shape(S, name, 2, sh);
    }
    dw_load_at(d, S, name, 0, O, I);
}

/* a vector of n floats (the norms, the scales), whatever float type the file has */
static float *load_vec(shards *S, const char *name, int n) {
    st_tensor *t = st_find(S, name);
    if (!t) st_die_missing(S, name);
    if (t->numel != n) { fprintf(stderr, "[gemma4] %s: %lld elements, expected %d -- refusing\n", name, (long long)t->numel, n); exit(1); }
    float *out = xmalloc((size_t)n * sizeof(float), name);
    if (st_is_ggml(t->dtype)) {
        uint8_t *raw = xmalloc((size_t)t->nbytes, name);
        st_pread_full(t->fd, raw, t->nbytes, t->off, "pread vector");
        if (gq_dequant_row(st_ggml_type(t->dtype), raw, out, n) < 0) { fprintf(stderr, "[gemma4] %s: no reader for its type\n", name); exit(1); }
        free(raw);
    } else st_read_f32(S, name, out, 0);
    return out;
}

/* A table read a row at a time from the file (the embedding, the per-layer embeddings): float
 * rows, or a GGUF's blocks */
typedef struct { int fd; int64_t off; int dtype; int64_t rows, cols, rb; } RowTab;
static void rowtab_open(RowTab *r, shards *S, const char *name, int64_t rows, int64_t cols) {
    st_tensor *t = st_find(S, name);
    if (!t) st_die_missing(S, name);
    if (t->numel != rows * cols) { fprintf(stderr, "[gemma4] %s: not [%lld, %lld] -- refusing\n", name, (long long)rows, (long long)cols); exit(1); }
    r->fd = t->fd; r->off = t->off; r->dtype = t->dtype; r->rows = rows; r->cols = cols;
    if (st_is_ggml(t->dtype)) r->rb = gq_row_bytes(st_ggml_type(t->dtype), cols);
    else if (t->dtype == 2) r->rb = cols * 4;
    else if (t->dtype == 0 || t->dtype == 1) r->rb = cols * 2;
    else { fprintf(stderr, "[gemma4] %s: %s rows have no reader\n", name, st_dtype_name(t->dtype)); exit(1); }
    if (r->rb <= 0 || r->rb * rows != t->nbytes) { fprintf(stderr, "[gemma4] %s: bytes and shape disagree -- refusing\n", name); exit(1); }
}
static void rowtab_read(const RowTab *r, int64_t row, float *out) {
    if (row < 0 || row >= r->rows) { fprintf(stderr, "[gemma4] row %lld outside the table\n", (long long)row); exit(1); }
    uint8_t *raw = xmalloc((size_t)r->rb, "table row");
    st_pread_full(r->fd, raw, r->rb, r->off + row * r->rb, "pread row");
    if (st_is_ggml(r->dtype)) gq_dequant_row(st_ggml_type(r->dtype), raw, out, r->cols);
    else if (r->dtype == 2) memcpy(out, raw, (size_t)r->cols * 4);
    else if (r->dtype == 0) bf16_to_f32_bulk((uint16_t *)raw, out, r->cols);
    else f16_to_f32_bulk((uint16_t *)raw, out, r->cols);
    free(raw);
}

/* ------------------------------------------------------------------ model ---- */

/* An expert's matrix in the file: the tensor and the element its [O, I] starts at (the release's
 * one tensor for every expert, or a GGUF's entry for this expert). Read when routed. */
typedef struct { char *name; int64_t off; int O, I; } EMat;
/* A layer's expert cache: slots of three matrices, the least recently used one gives way. */
typedef struct { int eid; uint64_t used; DW g, u, d; } ESlot;
typedef struct { ESlot *s; int n, cap; int *where; } ECache;

typedef struct {
    float *ln_in, *ln_post_attn, *ln_pre_ffn, *ln_post_ffn, scalar;
    float *qn, *kn;               /* [hd]; kn NULL on a KV-shared layer */
    DW q, k, v, o;                /* k, v empty on a KV-shared layer, v empty with k_eq_v */
    DW gate, up, down;            /* the dense MLP */
    /* MoE */
    float *router, *rscale, *pes; /* [E, H], [H], [E] */
    float *ln_pre_ffn2, *ln_post_ffn1, *ln_post_ffn2;
    EMat *mg, *mu, *md;           /* [E]: where each expert's gate [I, H], up [I, H], down [H, I] are */
    ECache ec;                    /* the experts read so far, at most ec.cap */
    /* PLE */
    DW ple_gate, ple_proj;        /* [P, H], [H, P] */
    float *ln_ple;
    /* KV (a layer that owns it): a global layer [ctx][kvh][hd]; a sliding one a ring of rows */
    float *K, *V;
    int *ring_pos;
    int rows;
} Layer;

typedef struct {
    Cfg c;
    shards S;
    Layer L[G4_MAX_LAYERS];
    RowTab embed, ple_tab;
    DW head, ple_model_proj;      /* the head (the embedding when tied); [L*P, H] */
    float *norm, *ple_norm;
    float embed_scale, ple_scale, ple_proj_scale, router_root;
    float inv_swa[G4_MAX_HEAD / 2], inv_full[G4_MAX_HEAD / 2];
    int ctx, pos, chunk, spare;   /* spare: a sliding ring's rows past window + chunk (a turn's rewind) */
    kv_prefix kvp;                /* the ids the state was built from, position by position */
    int ecap;                     /* experts a layer keeps (GEMMA4_EXPERT_CACHE, or sized from the RAM) */
    uint64_t clock, e_hits, e_miss, e_bytes;
    double t_eread;
} Model;

static void rope_tables(Model *m) {
    const Cfg *c = &m->c;
    int hs = 0, hf = 0;
    for (int i = 0; i < c->n_layers; i++) { if (c->global[i]) hf = c->hd[i]; else hs = c->hd[i]; }
    /* "default": 1 / theta^(2j / hd) over the whole head, float32 as torch builds it */
    for (int j = 0; j < hs / 2; j++)
        m->inv_swa[j] = 1.0f / powf(c->theta_swa, (float)(2 * j) / (float)hs);
    /* "proportional": the first int(partial * hd // 2) pairs, the exponent over the whole head,
     * the rest 0 (cos 1, sin 0: unrotated); then / factor */
    const int angles = c->full_proportional ? (int)floor((double)c->full_partial * hf / 2.0) : hf / 2;
    for (int j = 0; j < hf / 2; j++)
        m->inv_full[j] = j < angles ? 1.0f / powf(c->theta_full, (float)(2 * j) / (float)hf) / c->full_factor : 0.0f;
}

/* rotate_half on one head: (x_j, x_{j+h}) by the angle pos * inv[j] */
static void rope_head(float *x, int hd, const float *inv, int pos) {
    const int h = hd / 2;
    for (int j = 0; j < h; j++) {
        if (inv[j] == 0.0f) continue;
        const float ang = (float)pos * inv[j], cs = cosf(ang), sn = sinf(ang);
        const float a = x[j], b = x[j + h];
        x[j] = a * cs - b * sn;
        x[j + h] = b * cs + a * sn;
    }
}

/* x * (mean(x^2) + eps)^-0.5, times w when given (Gemma4RMSNorm, float32) */
static void rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float r = (float)(1.0 / sqrt(ss / n + eps));
    if (w) for (int i = 0; i < n; i++) out[i] = (x[i] * r) * w[i];
    else for (int i = 0; i < n; i++) out[i] = x[i] * r;
}

static void kv_alloc(Model *m, int ctx) {
    Cfg *c = &m->c;
    m->ctx = ctx;
    for (int li = 0; li < c->n_layers; li++) {
        Layer *l = &m->L[li];
        if (c->src[li] != li) continue;   /* it reads its producer's */
        const size_t kd = (size_t)c->kvh[li] * c->hd[li];
        /* a sliding layer's ring: the window and a prefill block past it, so a block's rows go in
         * before any is read and every key its rows see is still there, and `spare` rows more, so a
         * served turn can go back that far into the previous one (kv_rewind) */
        const int want = c->window + m->chunk + m->spare;
        l->rows = c->global[li] ? ctx : (want < ctx ? want : ctx);
        l->K = xmalloc((size_t)l->rows * kd * sizeof(float), "K cache");
        l->V = xmalloc((size_t)l->rows * kd * sizeof(float), "V cache");
        l->ring_pos = xmalloc((size_t)l->rows * sizeof(int), "ring positions");
        for (int r = 0; r < l->rows; r++) l->ring_pos[r] = -1;
    }
    kv_prefix_alloc(&m->kvp, ctx);
}

static void model_reset(Model *m) {
    for (int li = 0; li < m->c.n_layers; li++)
        if (m->L[li].ring_pos) for (int r = 0; r < m->L[li].rows; r++) m->L[li].ring_pos[r] = -1;
    m->pos = 0;
    kv_prefix_clear(&m->kvp);
}

/* Go back to position `keep` (< m->pos): the global layers hold every position, a sliding layer
 * its last `rows`; going back is exact when every position the next row's window reads,
 * [keep - window + 1, keep), is still in each ring. 1 when done, 0 when the state must start over. */
static int kv_rewind(Model *m, int keep) {
    const Cfg *c = &m->c;
    if (keep < 0 || keep > m->pos) return 0;
    const int jmin = keep - c->window + 1 > 0 ? keep - c->window + 1 : 0;
    for (int li = 0; li < c->n_layers; li++) {
        const Layer *l = &m->L[li];
        if (c->src[li] != li || c->global[li] || keep == 0) continue;
        if (jmin < m->pos - l->rows) return 0;
        /* the ring itself, not only its length: a state read back from disk (kv_snap_load) holds
         * just the window its last position needs */
        for (int j = jmin; j < keep; j++) if (l->ring_pos[j % l->rows] != j) return 0;
    }
    m->pos = keep;
    if (m->kvp.len > keep) m->kvp.len = keep;
    return 1;
}

/* ---- The system turn's state on disk (GEMMA4_KV_DIR, served only) ---------------------------
 * An agent sends the same system turn (its instructions and tool declarations, often 1,000-2,000
 * tokens) at the top of every conversation, and reading it was most of the wait before a new
 * session's first word. Here the state at the end of that turn -- the K and V rows each layer that
 * keeps its own needs from then on: every position for a global layer, the last window - 1 for a
 * sliding one -- is written once to a file named by the model and the turn's ids, and read back
 * when a later prompt begins with the same ids and the state in memory does not already hold
 * them. The rows are the float32 the prefill computed, so a prompt read on top of them gives the
 * logits it would have given read whole (block invariance; tests/gemma4_tiny_harness.py holds it).
 * Only a turn opened as `<|turn>system` and closed by `<turn|>` is kept: never a user's turn, so no
 * message text reaches the disk unless a client puts it in its system turn. A file names the build
 * and the model's files it came from, and a file whose header or ids disagree is ignored. */
#define KV_SNAP_MAGIC "G4KVSNP1"
#define KV_SNAP_KEEP 4                /* files kept in the directory, the newest */
static const char *g_kv_dir;
static uint64_t g_kv_key;
static int g_turn_open = -1, g_turn_close = -1;

static uint64_t fnv1a(uint64_t h, const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
static uint64_t fnv_str(uint64_t h, const char *s) { return fnv1a(h, s ? s : "", (s ? strlen(s) : 0) + 1); }

/* what the rows depend on: this build, its kernels and switches, the model's config and files */
static uint64_t kv_model_key(Model *m, const char *dir) {
    uint64_t h = 1469598103934665603ull;
    h = fnv_str(h, KV_SNAP_MAGIC); h = fnv_str(h, __DATE__ " " __TIME__); h = fnv_str(h, r16_kernels());
    h = fnv_str(h, getenv("GEMMA4_ROWS16")); h = fnv_str(h, getenv("GQ_EXACT"));
    h = fnv1a(h, &g_dense_bits, sizeof(g_dense_bits));
    char path[4096];
    snprintf(path, sizeof(path), "%s/config.json", dir);
    FILE *f = fopen(path, "rb");
    if (f) { char buf[65536]; size_t r; while ((r = fread(buf, 1, sizeof(buf), f)) > 0) h = fnv1a(h, buf, r); fclose(f); }
    for (int i = 0; i < m->S.nfd; i++) {
        struct stat sb; int64_t sz = -1, mt = -1;
        if (m->S.paths[i] && stat(m->S.paths[i], &sb) == 0) { sz = (int64_t)sb.st_size; mt = (int64_t)sb.st_mtime; }
        h = fnv_str(h, m->S.paths[i]); h = fnv1a(h, &sz, sizeof(sz)); h = fnv1a(h, &mt, sizeof(mt));
    }
    return h;
}
static int tok_single(Tok *T, const char *s) {
    int ids[8];
    const int n = tok_encode(T, s, (int)strlen(s), ids, 8);
    return n == 1 ? ids[0] : -1;
}
/* the position after the first turn's `<turn|>` when that turn is the system's, else 0 */
static int system_turn_end(Tok *T, const int *ids, int n) {
    if (g_turn_open < 0 || g_turn_close < 0 || n < 4) return 0;
    const int o = ids[0] == g_turn_open ? 0 : ids[1] == g_turn_open ? 1 : -1;
    if (o < 0) return 0;
    char piece[64];
    const int w = tok_decode(T, &ids[o + 1], 1, piece, (int)sizeof(piece) - 1);
    if (w < 6 || strncmp(piece, "system", 6)) return 0;
    for (int i = o + 2; i < n; i++) {
        if (ids[i] == g_turn_open) return 0;
        if (ids[i] == g_turn_close) return i + 1;
    }
    return 0;
}
static void kv_snap_path(char *out, size_t cap, const int *ids, int n, const char *suffix) {
    const uint64_t h = fnv1a(fnv1a(g_kv_key, &n, sizeof(n)), ids, (size_t)n * sizeof(int));
    snprintf(out, cap, "%s/%016llx.g4kv%s", g_kv_dir, (unsigned long long)h, suffix);
}
/* the positions layer li keeps for a state of n positions: every one, or a sliding window's */
static int kv_snap_first(const Model *m, int li, int n) {
    if (m->c.global[li]) return 0;
    const int f = n - (m->c.window - 1);
    return f > 0 ? f : 0;
}
static int kv_snap_write_all(FILE *f, const void *p, size_t n) { return fwrite(p, 1, n, f) == n; }

/* the state's first n positions into the directory; the oldest files past KV_SNAP_KEEP go */
static void kv_snap_save(Model *m, const int *ids, int n) {
    const Cfg *c = &m->c;
    char path[4096], tmp[4200];
    kv_snap_path(path, sizeof(path), ids, n, "");
    if (access(path, F_OK) == 0) return;
    kv_snap_path(tmp, sizeof(tmp), ids, n, ".tmp");
#ifdef _WIN32
    FILE *f = fopen(tmp, "wb");
#else
    const int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    FILE *f = fd >= 0 ? fdopen(fd, "wb") : NULL;
#endif
    if (!f) { fprintf(stderr, "[gemma4] cannot write %s: %s\n", tmp, strerror(errno)); return; }
    int ok = kv_snap_write_all(f, KV_SNAP_MAGIC, 8) && kv_snap_write_all(f, &g_kv_key, 8) &&
             kv_snap_write_all(f, &n, 4) && kv_snap_write_all(f, ids, (size_t)n * sizeof(int));
    for (int li = 0; li < c->n_layers && ok; li++) {
        const Layer *l = &m->L[li];
        if (c->src[li] != li) continue;
        const int kd = c->kvh[li] * c->hd[li], first = kv_snap_first(m, li, n);
        const int head[3] = { li, kd, first };
        ok = kv_snap_write_all(f, head, sizeof(head));
        for (int p = first; p < n && ok; p++) {
            const int slot = p % l->rows;
            if (l->ring_pos[slot] != p) { ok = 0; break; }   /* not in the ring: no file */
            ok = kv_snap_write_all(f, l->K + (size_t)slot * kd, (size_t)kd * sizeof(float)) &&
                 kv_snap_write_all(f, l->V + (size_t)slot * kd, (size_t)kd * sizeof(float));
        }
    }
    ok = ok && kv_snap_write_all(f, KV_SNAP_MAGIC, 8);
    ok = (fclose(f) == 0) && ok;
    if (!ok || rename(tmp, path) != 0) { remove(tmp); fprintf(stderr, "[gemma4] system turn not saved (%s)\n", path); return; }
    /* the newest KV_SNAP_KEEP stay */
    DIR *d = opendir(g_kv_dir);
    if (!d) return;
    char *names[256]; time_t when[256]; int k = 0;
    struct dirent *e;
    while ((e = readdir(d)) && k < 256) {
        const size_t len = strlen(e->d_name);
        if (len < 6 || strcmp(e->d_name + len - 5, ".g4kv")) continue;
        char full[4400]; struct stat sb;
        snprintf(full, sizeof(full), "%s/%s", g_kv_dir, e->d_name);
        if (stat(full, &sb) != 0) continue;
        names[k] = strdup(full); when[k] = sb.st_mtime; if (names[k]) k++;
    }
    closedir(d);
    while (k > KV_SNAP_KEEP) {
        int old = 0;
        for (int i = 1; i < k; i++) if (when[i] < when[old]) old = i;
        if (strcmp(names[old], path)) remove(names[old]);
        free(names[old]); names[old] = names[k - 1]; when[old] = when[k - 1]; k--;
    }
    for (int i = 0; i < k; i++) free(names[i]);
}
/* the state of ids[0..n) back from the directory: 1 when read (the model then at position n), 0
 * when there is no such file or it does not fit (the model reset) */
static int kv_snap_load(Model *m, const int *ids, int n) {
    const Cfg *c = &m->c;
    char path[4096];
    kv_snap_path(path, sizeof(path), ids, n, "");
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    model_reset(m);
    char magic[8]; uint64_t key = 0; int nn = -1, ok = 1;
    ok = fread(magic, 1, 8, f) == 8 && !memcmp(magic, KV_SNAP_MAGIC, 8) && fread(&key, 8, 1, f) == 1 && key == g_kv_key &&
         fread(&nn, 4, 1, f) == 1 && nn == n && n < m->ctx;
    int *fid = ok ? xmalloc((size_t)n * sizeof(int), "snapshot ids") : NULL;
    ok = ok && fread(fid, sizeof(int), (size_t)n, f) == (size_t)n && !memcmp(fid, ids, (size_t)n * sizeof(int));
    free(fid);
    for (int li = 0; li < c->n_layers && ok; li++) {
        Layer *l = &m->L[li];
        if (c->src[li] != li) continue;
        const int kd = c->kvh[li] * c->hd[li], first = kv_snap_first(m, li, n);
        int head[3];
        ok = fread(head, sizeof(int), 3, f) == 3 && head[0] == li && head[1] == kd && head[2] == first && n - first <= l->rows;
        for (int p = first; p < n && ok; p++) {
            const int slot = p % l->rows;
            ok = fread(l->K + (size_t)slot * kd, sizeof(float), (size_t)kd, f) == (size_t)kd &&
                 fread(l->V + (size_t)slot * kd, sizeof(float), (size_t)kd, f) == (size_t)kd;
            l->ring_pos[slot] = p;
        }
    }
    ok = ok && fread(magic, 1, 8, f) == 8 && !memcmp(magic, KV_SNAP_MAGIC, 8);
    fclose(f);
    if (!ok) { model_reset(m); remove(path); return 0; }   /* not this state's file after all: written again */
    m->pos = n;
    kv_prefix_record(&m->kvp, ids, 0, n);
    utime(path, NULL);   /* the newest is the last used */
    return 1;
}

/* the text model's prefix: Gemma4ForCausalLM's "model.", the multimodal release's
 * "model.language_model." */
static void find_prefix(Model *m) {
    static const char *const prefixes[] = {"model.language_model.", "model.", "language_model.model.", ""};
    char name[256];
    for (size_t i = 0; i < sizeof(prefixes) / sizeof(*prefixes); i++) {
        snprintf(name, sizeof(name), "%sembed_tokens.weight", prefixes[i]);
        if (st_find(&m->S, name)) { snprintf(m->c.prefix, sizeof(m->c.prefix), "%s", prefixes[i]); return; }
    }
    fprintf(stderr, "[gemma4] no embed_tokens.weight under any known prefix -- is this a Gemma 4 checkpoint?\n");
    exit(1);
}

static void model_load(Model *m, const char *dir) {
    Cfg *c = &m->c;
    load_cfg(c, dir);
    st_init_multi(&m->S, dir, getenv("GEMMA4_DIRS"));
    g_dense_bits = env_int("GEMMA4_DENSE_BITS", 0);
    if (g_dense_bits != 0 && g_dense_bits != 8 && g_dense_bits != 32) {
        fprintf(stderr, "[gemma4] GEMMA4_DENSE_BITS must be 0 (as the checkpoint has them), 8 or 32\n"); exit(1);
    }
    find_prefix(m);
    const int H = c->hidden, L = c->n_layers, P = c->ple;
    char nm[512];
#define TNAME(fmt, ...) (snprintf(nm, sizeof(nm), "%s" fmt, c->prefix, __VA_ARGS__), nm)
    rowtab_open(&m->embed, &m->S, TNAME("%s", "embed_tokens.weight"), c->vocab, H);
    /* the scales as transformers holds them: Python floats rounded to float32 */
    m->embed_scale = (float)sqrt((double)H);
    m->router_root = (float)(1.0 / sqrt((double)H));
    m->norm = load_vec(&m->S, TNAME("%s", "norm.weight"), H);
    {   /* the head: lm_head.weight, or the embedding (tied) */
        char head[512];
        snprintf(head, sizeof(head), "lm_head.weight");
        if (!c->tied && st_find(&m->S, head)) dw_load(&m->head, &m->S, head, c->vocab, H);
        else {
            if (!c->tied) fprintf(stderr, "[gemma4] tie_word_embeddings false but no lm_head.weight: the embedding as the head\n");
            dw_load(&m->head, &m->S, TNAME("%s", "embed_tokens.weight"), c->vocab, H);
        }
    }
    if (P) {
        rowtab_open(&m->ple_tab, &m->S, TNAME("%s", "embed_tokens_per_layer.weight"), c->ple_vocab, (int64_t)L * P);
        dw_load(&m->ple_model_proj, &m->S, TNAME("%s", "per_layer_model_projection.weight"), L * P, H);
        m->ple_norm = load_vec(&m->S, TNAME("%s", "per_layer_projection_norm.weight"), P);
        m->ple_scale = (float)sqrt((double)P);
        m->ple_proj_scale = (float)(1.0 / sqrt((double)H));
    }
    for (int li = 0; li < L; li++) {
        Layer *l = &m->L[li];
        const int hd = c->hd[li], kvh = c->kvh[li], own = c->src[li] == li;
#define LNAME(fmt) TNAME("layers.%d." fmt, li)
        l->ln_in = load_vec(&m->S, LNAME("input_layernorm.weight"), H);
        l->ln_post_attn = load_vec(&m->S, LNAME("post_attention_layernorm.weight"), H);
        l->ln_pre_ffn = load_vec(&m->S, LNAME("pre_feedforward_layernorm.weight"), H);
        l->ln_post_ffn = load_vec(&m->S, LNAME("post_feedforward_layernorm.weight"), H);
        {
            float *s = load_vec(&m->S, LNAME("layer_scalar"), 1);
            l->scalar = s[0]; free(s);
        }
        dw_load(&l->q, &m->S, LNAME("self_attn.q_proj.weight"), c->heads * hd, H);
        l->qn = load_vec(&m->S, LNAME("self_attn.q_norm.weight"), hd);
        if (own) {
            dw_load(&l->k, &m->S, LNAME("self_attn.k_proj.weight"), kvh * hd, H);
            if (!c->k_eq_v[li]) dw_load(&l->v, &m->S, LNAME("self_attn.v_proj.weight"), kvh * hd, H);
            l->kn = load_vec(&m->S, LNAME("self_attn.k_norm.weight"), hd);
        }
        dw_load(&l->o, &m->S, LNAME("self_attn.o_proj.weight"), H, c->heads * hd);
        dw_load(&l->gate, &m->S, LNAME("mlp.gate_proj.weight"), c->ffn[li], H);
        dw_load(&l->up, &m->S, LNAME("mlp.up_proj.weight"), c->ffn[li], H);
        dw_load(&l->down, &m->S, LNAME("mlp.down_proj.weight"), H, c->ffn[li]);
        if (c->moe) {
            const int E = c->n_experts, I = c->moe_inter;
            l->router = load_vec(&m->S, LNAME("router.proj.weight"), E * H);
            l->rscale = load_vec(&m->S, LNAME("router.scale"), H);
            l->pes = load_vec(&m->S, LNAME("router.per_expert_scale"), E);
            l->ln_pre_ffn2 = load_vec(&m->S, LNAME("pre_feedforward_layernorm_2.weight"), H);
            l->ln_post_ffn1 = load_vec(&m->S, LNAME("post_feedforward_layernorm_1.weight"), H);
            l->ln_post_ffn2 = load_vec(&m->S, LNAME("post_feedforward_layernorm_2.weight"), H);
            l->mg = xcalloc((size_t)E, sizeof(EMat), "experts");
            l->mu = xcalloc((size_t)E, sizeof(EMat), "experts");
            l->md = xcalloc((size_t)E, sizeof(EMat), "experts");
            char gu[512], dn[512];
            snprintf(gu, sizeof(gu), "%s", LNAME("experts.gate_up_proj"));
            snprintf(dn, sizeof(dn), "%s", LNAME("experts.down_proj"));
            if (st_find(&m->S, gu)) {   /* the release's: every expert in one tensor, gate then up */
                int64_t sgu[3] = {E, 2 * I, H}, sdn[3] = {E, H, I};
                need_shape(&m->S, gu, 3, sgu);
                need_shape(&m->S, dn, 3, sdn);
                for (int e = 0; e < E; e++) {
                    l->mg[e] = (EMat){strdup(gu), (int64_t)e * 2 * I * H, I, H};
                    l->mu[e] = (EMat){strdup(gu), (int64_t)e * 2 * I * H + (int64_t)I * H, I, H};
                    l->md[e] = (EMat){strdup(dn), (int64_t)e * H * I, H, I};
                }
            } else {   /* a GGUF's, one entry an expert (st_gguf.h): gate|up fused, or apart */
                for (int e = 0; e < E; e++) {
                    char a[512], b[512];
                    snprintf(a, sizeof(a), "%slayers.%d.experts.%d.gate_up_proj", c->prefix, li, e);
                    if (st_find(&m->S, a)) {
                        int64_t sh[2] = {2 * I, H};
                        need_shape(&m->S, a, 2, sh);
                        l->mg[e] = (EMat){strdup(a), 0, I, H};
                        l->mu[e] = (EMat){strdup(a), (int64_t)I * H, I, H};
                    } else {
                        snprintf(a, sizeof(a), "%slayers.%d.experts.%d.gate_proj", c->prefix, li, e);
                        snprintf(b, sizeof(b), "%slayers.%d.experts.%d.up_proj", c->prefix, li, e);
                        int64_t sh[2] = {I, H};
                        need_shape(&m->S, a, 2, sh);
                        need_shape(&m->S, b, 2, sh);
                        l->mg[e] = (EMat){strdup(a), 0, I, H};
                        l->mu[e] = (EMat){strdup(b), 0, I, H};
                    }
                    snprintf(a, sizeof(a), "%slayers.%d.experts.%d.down_proj", c->prefix, li, e);
                    int64_t sd[2] = {H, I};
                    need_shape(&m->S, a, 2, sd);
                    l->md[e] = (EMat){strdup(a), 0, H, I};
                }
            }
        }
        if (P) {
            dw_load(&l->ple_gate, &m->S, LNAME("per_layer_input_gate.weight"), P, H);
            dw_load(&l->ple_proj, &m->S, LNAME("per_layer_projection.weight"), H, P);
            l->ln_ple = load_vec(&m->S, LNAME("post_per_layer_input_norm.weight"), H);
        }
#undef LNAME
    }
#undef TNAME
    rope_tables(m);
}

/* ------------------------------------------------------------ the forward ---- */

/* The attention of layer li for n rows at positions p0..: xn the normed input [n, H], out the
 * o projection's output [n, H]. */
static void attention(Model *m, int li, const float *xn, int n, int p0, float *out) {
    const Cfg *c = &m->c;
    Layer *l = &m->L[li];
    const int nh = c->heads, hd = c->hd[li], kvh = c->kvh[li], qd = nh * hd, kd = kvh * hd;
    const int own = c->src[li] == li, glob = c->global[li];
    Layer *kvl = &m->L[c->src[li]];
    const float *inv = glob ? m->inv_full : m->inv_swa;
    float *q = xmalloc((size_t)n * qd * sizeof(float), "q");
    float *k = NULL, *v = NULL;
    g_pf_cat = PF_PROJ;
    if (own) {   /* q, k and v read the same rows: one quantization */
        k = xmalloc((size_t)n * kd * sizeof(float), "k");
        v = l->v.w ? xmalloc((size_t)n * kd * sizeof(float), "v") : NULL;
        float *const ys[3] = { q, k, v }; const DW *const ds[3] = { &l->q, &l->k, &l->v };
        dw_matmul_same(ys, ds, v ? 3 : 2, xn, n);
    } else dw_matmul(q, xn, n, &l->q);
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < n; t++)
        for (int h = 0; h < nh; h++) {
            float *qh = q + (size_t)t * qd + (size_t)h * hd;
            rmsnorm(qh, qh, l->qn, hd, c->eps);
            rope_head(qh, hd, inv, p0 + t);
        }
    if (own) {   /* this block's keys and values into the cache, before any row reads them */
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < n; t++) {
            const int p = p0 + t, slot = p % l->rows;
            float *Kr = l->K + (size_t)slot * kd, *Vr = l->V + (size_t)slot * kd;
            const float *kt = k + (size_t)t * kd, *vt = v ? v + (size_t)t * kd : kt;   /* k_eq_v: the keys' projection */
            for (int h = 0; h < kvh; h++) {
                rmsnorm(Vr + (size_t)h * hd, vt + (size_t)h * hd, NULL, hd, c->eps);
                rmsnorm(Kr + (size_t)h * hd, kt + (size_t)h * hd, l->kn, hd, c->eps);
                rope_head(Kr + (size_t)h * hd, hd, inv, p);
            }
            l->ring_pos[slot] = p;
        }
        free(k); free(v);
    }
    const int rows = kvl->rows, window = glob ? 0 : c->window, group = nh / kvh;
    /* every position this block reads is in the ring: checked once here, not per query and head */
    {
        const int jmin = window && p0 - (window - 1) > 0 ? p0 - (window - 1) : 0;
        for (int j = jmin; j < p0 + n; j++)
            if (kvl->ring_pos[j % rows] != j) { fprintf(stderr, "[gemma4] layer %d lost position %d\n", li, j); exit(1); }
    }
    float *ctxv = xcalloc((size_t)n * qd, sizeof(float), "attention output");
    const double ta = pf_on() ? now_s() : 0;
    /* A task: one key-value head and up to ATT_TQ consecutive queries, so the group's query heads
     * times those queries (up to ATT_QV vectors) share every key and value row read. Each score is
     * dot_f32_lanes' (dot4_lanes gives its bits) and each output sums its keys in order, so a
     * query's result does not depend on the block or the tile it is in. */
    enum { ATT_TQ = 4, ATT_QV = 64 };
    if (group > ATT_QV) { fprintf(stderr, "[gemma4] %d query heads a key head: more than %d\n", group, ATT_QV); exit(1); }
    const int tq = n >= 2 * ATT_TQ && group * ATT_TQ <= ATT_QV ? ATT_TQ : 1;
    const int ntile = (n + tq - 1) / tq, nqv_max = tq * group;
    const int span_max = (window ? window : p0 + n) + tq;
    #pragma omp parallel
    {
        float *score = xmalloc((size_t)nqv_max * span_max * sizeof(float), "scores");
        const float *qv[ATT_QV]; float *ov[ATT_QV]; int lo[ATT_QV], hi[ATT_QV];
        #pragma omp for collapse(2) schedule(dynamic, 1)
        for (int tt = 0; tt < ntile; tt++)
            for (int kh = 0; kh < kvh; kh++) {
                const int t0 = tt * tq, t1 = t0 + tq < n ? t0 + tq : n;
                int nqv = 0;
                for (int t = t0; t < t1; t++) {
                    const int p = p0 + t, first = window && p - (window - 1) > 0 ? p - (window - 1) : 0;
                    for (int g = 0; g < group; g++, nqv++) {
                        const int h = kh * group + g;
                        qv[nqv] = q + (size_t)t * qd + (size_t)h * hd;
                        ov[nqv] = ctxv + (size_t)t * qd + (size_t)h * hd;
                        lo[nqv] = first; hi[nqv] = p;
                    }
                }
                const int jlo = lo[0], jhi = hi[nqv - 1], span = jhi - jlo + 1;
                const float *Kb = kvl->K + (size_t)kh * hd, *Vb = kvl->V + (size_t)kh * hd;
                /* scores: every key row once for the tile's vectors that see it */
                for (int j = jlo, slot = jlo % rows; j <= jhi; j++, slot = slot + 1 == rows ? 0 : slot + 1) {
                    const float *kr = Kb + (size_t)slot * kd;
                    int a = 0;
                    while (a < nqv && !(lo[a] <= j && j <= hi[a])) a++;
                    int b = a;
                    while (b < nqv && lo[b] <= j && j <= hi[b]) b++;   /* [a, b): the vectors that see j */
                    int v = a;
                    for (; v + 4 <= b; v += 4) {
                        float o4[4];
                        dot4_lanes(o4, qv[v], qv[v + 1], qv[v + 2], qv[v + 3], kr, hd);
                        for (int e = 0; e < 4; e++) score[(size_t)(v + e) * span + (j - jlo)] = o4[e];
                    }
                    for (; v < b; v++) score[(size_t)v * span + (j - jlo)] = dot_f32_lanes(qv[v], kr, hd);
                }
                /* softmax over each vector's own keys, the weights in place */
                for (int v = 0; v < nqv; v++) {
                    float *sc = score + (size_t)v * span + (lo[v] - jlo);
                    const int cnt = hi[v] - lo[v] + 1;
                    float best = -INFINITY, den = 0;
                    for (int j = 0; j < cnt; j++) if (sc[j] > best) best = sc[j];
                    for (int j = 0; j < cnt; j++) { sc[j] = expf(sc[j] - best); den += sc[j]; }
                    const float inv_den = 1.0f / den;
                    for (int j = 0; j < cnt; j++) sc[j] *= inv_den;
                }
                /* values: every value row once, added to the outputs of the vectors that see it */
                for (int j = jlo, slot = jlo % rows; j <= jhi; j++, slot = slot + 1 == rows ? 0 : slot + 1) {
                    const float *vr = Vb + (size_t)slot * kd;
                    for (int v = 0; v < nqv; v++) {
                        if (j < lo[v] || j > hi[v]) continue;
                        const float w = score[(size_t)v * span + (j - jlo)];
                        float *o = ov[v];
                        #pragma omp simd
                        for (int i = 0; i < hd; i++) o[i] += w * vr[i];
                    }
                }
            }
        free(score);
    }
    if (pf_on()) g_pf[PF_ATTN] += now_s() - ta;
    dw_matmul(out, ctxv, n, &l->o);
    free(ctxv); free(q);
}

/* down(gelu(gate x) * up x) over n rows */
static void mlp(const DW *gate, const DW *up, const DW *down, const float *xn, int n, float *out) {
    const int F = gate->O;
    float *g = xmalloc((size_t)n * F * sizeof(float), "mlp gate");
    float *u = xmalloc((size_t)n * F * sizeof(float), "mlp up");
    g_pf_cat = PF_MLP;
    float *const ys[2] = { g, u }; const DW *const ds[2] = { gate, up };
    dw_matmul_same(ys, ds, 2, xn, n);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)n * F; i++) g[i] = gelu_tanh(g[i]) * u[i];
    dw_matmul(out, g, n, down);
    free(g); free(u);
}

/* ---------------------------------------------------------------- experts ---- */

/* the bytes an expert takes in RAM, read as dw_load_at reads it */
static int64_t emat_bytes(Model *m, const EMat *e) {
    st_tensor *t = st_find(&m->S, e->name);
    if (!t) st_die_missing(&m->S, e->name);
    if (st_is_ggml(t->dtype))   /* in the form dw_load_at holds it */
        return gq_row_bytes(coli_ggml_held_type(st_ggml_type(t->dtype), e->O, e->I, "GEMMA4_ROWS16"), e->I) * e->O;
    if (t->dtype == 0 && g_dense_bits == 0) return (int64_t)e->O * e->I * 2;
    if (g_dense_bits == 8) return (int64_t)e->O * e->I + (int64_t)e->O * 4;
    return (int64_t)e->O * e->I * 4;
}

/* How many experts a layer keeps: GEMMA4_EXPERT_CACHE, else every expert when they all fit in
 * the RAM the dense part left (less GEMMA4_RESERVE_GB, 1.5 by default), else as many as fit,
 * never fewer than top-k (a routing step's) */
static void experts_init(Model *m) {
    const Cfg *c = &m->c;
    if (!c->moe) return;
    const int64_t eb = emat_bytes(m, &m->L[0].mg[0]) + emat_bytes(m, &m->L[0].mu[0]) + emat_bytes(m, &m->L[0].md[0]);
    int cap = env_int("GEMMA4_EXPERT_CACHE", 0);
    const char *how = "GEMMA4_EXPERT_CACHE";
    if (cap <= 0) {
        const char *rs = getenv("GEMMA4_RESERVE_GB");
        const double reserve = rs && *rs ? atof(rs) : 1.5;
        const double avail = compat_mem_available_gb() - reserve;
        const double per = (double)eb * c->n_layers / 1e9;   /* GB for one expert in every layer */
        cap = per > 0 ? (int)(avail / per) : c->n_experts;
        how = "sized from the RAM available";
    }
    if (cap > c->n_experts) cap = c->n_experts;
    if (cap < c->topk) cap = c->topk;
    m->ecap = cap;
    for (int li = 0; li < c->n_layers; li++) {
        ECache *ec = &m->L[li].ec;
        ec->cap = cap; ec->n = 0;
        ec->s = xcalloc((size_t)cap, sizeof(ESlot), "expert slots");
        ec->where = xmalloc((size_t)c->n_experts * sizeof(int), "expert slots");
        for (int e = 0; e < c->n_experts; e++) ec->where[e] = -1;
    }
    fprintf(stderr, "[gemma4] experts: %.2f MB each, %d of %d a layer kept in RAM (%s, at most %.2f GB), the rest "
                    "read from the file when routed\n", eb / 1e6, cap, c->n_experts, how,
            (double)eb * cap * c->n_layers / 1e9);
}

/* GEMMA4_EXPERT_DROP=1: an expert's bytes leave the page cache once read, so the next read of it
 * comes from the disk, as on a machine whose RAM holds no more than the engine's own cache (and
 * as the measurements of a small machine on a large one need) */
static int g_edrop = -1;
static void emat_drop(Model *m, const EMat *e) {
    st_tensor *t = st_find(&m->S, e->name);
    if (!t) return;
    int64_t from, len;
    if (st_is_ggml(t->dtype)) {
        const int64_t rb = gq_row_bytes(st_ggml_type(t->dtype), e->I);
        from = (e->off / e->I) * rb; len = rb * e->O;
    } else {
        const int64_t esz = st_dtype_esz(t->dtype);
        from = e->off * esz; len = (int64_t)e->O * e->I * esz;
    }
    posix_fadvise(t->fd, t->off + from, len, POSIX_FADV_DONTNEED);
}

/* expert e of layer li, read into the layer's cache when it is not there (the least recently
 * used slot gives way) */
static const ESlot *expert_get(Model *m, int li, int e) {
    Layer *l = &m->L[li];
    ECache *ec = &l->ec;
    m->clock++;
    int si = ec->where[e];
    if (si >= 0) { ec->s[si].used = m->clock; m->e_hits++; return &ec->s[si]; }
    if (ec->n < ec->cap) si = ec->n++;
    else {
        si = 0;
        for (int i = 1; i < ec->n; i++) if (ec->s[i].used < ec->s[si].used) si = i;
        ESlot *v = &ec->s[si];
        ec->where[v->eid] = -1;
        dw_free(&v->g); dw_free(&v->u); dw_free(&v->d);
    }
    ESlot *sl = &ec->s[si];
    const double t0 = now_s();
    dw_load_at(&sl->g, &m->S, l->mg[e].name, l->mg[e].off, l->mg[e].O, l->mg[e].I);
    dw_load_at(&sl->u, &m->S, l->mu[e].name, l->mu[e].off, l->mu[e].O, l->mu[e].I);
    dw_load_at(&sl->d, &m->S, l->md[e].name, l->md[e].off, l->md[e].O, l->md[e].I);
    if (g_edrop < 0) g_edrop = env_int("GEMMA4_EXPERT_DROP", 0);
    if (g_edrop) { emat_drop(m, &l->mg[e]); emat_drop(m, &l->mu[e]); emat_drop(m, &l->md[e]); }
    m->t_eread += now_s() - t0;
    m->e_bytes += emat_bytes(m, &l->mg[e]) + emat_bytes(m, &l->mu[e]) + emat_bytes(m, &l->md[e]);
    m->e_miss++;
    sl->eid = e; sl->used = m->clock;
    ec->where[e] = si;
    return sl;
}

/* The routed experts of layer li over n rows: resid the attention's residual (what the router
 * reads), x2 the experts' normed input; out [n, H] */
static void moe_body(Model *m, int li, const float *resid, const float *x2, int n, float *out);
static void moe(Model *m, int li, const float *resid, const float *x2, int n, float *out) {
    const double t0 = pf_on() ? now_s() : 0;
    g_pf_cat = PF_N;
    moe_body(m, li, resid, x2, n, out);
    if (pf_on()) g_pf[PF_MOE] += now_s() - t0;
}
static void moe_body(Model *m, int li, const float *resid, const float *x2, int n, float *out) {
    const Cfg *c = &m->c;
    Layer *l = &m->L[li];
    const int H = c->hidden, E = c->n_experts, K = c->topk, I = c->moe_inter;
    int *sel = xmalloc((size_t)n * K * sizeof(int), "routing");
    float *wt = xmalloc((size_t)n * K * sizeof(float), "routing");
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < n; t++) {
        float *xr = xmalloc((size_t)H * sizeof(float), "router input");
        float *pr = xmalloc((size_t)E * sizeof(float), "router probs");
        rmsnorm(xr, resid + (size_t)t * H, NULL, H, c->eps);
        for (int i = 0; i < H; i++) xr[i] = xr[i] * l->rscale[i] * m->router_root;
        float mx = -INFINITY;
        for (int e = 0; e < E; e++) {
            const float *w = l->router + (size_t)e * H;
            float s = 0;
            for (int i = 0; i < H; i++) s += xr[i] * w[i];
            pr[e] = s;
            if (s > mx) mx = s;
        }
        float den = 0;
        for (int e = 0; e < E; e++) { pr[e] = expf(pr[e] - mx); den += pr[e]; }
        for (int e = 0; e < E; e++) pr[e] /= den;
        /* the top-k, largest first, renormalised, times the scale of each */
        float sum = 0;
        for (int k = 0; k < K; k++) {
            int b = -1;
            for (int e = 0; e < E; e++) {
                int taken = 0;
                for (int j = 0; j < k; j++) taken |= sel[(size_t)t * K + j] == e;
                if (!taken && (b < 0 || pr[e] > pr[b])) b = e;
            }
            sel[(size_t)t * K + k] = b; wt[(size_t)t * K + k] = pr[b]; sum += pr[b];
        }
        for (int k = 0; k < K; k++) wt[(size_t)t * K + k] = wt[(size_t)t * K + k] / sum * l->pes[sel[(size_t)t * K + k]];
        free(xr); free(pr);
    }
    /* every routed expert once: its rows gathered, computed together; the outputs kept by
     * (row, k) and summed in each row's top-k order, the order one row at a time sums them, so
     * a row's result does not depend on the rows beside it in the block */
    float *Y = xmalloc((size_t)n * K * H * sizeof(float), "expert outputs");
    float *X = xmalloc((size_t)n * H * sizeof(float), "expert rows");
    float *G = xmalloc((size_t)n * I * sizeof(float), "expert gate");
    float *U = xmalloc((size_t)n * I * sizeof(float), "expert up");
    float *D = xmalloc((size_t)n * H * sizeof(float), "expert down");
    int *who = xmalloc((size_t)n * K * sizeof(int), "expert rows");
    unsigned char *done = xcalloc((size_t)n * K, 1, "expert rows");
    for (int a = 0; a < n * K; a++) {
        if (done[a]) continue;
        const int e = sel[a];
        int cnt = 0;
        for (int b = a; b < n * K; b++)
            if (!done[b] && sel[b] == e) { who[cnt] = b; done[b] = 1; memcpy(X + (size_t)cnt * H, x2 + (size_t)(b / K) * H, (size_t)H * sizeof(float)); cnt++; }
        const ESlot *sl = expert_get(m, li, e);
        dw_matmul(G, X, cnt, &sl->g);
        dw_matmul(U, X, cnt, &sl->u);
        for (int64_t i = 0; i < (int64_t)cnt * I; i++) G[i] = gelu_tanh(G[i]) * U[i];
        dw_matmul(D, G, cnt, &sl->d);
        for (int r = 0; r < cnt; r++) memcpy(Y + (size_t)who[r] * H, D + (size_t)r * H, (size_t)H * sizeof(float));
    }
    memset(out, 0, (size_t)n * H * sizeof(float));
    for (int t = 0; t < n; t++)
        for (int k = 0; k < K; k++) {
            float *o = out + (size_t)t * H;
            const float *y = Y + ((size_t)t * K + k) * H, w = wt[(size_t)t * K + k];
            for (int i = 0; i < H; i++) o[i] += y[i] * w;
        }
    free(Y); free(X); free(G); free(U); free(D); free(who); free(done); free(sel); free(wt);
}

/* The per-layer inputs of n tokens: [n, L, P] */
static void ple_inputs(Model *m, const int *ids, const float *emb, int n, float *pli) {
    const Cfg *c = &m->c;
    const int L = c->n_layers, P = c->ple, LP = L * P;
    g_pf_cat = PF_PLE;
    dw_matmul(pli, emb, n, &m->ple_model_proj);
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < n; t++) {
        float *row = xmalloc((size_t)LP * sizeof(float), "per-layer row");
        float *x = pli + (size_t)t * LP;
        for (int i = 0; i < LP; i++) x[i] *= m->ple_proj_scale;
        for (int li = 0; li < L; li++) rmsnorm(x + (size_t)li * P, x + (size_t)li * P, m->ple_norm, P, c->eps);
        if (ids[t] < 0 || ids[t] >= c->ple_vocab) { fprintf(stderr, "[gemma4] token %d outside the per-layer table\n", ids[t]); exit(1); }
        rowtab_read(&m->ple_tab, ids[t], row);
        const float s2 = (float)(1.0 / sqrt(2.0));
        for (int i = 0; i < LP; i++) x[i] = (x[i] + row[i] * m->ple_scale) * s2;
        free(row);
    }
}

/* One block of n tokens (n <= chunk) at m->pos. logits: NULL, or [n, V] when all_rows, else [V]
 * for the last row. */
/* ---- The decode team ----------------------------------------------------------------------
 * Reading a prompt is arithmetic and wants every core; writing a token is one pass over the
 * weights, bound by the memory, where the last cores can cost more than they bring: a Ryzen 7
 * 5800X3D wrote 7.18 tok/s with 6 threads and 6.21 with all 8 of its cores (and 3-4 with 4). No
 * result depends on the team's size (each group of rows is one thread's; the logits of a prompt
 * read with 2 and with 4 threads are the same bits), so a single-row forward may use a smaller
 * team than a block. GEMMA4_DECODE_THREADS fixes it. Served without it, the engine compares the
 * best team so far (the full one at first) with one thread fewer, in blocks of DEC_TUNE_BLOCK
 * tokens, the two in turn twice (a block's first two tokens left out, the medians of the rest),
 * and takes the smaller team when it is 2% faster, down to three quarters of the cores. Two
 * earlier ways went wrong on that Ryzen: whole windows one after the other, while a virus scan
 * ran, kept 8; teams alternated token by token made 4 look as fast as 8, and 4 then wrote at
 * 240 ms a token, not 156. */
#define DEC_TUNE_BLOCK 16
#define DEC_TUNE_SKIP 2
#define DEC_TUNE_N (2 * (DEC_TUNE_BLOCK - DEC_TUNE_SKIP))
static int g_team_all = 1, g_team_dec = 1, g_tune_on, g_tune_best_t, g_tune_cand, g_tune_floor;
static int g_tune_tok, g_tune_nb, g_tune_nc;
static double g_tune_sb[DEC_TUNE_N], g_tune_sc[DEC_TUNE_N], g_tune_first;

static void team_init(int served) {
#ifdef _OPENMP
    g_team_all = g_team_dec = omp_get_max_threads();
#endif
    const int fixed = env_int("GEMMA4_DECODE_THREADS", 0);
    if (fixed > 0) { g_team_dec = fixed < g_team_all ? fixed : g_team_all; return; }
    g_tune_floor = (3 * g_team_all + 3) / 4;
    if (served && g_team_all - 1 >= g_tune_floor) { g_tune_on = 1; g_tune_best_t = g_team_all; g_tune_cand = g_team_all - 1; }
}
static void team_use(int n) {
#ifdef _OPENMP
    omp_set_num_threads(n == 1 ? g_team_dec : g_team_all);
#else
    (void)n;
#endif
}
static double median_of(double *v, int n) {
    for (int i = 1; i < n; i++)
        for (int j = i; j > 0 && v[j] < v[j - 1]; j--) { const double t = v[j]; v[j] = v[j - 1]; v[j - 1] = t; }
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
/* one decode token's forward, with the team g_team_dec, took dt seconds (served, while choosing) */
static void team_tune(double dt) {
    if (!g_tune_on) return;
    const int block = g_tune_tok / DEC_TUNE_BLOCK, in_block = g_tune_tok % DEC_TUNE_BLOCK;   /* blocks: best, cand, best, cand */
    if (in_block >= DEC_TUNE_SKIP) {
        if (block % 2 == 0) g_tune_sb[g_tune_nb++] = dt; else g_tune_sc[g_tune_nc++] = dt;
    }
    g_tune_tok++;
    if (g_tune_tok < 4 * DEC_TUNE_BLOCK) {
        g_team_dec = (g_tune_tok / DEC_TUNE_BLOCK) % 2 == 0 ? g_tune_best_t : g_tune_cand;
        return;
    }
    const double mb = median_of(g_tune_sb, g_tune_nb), mc = median_of(g_tune_sc, g_tune_nc);
    if (g_tune_first == 0) g_tune_first = mb;
    fprintf(stderr, "[gemma4] writing: %d threads %.0f ms a token, %d threads %.0f ms\n",
            g_tune_best_t, 1e3 * mb, g_tune_cand, 1e3 * mc);
    g_tune_tok = g_tune_nb = g_tune_nc = 0;
    if (mc < 0.98 * mb) {
        g_tune_best_t = g_tune_cand;
        if (g_tune_cand - 1 >= g_tune_floor) { g_tune_cand--; g_team_dec = g_tune_best_t; return; }
    }
    g_team_dec = g_tune_best_t; g_tune_on = 0;
    fprintf(stderr, "[gemma4] writing with %d threads of %d: %.0f ms a token (with %d: %.0f ms)\n",
            g_team_dec, g_team_all, 1e3 * (g_team_dec == g_tune_cand ? mc : mb), g_team_all, 1e3 * g_tune_first);
}

#ifdef _WIN32
/* Windows 11 slows down ("EcoQoS": a lower clock, the efficiency cores) a process it judges to be
 * in the background, and the engine, started without a window by the gateway, is one. Opted out,
 * as Windows allows any process to (SetProcessInformation, ProcessPowerThrottling; looked up, so
 * an older Windows without it simply skips this). */
static void win_no_throttle(void) {
    typedef BOOL (WINAPI *set_info_fn)(HANDLE, int, LPVOID, DWORD);
    HMODULE k32 = GetModuleHandleA("kernel32.dll");
    set_info_fn f = k32 ? (set_info_fn)(void *)GetProcAddress(k32, "SetProcessInformation") : NULL;
    if (!f) return;
    struct { ULONG version, control, state; } st = { 1, 0x1, 0 };   /* EXECUTION_SPEED: never throttled */
    f(GetCurrentProcess(), 4 /* ProcessPowerThrottling */, &st, sizeof(st));
}
#endif

static void forward(Model *m, const int *ids, int n, float *logits, int all_rows) {
    const Cfg *c = &m->c;
    team_use(n);
    const int H = c->hidden, L = c->n_layers, P = c->ple;
    if (n > m->chunk) { fprintf(stderr, "[gemma4] a block of %d rows past the chunk %d\n", n, m->chunk); exit(1); }
    if (m->pos + n > m->ctx) { fprintf(stderr, "[gemma4] context full (%d + %d > %d)\n", m->pos, n, m->ctx); exit(1); }
    float *h = xcalloc((size_t)n * H, sizeof(float), "residual");
    float *xn = xmalloc((size_t)n * H * sizeof(float), "normed");
    float *a = xmalloc((size_t)n * H * sizeof(float), "branch");
    float *b = xmalloc((size_t)n * H * sizeof(float), "branch");
    float *pli = P ? xmalloc((size_t)n * L * P * sizeof(float), "per-layer inputs") : NULL;
    float *pg = P ? xmalloc((size_t)n * P * sizeof(float), "per-layer gate") : NULL;
    for (int t = 0; t < n; t++) {
        if (ids[t] < 0 || ids[t] >= c->vocab) { fprintf(stderr, "[gemma4] token id %d out of range\n", ids[t]); exit(1); }
        rowtab_read(&m->embed, ids[t], h + (size_t)t * H);
        for (int i = 0; i < H; i++) h[(size_t)t * H + i] *= m->embed_scale;
    }
    if (P) ple_inputs(m, ids, h, n, pli);
    for (int li = 0; li < L; li++) {
        Layer *l = &m->L[li];
        #pragma omp parallel for schedule(static) if (n > 1)
        for (int t = 0; t < n; t++) rmsnorm(xn + (size_t)t * H, h + (size_t)t * H, l->ln_in, H, c->eps);
        attention(m, li, xn, n, m->pos, a);
        #pragma omp parallel for schedule(static) if (n > 1)
        for (int t = 0; t < n; t++) {
            rmsnorm(a + (size_t)t * H, a + (size_t)t * H, l->ln_post_attn, H, c->eps);
            for (int i = 0; i < H; i++) h[(size_t)t * H + i] += a[(size_t)t * H + i];
        }
        #pragma omp parallel for schedule(static) if (n > 1)
        for (int t = 0; t < n; t++) rmsnorm(xn + (size_t)t * H, h + (size_t)t * H, l->ln_pre_ffn, H, c->eps);
        mlp(&l->gate, &l->up, &l->down, xn, n, a);
        if (c->moe) {
            #pragma omp parallel for schedule(static) if (n > 1)
            for (int t = 0; t < n; t++) {
                rmsnorm(a + (size_t)t * H, a + (size_t)t * H, l->ln_post_ffn1, H, c->eps);
                rmsnorm(xn + (size_t)t * H, h + (size_t)t * H, l->ln_pre_ffn2, H, c->eps);
            }
            moe(m, li, h, xn, n, b);
            #pragma omp parallel for schedule(static) if (n > 1)
            for (int t = 0; t < n; t++) {
                rmsnorm(b + (size_t)t * H, b + (size_t)t * H, l->ln_post_ffn2, H, c->eps);
                for (int i = 0; i < H; i++) a[(size_t)t * H + i] += b[(size_t)t * H + i];
            }
        }
        #pragma omp parallel for schedule(static) if (n > 1)
        for (int t = 0; t < n; t++) {
            rmsnorm(a + (size_t)t * H, a + (size_t)t * H, l->ln_post_ffn, H, c->eps);
            for (int i = 0; i < H; i++) h[(size_t)t * H + i] += a[(size_t)t * H + i];
        }
        if (P) {   /* the per-layer input gated into the residual */
            g_pf_cat = PF_PLE;
            dw_matmul(pg, h, n, &l->ple_gate);
            #pragma omp parallel for schedule(static) if (n > 1)
            for (int t = 0; t < n; t++) {
                const float *in = pli + ((size_t)t * L + li) * P;
                float *g = pg + (size_t)t * P;
                for (int i = 0; i < P; i++) g[i] = gelu_tanh(g[i]) * in[i];
            }
            dw_matmul(a, pg, n, &l->ple_proj);
            #pragma omp parallel for schedule(static) if (n > 1)
            for (int t = 0; t < n; t++) {
                rmsnorm(a + (size_t)t * H, a + (size_t)t * H, l->ln_ple, H, c->eps);
                for (int i = 0; i < H; i++) h[(size_t)t * H + i] += a[(size_t)t * H + i];
            }
        }
        #pragma omp parallel for schedule(static) if (n > 1)
        for (int64_t i = 0; i < (int64_t)n * H; i++) h[i] *= l->scalar;
    }
    if (logits) {
        const int from = all_rows ? 0 : n - 1, rows = n - from;
        #pragma omp parallel for schedule(static) if (n > 1)
        for (int t = from; t < n; t++) rmsnorm(xn + (size_t)(t - from) * H, h + (size_t)t * H, m->norm, H, c->eps);
        g_pf_cat = PF_HEAD;
        dw_matmul(logits, xn, rows, &m->head);
        if (c->softcap > 0) {
            const float cap = c->softcap;
            for (int64_t i = 0; i < (int64_t)rows * c->vocab; i++) logits[i] = tanhf(logits[i] / cap) * cap;
        }
    }
    kv_prefix_record(&m->kvp, ids, m->pos, n);
    m->pos += n;
    free(h); free(xn); free(a); free(b); free(pli); free(pg);
}

/* A prompt in blocks of m->chunk rows: the last row's logits, or every row's into all_logits */
static void prefill(Model *m, const int *ids, int n, float *logits, float *all_logits) {
    const int V = m->c.vocab;
    const double t0 = pf_on() ? now_s() : 0;
    for (int b = 0; b < n; b += m->chunk) {
        const int nb = n - b < m->chunk ? n - b : m->chunk;
        if (all_logits) forward(m, ids + b, nb, all_logits + (size_t)b * V, 1);
        else forward(m, ids + b, nb, b + nb == n ? logits : NULL, 0);
    }
    if (all_logits && logits) memcpy(logits, all_logits + (size_t)(n - 1) * V, (size_t)V * sizeof(float));
    if (pf_on()) { g_pf[PF_ALL] += now_s() - t0; pf_report("prompt (cumulative)"); }
}

static int argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}

/* temperature 0: the argmax; else softmax(logits / temperature), the smallest set of tokens whose
 * probability reaches top_p (1: all of them), one drawn from it */
typedef struct { float p; int id; } ProbId;
static int prob_desc(const void *a, const void *b) {
    const float x = ((const ProbId *)a)->p, y = ((const ProbId *)b)->p;
    return x < y ? 1 : x > y ? -1 : 0;
}
/* Nucleus sampling. The nucleus is the most probable tokens up to top_p of the mass: only the
 * tokens above a floor (1e-5 of the mass) are sorted when their mass covers top_p, which then
 * lies inside them (every one of them comes before every other in the sorted order), else all
 * are; a full sort of the vocabulary (262,144) a token cost more than the rest of sampling. */
static int sample(const float *logits, int vocab, float temperature, float top_p) {
    if (!(temperature > 0)) return argmax(logits, vocab);
    const double mx = logits[argmax(logits, vocab)];
    ProbId *pr = xmalloc((size_t)vocab * sizeof(ProbId), "sampling");
    double sum = 0;
    for (int i = 0; i < vocab; i++) { pr[i].p = (float)exp((logits[i] - mx) / temperature); pr[i].id = i; sum += pr[i].p; }
    int n = vocab;
    if (top_p > 0 && top_p < 1) {
        const float floor_p = (float)(sum * 1e-5);
        int c = 0; double mass = 0;
        for (int i = 0; i < vocab; i++)
            if (pr[i].p >= floor_p) { mass += pr[i].p; pr[c++] = pr[i]; }
        if (mass / sum < top_p) {   /* the floor left out part of the nucleus: every token */
            for (int i = 0; i < vocab; i++) { pr[i].p = (float)exp((logits[i] - mx) / temperature); pr[i].id = i; }
            c = vocab;
        }
        qsort(pr, (size_t)c, sizeof(ProbId), prob_desc);
        double acc = 0;
        for (n = 0; n < c; n++) { acc += pr[n].p / sum; if (acc >= top_p) { n++; break; } }
        if (n > c) n = c;
        sum = 0;
        for (int i = 0; i < n; i++) sum += pr[i].p;
    }
    double r = (double)rand() / ((double)RAND_MAX + 1.0) * sum;
    int out = pr[n - 1].id;
    for (int i = 0; i < n; i++) { r -= pr[i].p; if (r <= 0) { out = pr[i].id; break; } }
    free(pr);
    return out;
}

/* ------------------------------------------------------------------ serve ---- */

/* SERVE=1: the gateway's protocol (docs/serve_protocol.md): READY, then SUBMIT frames with the
 * rendered prompt, DATA frames a decoded token each, DONE with the turn's numbers. One
 * conversation at a time: a turn whose prompt begins with the ids the state holds reads only what
 * is new, and one that leaves it further back goes back there when the sliding rings still hold
 * what that position needs (kv_rewind), else starts over. */
/* The reasoning a turn may write (GEMMA4_THINK_BUDGET, 512 tokens; 0: no limit). With tools in its
 * prompt Gemma 4 reasons before it answers, and MedGemma 2 26B-A4B once reasoned for all of the
 * 2,048 tokens its client allowed and gave no answer: eight minutes on a Ryzen. Past the budget the
 * engine writes `<channel|>` for the model, which closes the thought, and the model goes on with
 * its answer (budget forcing). Counted over the whole turn, so a thought reopened is closed again
 * at once. */
static int g_chan_open = -1, g_chan_close = -1, g_think_budget;

/* A turn caught in a loop: its last 3 p tokens the same p tokens three times over, for a period p
 * of LOOP_MIN to LOOP_MAX tokens. MedGemma 2 E4B, its reasoning cut by the budget, once wrote the
 * same three sentences again and again until the client's 2,048 tokens ran out; the engine ends
 * such a turn as if the model had (GEMMA4_LOOP_STOP=0 lets it run). */
#define LOOP_MIN 16
#define LOOP_MAX 256
static int turn_loops(const int *g, int n) {
    for (int p = LOOP_MIN; p <= LOOP_MAX && 3 * p <= n; p++)
        if (g[n - 1] == g[n - 1 - p] && !memcmp(g + n - p, g + n - 2 * p, (size_t)p * sizeof(int)) &&
            !memcmp(g + n - 2 * p, g + n - 3 * p, (size_t)p * sizeof(int)))
            return p;
    return 0;
}

static const ColiServeWireProfile g4_wire = {
    .max_header_bytes = 511,
    .max_payload_bytes = 1u << 26,
    .max_extension_bytes = 0,
    .max_tokens = 1 << 20,
    .require_exact_lf = 1,
    .require_finite_sampling = 1,
    .allow_extension_bytes = 1,
};

static int serve_budget(int prompt, int requested, int context) {
    if (prompt < 1 || prompt > context) return -1;
    const int budget = requested > 0 ? requested : 256, room = context - prompt;
    if (room == 0) return -1;
    return budget < room ? budget : room;
}

static void serve_loop(Model *m, Tok *tokenizer, const char *dir) {
    const Cfg *c = &m->c;
    coli_serve_stdio_init();
    int eos[8];
    const int n_eos = coli_load_stop_ids(dir, eos, 8, NULL);
    g_chan_open = tok_single(tokenizer, "<|channel>"); g_chan_close = tok_single(tokenizer, "<channel|>");
    g_think_budget = g_chan_open >= 0 && g_chan_close >= 0 ? env_int("GEMMA4_THINK_BUDGET", 512) : 0;
    g_kv_dir = getenv("GEMMA4_KV_DIR");
    if (g_kv_dir && !*g_kv_dir) g_kv_dir = NULL;
    if (g_kv_dir) {
        g_kv_key = kv_model_key(m, dir);
        g_turn_open = tok_single(tokenizer, "<|turn>"); g_turn_close = tok_single(tokenizer, "<turn|>");
        if (g_turn_open < 0 || g_turn_close < 0) g_kv_dir = NULL;
        else fprintf(stderr, "[gemma4] system turns kept in %s\n", g_kv_dir);
    }
    coli_serve_write_ready_caps(stdout, rss_gb(), "vision=0");
    float *logits = xmalloc((size_t)c->vocab * sizeof(float), "logits");
    int *ids = xmalloc(((size_t)m->ctx + 1) * sizeof(int), "prompt ids");
    char piece[512];
    for (;;) {
        ColiServeCommand cmd;
        ColiServeReadResult result = coli_serve_read_command(stdin, &g4_wire, &cmd);
        if (result == COLI_SERVE_READ_EOF || result == COLI_SERVE_READ_BAD_FRAME) break;
        if (result == COLI_SERVE_READ_NOMEM) { coli_serve_write_error(stdout, cmd.id, "out of memory"); break; }
        if (result == COLI_SERVE_READ_BAD_REQUEST) {
            if (cmd.kind == COLI_SERVE_COMMAND_SUBMIT) coli_serve_write_error(stdout, cmd.id, "bad submit header");
            coli_serve_command_dispose(&cmd);
            continue;
        }
        if (cmd.kind != COLI_SERVE_COMMAND_SUBMIT) {
            if (cmd.kind == COLI_SERVE_COMMAND_CANCEL) coli_serve_write_error(stdout, cmd.id, "NOT_FOUND");
            else if (cmd.kind == COLI_SERVE_COMMAND_IMAGE) coli_serve_write_error(stdout, cmd.id, "this Gemma 4 engine reads text only");
            coli_serve_command_dispose(&cmd);
            continue;
        }
        if (cmd.logprobs > 0) {
            coli_serve_write_error(stdout, cmd.id, "NOT_SUPPORTED logprobs");
            coli_serve_command_dispose(&cmd);
            continue;
        }
        const double started = now_s();
        const uint64_t hits0 = m->e_hits, miss0 = m->e_miss;
        const int n_prompt = tok_encode(tokenizer, (const char *)cmd.payload, (int)cmd.payload_bytes, ids, m->ctx + 1);
        const int budget = serve_budget(n_prompt, cmd.max_tokens, m->ctx);
        if (budget < 0) {
            char message[160];
            snprintf(message, sizeof(message), "CONTEXT_EXCEEDED prompt_tokens=%d requested=%d capacity=%d",
                     n_prompt, cmd.max_tokens, m->ctx);
            coli_serve_write_error(stdout, cmd.id, n_prompt < 1 ? "EMPTY_PROMPT" : message);
            coli_serve_command_dispose(&cmd);
            continue;
        }
        /* how much of the state this prompt can keep: the ids they share, less one so a row is fed */
        int keep = 0;
        if (env_int("COLI_KV_PREFIX", 1) && !m->kvp.tainted) {
            const int lim = m->kvp.len < n_prompt - 1 ? m->kvp.len : n_prompt - 1;
            while (keep < lim && m->kvp.fed[keep] == ids[keep]) keep++;
        }
        if (keep < m->pos && !kv_rewind(m, keep)) keep = 0;
        if (keep == 0) model_reset(m);
        /* the system turn from disk when the state in memory holds less of it (GEMMA4_KV_DIR) */
        const int sys_end = g_kv_dir && !m->kvp.tainted ? system_turn_end(tokenizer, ids, n_prompt - 1) : 0;
        int from_disk = 0;
        double snap_s = 0;
        if (sys_end > keep) {
            const double ts = now_s();
            if (kv_snap_load(m, ids, sys_end)) { keep = sys_end; from_disk = 1; }
            else if (keep > 0 && !kv_rewind(m, keep)) { keep = 0; model_reset(m); }
            snap_s = now_s() - ts;
        }
        if (getenv("COLI_PREFIX_LOG"))
            fprintf(stderr, "[PREFIX] reusing %d of %d prompt tokens\n", keep, n_prompt);
        coli_serve_write_accept(stdout, cmd.id, n_prompt);
        const double t_prefill = now_s();
        if (sys_end > keep) {   /* read up to the system turn's end, keep that state, then the rest */
            prefill(m, ids + keep, sys_end - keep, NULL, NULL);
            const double ts = now_s();
            kv_snap_save(m, ids, sys_end);
            fprintf(stderr, "[gemma4] system turn: %d tokens saved in %.2f s\n", sys_end, now_s() - ts);
            prefill(m, ids + sys_end, n_prompt - sys_end, logits, NULL);
        } else prefill(m, ids + keep, n_prompt - keep, logits, NULL);
        if (from_disk) fprintf(stderr, "[gemma4] system turn: %d tokens read back from disk in %.2f s\n", sys_end, snap_s);
        const double prefill_s = now_s() - t_prefill;
        int emitted = 0, limited = 1, cancelled = 0, done_early = 0, in_thought = 0, thought_n = 0, cut = 0, looped = 0;
        int *gen = xmalloc((size_t)budget * sizeof(int), "turn tokens");
        const int loop_stop = env_int("GEMMA4_LOOP_STOP", 1);
        while (emitted < budget && !cancelled && !done_early) {
            int token = sample(logits, c->vocab, cmd.temperature, cmd.top_p);
            if (in_thought && g_think_budget > 0 && thought_n >= g_think_budget) { token = g_chan_close; cut = 1; }
            if (token == g_chan_open) in_thought = 1;
            else if (token == g_chan_close) in_thought = 0;
            else if (in_thought) thought_n++;
            int stop = 0;
            for (int i = 0; i < n_eos; i++) stop |= token == eos[i];
            if (stop) { limited = 0; break; }
            const int written = tok_decode(tokenizer, &token, 1, piece, (int)sizeof(piece));
            if (written > 0) coli_serve_write_data(stdout, cmd.id, piece, (size_t)written);
            gen[emitted++] = token;
            if (loop_stop && (looped = turn_loops(gen, emitted)) > 0) { limited = 0; break; }
            while (coli_serve_stdin_ready()) {
                ColiServeCommand control;
                ColiServeReadResult inner = coli_serve_read_command(stdin, &g4_wire, &control);
                if (inner == COLI_SERVE_READ_EOF) { done_early = 1; break; }
                if (control.kind == COLI_SERVE_COMMAND_CANCEL && !strcmp(control.id, cmd.id)) cancelled = 1;
                else if (control.kind == COLI_SERVE_COMMAND_STOP && !strcmp(control.id, cmd.id)) { limited = 0; done_early = 1; }
                else if (control.kind == COLI_SERVE_COMMAND_SUBMIT) coli_serve_write_error(stdout, control.id, "SLOT_BUSY");
                coli_serve_command_dispose(&control);
            }
            if (cancelled || done_early || emitted >= budget) break;
            const double tf = now_s();
            forward(m, &token, 1, logits, 0);
            team_tune(now_s() - tf);
        }
        free(gen);
        if (cancelled) {
            coli_serve_write_error(stdout, cmd.id, "CANCELLED");
            coli_serve_command_dispose(&cmd);
            continue;
        }
        const double wall = now_s() - started;
        {   /* one line a request in the server's log: counts and times, no text */
            const double gen_s = wall - prefill_s - (t_prefill - started);
            fprintf(stderr, "[gemma4] request: %d prompt tokens, %d reused, read in %.1f s (%.1f tok/s); "
                    "%d generated (%d reasoning%s%s) in %.1f s (%.1f tok/s)\n", n_prompt, keep, prefill_s,
                    prefill_s > 0 ? (n_prompt - keep) / prefill_s : 0.0, emitted, thought_n,
                    cut ? ", cut at GEMMA4_THINK_BUDGET" : "", looped ? ", stopped in a loop" : "",
                    gen_s, gen_s > 0 ? emitted / gen_s : 0.0);
            fflush(stderr);
        }
        const uint64_t th = m->e_hits - hits0, tm = m->e_miss - miss0;
        ColiServeDone done = { emitted, wall > 0 ? emitted / wall : 0.0,
                               (th + tm) ? 100.0 * th / (double)(th + tm) : 0.0, rss_gb(), n_prompt, limited };
        coli_serve_write_done(stdout, cmd.id, &done);
        fflush(stdout);
        coli_serve_command_dispose(&cmd);
    }
    free(ids); free(logits);
}

/* ------------------------------------------------------------------- main ---- */

static int parse_ids(const char *text, int *out, int cap) {
    int n = 0;
    const char *p = text;
    while (*p && n < cap) {
        while (*p == ' ' || *p == ',' || *p == '\t' || *p == '\n') p++;
        if (!*p) break;
        char *end;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        out[n++] = (int)v;
        p = end;
    }
    return n;
}
static int is_dir(const char *path) {
    struct stat sb;
    return stat(path, &sb) == 0 && S_ISDIR(sb.st_mode);
}

int main(int argc, char **argv) {
    coli_omp_tune_threads("gemma4");
    team_init(env_int("SERVE", 0) != 0);
#ifdef _WIN32
    win_no_throttle();
#endif
    const char *dir = getenv("SNAP");
    const char *ids_text = NULL, *prompt = NULL;
    int ngen = 32;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--ids") && i + 1 < argc) ids_text = argv[++i];
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "--ngen") && i + 1 < argc) ngen = coli_arg_int(argv[++i], "--ngen");
        else if (is_dir(argv[i])) dir = argv[i];
        else if (argv[i][0] >= '0' && argv[i][0] <= '9') {
            /* the gateway's argument: the experts a layer keeps (0: sized from the RAM) */
            const int cap = coli_arg_int(argv[i], "cache/layer");
            if (cap > 0 && !getenv("GEMMA4_EXPERT_CACHE")) {
                char v[32]; snprintf(v, sizeof(v), "%d", cap);
                setenv("GEMMA4_EXPERT_CACHE", v, 1);
            }
        }
        else { fprintf(stderr, "[gemma4] unknown argument %s\n", argv[i]); return 2; }
    }
    if (!dir) {
        fprintf(stderr, "usage: %s <model dir> [--ids \"1 2 3\" | --prompt TEXT] [--ngen N]\n", argv[0]);
        return 2;
    }
    Model *m = xcalloc(1, sizeof(Model), "model");
    double t0 = now_s();
    model_load(m, dir);
    Cfg *c = &m->c;
    experts_init(m);
    m->chunk = env_int("GEMMA4_CHUNK", 256);
    if (m->chunk < 1) m->chunk = 1;
    m->spare = env_int("GEMMA4_RING_SPARE", 512);
    if (m->spare < 0) m->spare = 0;
    /* the gateway sets CTX (the family's context_env); GEMMA4_CTX by hand */
    int ctx = env_int("CTX", env_int("GEMMA4_CTX", 8192));
    if (ctx > c->max_positions) ctx = c->max_positions;
    if (ctx < 2) ctx = 2;
    kv_alloc(m, ctx);
    model_reset(m);
    int glob = 0, shared = 0;
    for (int i = 0; i < c->n_layers; i++) { glob += c->global[i]; shared += c->src[i] != i; }
    fprintf(stderr, "[gemma4] %d layers (%d sliding window %d, %d global), %d KV-shared, %s%s, dense %s, ctx %d, "
                    "prefix \"%s\" -- loaded in %.2fs\n",
            c->n_layers, c->n_layers - glob, c->window, glob, shared,
            c->moe ? "MoE" : "dense", c->ple ? " + per-layer embeddings" : "",
            g_dense_bits == 0 ? "as stored" : g_dense_bits == 8 ? "int8" : "f32", m->ctx, c->prefix, now_s() - t0);
    if (g_rows_file + g_rows_r16 > 0)
        fprintf(stderr, "[gemma4] quantized matrices: %.2f GB interleaved by 16 rows (%s kernels), %.2f GB as the file's rows\n",
                g_rows_r16 / 1e9, r16_kernels(), g_rows_file / 1e9);

    char tok_path[4096];
    snprintf(tok_path, sizeof(tok_path), "%s/tokenizer.json", dir);
    const int have_tok = access(tok_path, R_OK) == 0;
    Tok tokenizer;
    if (have_tok) tok_load(&tokenizer, tok_path);
    const char *seed = getenv("SEED");
    srand(seed ? (unsigned)strtoul(seed, NULL, 10) : (unsigned)time(NULL));
    if (env_int("SERVE", 0)) {
        if (!have_tok) { fprintf(stderr, "[gemma4] SERVE needs %s\n", tok_path); return 1; }
        const char *ks = getenv("KV_SLOTS");
        if (ks && *ks && atoi(ks) > 1)
            fprintf(stderr, "[gemma4] KV_SLOTS=%s: this engine serves one conversation at a time; the others wait\n", ks);
        serve_loop(m, &tokenizer, dir);
        return 0;
    }

    int *ids = xmalloc(((size_t)m->ctx + 1) * sizeof(int), "ids");
    int n = 0;
    if (ids_text) n = parse_ids(ids_text, ids, m->ctx);
    else if (prompt && have_tok) n = tok_encode(&tokenizer, prompt, (int)strlen(prompt), ids, m->ctx);
    else { fprintf(stderr, "[gemma4] give --ids, or --prompt with a tokenizer.json in the model dir\n"); return 2; }
    if (n < 1) { fprintf(stderr, "[gemma4] empty prompt\n"); return 2; }
    if (n + ngen > m->ctx) { fprintf(stderr, "[gemma4] prompt + ngen exceed the context %d\n", m->ctx); return 2; }
    float *logits = xmalloc((size_t)c->vocab * sizeof(float), "logits");
    const char *dump = getenv("GEMMA4_LOGITS");
    float *all = dump ? xmalloc((size_t)n * c->vocab * sizeof(float), "all logits") : NULL;
    double tp = now_s();
    prefill(m, ids, n, logits, all);
    double prefill_s = now_s() - tp;
    if (dump) {
        FILE *f = fopen(dump, "wb");
        if (!f || fwrite(all, sizeof(float), (size_t)n * c->vocab, f) != (size_t)n * c->vocab) {
            fprintf(stderr, "[gemma4] cannot write %s\n", dump); return 1;
        }
        fclose(f);
    }
    float temperature = getenv("COLI_TEMP") ? (float)atof(getenv("COLI_TEMP")) : 0.0f;
    int eos[8], n_eos = coli_load_stop_ids(dir, eos, 8, NULL);
    if (pf_on()) memset(g_pf, 0, sizeof(g_pf));   /* from here on: decode */
    double td = now_s();
    int produced = 0;
    char piece[512];
    for (int g = 0; g < ngen; g++) {
        const int token = sample(logits, c->vocab, temperature, 1.0f);
        int stop = 0;
        for (int i = 0; i < n_eos; i++) stop |= token == eos[i];
        if (have_tok && !ids_text) {
            int w = tok_decode(&tokenizer, &token, 1, piece, (int)sizeof(piece));
            fwrite(piece, 1, (size_t)(w > 0 ? w : 0), stdout);
        } else printf("%d ", token);
        fflush(stdout);
        produced++;
        if (stop && have_tok && !ids_text) break;
        if (g + 1 < ngen) {
            const double tf = pf_on() ? now_s() : 0;
            forward(m, &token, 1, logits, 0);
            if (pf_on()) g_pf[PF_ALL] += now_s() - tf;
        }
    }
    pf_report("decode, one token at a time");
    printf("\n");
    fflush(stdout);
    double decode_s = now_s() - td;
    fprintf(stderr, "[gemma4] prefill %d tokens %.2fs (%.1f tok/s), decode %d tokens %.2fs (%.2f tok/s), rss %.2f GB\n",
            n, prefill_s, prefill_s > 0 ? n / prefill_s : 0.0, produced, decode_s,
            decode_s > 0 ? produced / decode_s : 0.0, rss_gb());
    if (c->moe)
        fprintf(stderr, "[gemma4] experts: %llu from the cache, %llu read (%.1f MB in %.2fs, %.0f MB/s)\n",
                (unsigned long long)m->e_hits, (unsigned long long)m->e_miss, m->e_bytes / 1e6, m->t_eread,
                m->t_eread > 0 ? m->e_bytes / 1e6 / m->t_eread : 0.0);
    return 0;
}
