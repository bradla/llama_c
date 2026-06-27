/*
 * llama.c - from-scratch Llama inference engine implementation.
 * Part of the ansi-ollama port. C99.
 */
#include "llama.h"
#include "tensor.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* fetch an arch-prefixed metadata key, e.g. ("llama","embedding_length"). */
static uint64_t arch_u64(const Gguf *g, const char *arch, const char *suffix,
                         uint64_t def)
{
    char key[128];
    snprintf(key, sizeof(key), "%s.%s", arch, suffix);
    return gguf_u64(g, key, def);
}

static double arch_f64(const Gguf *g, const char *arch, const char *suffix,
                       double def)
{
    char key[128];
    snprintf(key, sizeof(key), "%s.%s", arch, suffix);
    return gguf_f64(g, key, def);
}

static const GgufTensor *layer_tensor(const Gguf *g, int l, const char *suffix)
{
    char name[128];
    snprintf(name, sizeof(name), "blk.%d.%s", l, suffix);
    return gguf_tensor(g, name);
}

int llama_load(LlamaModel *m, const char *path)
{
    const char *err = NULL;
    const char *arch;
    LlamaConfig *c = &m->cfg;
    int          l;
    size_t       kvsz;

    memset(m, 0, sizeof(*m));
    if (gguf_open(path, &m->gguf, &err) != 0) {
        fprintf(stderr, "llama: %s: %s\n", path, err ? err : "open failed");
        return -1;
    }

    arch = gguf_str(&m->gguf, "general.architecture", "llama");
    if (strcmp(arch, "llama") != 0) {
        fprintf(stderr, "llama: architecture '%s' not yet supported "
                "(this engine implements 'llama'; qwen2 etc. need attention "
                "bias and are a later milestone)\n", arch);
        gguf_close(&m->gguf);
        return -1;
    }

    c->dim        = (int)arch_u64(&m->gguf, arch, "embedding_length", 0);
    c->hidden_dim = (int)arch_u64(&m->gguf, arch, "feed_forward_length", 0);
    c->n_layers   = (int)arch_u64(&m->gguf, arch, "block_count", 0);
    c->n_heads    = (int)arch_u64(&m->gguf, arch, "attention.head_count", 0);
    c->n_kv_heads = (int)arch_u64(&m->gguf, arch, "attention.head_count_kv", c->n_heads);
    c->vocab_size = (int)gguf_arr_len(&m->gguf, "tokenizer.ggml.tokens");
    c->seq_len    = (int)arch_u64(&m->gguf, arch, "context_length", 2048);
    c->rms_eps    = (float)arch_f64(&m->gguf, arch, "attention.layer_norm_rms_epsilon", 1e-5);
    c->rope_base  = (float)arch_f64(&m->gguf, arch, "rope.freq_base", 10000.0);
    c->head_dim   = (int)arch_u64(&m->gguf, arch, "rope.dimension_count",
                                  c->n_heads ? c->dim / c->n_heads : 0);

    /* cap context to keep the KV cache modest */
    if (c->seq_len > 2048) c->seq_len = 2048;

    if (c->dim <= 0 || c->n_layers <= 0 || c->n_heads <= 0 || c->vocab_size <= 0) {
        fprintf(stderr, "llama: incomplete config\n");
        gguf_close(&m->gguf);
        return -1;
    }

    if (tokenizer_init(&m->tok, &m->gguf) != 0) {
        gguf_close(&m->gguf);
        return -1;
    }

    /* resolve global + per-layer weight tensors */
    m->token_embd  = gguf_tensor(&m->gguf, "token_embd.weight");
    m->output_norm = gguf_tensor(&m->gguf, "output_norm.weight");
    m->output      = gguf_tensor(&m->gguf, "output.weight");
    if (m->output == NULL) m->output = m->token_embd; /* tied embeddings */

    m->layers = (LlamaLayer *)calloc(c->n_layers, sizeof(LlamaLayer));
    if (m->layers == NULL) { llama_free(m); return -1; }
    for (l = 0; l < c->n_layers; l++) {
        LlamaLayer *L = &m->layers[l];
        L->attn_norm = layer_tensor(&m->gguf, l, "attn_norm.weight");
        L->ffn_norm  = layer_tensor(&m->gguf, l, "ffn_norm.weight");
        L->wq = layer_tensor(&m->gguf, l, "attn_q.weight");
        L->wk = layer_tensor(&m->gguf, l, "attn_k.weight");
        L->wv = layer_tensor(&m->gguf, l, "attn_v.weight");
        L->wo = layer_tensor(&m->gguf, l, "attn_output.weight");
        L->w_gate = layer_tensor(&m->gguf, l, "ffn_gate.weight");
        L->w_up   = layer_tensor(&m->gguf, l, "ffn_up.weight");
        L->w_down = layer_tensor(&m->gguf, l, "ffn_down.weight");
        if (!L->attn_norm || !L->ffn_norm || !L->wq || !L->wk || !L->wv ||
            !L->wo || !L->w_gate || !L->w_up || !L->w_down) {
            fprintf(stderr, "llama: layer %d missing a weight tensor\n", l);
            llama_free(m);
            return -1;
        }
    }
    if (!m->token_embd || !m->output_norm || !m->output) {
        fprintf(stderr, "llama: missing global weight tensor\n");
        llama_free(m);
        return -1;
    }

    /* scratch + KV cache */
    {
        int dim   = c->dim;
        int kvdim = c->n_kv_heads * c->head_dim;
        int qdim  = c->n_heads * c->head_dim;
        m->x      = (float *)malloc(sizeof(float) * dim);
        m->xb     = (float *)malloc(sizeof(float) * dim);
        m->xb2    = (float *)malloc(sizeof(float) * qdim);
        m->q      = (float *)malloc(sizeof(float) * qdim);
        m->k      = (float *)malloc(sizeof(float) * kvdim);
        m->v      = (float *)malloc(sizeof(float) * kvdim);
        m->att    = (float *)malloc(sizeof(float) * c->seq_len);
        m->hb     = (float *)malloc(sizeof(float) * c->hidden_dim);
        m->hb2    = (float *)malloc(sizeof(float) * c->hidden_dim);
        m->logits = (float *)malloc(sizeof(float) * c->vocab_size);
        kvsz = (size_t)c->n_layers * c->seq_len * kvdim * sizeof(float);
        m->key_cache = (float *)malloc(kvsz);
        m->val_cache = (float *)malloc(kvsz);
        if (!m->x || !m->xb || !m->xb2 || !m->q || !m->k || !m->v || !m->att ||
            !m->hb || !m->hb2 || !m->logits || !m->key_cache || !m->val_cache) {
            fprintf(stderr, "llama: out of memory allocating run state\n");
            llama_free(m);
            return -1;
        }
    }
    return 0;
}

void llama_free(LlamaModel *m)
{
    free(m->layers);
    free(m->x); free(m->xb); free(m->xb2);
    free(m->q); free(m->k); free(m->v);
    free(m->att); free(m->hb); free(m->hb2); free(m->logits);
    free(m->key_cache); free(m->val_cache);
    tokenizer_free(&m->tok);
    gguf_close(&m->gguf);
    memset(m, 0, sizeof(*m));
}

/* ------------------------------------------------------------------ */
/* math helpers                                                        */
/* ------------------------------------------------------------------ */

/* y = rmsnorm(x) * weight, weight is an F32 [size] tensor. */
static void rmsnorm(float *y, const float *x, const GgufTensor *w, int size, float eps)
{
    const float *g = (const float *)w->data; /* attn/ffn norms are F32 */
    float ss = 0.0f;
    int   i;
    for (i = 0; i < size; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / size + eps);
    for (i = 0; i < size; i++) y[i] = x[i] * ss * g[i];
}

static void softmax(float *x, int n)
{
    int   i;
    float max = x[0], sum = 0.0f;
    for (i = 1; i < n; i++) if (x[i] > max) max = x[i];
    for (i = 0; i < n; i++) { x[i] = expf(x[i] - max); sum += x[i]; }
    for (i = 0; i < n; i++) x[i] /= sum;
}

/* interleaved RoPE (adjacent pairs), the convention GGUF llama weights use. */
static void rope(float *vec, int n_heads, int head_dim, int pos, float base)
{
    int h, i;
    for (h = 0; h < n_heads; h++) {
        float *v = vec + h * head_dim;
        for (i = 0; i < head_dim / 2; i++) {
            float freq  = powf(base, -(2.0f * i) / head_dim);
            float theta = pos * freq;
            float c = cosf(theta), s = sinf(theta);
            float x0 = v[2 * i], x1 = v[2 * i + 1];
            v[2 * i]     = x0 * c - x1 * s;
            v[2 * i + 1] = x0 * s + x1 * c;
        }
    }
}

/* ------------------------------------------------------------------ */
/* forward                                                             */
/* ------------------------------------------------------------------ */

float *llama_forward(LlamaModel *m, int token, int pos)
{
    LlamaConfig *c = &m->cfg;
    int dim    = c->dim;
    int hdim   = c->head_dim;
    int qdim   = c->n_heads * hdim;
    int kvdim  = c->n_kv_heads * hdim;
    int kv_mul = c->n_heads / c->n_kv_heads; /* GQA grouping */
    int l, h, i, t;
    float scale = 1.0f / sqrtf((float)hdim);

    /* token embedding */
    get_row(m->token_embd, token, dim, m->x);

    for (l = 0; l < c->n_layers; l++) {
        LlamaLayer *L = &m->layers[l];
        float *kc = m->key_cache + ((size_t)l * c->seq_len) * kvdim;
        float *vc = m->val_cache + ((size_t)l * c->seq_len) * kvdim;

        /* attention block */
        rmsnorm(m->xb, m->x, L->attn_norm, dim, c->rms_eps);
        matvec(L->wq, m->xb, dim, qdim,  m->q);
        matvec(L->wk, m->xb, dim, kvdim, m->k);
        matvec(L->wv, m->xb, dim, kvdim, m->v);

        rope(m->q, c->n_heads,    hdim, pos, c->rope_base);
        rope(m->k, c->n_kv_heads, hdim, pos, c->rope_base);

        /* cache k,v at this position */
        memcpy(kc + (size_t)pos * kvdim, m->k, sizeof(float) * kvdim);
        memcpy(vc + (size_t)pos * kvdim, m->v, sizeof(float) * kvdim);

        /* per-head causal attention */
        for (h = 0; h < c->n_heads; h++) {
            const float *qh = m->q + h * hdim;
            int kvh = h / kv_mul;
            float *out = m->xb2 + h * hdim;
            for (t = 0; t <= pos; t++) {
                const float *kt = kc + (size_t)t * kvdim + kvh * hdim;
                float score = 0.0f;
                for (i = 0; i < hdim; i++) score += qh[i] * kt[i];
                m->att[t] = score * scale;
            }
            softmax(m->att, pos + 1);
            for (i = 0; i < hdim; i++) out[i] = 0.0f;
            for (t = 0; t <= pos; t++) {
                const float *vt = vc + (size_t)t * kvdim + kvh * hdim;
                float a = m->att[t];
                for (i = 0; i < hdim; i++) out[i] += a * vt[i];
            }
        }

        /* output projection, residual */
        matvec(L->wo, m->xb2, qdim, dim, m->xb);
        for (i = 0; i < dim; i++) m->x[i] += m->xb[i];

        /* FFN: SwiGLU */
        rmsnorm(m->xb, m->x, L->ffn_norm, dim, c->rms_eps);
        matvec(L->w_gate, m->xb, dim, c->hidden_dim, m->hb);
        matvec(L->w_up,   m->xb, dim, c->hidden_dim, m->hb2);
        for (i = 0; i < c->hidden_dim; i++) {
            float g = m->hb[i];
            g = g * (1.0f / (1.0f + expf(-g))); /* SiLU */
            m->hb[i] = g * m->hb2[i];
        }
        matvec(L->w_down, m->hb, c->hidden_dim, dim, m->xb);
        for (i = 0; i < dim; i++) m->x[i] += m->xb[i];
    }

    /* final norm + output projection to logits */
    rmsnorm(m->x, m->x, m->output_norm, dim, c->rms_eps);
    matvec(m->output, m->x, dim, c->vocab_size, m->logits);
    return m->logits;
}

/* ------------------------------------------------------------------ */
/* sampling                                                            */
/* ------------------------------------------------------------------ */

static float rng_f32(unsigned *s)
{
    /* xorshift32 -> [0,1) */
    unsigned x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return (x >> 8) / 16777216.0f;
}

typedef struct { float prob; int idx; } ProbIdx;

static int cmp_prob_desc(const void *a, const void *b)
{
    float fa = ((const ProbIdx *)a)->prob, fb = ((const ProbIdx *)b)->prob;
    return (fa < fb) - (fa > fb);
}

int llama_sample(const LlamaModel *m, float *logits, float temperature,
                 float top_p, unsigned *rng_state)
{
    int n = m->cfg.vocab_size;
    int i;

    if (temperature <= 0.0f) {
        int   best = 0;
        float bestv = logits[0];
        for (i = 1; i < n; i++) if (logits[i] > bestv) { bestv = logits[i]; best = i; }
        return best;
    }

    for (i = 0; i < n; i++) logits[i] /= temperature;
    softmax(logits, n);

    if (top_p > 0.0f && top_p < 1.0f) {
        ProbIdx *pi = (ProbIdx *)malloc(sizeof(ProbIdx) * n);
        float cum = 0.0f, r, c2 = 0.0f;
        int   cut = n, chosen;
        if (pi == NULL) return 0;
        for (i = 0; i < n; i++) { pi[i].prob = logits[i]; pi[i].idx = i; }
        qsort(pi, n, sizeof(ProbIdx), cmp_prob_desc);
        for (i = 0; i < n; i++) { cum += pi[i].prob; if (cum > top_p) { cut = i + 1; break; } }
        r = rng_f32(rng_state) * cum;
        chosen = pi[cut - 1].idx;
        for (i = 0; i < cut; i++) { c2 += pi[i].prob; if (r < c2) { chosen = pi[i].idx; break; } }
        free(pi);
        return chosen;
    } else {
        float r = rng_f32(rng_state), cdf = 0.0f;
        for (i = 0; i < n; i++) { cdf += logits[i]; if (r < cdf) return i; }
        return n - 1;
    }
}
