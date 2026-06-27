/*
 * llama.h - the from-scratch Llama-architecture inference engine.
 *
 * Loads a llama-architecture GGUF (RMSNorm, RoPE, SwiGLU FFN, grouped-query
 * attention) and runs autoregressive decoding with a KV cache. Weights stay
 * quantized in the mmap; matvecs dequantize on the fly (see tensor.c).
 *
 * Pure C, no ggml, no llama.cpp. Part of the ansi-ollama port.
 */
#ifndef OLL_LLAMA_H
#define OLL_LLAMA_H

#include "gguf.h"
#include "tokenizer.h"

typedef struct {
    int dim;          /* embedding length */
    int hidden_dim;   /* FFN inner length */
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int head_dim;
    int vocab_size;
    int seq_len;      /* max context we allocate KV cache for */
    float rms_eps;
    float rope_base;
} LlamaConfig;

/* Per-layer weight tensor handles (point into the GGUF mmap). */
typedef struct {
    const GgufTensor *attn_norm, *ffn_norm;
    const GgufTensor *wq, *wk, *wv, *wo;
    const GgufTensor *w_gate, *w_up, *w_down;
} LlamaLayer;

typedef struct {
    Gguf        gguf;
    LlamaConfig cfg;
    Tokenizer   tok;

    const GgufTensor *token_embd;
    const GgufTensor *output_norm;
    const GgufTensor *output;   /* may alias token_embd if tied */
    LlamaLayer       *layers;

    /* run state (scratch, reused across steps) */
    float *x, *xb, *xb2;
    float *q, *k, *v;
    float *att;
    float *hb, *hb2;
    float *logits;
    /* KV cache: [layer][pos][n_kv_heads*head_dim] */
    float *key_cache;
    float *val_cache;
} LlamaModel;

/* Load a model from a GGUF file. Returns 0 / -1 (prints reason to stderr). */
int  llama_load(LlamaModel *m, const char *path);
void llama_free(LlamaModel *m);

/* Run one decode step for `token` at position `pos`; returns a pointer to the
 * logits over the vocabulary (length vocab_size), owned by the model. */
float *llama_forward(LlamaModel *m, int token, int pos);

/* Sampling: greedy if temperature <= 0, else temperature + nucleus (top-p). */
int  llama_sample(const LlamaModel *m, float *logits, float temperature,
                  float top_p, unsigned *rng_state);

#endif /* OLL_LLAMA_H */
