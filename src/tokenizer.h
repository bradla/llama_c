/*
 * tokenizer.h - SentencePiece (llama) BPE tokenizer driven by GGUF vocab.
 *
 * Reads tokenizer.ggml.tokens / .scores from the model and implements the
 * score-based greedy merge used by llama.cpp's SPM tokenizer: text is split
 * into UTF-8 symbols, spaces become U+2581 ("▁"), and adjacent symbols
 * are merged by descending vocab score. Unknown symbols fall back to the
 * model's <0xXX> byte tokens.
 *
 * Part of the ansi-ollama port. C99.
 */
#ifndef OLL_TOKENIZER_H
#define OLL_TOKENIZER_H

#include "gguf.h"
#include <stddef.h>

typedef struct {
    size_t      n_vocab;
    const char**pieces;   /* id -> piece string (borrowed from gguf) */
    const float*scores;   /* id -> score (borrowed) — may be NULL */
    int         bos_id;
    int         eos_id;
    int         unk_id;

    /* open-addressing hash map: piece string -> id */
    int        *ht_ids;   /* -1 if empty slot */
    size_t      ht_cap;
} Tokenizer;

/* Build from an open GGUF. Returns 0 / -1. */
int  tokenizer_init(Tokenizer *t, const Gguf *g);
void tokenizer_free(Tokenizer *t);

/* Encode text into token ids. Writes up to max_tokens ids into out, returns the
 * count (or -1 on error). If add_bos, prepends the BOS token. */
int  tokenizer_encode(const Tokenizer *t, const char *text, int add_bos,
                      int *out, int max_tokens);

/* Decode a single token to a freshly written piece in `out` (size out_cap),
 * resolving the U+2581 space marker and <0xXX> byte tokens. Returns bytes
 * written (excluding NUL). `prev` is the previously emitted token (or -1), used
 * to suppress the leading space llama emits after BOS. */
int  tokenizer_decode(const Tokenizer *t, int prev, int token,
                      char *out, int out_cap);

/* Look up a piece string's id, or -1. */
int  tokenizer_lookup(const Tokenizer *t, const char *piece);

#endif /* OLL_TOKENIZER_H */
