/*
 * tokenizer.c - SentencePiece BPE tokenizer implementation.
 * Part of the ansi-ollama port. C99.
 */
#include "tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* U+2581 "LOWER ONE EIGHTH BLOCK", SentencePiece's visible space. */
static const char SPACE_MARK[] = "\xe2\x96\x81";

/* ------------------------------------------------------------------ */
/* hash map: piece -> id                                               */
/* ------------------------------------------------------------------ */

static size_t hash_str(const char *s)
{
    size_t h = 1469598103934665603ULL; /* FNV-1a */
    while (*s) {
        h ^= (unsigned char)*s++;
        h *= 1099511628211ULL;
    }
    return h;
}

static void ht_insert(Tokenizer *t, const char *piece, int id)
{
    size_t i = hash_str(piece) & (t->ht_cap - 1);
    for (;;) {
        if (t->ht_ids[i] < 0) {
            t->ht_ids[i] = id;
            return;
        }
        /* keep the first (lowest-id) mapping for duplicate pieces */
        if (strcmp(t->pieces[t->ht_ids[i]], piece) == 0)
            return;
        i = (i + 1) & (t->ht_cap - 1);
    }
}

int tokenizer_lookup(const Tokenizer *t, const char *piece)
{
    size_t i = hash_str(piece) & (t->ht_cap - 1);
    for (;;) {
        int id = t->ht_ids[i];
        if (id < 0)
            return -1;
        if (strcmp(t->pieces[id], piece) == 0)
            return id;
        i = (i + 1) & (t->ht_cap - 1);
    }
}

/* ------------------------------------------------------------------ */
/* init / free                                                         */
/* ------------------------------------------------------------------ */

int tokenizer_init(Tokenizer *t, const Gguf *g)
{
    const GgufKV *toks = gguf_find(g, "tokenizer.ggml.tokens");
    const GgufKV *scor = gguf_find(g, "tokenizer.ggml.scores");
    size_t        i, cap;

    memset(t, 0, sizeof(*t));
    if (toks == NULL || toks->type != GGUF_TYPE_ARRAY ||
        toks->arr_type != GGUF_TYPE_STRING) {
        fprintf(stderr, "tokenizer: missing tokenizer.ggml.tokens\n");
        return -1;
    }
    t->n_vocab = (size_t)toks->arr_len;
    t->pieces  = (const char **)toks->arr_strs;
    t->scores  = (scor != NULL && scor->type == GGUF_TYPE_ARRAY)
                     ? (const float *)scor->arr_data : NULL;
    t->bos_id  = (int)gguf_u64(g, "tokenizer.ggml.bos_token_id", 1);
    t->eos_id  = (int)gguf_u64(g, "tokenizer.ggml.eos_token_id", 2);
    t->unk_id  = (int)gguf_u64(g, "tokenizer.ggml.unknown_token_id", 0);

    /* hash table sized to the next power of two >= 2*n_vocab */
    cap = 1;
    while (cap < t->n_vocab * 2) cap <<= 1;
    t->ht_cap = cap;
    t->ht_ids = (int *)malloc(cap * sizeof(int));
    if (t->ht_ids == NULL)
        return -1;
    for (i = 0; i < cap; i++) t->ht_ids[i] = -1;
    for (i = 0; i < t->n_vocab; i++)
        if (t->pieces[i] != NULL)
            ht_insert(t, t->pieces[i], (int)i);
    return 0;
}

void tokenizer_free(Tokenizer *t)
{
    free(t->ht_ids);
    memset(t, 0, sizeof(*t));
}

/* ------------------------------------------------------------------ */
/* encode                                                              */
/* ------------------------------------------------------------------ */

/* A symbol is a slice of the working text buffer. */
typedef struct { char *str; int len; int id; float score; } Sym;

static int utf8_len(unsigned char c)
{
    if (c < 0x80) return 1;
    if ((c >> 5) == 0x6) return 2;
    if ((c >> 4) == 0xE) return 3;
    if ((c >> 3) == 0x1E) return 4;
    return 1;
}

int tokenizer_encode(const Tokenizer *t, const char *text, int add_bos,
                     int *out, int max_tokens)
{
    /* 1. Normalize: prepend a space (SPM dummy prefix) and replace each ' '
     *    with the U+2581 marker. */
    size_t tlen = strlen(text);
    size_t cap  = (tlen + 1) * 3 + 1; /* worst case each char -> 3-byte marker */
    char  *norm = (char *)malloc(cap);
    size_t np   = 0;
    Sym   *syms;
    int    nsyms = 0, n = 0, i;
    const char *p;

    if (norm == NULL) return -1;

    /* dummy prefix space */
    memcpy(norm + np, SPACE_MARK, 3); np += 3;
    for (p = text; *p; ) {
        if (*p == ' ') {
            memcpy(norm + np, SPACE_MARK, 3); np += 3; p++;
        } else {
            int l = utf8_len((unsigned char)*p), k;
            for (k = 0; k < l && *p; k++) norm[np++] = *p++;
        }
    }
    norm[np] = '\0';

    /* 2. Initial symbols: one per UTF-8 codepoint. */
    syms = (Sym *)malloc((np + 1) * sizeof(Sym));
    if (syms == NULL) { free(norm); return -1; }
    for (i = 0; (size_t)i < np; ) {
        int l = utf8_len((unsigned char)norm[i]);
        if ((size_t)(i + l) > np) l = 1;
        syms[nsyms].str   = norm + i;
        syms[nsyms].len   = l;
        syms[nsyms].id    = -1;
        syms[nsyms].score = 0.0f;
        nsyms++;
        i += l;
    }

    /* 3. Greedy merge by best vocab score among adjacent pairs. */
    for (;;) {
        int   best = -1;
        float best_score = -1e30f;
        char  tmp[256];
        for (i = 0; i < nsyms - 1; i++) {
            int total = syms[i].len + syms[i + 1].len;
            int id;
            if (total >= (int)sizeof(tmp)) continue;
            memcpy(tmp, syms[i].str, syms[i].len);
            memcpy(tmp + syms[i].len, syms[i + 1].str, syms[i + 1].len);
            tmp[total] = '\0';
            id = tokenizer_lookup(t, tmp);
            if (id >= 0 && t->scores != NULL && t->scores[id] > best_score) {
                best_score = t->scores[id];
                best = i;
            }
        }
        if (best < 0) break;
        /* merge best and best+1 */
        syms[best].len += syms[best + 1].len;
        for (i = best + 1; i < nsyms - 1; i++)
            syms[i] = syms[i + 1];
        nsyms--;
    }

    /* 4. Emit tokens; byte-fallback for unknown symbols. */
    if (add_bos && n < max_tokens) out[n++] = t->bos_id;
    for (i = 0; i < nsyms; i++) {
        char piece[256];
        int  id;
        if (syms[i].len < (int)sizeof(piece)) {
            memcpy(piece, syms[i].str, syms[i].len);
            piece[syms[i].len] = '\0';
            id = tokenizer_lookup(t, piece);
        } else {
            id = -1;
        }
        if (id >= 0) {
            if (n < max_tokens) out[n++] = id;
        } else {
            int b;
            for (b = 0; b < syms[i].len; b++) {
                char bt[8];
                int  bid;
                snprintf(bt, sizeof(bt), "<0x%02X>", (unsigned char)syms[i].str[b]);
                bid = tokenizer_lookup(t, bt);
                if (bid < 0) bid = t->unk_id;
                if (n < max_tokens) out[n++] = bid;
            }
        }
    }

    free(syms);
    free(norm);
    return n;
}

/* ------------------------------------------------------------------ */
/* decode                                                              */
/* ------------------------------------------------------------------ */

int tokenizer_decode(const Tokenizer *t, int prev, int token,
                     char *out, int out_cap)
{
    const char *piece;
    int         n = 0;

    if (token < 0 || (size_t)token >= t->n_vocab) { out[0] = '\0'; return 0; }
    piece = t->pieces[token];
    if (piece == NULL) { out[0] = '\0'; return 0; }

    /* byte token "<0xXX>" -> raw byte */
    if (piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' &&
        piece[3] != '\0' && piece[5] == '>') {
        unsigned v = (unsigned)strtoul(piece + 3, NULL, 16);
        if (n < out_cap - 1) out[n++] = (char)v;
        out[n] = '\0';
        return n;
    }

    /* normal piece: replace U+2581 marker with a space. llama suppresses the
     * very first marker-space after BOS. */
    {
        const char *s = piece;
        while (*s) {
            if ((unsigned char)s[0] == 0xE2 && (unsigned char)s[1] == 0x96 &&
                (unsigned char)s[2] == 0x81) {
                /* leading space after BOS is dropped */
                if (!(prev == t->bos_id && s == piece)) {
                    if (n < out_cap - 1) out[n++] = ' ';
                }
                s += 3;
            } else {
                if (n < out_cap - 1) out[n++] = *s;
                s++;
            }
        }
    }
    out[n] = '\0';
    return n;
}
