/*
 * gguf.h - a pure-C reader for GGUF model files.
 *
 * GGUF is the on-disk format Ollama / llama.cpp use for model weights: a header,
 * a metadata key/value store (hyperparameters, tokenizer vocab, ...), and a
 * directory of named tensors followed by their packed (often quantized) data.
 *
 * This reader mmaps the file and parses the header + metadata + tensor directory
 * without copying the (large) tensor data. It is the foundation of the
 * from-scratch inference engine: no ggml, no llama.cpp.
 *
 * Assumes a little-endian host (x86_64, aarch64). Part of the ansi-ollama port.
 */
#ifndef OLL_GGUF_H
#define OLL_GGUF_H

#include <stddef.h>
#include <stdint.h>

/* GGUF metadata value types (the on-disk enum). */
enum {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12
};

/* GGML tensor data types we recognize (subset of ggml's enum). */
enum {
    GGML_TYPE_F32  = 0,
    GGML_TYPE_F16  = 1,
    GGML_TYPE_Q4_0 = 2,
    GGML_TYPE_Q4_1 = 3,
    GGML_TYPE_Q5_0 = 6,
    GGML_TYPE_Q5_1 = 7,
    GGML_TYPE_Q8_0 = 8,
    GGML_TYPE_Q8_1 = 9,
    GGML_TYPE_Q2_K = 10,
    GGML_TYPE_Q3_K = 11,
    GGML_TYPE_Q4_K = 12,
    GGML_TYPE_Q5_K = 13,
    GGML_TYPE_Q6_K = 14,
    GGML_TYPE_Q8_K = 15
};

#define GGUF_MAX_DIMS 4

/* One metadata key/value entry. For arrays, `arr_*` describe the elements;
 * string elements are pre-indexed into `arr_strs` for O(1) access. */
typedef struct {
    char    *key;          /* owned, NUL-terminated */
    uint32_t type;         /* GGUF_TYPE_* */

    /* scalar payloads (whichever matches `type`) */
    uint64_t u;            /* unsigned / bool, zero-extended */
    int64_t  i;            /* signed, sign-extended */
    double   f;            /* float32/float64 */
    char    *str;          /* GGUF_TYPE_STRING: owned NUL-terminated copy */

    /* array payloads (type == GGUF_TYPE_ARRAY) */
    uint32_t arr_type;     /* element GGUF_TYPE_* */
    uint64_t arr_len;
    const void *arr_data;  /* numeric arrays: pointer into mmap (fixed stride) */
    char  **arr_strs;      /* string arrays: owned array of NUL-terminated copies */
} GgufKV;

/* One tensor's directory entry. `data` points into the mmap (read-only). */
typedef struct {
    char    *name;                 /* owned, NUL-terminated */
    uint32_t n_dims;
    uint64_t dims[GGUF_MAX_DIMS];  /* dims[0] is the fastest-varying (row) axis */
    uint32_t type;                 /* GGML_TYPE_* */
    uint64_t offset;               /* byte offset within the data section */
    const void *data;              /* mmap base + data_section + offset */
    uint64_t nbytes;               /* packed size in bytes */
} GgufTensor;

typedef struct {
    void   *map;       /* mmap base */
    size_t  map_size;
    uint32_t version;
    uint64_t alignment;

    GgufKV     *kv;
    size_t      kv_len;

    GgufTensor *tensors;
    size_t      tensor_len;
} Gguf;

/* Open and parse a GGUF file. Returns 0 on success (fills *g), -1 on error
 * (sets *err to a static message if non-NULL). Free with gguf_close. */
int  gguf_open(const char *path, Gguf *g, const char **err);
void gguf_close(Gguf *g);

/* ---- metadata accessors (all tolerant of missing keys) ---- */
const GgufKV *gguf_find(const Gguf *g, const char *key);
const char   *gguf_str(const Gguf *g, const char *key, const char *def);
uint64_t      gguf_u64(const Gguf *g, const char *key, uint64_t def);
int64_t       gguf_i64(const Gguf *g, const char *key, int64_t def);
double        gguf_f64(const Gguf *g, const char *key, double def);

/* Array helpers. Return 0/length on type mismatch. */
uint64_t      gguf_arr_len(const Gguf *g, const char *key);
const char   *gguf_arr_str(const Gguf *g, const char *key, uint64_t i);  /* NULL if OOB */
float         gguf_arr_f32(const Gguf *g, const char *key, uint64_t i);
int32_t       gguf_arr_i32(const Gguf *g, const char *key, uint64_t i);

/* ---- tensor accessors ---- */
const GgufTensor *gguf_tensor(const Gguf *g, const char *name); /* NULL if absent */

/* Size info for a GGML type: returns block element count and bytes-per-block.
 * Returns 0 for unknown types. */
size_t gguf_type_block(uint32_t ggml_type);
size_t gguf_type_block_bytes(uint32_t ggml_type);
const char *gguf_type_name(uint32_t ggml_type);

#endif /* OLL_GGUF_H */
