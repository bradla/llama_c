/*
 * gguf.c - pure-C GGUF reader implementation.
 * Part of the ansi-ollama port. C99 + POSIX (mmap). Little-endian host.
 */
#include "gguf.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

#define GGUF_MAGIC 0x46554747u /* "GGUF" little-endian */

/* ------------------------------------------------------------------ */
/* ggml type size table                                                */
/* ------------------------------------------------------------------ */

typedef struct { size_t block; size_t bytes; const char *name; } TypeInfo;

static TypeInfo type_info(uint32_t t)
{
    switch (t) {
    case GGML_TYPE_F32:  { TypeInfo x = {1,   4,   "F32"};  return x; }
    case GGML_TYPE_F16:  { TypeInfo x = {1,   2,   "F16"};  return x; }
    case GGML_TYPE_Q4_0: { TypeInfo x = {32,  18,  "Q4_0"}; return x; }
    case GGML_TYPE_Q4_1: { TypeInfo x = {32,  20,  "Q4_1"}; return x; }
    case GGML_TYPE_Q5_0: { TypeInfo x = {32,  22,  "Q5_0"}; return x; }
    case GGML_TYPE_Q5_1: { TypeInfo x = {32,  24,  "Q5_1"}; return x; }
    case GGML_TYPE_Q8_0: { TypeInfo x = {32,  34,  "Q8_0"}; return x; }
    case GGML_TYPE_Q8_1: { TypeInfo x = {32,  36,  "Q8_1"}; return x; }
    case GGML_TYPE_Q2_K: { TypeInfo x = {256, 84,  "Q2_K"}; return x; }
    case GGML_TYPE_Q3_K: { TypeInfo x = {256, 110, "Q3_K"}; return x; }
    case GGML_TYPE_Q4_K: { TypeInfo x = {256, 144, "Q4_K"}; return x; }
    case GGML_TYPE_Q5_K: { TypeInfo x = {256, 176, "Q5_K"}; return x; }
    case GGML_TYPE_Q6_K: { TypeInfo x = {256, 210, "Q6_K"}; return x; }
    case GGML_TYPE_Q8_K: { TypeInfo x = {256, 292, "Q8_K"}; return x; }
    default:             { TypeInfo x = {0,   0,   "?"};    return x; }
    }
}

size_t gguf_type_block(uint32_t t)       { return type_info(t).block; }
size_t gguf_type_block_bytes(uint32_t t) { return type_info(t).bytes; }
const char *gguf_type_name(uint32_t t)   { return type_info(t).name; }

/* ------------------------------------------------------------------ */
/* bounds-checked cursor over the mmap                                 */
/* ------------------------------------------------------------------ */

typedef struct {
    const unsigned char *p;
    const unsigned char *end;
    const char          *err;
} Cur;

static int cur_take(Cur *c, size_t n, const unsigned char **out)
{
    if ((size_t)(c->end - c->p) < n) {
        c->err = "unexpected end of file";
        return -1;
    }
    *out = c->p;
    c->p += n;
    return 0;
}

static int rd_u8 (Cur *c, uint8_t  *v) { const unsigned char *p; if (cur_take(c,1,&p)) return -1; *v = p[0]; return 0; }
static int rd_u16(Cur *c, uint16_t *v) { const unsigned char *p; if (cur_take(c,2,&p)) return -1; memcpy(v,p,2); return 0; }
static int rd_u32(Cur *c, uint32_t *v) { const unsigned char *p; if (cur_take(c,4,&p)) return -1; memcpy(v,p,4); return 0; }
static int rd_u64(Cur *c, uint64_t *v) { const unsigned char *p; if (cur_take(c,8,&p)) return -1; memcpy(v,p,8); return 0; }
static int rd_f32(Cur *c, float    *v) { const unsigned char *p; if (cur_take(c,4,&p)) return -1; memcpy(v,p,4); return 0; }
static int rd_f64(Cur *c, double   *v) { const unsigned char *p; if (cur_take(c,8,&p)) return -1; memcpy(v,p,8); return 0; }

/* GGUF string: uint64 length + raw bytes. Returns an owned NUL-terminated copy,
 * or NULL on error. */
static char *rd_str(Cur *c)
{
    uint64_t n;
    const unsigned char *p;
    char *s;
    if (rd_u64(c, &n) != 0)
        return NULL;
    if (n > (uint64_t)(c->end - c->p)) { c->err = "string overruns file"; return NULL; }
    s = (char *)malloc((size_t)n + 1);
    if (s == NULL) { c->err = "out of memory"; return NULL; }
    if (cur_take(c, (size_t)n, &p) != 0) { free(s); return NULL; }
    memcpy(s, p, (size_t)n);
    s[n] = '\0';
    return s;
}

/* Size in bytes of a single non-array scalar value of the given GGUF type. */
static size_t scalar_size(uint32_t t)
{
    switch (t) {
    case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL: return 1;
    case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: return 2;
    case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: return 4;
    case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: return 8;
    default: return 0; /* STRING/ARRAY are variable */
    }
}

/* Read a scalar value of the given type into the KV (non-array, non-string). */
static int rd_scalar(Cur *c, uint32_t t, GgufKV *kv)
{
    switch (t) {
    case GGUF_TYPE_UINT8:  { uint8_t  v; if (rd_u8(c,&v))  return -1; kv->u = v; kv->i = v; break; }
    case GGUF_TYPE_INT8:   { uint8_t  v; if (rd_u8(c,&v))  return -1; kv->i = (int8_t)v;  kv->u = (uint64_t)kv->i; break; }
    case GGUF_TYPE_UINT16: { uint16_t v; if (rd_u16(c,&v)) return -1; kv->u = v; kv->i = v; break; }
    case GGUF_TYPE_INT16:  { uint16_t v; if (rd_u16(c,&v)) return -1; kv->i = (int16_t)v; kv->u = (uint64_t)kv->i; break; }
    case GGUF_TYPE_UINT32: { uint32_t v; if (rd_u32(c,&v)) return -1; kv->u = v; kv->i = v; break; }
    case GGUF_TYPE_INT32:  { uint32_t v; if (rd_u32(c,&v)) return -1; kv->i = (int32_t)v; kv->u = (uint64_t)kv->i; break; }
    case GGUF_TYPE_FLOAT32:{ float    v; if (rd_f32(c,&v)) return -1; kv->f = v; break; }
    case GGUF_TYPE_BOOL:   { uint8_t  v; if (rd_u8(c,&v))  return -1; kv->u = v ? 1 : 0; kv->i = kv->u; break; }
    case GGUF_TYPE_UINT64: { uint64_t v; if (rd_u64(c,&v)) return -1; kv->u = v; kv->i = (int64_t)v; break; }
    case GGUF_TYPE_INT64:  { uint64_t v; if (rd_u64(c,&v)) return -1; kv->i = (int64_t)v; kv->u = v; break; }
    case GGUF_TYPE_FLOAT64:{ double   v; if (rd_f64(c,&v)) return -1; kv->f = v; break; }
    default: c->err = "unknown scalar type"; return -1;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* metadata parsing                                                    */
/* ------------------------------------------------------------------ */

static int rd_kv(Cur *c, GgufKV *kv)
{
    memset(kv, 0, sizeof(*kv));
    kv->key = rd_str(c);
    if (kv->key == NULL)
        return -1;
    if (rd_u32(c, &kv->type) != 0)
        return -1;

    if (kv->type == GGUF_TYPE_STRING) {
        kv->str = rd_str(c);
        return kv->str ? 0 : -1;
    }
    if (kv->type == GGUF_TYPE_ARRAY) {
        uint64_t i;
        if (rd_u32(c, &kv->arr_type) != 0) return -1;
        if (rd_u64(c, &kv->arr_len)  != 0) return -1;

        if (kv->arr_type == GGUF_TYPE_STRING) {
            kv->arr_strs = (char **)calloc(kv->arr_len ? (size_t)kv->arr_len : 1,
                                           sizeof(char *));
            if (kv->arr_strs == NULL) { c->err = "out of memory"; return -1; }
            for (i = 0; i < kv->arr_len; i++) {
                kv->arr_strs[i] = rd_str(c);
                if (kv->arr_strs[i] == NULL) return -1;
            }
        } else {
            size_t esz = scalar_size(kv->arr_type);
            const unsigned char *p;
            if (esz == 0) { c->err = "bad array element type"; return -1; }
            if (kv->arr_len > (uint64_t)(c->end - c->p) / esz) {
                c->err = "array overruns file"; return -1;
            }
            kv->arr_data = c->p; /* fixed-stride: point into the mmap */
            if (cur_take(c, (size_t)kv->arr_len * esz, &p) != 0) return -1;
        }
        return 0;
    }
    /* plain scalar */
    return rd_scalar(c, kv->type, kv);
}

/* ------------------------------------------------------------------ */
/* open / close                                                        */
/* ------------------------------------------------------------------ */

static void free_kv(GgufKV *kv)
{
    free(kv->key);
    free(kv->str);
    if (kv->arr_strs != NULL) {
        uint64_t i;
        for (i = 0; i < kv->arr_len; i++)
            free(kv->arr_strs[i]);
        free(kv->arr_strs);
    }
}

int gguf_open(const char *path, Gguf *g, const char **err)
{
    int         fd;
    struct stat st;
    Cur         c;
    uint32_t    magic;
    uint64_t    tensor_count, kv_count, i;
    uint64_t    data_off;

    memset(g, 0, sizeof(*g));
    g->alignment = 32;

    fd = open(path, O_RDONLY);
    if (fd < 0) { if (err) *err = "cannot open file"; return -1; }
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        if (err) { *err = "cannot stat file"; }
        close(fd);
        return -1;
    }
    g->map_size = (size_t)st.st_size;
    g->map = mmap(NULL, g->map_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (g->map == MAP_FAILED) { g->map = NULL; if (err) *err = "mmap failed"; return -1; }

    c.p   = (const unsigned char *)g->map;
    c.end = c.p + g->map_size;
    c.err = NULL;

    if (rd_u32(&c, &magic) != 0 || magic != GGUF_MAGIC) {
        if (err) *err = "not a GGUF file (bad magic)";
        gguf_close(g); return -1;
    }
    if (rd_u32(&c, &g->version) != 0) { if (err) *err = c.err; gguf_close(g); return -1; }
    if (g->version < 2 || g->version > 3) {
        if (err) *err = "unsupported GGUF version";
        gguf_close(g); return -1;
    }
    if (rd_u64(&c, &tensor_count) != 0 || rd_u64(&c, &kv_count) != 0) {
        if (err) { *err = c.err; }
        gguf_close(g);
        return -1;
    }

    /* metadata */
    g->kv = (GgufKV *)calloc(kv_count ? (size_t)kv_count : 1, sizeof(GgufKV));
    if (g->kv == NULL) { if (err) *err = "out of memory"; gguf_close(g); return -1; }
    for (i = 0; i < kv_count; i++) {
        if (rd_kv(&c, &g->kv[i]) != 0) {
            g->kv_len = i + 1; /* free the partial one too */
            if (err) *err = c.err ? c.err : "metadata parse error";
            gguf_close(g); return -1;
        }
        g->kv_len = i + 1;
    }
    g->alignment = gguf_u64(g, "general.alignment", 32);
    if (g->alignment == 0) g->alignment = 32;

    /* tensor directory */
    g->tensors = (GgufTensor *)calloc(tensor_count ? (size_t)tensor_count : 1,
                                      sizeof(GgufTensor));
    if (g->tensors == NULL) { if (err) *err = "out of memory"; gguf_close(g); return -1; }
    for (i = 0; i < tensor_count; i++) {
        GgufTensor *t = &g->tensors[i];
        uint32_t    d, nd;
        uint64_t    nelem = 1;
        size_t      block, bbytes;

        t->name = rd_str(&c);
        if (t->name == NULL) { g->tensor_len = i + 1; if (err) *err = c.err; gguf_close(g); return -1; }
        if (rd_u32(&c, &nd) != 0 || nd > GGUF_MAX_DIMS) {
            g->tensor_len = i + 1; if (err) *err = "bad tensor dim count"; gguf_close(g); return -1;
        }
        t->n_dims = nd;
        for (d = 0; d < nd; d++) {
            if (rd_u64(&c, &t->dims[d]) != 0) {
                g->tensor_len = i + 1; if (err) *err = c.err; gguf_close(g); return -1;
            }
            nelem *= t->dims[d];
        }
        if (rd_u32(&c, &t->type) != 0 || rd_u64(&c, &t->offset) != 0) {
            g->tensor_len = i + 1; if (err) *err = c.err; gguf_close(g); return -1;
        }
        block  = gguf_type_block(t->type);
        bbytes = gguf_type_block_bytes(t->type);
        if (block == 0) {
            g->tensor_len = i + 1; if (err) *err = "unknown tensor type"; gguf_close(g); return -1;
        }
        t->nbytes = (nelem / block) * bbytes;
        g->tensor_len = i + 1;
    }

    /* data section starts at the next alignment boundary after the directory */
    data_off = (uint64_t)(c.p - (const unsigned char *)g->map);
    data_off = (data_off + g->alignment - 1) / g->alignment * g->alignment;
    if (data_off > g->map_size) {
        if (err) { *err = "data section past end of file"; }
        gguf_close(g);
        return -1;
    }
    for (i = 0; i < g->tensor_len; i++) {
        GgufTensor *t = &g->tensors[i];
        if (t->offset + t->nbytes > g->map_size - data_off) {
            if (err) { *err = "tensor data overruns file"; }
            gguf_close(g);
            return -1;
        }
        t->data = (const unsigned char *)g->map + data_off + t->offset;
    }

    return 0;
}

void gguf_close(Gguf *g)
{
    size_t i;
    if (g->kv != NULL) {
        for (i = 0; i < g->kv_len; i++)
            free_kv(&g->kv[i]);
        free(g->kv);
    }
    if (g->tensors != NULL) {
        for (i = 0; i < g->tensor_len; i++)
            free(g->tensors[i].name);
        free(g->tensors);
    }
    if (g->map != NULL)
        munmap(g->map, g->map_size);
    memset(g, 0, sizeof(*g));
}

/* ------------------------------------------------------------------ */
/* accessors                                                           */
/* ------------------------------------------------------------------ */

const GgufKV *gguf_find(const Gguf *g, const char *key)
{
    size_t i;
    for (i = 0; i < g->kv_len; i++)
        if (strcmp(g->kv[i].key, key) == 0)
            return &g->kv[i];
    return NULL;
}

const char *gguf_str(const Gguf *g, const char *key, const char *def)
{
    const GgufKV *kv = gguf_find(g, key);
    return (kv != NULL && kv->type == GGUF_TYPE_STRING) ? kv->str : def;
}

uint64_t gguf_u64(const Gguf *g, const char *key, uint64_t def)
{
    const GgufKV *kv = gguf_find(g, key);
    if (kv == NULL || kv->type == GGUF_TYPE_ARRAY || kv->type == GGUF_TYPE_STRING)
        return def;
    if (kv->type == GGUF_TYPE_FLOAT32 || kv->type == GGUF_TYPE_FLOAT64)
        return (uint64_t)kv->f;
    return kv->u;
}

int64_t gguf_i64(const Gguf *g, const char *key, int64_t def)
{
    const GgufKV *kv = gguf_find(g, key);
    if (kv == NULL || kv->type == GGUF_TYPE_ARRAY || kv->type == GGUF_TYPE_STRING)
        return def;
    if (kv->type == GGUF_TYPE_FLOAT32 || kv->type == GGUF_TYPE_FLOAT64)
        return (int64_t)kv->f;
    return kv->i;
}

double gguf_f64(const Gguf *g, const char *key, double def)
{
    const GgufKV *kv = gguf_find(g, key);
    if (kv == NULL || kv->type == GGUF_TYPE_ARRAY || kv->type == GGUF_TYPE_STRING)
        return def;
    if (kv->type == GGUF_TYPE_FLOAT32 || kv->type == GGUF_TYPE_FLOAT64)
        return kv->f;
    return (double)kv->i;
}

uint64_t gguf_arr_len(const Gguf *g, const char *key)
{
    const GgufKV *kv = gguf_find(g, key);
    return (kv != NULL && kv->type == GGUF_TYPE_ARRAY) ? kv->arr_len : 0;
}

const char *gguf_arr_str(const Gguf *g, const char *key, uint64_t i)
{
    const GgufKV *kv = gguf_find(g, key);
    if (kv == NULL || kv->type != GGUF_TYPE_ARRAY ||
        kv->arr_type != GGUF_TYPE_STRING || i >= kv->arr_len)
        return NULL;
    return kv->arr_strs[i];
}

float gguf_arr_f32(const Gguf *g, const char *key, uint64_t i)
{
    const GgufKV *kv = gguf_find(g, key);
    float v = 0.0f;
    if (kv == NULL || kv->type != GGUF_TYPE_ARRAY || i >= kv->arr_len)
        return 0.0f;
    if (kv->arr_type == GGUF_TYPE_FLOAT32)
        memcpy(&v, (const unsigned char *)kv->arr_data + i * 4, 4);
    return v;
}

int32_t gguf_arr_i32(const Gguf *g, const char *key, uint64_t i)
{
    const GgufKV *kv = gguf_find(g, key);
    if (kv == NULL || kv->type != GGUF_TYPE_ARRAY || i >= kv->arr_len)
        return 0;
    if (kv->arr_type == GGUF_TYPE_INT32 || kv->arr_type == GGUF_TYPE_UINT32) {
        int32_t v; memcpy(&v, (const unsigned char *)kv->arr_data + i * 4, 4); return v;
    }
    return 0;
}

const GgufTensor *gguf_tensor(const Gguf *g, const char *name)
{
    size_t i;
    for (i = 0; i < g->tensor_len; i++)
        if (strcmp(g->tensors[i].name, name) == 0)
            return &g->tensors[i];
    return NULL;
}
