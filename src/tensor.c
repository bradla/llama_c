/*
 * tensor.c - dequantization and matrix-vector products.
 * Part of the ansi-ollama port. C99.
 */
#include "tensor.h"

#include <string.h>

float f16_to_f32(uint16_t h)
{
    /* Branchless-ish IEEE half -> single. */
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    float    f;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign; /* +/- zero */
        } else {
            /* subnormal: normalize */
            exp = 127 - 15 + 1;
            while ((mant & 0x400) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FF;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13); /* inf / nan */
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    memcpy(&f, &bits, 4);
    return f;
}

/* Q8_0 block: 1 f16 scale (d) followed by 32 int8 quants. 34 bytes. */
#define Q8_0_BLOCK 32

static void dequant_q8_0(const unsigned char *src, int n, float *out)
{
    int b, j;
    int nb = n / Q8_0_BLOCK;
    for (b = 0; b < nb; b++) {
        const unsigned char *blk = src + (size_t)b * 34;
        uint16_t dh;
        float    d;
        memcpy(&dh, blk, 2);
        d = f16_to_f32(dh);
        for (j = 0; j < Q8_0_BLOCK; j++)
            out[b * Q8_0_BLOCK + j] = d * (float)(int8_t)blk[2 + j];
    }
}

void dequant_row(uint32_t type, const void *src, int n, float *out)
{
    int i;
    switch (type) {
    case GGML_TYPE_F32:
        memcpy(out, src, (size_t)n * sizeof(float));
        break;
    case GGML_TYPE_F16: {
        const uint16_t *h = (const uint16_t *)src;
        for (i = 0; i < n; i++)
            out[i] = f16_to_f32(h[i]);
        break;
    }
    case GGML_TYPE_Q8_0:
        dequant_q8_0((const unsigned char *)src, n, out);
        break;
    default:
        for (i = 0; i < n; i++) out[i] = 0.0f;
        break;
    }
}

/* dot product of a dequantized weight row with x, fused to avoid materializing
 * the whole row. Specialized per type for the hot path. */
static float dot_row(uint32_t type, const unsigned char *row, const float *x, int n)
{
    int   i;
    float acc = 0.0f;

    switch (type) {
    case GGML_TYPE_F32: {
        const float *w = (const float *)row;
        for (i = 0; i < n; i++) acc += w[i] * x[i];
        return acc;
    }
    case GGML_TYPE_F16: {
        const uint16_t *w = (const uint16_t *)row;
        for (i = 0; i < n; i++) acc += f16_to_f32(w[i]) * x[i];
        return acc;
    }
    case GGML_TYPE_Q8_0: {
        int nb = n / Q8_0_BLOCK, b, j;
        for (b = 0; b < nb; b++) {
            const unsigned char *blk = row + (size_t)b * 34;
            uint16_t dh; float d; float bacc = 0.0f;
            memcpy(&dh, blk, 2);
            d = f16_to_f32(dh);
            for (j = 0; j < Q8_0_BLOCK; j++)
                bacc += (float)(int8_t)blk[2 + j] * x[b * Q8_0_BLOCK + j];
            acc += d * bacc;
        }
        return acc;
    }
    default:
        return 0.0f;
    }
}

/* bytes occupied by one logical row of n_in elements of the given type */
static size_t row_stride(uint32_t type, int n_in)
{
    size_t block = gguf_type_block(type);
    size_t bytes = gguf_type_block_bytes(type);
    if (block == 0) return 0;
    return ((size_t)n_in / block) * bytes;
}

int matvec(const GgufTensor *W, const float *x, int n_in, int n_out, float *y)
{
    size_t stride = row_stride(W->type, n_in);
    int    r;
    if (stride == 0)
        return -1;
    if (W->type != GGML_TYPE_F32 && W->type != GGML_TYPE_F16 &&
        W->type != GGML_TYPE_Q8_0)
        return -1;
    for (r = 0; r < n_out; r++) {
        const unsigned char *row = (const unsigned char *)W->data + (size_t)r * stride;
        y[r] = dot_row(W->type, row, x, n_in);
    }
    return 0;
}

int get_row(const GgufTensor *W, int r, int n_in, float *out)
{
    size_t stride = row_stride(W->type, n_in);
    if (stride == 0)
        return -1;
    dequant_row(W->type, (const unsigned char *)W->data + (size_t)r * stride,
                n_in, out);
    return 0;
}
