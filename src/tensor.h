/*
 * tensor.h - the numeric core: dequantization and matrix-vector products.
 *
 * Inference is dominated by y = W x where W is a (often quantized) weight
 * matrix. Rather than expand quantized weights to f32 in RAM (which would
 * multiply an 8-bit model's footprint by 4), we dequantize on the fly inside
 * the matvec, block by block. Supports F32, F16, and Q8_0 weights.
 *
 * Layout: a GGUF weight tensor with dims [n_in, n_out] is row-major with the
 * n_in axis contiguous; logically W is n_out rows of n_in elements each.
 *
 * Part of the ansi-ollama port. C99.
 */
#ifndef OLL_TENSOR_H
#define OLL_TENSOR_H

#include "gguf.h"
#include <stdint.h>

/* Convert one IEEE-754 half to float. */
float f16_to_f32(uint16_t h);

/* Dequantize `n` consecutive elements starting at `src` (of the given GGML
 * type) into `out`. `n` must be a multiple of the type's block size (or, for
 * F32/F16, any value). */
void dequant_row(uint32_t type, const void *src, int n, float *out);

/* y[r] = dot(W_row_r, x) for r in [0, n_out), where x has length n_in.
 * W is a GGUF weight tensor of shape [n_in, n_out]. Returns 0 on success,
 * -1 if the type is unsupported. */
int matvec(const GgufTensor *W, const float *x, int n_in, int n_out, float *y);

/* Copy/dequantize row `r` of an embedding-like tensor [n_in, n_rows] into out
 * (length n_in). Used for token-embedding lookup. */
int get_row(const GgufTensor *W, int r, int n_in, float *out);

#endif /* OLL_TENSOR_H */
