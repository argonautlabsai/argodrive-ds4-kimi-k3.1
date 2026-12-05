/* ds4_ergo_cuda.cu: Amazon Ergo's two matrix-vector products on an NVIDIA card, and the calls into the CUDA runtime
 * that ds4_ergo_cuda_host.c (the engine, plain C) makes through ds4_ergo_cuda.h.
 *
 * A row of the matrix is the work of one warp (32 threads), and both kernels round where ds4_ergo.h's stages round:
 * operands are bfloat16 values held in float32, sums are float32, and the flags say whether the result is rounded
 * to bfloat16 and whether relu(x)^2, rounded again, follows.
 *
 * THE ORDER OF ADDITIONS IS FIXED, so that every run gives the same bits on the same input. Every product-and-add
 * below is one fused operation (fmaf: the product is not rounded before the addition), written out, and the file is
 * built with --fmad=false so that the compiler fuses nothing else.
 *
 *   matvec_bf16, a row of n_in weights (n_in a multiple of 256):
 *     lane l of the warp (l = 0..31) owns the elements 256 c + 8 l + j, for c = 0 .. n_in/256 - 1 and j = 0..7.
 *     It keeps eight sums a[0..7], all starting at +0: a[j] = fma(w[256 c + 8 l + j], x[256 c + 8 l + j], a[j]),
 *     c ascending. Its lane sum is ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7])).
 *     The 32 lane sums v[0..31] are added as a tree, by lane number: v[i] += v[i + 16] for i < 16, then
 *     v[i] += v[i + 8] for i < 8, then v[i] += v[i + 4] for i < 4, then v[i] += v[i + 2] for i < 2, then
 *     v[0] + v[1] is the row's sum.
 *
 *   matvec_mxfp4, a row of n_in weights (n_in a multiple of 1024) in blocks of 32 with one scale byte each:
 *     lane l owns the blocks b = 32 c + l, for c = 0 .. n_in/1024 - 1. In a block it keeps four sums a[0..3] from
 *     +0: a[i mod 4] = fma(t[code of element i], x[32 b + i], a[i mod 4]), i = 0..31 ascending, where t is twice
 *     the E2M1 value (0, 1, 2, 3, 4, 6, 8, 12 and their negatives; code 8 counts as +0, as in ds4_ergo.h). The
 *     block's sum is (a[0] + a[1]) + (a[2] + a[3]); the lane's sum, from +0, is
 *     sum = fma(block sum, scale, sum), c ascending, with scale = 2^(e - 127) * 0.5 as ds4_ergo.h's e8m0() gives
 *     it (e = 0 counts as 2^-127). The 32 lane sums are added by the same tree as above.
 *
 *   matvec_q2 / matvec_q2_tok, the 2-bit variant's types (ds4_ergo_q2.h; n_in a multiple of 1024): a row is
 *     n_in / 32 groups of 32 elements; lane l owns the groups b = 32 c + l, c ascending, and its sum starts at +0.
 *     EGT_IQ2_XXS, group b (block b / 8, its group b % 8): four sums a[0..3] from +0;
 *       a[j mod 4] = fma(v, x[32 b + 8 k + j], a[j mod 4]) for k = 0..3 (the group's grid indices) and j = 0..7
 *       in that order, v = the grid byte j of index k, negated if its sign bit is set (whole numbers 8, 25, 43);
 *       sum = fma((a[0] + a[1]) + (a[2] + a[3]), scale, sum), scale = (d * (2 s + 1)) * 0.125 (exact).
 *     EGT_Q2_K, group b (block b / 8; its two halves of 16 elements, h = 0 then 1, each with its scale byte sc):
 *       sums aq[0..3] and ax[0..3] from +0; for i = 0..15: aq[i mod 4] = fma(q_i, x_i, aq[i mod 4]) and
 *       ax[i mod 4] = ax[i mod 4] + x_i, q_i the element's 2-bit code; sq = (aq[0] + aq[1]) + (aq[2] + aq[3]),
 *       sx likewise; sum = fma(d * (sc & 15), sq, sum); sum = fma(-(dmin * (sc >> 4)), sx, sum) (both products
 *       exact). The 32 lane sums are added by the same tree as above. ds4_ergo_q2.h's q2_row() is this on the CPU.
 *
 *   matvec_q8, the optional 8-bit spine (--spine q8; ds4_ergo_q8.h; n_in a multiple of 1024): Q8_0, codes
 *     [n_out][n_in] int8 and a float16 scale d for each 32 inputs of a row. Lane l owns the blocks b = 32 c + l,
 *     c ascending. In a block it keeps four sums a[0..3] from +0: a[i mod 4] = fma(q[32 b + i], x[32 b + i],
 *     a[i mod 4]), i = 0..31 ascending (the code as a float32 is exact: the byte is made 2^23 + code + 128 and
 *     2^23 + 128 taken off, both exact). The block's sum is (a[0] + a[1]) + (a[2] + a[3]); the lane's sum, from +0,
 *     is sum = fma(block sum, d, sum). The 32 lane sums are added by the same tree as above. ds4_ergo_q8.h's
 *     q8_row() is this on the CPU. Up to EG_MAX_TOK vectors to a launch, the matrix read once for all of them.
 *
 * A row's sum does not depend on what else a launch computes. The bfloat16 kernel takes up to EG_MAX_TOK tokens'
 * vectors at once (the prompt pass); the MXFP4 kernel takes up to EG_MAX_TOK products to a launch and gives a warp
 * four rows, for which it reads the vector once; with several cards a card may be given only some of a matrix's
 * rows. Every row of every token has sums of its own, added in exactly this order, so none of that changes a bit.
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ds4_ergo_cuda.h"
#include "ds4_ergo_q2.h"
#include "ds4_iq2_tables_cuda.inc"

#define ROWS_PER_BLOCK 8        /* warps (rows) to a thread block */

/* float32 rounded to the nearest bfloat16, ties to even, as bf16r() in ds4_ergo.h */
static __device__ __forceinline__ float round_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return f;
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}

static __device__ __forceinline__ float finish(float v, uint32_t flags) {
    if (flags & EG_ROUND) v = round_bf16(v);
    if (flags & EG_RELU2) {
        const float r = v > 0.0f ? v : 0.0f;
        v = round_bf16(r * r);
    }
    return v;
}

/* the warp's 32 lane sums added as the tree described above; every lane ends with the same value */
static __device__ __forceinline__ float warp_sum(float s) {
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    return s;
}

template <int T>
__global__ void matvec_bf16(const uint4 *w, const float *x, float *y, uint32_t n_in, uint32_t n_out, uint32_t flags,
                            uint32_t x_stride, uint32_t y_stride) {
    const uint32_t lane = threadIdx.x & 31u, row = blockIdx.x * ROWS_PER_BLOCK + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const uint32_t chunks = n_in >> 8;
    const uint4 *wr = w + (size_t)row * (n_in >> 3) + lane;     /* 16 bytes: this lane's eight weights of a chunk */
    float a[T][8];
    for (int t = 0; t < T; t++)
        for (int j = 0; j < 8; j++) a[t][j] = 0.0f;
    for (uint32_t c = 0; c < chunks; c++) {
        const uint4 u = wr[(size_t)c * 32];
        const float w0 = __uint_as_float(u.x << 16), w1 = __uint_as_float(u.x & 0xffff0000u);
        const float w2 = __uint_as_float(u.y << 16), w3 = __uint_as_float(u.y & 0xffff0000u);
        const float w4 = __uint_as_float(u.z << 16), w5 = __uint_as_float(u.z & 0xffff0000u);
        const float w6 = __uint_as_float(u.w << 16), w7 = __uint_as_float(u.w & 0xffff0000u);
        for (int t = 0; t < T; t++) {
            const float4 *xp = (const float4 *)(x + (size_t)t * x_stride + (size_t)c * 256 + lane * 8);
            const float4 x0 = xp[0], x1 = xp[1];
            a[t][0] = fmaf(w0, x0.x, a[t][0]);
            a[t][1] = fmaf(w1, x0.y, a[t][1]);
            a[t][2] = fmaf(w2, x0.z, a[t][2]);
            a[t][3] = fmaf(w3, x0.w, a[t][3]);
            a[t][4] = fmaf(w4, x1.x, a[t][4]);
            a[t][5] = fmaf(w5, x1.y, a[t][5]);
            a[t][6] = fmaf(w6, x1.z, a[t][6]);
            a[t][7] = fmaf(w7, x1.w, a[t][7]);
        }
    }
    for (int t = 0; t < T; t++) {
        float s = ((a[t][0] + a[t][4]) + (a[t][1] + a[t][5])) + ((a[t][2] + a[t][6]) + (a[t][3] + a[t][7]));
        s = warp_sum(s);
        if (lane == 0) y[(size_t)t * y_stride + row] = finish(s, flags);
    }
}

/* Testing only (DS4_ERGO_BF16_REVERSE=1, eg_bf16_rev): the same products in another order of additions, the chunks
 * c descending instead of ascending; everything else as matvec_bf16. Exact arithmetic in another order: what that
 * alone does to the model's results is the yardstick for any change of the spine's arithmetic. */
template <int T>
__global__ void matvec_bf16_rev(const uint4 *w, const float *x, float *y, uint32_t n_in, uint32_t n_out, uint32_t flags,
                                uint32_t x_stride, uint32_t y_stride) {
    const uint32_t lane = threadIdx.x & 31u, row = blockIdx.x * ROWS_PER_BLOCK + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const uint32_t chunks = n_in >> 8;
    const uint4 *wr = w + (size_t)row * (n_in >> 3) + lane;
    float a[T][8];
    for (int t = 0; t < T; t++)
        for (int j = 0; j < 8; j++) a[t][j] = 0.0f;
    for (uint32_t cc = 0; cc < chunks; cc++) {
        const uint32_t c = chunks - 1u - cc;
        const uint4 u = wr[(size_t)c * 32];
        const float w0 = __uint_as_float(u.x << 16), w1 = __uint_as_float(u.x & 0xffff0000u);
        const float w2 = __uint_as_float(u.y << 16), w3 = __uint_as_float(u.y & 0xffff0000u);
        const float w4 = __uint_as_float(u.z << 16), w5 = __uint_as_float(u.z & 0xffff0000u);
        const float w6 = __uint_as_float(u.w << 16), w7 = __uint_as_float(u.w & 0xffff0000u);
        for (int t = 0; t < T; t++) {
            const float4 *xp = (const float4 *)(x + (size_t)t * x_stride + (size_t)c * 256 + lane * 8);
            const float4 x0 = xp[0], x1 = xp[1];
            a[t][0] = fmaf(w0, x0.x, a[t][0]);
            a[t][1] = fmaf(w1, x0.y, a[t][1]);
            a[t][2] = fmaf(w2, x0.z, a[t][2]);
            a[t][3] = fmaf(w3, x0.w, a[t][3]);
            a[t][4] = fmaf(w4, x1.x, a[t][4]);
            a[t][5] = fmaf(w5, x1.y, a[t][5]);
            a[t][6] = fmaf(w6, x1.z, a[t][6]);
            a[t][7] = fmaf(w7, x1.w, a[t][7]);
        }
    }
    for (int t = 0; t < T; t++) {
        float s = ((a[t][0] + a[t][4]) + (a[t][1] + a[t][5])) + ((a[t][2] + a[t][6]) + (a[t][3] + a[t][7]));
        s = warp_sum(s);
        if (lane == 0) y[(size_t)t * y_stride + row] = finish(s, flags);
    }
}

/* twice the E2M1 value of a 4-bit code (its upper bits are ignored): ds4_ergo.h's MXFP4_TWICE */
static __device__ __forceinline__ float mxfp4_twice(uint32_t code) {
    const int mag = (int)((0x0c08060403020100ull >> ((code & 7u) * 8u)) & 0xffu);
    return (float)((code & 8u) ? -mag : mag);
}

/* up to EG_MAX_TOK products of the same shape to a launch: product blockIdx.y has its own matrix and vectors */
struct mxfp4_jobs {
    const uint4 *nib[EG_MAX_TOK];
    const uint8_t *scale[EG_MAX_TOK];
    const float *x[EG_MAX_TOK];
    float *y[EG_MAX_TOK];
};

/* A warp computes MXFP4_ROWS rows together: it reads its part of the vector once and uses it for each of them
 * (the vector, read again for every row, was most of the kernel's memory traffic). Every row has sums of its own,
 * added in the order described at the top. */
#define MXFP4_ROWS 4

__global__ void matvec_mxfp4(mxfp4_jobs jobs, uint32_t n_in, uint32_t n_out, uint32_t flags) {
    const uint32_t lane = threadIdx.x & 31u, row0 = (blockIdx.x * ROWS_PER_BLOCK + (threadIdx.x >> 5)) * MXFP4_ROWS;
    if (row0 >= n_out) return;
    const float *x = jobs.x[blockIdx.y];
    float *y = jobs.y[blockIdx.y];
    const uint32_t chunks = n_in >> 10;                         /* the lane's blocks of 32 elements */
    const size_t per_row = n_in >> 5;                           /* a row's blocks: 16 bytes of codes and a scale byte each */
    const uint4 *q = jobs.nib[blockIdx.y] + (size_t)row0 * per_row + lane;
    const uint8_t *sr = jobs.scale[blockIdx.y] + (size_t)row0 * per_row + lane;
    float sum[MXFP4_ROWS];
    for (int r = 0; r < MXFP4_ROWS; r++) sum[r] = 0.0f;
    for (uint32_t c = 0; c < chunks; c++) {
        const float4 *xp = (const float4 *)(x + ((size_t)c * 32 + lane) * 32);
        float4 xv[8];
        for (int j = 0; j < 8; j++) xv[j] = xp[j];
        for (int r = 0; r < MXFP4_ROWS; r++) {
            const uint4 v = q[(size_t)r * per_row + (size_t)c * 32];
            const uint32_t word[4] = {v.x, v.y, v.z, v.w};
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int j = 0; j < 4; j++) {                       /* eight elements: element k of the word is its bits 4k..4k+3 */
                const uint32_t u = word[j];
                const float4 xa = xv[2 * j], xb = xv[2 * j + 1];
                a0 = fmaf(mxfp4_twice(u), xa.x, a0);
                a1 = fmaf(mxfp4_twice(u >> 4), xa.y, a1);
                a2 = fmaf(mxfp4_twice(u >> 8), xa.z, a2);
                a3 = fmaf(mxfp4_twice(u >> 12), xa.w, a3);
                a0 = fmaf(mxfp4_twice(u >> 16), xb.x, a0);
                a1 = fmaf(mxfp4_twice(u >> 20), xb.y, a1);
                a2 = fmaf(mxfp4_twice(u >> 24), xb.z, a2);
                a3 = fmaf(mxfp4_twice(u >> 28), xb.w, a3);
            }
            const uint32_t e = sr[(size_t)r * per_row + (size_t)c * 32];
            const float sc = __uint_as_float(e == 0u ? 0x00400000u : e << 23) * 0.5f;
            sum[r] = fmaf((a0 + a1) + (a2 + a3), sc, sum[r]);
        }
    }
    for (int r = 0; r < MXFP4_ROWS; r++) {
        const float s = warp_sum(sum[r]);
        if (lane == 0) y[row0 + r] = finish(s, flags);
    }
}

/* One matrix, T vectors: a warp still computes MXFP4_ROWS rows; for every 32-element block it reads the rows' codes
 * and scales once and then, vector after vector, the vector's 32 values, adding each (row, vector)'s sums exactly
 * as matvec_mxfp4 adds them. The matrix is read once a launch, not once a vector. */
struct mxfp4_io {
    const float *x[EG_EXPERT_TOK];
    float *y[EG_EXPERT_TOK];
};

template <int T>
__global__ void matvec_mxfp4_tok(const uint4 *nib, const uint8_t *scale, mxfp4_io io, uint32_t n_in, uint32_t n_out, uint32_t flags) {
    const uint32_t lane = threadIdx.x & 31u, row0 = (blockIdx.x * ROWS_PER_BLOCK + (threadIdx.x >> 5)) * MXFP4_ROWS;
    if (row0 >= n_out) return;
    const uint32_t chunks = n_in >> 10;
    const size_t per_row = n_in >> 5;
    const uint4 *q = nib + (size_t)row0 * per_row + lane;
    const uint8_t *sr = scale + (size_t)row0 * per_row + lane;
    float sum[T][MXFP4_ROWS];
    for (int t = 0; t < T; t++)
        for (int r = 0; r < MXFP4_ROWS; r++) sum[t][r] = 0.0f;
    for (uint32_t c = 0; c < chunks; c++) {
        uint4 v[MXFP4_ROWS];
        float sc[MXFP4_ROWS];
        for (int r = 0; r < MXFP4_ROWS; r++) {
            v[r] = q[(size_t)r * per_row + (size_t)c * 32];
            const uint32_t e = sr[(size_t)r * per_row + (size_t)c * 32];
            sc[r] = __uint_as_float(e == 0u ? 0x00400000u : e << 23) * 0.5f;
        }
        for (int t = 0; t < T; t++) {
            const float4 *xp = (const float4 *)(io.x[t] + ((size_t)c * 32 + lane) * 32);
            float4 xv[8];
            for (int j = 0; j < 8; j++) xv[j] = xp[j];
            for (int r = 0; r < MXFP4_ROWS; r++) {
                const uint32_t word[4] = {v[r].x, v[r].y, v[r].z, v[r].w};
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int j = 0; j < 4; j++) {
                    const uint32_t u = word[j];
                    const float4 xa = xv[2 * j], xb = xv[2 * j + 1];
                    a0 = fmaf(mxfp4_twice(u), xa.x, a0);
                    a1 = fmaf(mxfp4_twice(u >> 4), xa.y, a1);
                    a2 = fmaf(mxfp4_twice(u >> 8), xa.z, a2);
                    a3 = fmaf(mxfp4_twice(u >> 12), xa.w, a3);
                    a0 = fmaf(mxfp4_twice(u >> 16), xb.x, a0);
                    a1 = fmaf(mxfp4_twice(u >> 20), xb.y, a1);
                    a2 = fmaf(mxfp4_twice(u >> 24), xb.z, a2);
                    a3 = fmaf(mxfp4_twice(u >> 28), xb.w, a3);
                }
                sum[t][r] = fmaf((a0 + a1) + (a2 + a3), sc[r], sum[t][r]);
            }
        }
    }
    for (int t = 0; t < T; t++)
        for (int r = 0; r < MXFP4_ROWS; r++) {
            const float s = warp_sum(sum[t][r]);
            if (lane == 0) io.y[t][row0 + r] = finish(s, flags);
        }
}


/* ---- the 2-bit variant's products (ds4_ergo_q2.h), in the order described at the top ---- */

struct q2_jobs {
    const uint8_t *w[EG_MAX_TOK];
    const float *x[EG_MAX_TOK];
    float *y[EG_MAX_TOK];
};

static __device__ __forceinline__ float half_f(uint32_t h) { return __half2float(__ushort_as_half((unsigned short)(h & 0xffffu))); }

/* a row's group b: what its 32 elements need besides x */
struct iq2_g { uint32_t g, aux; float scale; };
struct q2k_g { uint32_t q[8]; uint32_t sc2, shift; float d, dmin; };

static __device__ __forceinline__ void q2_load(const uint8_t *row, uint32_t b, iq2_g &o) {
    const uint8_t *blk = row + (size_t)(b >> 3) * Q2_IQ2XXS_BLOCK;
    const uint16_t *q = (const uint16_t *)(blk + 2u + 8u * (b & 7u));
    o.g = (uint32_t)q[0] | ((uint32_t)q[1] << 16);
    o.aux = (uint32_t)q[2] | ((uint32_t)q[3] << 16);
    o.scale = half_f(*(const uint16_t *)blk) * (float)(2u * (o.aux >> 28) + 1u) * 0.125f;
}

static __device__ __forceinline__ void q2_load(const uint8_t *row, uint32_t b, q2k_g &o) {
    const uint8_t *blk = row + (size_t)(b >> 3) * Q2_Q2K_BLOCK;
    const uint32_t ci = b & 7u, hf = ci >> 2, j = ci & 3u;
    const uint32_t *qw = (const uint32_t *)(blk + 16u + 32u * hf);
    for (int i = 0; i < 8; i++) o.q[i] = qw[i];
    o.sc2 = (uint32_t)blk[8u * hf + 2u * j] | ((uint32_t)blk[8u * hf + 2u * j + 1u] << 8);
    o.shift = 2u * j;
    const uint32_t dd = *(const uint32_t *)(blk + 80);
    o.d = half_f(dd);
    o.dmin = half_f(dd >> 16);
}

static __device__ __forceinline__ float iq2_v(uint64_t gv, uint32_t sg, int j) {
    const float m = (float)(uint32_t)((gv >> (8 * j)) & 255u);
    return ((sg >> j) & 1u) ? -m : m;
}

static __device__ __forceinline__ float q2_group(const iq2_g &o, const float4 *xv, const uint64_t *grid, const uint8_t *signs, float sum) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k = 0; k < 4; k++) {
        const uint64_t gv = grid[(o.g >> (8 * k)) & 255u];
        const uint32_t sg = signs[(o.aux >> (7 * k)) & 127u];
        const float4 xa = xv[2 * k], xb = xv[2 * k + 1];
        a0 = fmaf(iq2_v(gv, sg, 0), xa.x, a0);
        a1 = fmaf(iq2_v(gv, sg, 1), xa.y, a1);
        a2 = fmaf(iq2_v(gv, sg, 2), xa.z, a2);
        a3 = fmaf(iq2_v(gv, sg, 3), xa.w, a3);
        a0 = fmaf(iq2_v(gv, sg, 4), xb.x, a0);
        a1 = fmaf(iq2_v(gv, sg, 5), xb.y, a1);
        a2 = fmaf(iq2_v(gv, sg, 6), xb.z, a2);
        a3 = fmaf(iq2_v(gv, sg, 7), xb.w, a3);
    }
    return fmaf((a0 + a1) + (a2 + a3), o.scale, sum);
}

static __device__ __forceinline__ float q2_group(const q2k_g &o, const float4 *xv, const uint64_t *grid, const uint8_t *signs, float sum) {
    (void)grid;
    (void)signs;
    for (int h = 0; h < 2; h++) {
        const uint32_t sc = (o.sc2 >> (8 * h)) & 255u;
        float aq0 = 0.0f, aq1 = 0.0f, aq2 = 0.0f, aq3 = 0.0f, ax0 = 0.0f, ax1 = 0.0f, ax2 = 0.0f, ax3 = 0.0f;
        for (int w = 0; w < 4; w++) {
            const uint32_t word = o.q[4 * h + w] >> o.shift;
            const float4 xx = xv[4 * h + w];
            aq0 = fmaf((float)(word & 3u), xx.x, aq0);
            ax0 = ax0 + xx.x;
            aq1 = fmaf((float)((word >> 8) & 3u), xx.y, aq1);
            ax1 = ax1 + xx.y;
            aq2 = fmaf((float)((word >> 16) & 3u), xx.z, aq2);
            ax2 = ax2 + xx.z;
            aq3 = fmaf((float)((word >> 24) & 3u), xx.w, aq3);
            ax3 = ax3 + xx.w;
        }
        const float sq = (aq0 + aq1) + (aq2 + aq3), sx = (ax0 + ax1) + (ax2 + ax3);
        sum = fmaf(o.d * (float)(sc & 15u), sq, sum);
        sum = fmaf(-(o.dmin * (float)(sc >> 4)), sx, sum);
    }
    return sum;
}

/* the IQ2_XXS tables into the block's shared memory (both types call it: a launch's threads all reach it) */
static __device__ __forceinline__ void q2_tables(uint64_t *grid, uint8_t *signs) {
    for (uint32_t i = threadIdx.x; i < 256u; i += blockDim.x) grid[i] = cuda_iq2xxs_grid[i];
    for (uint32_t i = threadIdx.x; i < 128u; i += blockDim.x) signs[i] = cuda_ksigns_iq2xs[i];
    __syncthreads();
}

/* n products of one type to a launch, product blockIdx.y; a warp computes MXFP4_ROWS rows, reading its part of the
 * vector once for all of them */
template <typename G>
__global__ void matvec_q2(q2_jobs jobs, uint32_t n_in, uint32_t n_out, uint32_t row_bytes, uint32_t flags) {
    __shared__ uint64_t grid[256];
    __shared__ uint8_t signs[128];
    q2_tables(grid, signs);
    const uint32_t lane = threadIdx.x & 31u, row0 = (blockIdx.x * ROWS_PER_BLOCK + (threadIdx.x >> 5)) * MXFP4_ROWS;
    if (row0 >= n_out) return;
    const float *x = jobs.x[blockIdx.y];
    float *y = jobs.y[blockIdx.y];
    const uint8_t *w = jobs.w[blockIdx.y] + (size_t)row0 * row_bytes;
    float sum[MXFP4_ROWS];
    for (int r = 0; r < MXFP4_ROWS; r++) sum[r] = 0.0f;
    for (uint32_t c = 0; c < (n_in >> 10); c++) {
        const uint32_t b = c * 32u + lane;
        const float4 *xp = (const float4 *)(x + (size_t)b * 32);
        float4 xv[8];
        for (int j = 0; j < 8; j++) xv[j] = xp[j];
        for (int r = 0; r < MXFP4_ROWS; r++) {
            G o;
            q2_load(w + (size_t)r * row_bytes, b, o);
            sum[r] = q2_group(o, xv, grid, signs, sum[r]);
        }
    }
    for (int r = 0; r < MXFP4_ROWS; r++) {
        const float s = warp_sum(sum[r]);
        if (lane == 0) y[row0 + r] = finish(s, flags);
    }
}

/* one matrix, T vectors: the rows' groups are read once and used for every vector */
template <typename G, int T>
__global__ void matvec_q2_tok(const uint8_t *wm, mxfp4_io io, uint32_t n_in, uint32_t n_out, uint32_t row_bytes, uint32_t flags) {
    __shared__ uint64_t grid[256];
    __shared__ uint8_t signs[128];
    q2_tables(grid, signs);
    const uint32_t lane = threadIdx.x & 31u, row0 = (blockIdx.x * ROWS_PER_BLOCK + (threadIdx.x >> 5)) * MXFP4_ROWS;
    if (row0 >= n_out) return;
    const uint8_t *w = wm + (size_t)row0 * row_bytes;
    float sum[T][MXFP4_ROWS];
    for (int t = 0; t < T; t++)
        for (int r = 0; r < MXFP4_ROWS; r++) sum[t][r] = 0.0f;
    for (uint32_t c = 0; c < (n_in >> 10); c++) {
        const uint32_t b = c * 32u + lane;
        G o[MXFP4_ROWS];
        for (int r = 0; r < MXFP4_ROWS; r++) q2_load(w + (size_t)r * row_bytes, b, o[r]);
        for (int t = 0; t < T; t++) {
            const float4 *xp = (const float4 *)(io.x[t] + (size_t)b * 32);
            float4 xv[8];
            for (int j = 0; j < 8; j++) xv[j] = xp[j];
            for (int r = 0; r < MXFP4_ROWS; r++) sum[t][r] = q2_group(o[r], xv, grid, signs, sum[t][r]);
        }
    }
    for (int t = 0; t < T; t++)
        for (int r = 0; r < MXFP4_ROWS; r++) {
            const float s = warp_sum(sum[t][r]);
            if (lane == 0) io.y[t][row0 + r] = finish(s, flags);
        }
}

/* ---- the optional 8-bit spine (ds4_ergo_q8.h), in the order described at the top ----
 * A warp computes Q8_ROWS rows; for every block of 32 inputs it reads the rows' codes and scales once and then, vector
 * after vector, the vector's 32 values, adding each (row, vector)'s sums in the documented order. Q8_WARPS warps to a
 * thread block, so that a matrix of a few thousand rows still spreads over every multiprocessor. */
#define Q8_ROWS 4
#define Q8_WARPS 4

/* code k (0..3) of a word whose bytes were given + 128 (^ 0x80): 0x4B0000bb is 2^23 + bb, exactly; less 2^23 + 128 */
static __device__ __forceinline__ float q8_code(uint32_t biased, uint32_t sel) {
    return __uint_as_float(__byte_perm(biased, 0x4B000000u, sel)) - 8388736.0f;
}

template <int T>
__global__ void matvec_q8(const uint4 *q, const uint16_t *sc, const float *x, float *y, uint32_t n_in, uint32_t n_out,
                          uint32_t flags, uint32_t x_stride, uint32_t y_stride) {
    const uint32_t lane = threadIdx.x & 31u, row0 = (blockIdx.x * Q8_WARPS + (threadIdx.x >> 5)) * Q8_ROWS;
    if (row0 >= n_out) return;
    const uint32_t chunks = n_in >> 10;
    const size_t row_q = n_in >> 4, row_s = n_in >> 5;          /* a row's codes in 16-byte units; its scales */
    const uint4 *qr = q + (size_t)row0 * row_q + 2u * lane;     /* block b = 32 c + lane: its 32 codes, two uint4 */
    const uint16_t *sr = sc + (size_t)row0 * row_s + lane;
    float sum[T][Q8_ROWS];
    for (int t = 0; t < T; t++)
        for (int r = 0; r < Q8_ROWS; r++) sum[t][r] = 0.0f;
    for (uint32_t c = 0; c < chunks; c++) {
        uint4 v[Q8_ROWS][2];
        float d[Q8_ROWS];
        for (int r = 0; r < Q8_ROWS; r++) {
            v[r][0] = qr[(size_t)r * row_q + (size_t)c * 64];
            v[r][1] = qr[(size_t)r * row_q + (size_t)c * 64 + 1];
            d[r] = __half2float(__ushort_as_half(sr[(size_t)r * row_s + (size_t)c * 32]));
        }
        for (int t = 0; t < T; t++) {
            const float4 *xp = (const float4 *)(x + (size_t)t * x_stride + ((size_t)c * 32 + lane) * 32);
            float4 xv[8];
            for (int j = 0; j < 8; j++) xv[j] = xp[j];
            for (int r = 0; r < Q8_ROWS; r++) {
                const uint32_t word[8] = {v[r][0].x, v[r][0].y, v[r][0].z, v[r][0].w, v[r][1].x, v[r][1].y, v[r][1].z, v[r][1].w};
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int j = 0; j < 8; j++) {                   /* elements 4 j .. 4 j + 3: the word's bytes 0..3 */
                    const uint32_t u = word[j] ^ 0x80808080u;
                    const float4 xx = xv[j];
                    a0 = fmaf(q8_code(u, 0x7650u), xx.x, a0);
                    a1 = fmaf(q8_code(u, 0x7651u), xx.y, a1);
                    a2 = fmaf(q8_code(u, 0x7652u), xx.z, a2);
                    a3 = fmaf(q8_code(u, 0x7653u), xx.w, a3);
                }
                sum[t][r] = fmaf((a0 + a1) + (a2 + a3), d[r], sum[t][r]);
            }
        }
    }
    for (int t = 0; t < T; t++)
        for (int r = 0; r < Q8_ROWS; r++) {
            const float s = warp_sum(sum[t][r]);
            if (lane == 0) y[(size_t)t * y_stride + row0 + r] = finish(s, flags);
        }
}

__global__ void transpose_u16(uint16_t *dst, const uint16_t *src, uint32_t n_in, uint32_t n_out, uint32_t row0, uint32_t rows) {
    const size_t at = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (size_t)n_in * rows) return;
    dst[at] = src[(at % n_in) * n_out + row0 + at / n_in];
}

/* ---- the model's attention over its cached keys and values (the engine's --attn card) ----
 *
 * The two loops of ds4_ergo.h's attn_heads that take the time, in that function's own order of operations, so that
 * the result has the same bits as on the host; the step between them (the largest score, exp, the sum, the
 * division: attn_weights) stays on the host, where its exp is the host's.
 *   attn_scores: for token t of a batch (position pos0 + t), query head h, and every key j of the positions it
 *     attends to (first .. its own): s = 0; s = s + q[d] * k[d] for d = 0..127 in order, each a product rounded
 *     and then a sum rounded (never fused); the score is s * scaling.
 *   attn_blend: out[d] = 0; out[d] = out[d] + w[j] * v[j][d] for the keys j in order, never fused; then rounded to
 *     bfloat16.
 * Keys and values are the layer's cache on the card, bfloat16 (what the host's float32 cache holds is bfloat16
 * values). A token attends to the positions first .. pos: every one, or with a window the last `window`. */
struct attn_args {
    const uint16_t *K, *V;      /* [position][8][128] */
    const float *q;             /* [token][64][128] */
    float *w;                   /* [token * 64 + head][stride]: the scores out, later the weights in */
    float *out;                 /* [token][64][128] */
    int pos0, window, stride;
    float scaling;
};

__global__ void attn_scores(attn_args a) {
    const int tid = threadIdx.x, head = blockIdx.x, t = blockIdx.y, g = head >> 3;
    const int pos = a.pos0 + t, first = a.window && pos >= a.window ? pos - a.window + 1 : 0, n = pos - first + 1;
    const float *q = a.q + ((size_t)t * 64 + head) * 128;
    float *w = a.w + ((size_t)t * 64 + head) * a.stride;
    for (int j = tid; j < n; j += 256) {
        const uint16_t *k = a.K + ((size_t)(first + j) * 8 + g) * 128;
        float s = 0.0f;
        for (int d = 0; d < 128; d++) s = __fadd_rn(s, __fmul_rn(q[d], __uint_as_float((uint32_t)k[d] << 16)));
        w[j] = __fmul_rn(s, a.scaling);
    }
}

__global__ void attn_blend(attn_args a) {
    const int d = threadIdx.x, head = blockIdx.x, t = blockIdx.y, g = head >> 3;
    const int pos = a.pos0 + t, first = a.window && pos >= a.window ? pos - a.window + 1 : 0, n = pos - first + 1;
    const float *w = a.w + ((size_t)t * 64 + head) * a.stride;
    const uint16_t *v = a.V + ((size_t)first * 8 + g) * 128 + d;
    float acc = 0.0f;
    for (int j = 0; j < n; j++) acc = __fadd_rn(acc, __fmul_rn(w[j], __uint_as_float((uint32_t)v[(size_t)j * 1024] << 16)));
    a.out[((size_t)t * 64 + head) * 128 + d] = round_bf16(acc);
}

/* ---- the drafter's own kernels (ds4_ergo_dspark.h) ----
 *
 * dspark_attention: the drafter's attention for a block of rows. Row r is at position p + r; query head h reads
 * key/value head h / 8. Its keys are the context positions lo .. p - 1 (lo = max(0, p + r - (window - 1)), from the
 * layer's stored keys and values, bfloat16) and then the block's own rows 0 .. r. One thread block computes one
 * (row, head), in this fixed order:
 *   score of key j: s = fma(q[d], key[d], s) for d = 0..127 from +0, then s * (1 / sqrt(128));
 *   m = the largest score;  e_j = expf(s_j - m);
 *   the sum of the e_j: thread t adds those of the keys j = t, t + 256, ... in rising order, and the 256 threads'
 *   sums are added as a tree (t with t + 128, then t with t + 64, ... t with t + 1);
 *   p_j = e_j / sum;  out[d] = fma(p_j, value_j[d], out[d]) for j rising from +0, rounded to bfloat16. */
struct dspark_attn {
    const uint16_t *K, *V;      /* the layer's context: [position][8][128] bfloat16 */
    const float *q, *k, *v;     /* the block's rows: q [row][64][128], k and v [row][8][128] */
    float *scores;              /* [row * 64 + head][max_keys] */
    float *out;                 /* [row][64][128] */
    int p, window, max_keys;
};

__global__ void dspark_attention(dspark_attn a) {
    __shared__ float red[256];
    const int tid = threadIdx.x, head = blockIdx.x, row = blockIdx.y, g = head >> 3;
    const int pos = a.p + row;
    const int lo = pos - (a.window - 1) > 0 ? pos - (a.window - 1) : 0;
    const int n_c = a.p > lo ? a.p - lo : 0;                    /* context keys */
    const int n_keys = n_c + row + 1;
    float *sc = a.scores + (size_t)(row * 64 + head) * a.max_keys;
    const float *qv = a.q + (size_t)(row * 64 + head) * 128;
    float best = -INFINITY;
    for (int j = tid; j < n_keys; j += 256) {
        float s = 0.0f;
        if (j < n_c) {
            const uint16_t *kk = a.K + ((size_t)(lo + j) * 8 + g) * 128;
            for (int d = 0; d < 128; d++) s = fmaf(qv[d], __uint_as_float((uint32_t)kk[d] << 16), s);
        } else {
            const float *kk = a.k + ((size_t)(j - n_c) * 8 + g) * 128;
            for (int d = 0; d < 128; d++) s = fmaf(qv[d], kk[d], s);
        }
        s *= 0.088388347648318440550f;                          /* 1 / sqrt(128) */
        sc[j] = s;
        if (s > best) best = s;
    }
    red[tid] = best;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && red[tid + s] > red[tid]) red[tid] = red[tid + s];
        __syncthreads();
    }
    const float m = red[0];
    __syncthreads();
    float part = 0.0f;
    for (int j = tid; j < n_keys; j += 256) {
        const float e = expf(sc[j] - m);
        sc[j] = e;
        part += e;
    }
    red[tid] = part;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) red[tid] = red[tid] + red[tid + s];
        __syncthreads();
    }
    const float total = red[0];
    for (int j = tid; j < n_keys; j += 256) sc[j] = sc[j] / total;
    __syncthreads();
    if (tid < 128) {
        float acc = 0.0f;
        for (int j = 0; j < n_keys; j++) {
            const float value = j < n_c ? __uint_as_float((uint32_t)a.V[((size_t)(lo + j) * 8 + g) * 128 + tid] << 16)
                                        : a.v[((size_t)(j - n_c) * 8 + g) * 128 + tid];
            acc = fmaf(sc[j], value, acc);
        }
        a.out[(size_t)(row * 64 + head) * 128 + tid] = round_bf16(acc);
    }
}

/* out = bf16(bf16(silu(gate)) * up), silu(x) = x / (1 + exp(-x)) in double before the first rounding */
__global__ void dspark_silu_mul(const float *gate, const float *up, float *out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double x = (double)gate[i];
    const float act = round_bf16((float)(x / (1.0 + exp(-x))));
    out[i] = round_bf16(act * up[i]);
}

/* One step of the drafter's walk: the largest of bf16(base[i] + bias[i]) over the vocabulary and the lowest id that
 * has it. Thread block b looks at the ids 1024 b .. 1024 b + 1023 and writes its own best to out[2 b] (the value) and
 * out[2 b + 1] (the id, as a float: ids are below 2^24); the caller takes the best of the blocks the same way. */
__global__ void dspark_step_best(const float *base, const float *bias, float *out, uint32_t n) {
    __shared__ float val[256];
    __shared__ uint32_t idx[256];
    const uint32_t tid = threadIdx.x, first = blockIdx.x * 1024u + tid * 4u;
    float best = -INFINITY;
    uint32_t at = first;
    for (uint32_t i = first; i < first + 4u && i < n; i++) {
        const float s = round_bf16(base[i] + bias[i]);
        if (s > best) { best = s; at = i; }
    }
    val[tid] = best;
    idx[tid] = at;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (tid < s && (val[tid + s] > val[tid] || (val[tid + s] == val[tid] && idx[tid + s] < idx[tid]))) {
            val[tid] = val[tid + s];
            idx[tid] = idx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[2 * blockIdx.x] = val[0];
        out[2 * blockIdx.x + 1] = (float)idx[0];
    }
}

/* ---- the runtime ---- */

struct eg_dev {
    int id;
    cudaStream_t work, up, down;
    cudaEvent_t mark, up_mark;
    char name[160];
};

static void fail(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "ds4-ergo: CUDA: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(1);
}

#define CK(d, call) do { const cudaError_t e_ = (call); if (e_ != cudaSuccess) fail("card %d: %s: %s", (d)->id, #call, cudaGetErrorString(e_)); } while (0)
#define ON(d) do { const cudaError_t e_ = cudaSetDevice((d)->id); if (e_ != cudaSuccess) fail("card %d: %s", (d)->id, cudaGetErrorString(e_)); } while (0)

extern "C" int eg_count(void) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}

extern "C" eg_dev *eg_open(int gpu) {
    eg_dev *d = (eg_dev *)calloc(1, sizeof(eg_dev));
    if (!d) fail("out of memory");
    d->id = gpu;
    if (gpu < 0 || gpu >= eg_count()) fail("there is no card %d (%d found)", gpu, eg_count());
    ON(d);
    cudaDeviceProp p;
    CK(d, cudaGetDeviceProperties(&p, gpu));
    snprintf(d->name, sizeof(d->name), "%.150s", p.name);
    if (p.warpSize != 32) fail("card %d runs %d threads a warp; the kernels are written for 32", gpu, p.warpSize);
    CK(d, cudaStreamCreateWithFlags(&d->work, cudaStreamNonBlocking));
    CK(d, cudaStreamCreateWithFlags(&d->up, cudaStreamNonBlocking));
    CK(d, cudaStreamCreateWithFlags(&d->down, cudaStreamNonBlocking));
    CK(d, cudaEventCreateWithFlags(&d->mark, cudaEventDisableTiming));
    CK(d, cudaEventCreateWithFlags(&d->up_mark, cudaEventDisableTiming));
    return d;
}

extern "C" const char *eg_name(const eg_dev *d) { return d->name; }

extern "C" void eg_memory(eg_dev *d, size_t *free_bytes, size_t *total_bytes) {
    ON(d);
    CK(d, cudaMemGetInfo(free_bytes, total_bytes));
}

extern "C" void *eg_alloc(eg_dev *d, size_t bytes) {
    void *p = NULL;
    ON(d);
    if (cudaMalloc(&p, bytes) != cudaSuccess) { cudaGetLastError(); return NULL; }
    return p;
}

extern "C" void eg_free(eg_dev *d, void *p) {
    ON(d);
    CK(d, cudaFree(p));
}

extern "C" void *eg_host_alloc(size_t bytes) {
    void *p = NULL;
    const cudaError_t e = cudaHostAlloc(&p, bytes, cudaHostAllocPortable);
    if (e != cudaSuccess) fail("%zu bytes of page-locked host memory: %s", bytes, cudaGetErrorString(e));
    return p;
}

extern "C" void eg_host_free(void *p) { cudaFreeHost(p); }

extern "C" void eg_put(eg_dev *d, void *dst, const void *host_src, size_t bytes) {
    ON(d);
    CK(d, cudaMemcpyAsync(dst, host_src, bytes, cudaMemcpyHostToDevice, d->work));
}

extern "C" void eg_get(eg_dev *d, void *host_dst, const void *src, size_t bytes) {
    ON(d);
    CK(d, cudaMemcpyAsync(host_dst, src, bytes, cudaMemcpyDeviceToHost, d->work));
}

extern "C" void eg_mark(eg_dev *d) {
    ON(d);
    CK(d, cudaEventRecord(d->mark, d->work));
}

extern "C" void eg_wait_mark(eg_dev *d) {
    ON(d);
    CK(d, cudaEventSynchronize(d->mark));
}

extern "C" void eg_wait(eg_dev *d) {
    ON(d);
    CK(d, cudaStreamSynchronize(d->work));
}

extern "C" void eg_up_put(eg_dev *d, void *dst, const void *host_src, size_t bytes) {
    ON(d);
    CK(d, cudaMemcpyAsync(dst, host_src, bytes, cudaMemcpyHostToDevice, d->up));
}

extern "C" void eg_down_get(eg_dev *d, void *host_dst, const void *src, size_t bytes) {
    ON(d);
    CK(d, cudaMemcpyAsync(host_dst, src, bytes, cudaMemcpyDeviceToHost, d->down));
}

extern "C" void eg_down_wait(eg_dev *d) {
    ON(d);
    CK(d, cudaStreamSynchronize(d->down));
}

/* returns when the copies given so far are done (others may be given meanwhile, by other threads); one waiter a card */
extern "C" void eg_up_wait(eg_dev *d) {
    ON(d);
    CK(d, cudaEventRecord(d->up_mark, d->up));
    CK(d, cudaEventSynchronize(d->up_mark));
}

extern "C" void eg_bf16(eg_dev *d, const void *w, const float *x, float *y, uint32_t n_out, uint32_t n_in, uint32_t flags,
                        int n_tok, uint32_t x_stride, uint32_t y_stride) {
    if ((n_in & 255u) || n_tok < 1 || n_tok > EG_MAX_TOK || (x_stride & 3u) || ((uintptr_t)w & 15u) || ((uintptr_t)x & 15u))
        fail("eg_bf16: %u inputs, %d tokens, stride %u or an address not on 16 bytes", n_in, n_tok, x_stride);
    const dim3 grid((n_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), block(ROWS_PER_BLOCK * 32);
    const uint4 *wp = (const uint4 *)w;
    ON(d);
    switch (n_tok) {
    case 1: matvec_bf16<1><<<grid, block, 0, d->work>>>(wp, x, y, n_in, n_out, flags, x_stride, y_stride); break;
    case 2: matvec_bf16<2><<<grid, block, 0, d->work>>>(wp, x, y, n_in, n_out, flags, x_stride, y_stride); break;
    case 3: matvec_bf16<3><<<grid, block, 0, d->work>>>(wp, x, y, n_in, n_out, flags, x_stride, y_stride); break;
    case 4: matvec_bf16<4><<<grid, block, 0, d->work>>>(wp, x, y, n_in, n_out, flags, x_stride, y_stride); break;
    case 5: matvec_bf16<5><<<grid, block, 0, d->work>>>(wp, x, y, n_in, n_out, flags, x_stride, y_stride); break;
    case 6: matvec_bf16<6><<<grid, block, 0, d->work>>>(wp, x, y, n_in, n_out, flags, x_stride, y_stride); break;
    case 7: matvec_bf16<7><<<grid, block, 0, d->work>>>(wp, x, y, n_in, n_out, flags, x_stride, y_stride); break;
    case 8: matvec_bf16<8><<<grid, block, 0, d->work>>>(wp, x, y, n_in, n_out, flags, x_stride, y_stride); break;
    default: matvec_bf16<9><<<grid, block, 0, d->work>>>(wp, x, y, n_in, n_out, flags, x_stride, y_stride); break;
    }
    CK(d, cudaGetLastError());
}

extern "C" void eg_bf16_rev(eg_dev *d, const void *w, const float *x, float *y, uint32_t n_out, uint32_t n_in, uint32_t flags,
                            int n_tok, uint32_t x_stride, uint32_t y_stride) {
    if ((n_in & 255u) || n_tok < 1 || n_tok > EG_MAX_TOK || (x_stride & 3u) || ((uintptr_t)w & 15u) || ((uintptr_t)x & 15u))
        fail("eg_bf16_rev: %u inputs, %d tokens, stride %u or an address not on 16 bytes", n_in, n_tok, x_stride);
    const dim3 grid((n_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), block(ROWS_PER_BLOCK * 32);
    const uint4 *wp = (const uint4 *)w;
    ON(d);
#define REVLAUNCH(T) case T: matvec_bf16_rev<T><<<grid, block, 0, d->work>>>(wp, x, y, n_in, n_out, flags, x_stride, y_stride); break
    switch (n_tok) {
        REVLAUNCH(1); REVLAUNCH(2); REVLAUNCH(3); REVLAUNCH(4); REVLAUNCH(5); REVLAUNCH(6); REVLAUNCH(7); REVLAUNCH(8); REVLAUNCH(9);
    }
#undef REVLAUNCH
    CK(d, cudaGetLastError());
}

extern "C" void eg_mxfp4(eg_dev *d, int n, const void *const *nib, const void *const *scale, const float *const *x,
                         float *const *y, uint32_t n_out, uint32_t n_in, uint32_t flags) {
    mxfp4_jobs jobs;
    if ((n_in & 1023u) || (n_out % MXFP4_ROWS) || n < 1 || n > EG_MAX_TOK) fail("eg_mxfp4: %u inputs, %u outputs, %d products", n_in, n_out, n);
    memset(&jobs, 0, sizeof(jobs));
    for (int i = 0; i < n; i++) {
        if (((uintptr_t)nib[i] & 15u) || ((uintptr_t)x[i] & 15u)) fail("eg_mxfp4: an address not on 16 bytes");
        jobs.nib[i] = (const uint4 *)nib[i];
        jobs.scale[i] = (const uint8_t *)scale[i];
        jobs.x[i] = x[i];
        jobs.y[i] = y[i];
    }
    const unsigned rows_per_block = ROWS_PER_BLOCK * MXFP4_ROWS;
    const dim3 grid((n_out + rows_per_block - 1) / rows_per_block, (unsigned)n), block(ROWS_PER_BLOCK * 32);
    ON(d);
    matvec_mxfp4<<<grid, block, 0, d->work>>>(jobs, n_in, n_out, flags);
    CK(d, cudaGetLastError());
}

extern "C" void eg_q8(eg_dev *d, const void *q, const void *scale, const float *x, float *y, uint32_t n_out, uint32_t n_in,
                      uint32_t flags, int n_tok, uint32_t x_stride, uint32_t y_stride) {
    if ((n_in & 1023u) || (n_out % Q8_ROWS) || !n_out || n_tok < 1 || n_tok > EG_MAX_TOK || (x_stride & 3u) || ((uintptr_t)q & 15u) ||
        ((uintptr_t)scale & 1u) || ((uintptr_t)x & 15u))
        fail("eg_q8: %u inputs, %u outputs, %d tokens, stride %u or an address not aligned", n_in, n_out, n_tok, x_stride);
    const unsigned rows_per_block = Q8_WARPS * Q8_ROWS;
    const dim3 grid((n_out + rows_per_block - 1) / rows_per_block), block(Q8_WARPS * 32);
    const uint4 *qp = (const uint4 *)q;
    const uint16_t *sp = (const uint16_t *)scale;
    ON(d);
#define Q8LAUNCH(T) case T: matvec_q8<T><<<grid, block, 0, d->work>>>(qp, sp, x, y, n_in, n_out, flags, x_stride, y_stride); break
    switch (n_tok) {
        Q8LAUNCH(1); Q8LAUNCH(2); Q8LAUNCH(3); Q8LAUNCH(4); Q8LAUNCH(5); Q8LAUNCH(6); Q8LAUNCH(7); Q8LAUNCH(8); Q8LAUNCH(9);
    }
#undef Q8LAUNCH
    CK(d, cudaGetLastError());
}

extern "C" void eg_transpose_u16(eg_dev *d, void *dst, const void *src, uint32_t n_in, uint32_t n_out, uint32_t row0, uint32_t rows) {
    const size_t n = (size_t)n_in * rows;
    const dim3 grid((unsigned)((n + 255) / 256)), block(256);
    if (row0 + rows > n_out || !rows) fail("eg_transpose_u16: rows %u and on, %u of them, of %u", row0, rows, n_out);
    ON(d);
    transpose_u16<<<grid, block, 0, d->work>>>((uint16_t *)dst, (const uint16_t *)src, n_in, n_out, row0, rows);
    CK(d, cudaGetLastError());
}

extern "C" void eg_dspark_attention(eg_dev *d, const void *K, const void *V, const float *q, const float *k, const float *v,
                                    float *scores, float *out, int p, int n_rows, int window, int max_keys) {
    dspark_attn a;
    a.K = (const uint16_t *)K;
    a.V = (const uint16_t *)V;
    a.q = q;
    a.k = k;
    a.v = v;
    a.scores = scores;
    a.out = out;
    a.p = p;
    a.window = window;
    a.max_keys = max_keys;
    if (n_rows < 1 || p < 0 || window < 1) fail("eg_dspark_attention: %d rows at position %d", n_rows, p);
    ON(d);
    dspark_attention<<<dim3(64, (unsigned)n_rows), 256, 0, d->work>>>(a);
    CK(d, cudaGetLastError());
}

extern "C" void eg_dspark_silu_mul(eg_dev *d, const float *gate, const float *up, float *out, uint32_t n) {
    ON(d);
    dspark_silu_mul<<<(n + 255) / 256, 256, 0, d->work>>>(gate, up, out, n);
    CK(d, cudaGetLastError());
}

extern "C" void eg_dspark_step_best(eg_dev *d, const float *base, const float *bias, float *out, uint32_t n) {
    ON(d);
    dspark_step_best<<<(n + 1023) / 1024, 256, 0, d->work>>>(base, bias, out, n);
    CK(d, cudaGetLastError());
}

extern "C" void eg_attn(eg_dev *d, int blend, const void *K, const void *V, const float *q, float *w, float *out, int pos0, int n_tok,
                        int window, int stride, float scaling) {
    attn_args a;
    a.K = (const uint16_t *)K;
    a.V = (const uint16_t *)V;
    a.q = q;
    a.w = w;
    a.out = out;
    a.pos0 = pos0;
    a.window = window;
    a.stride = stride;
    a.scaling = scaling;
    if (n_tok < 1 || pos0 < 0 || stride < 1) fail("eg_attn: %d tokens from position %d", n_tok, pos0);
    ON(d);
    if (blend) attn_blend<<<dim3(64, (unsigned)n_tok), 128, 0, d->work>>>(a);
    else attn_scores<<<dim3(64, (unsigned)n_tok), 256, 0, d->work>>>(a);
    CK(d, cudaGetLastError());
}

extern "C" void eg_mxfp4_tok(eg_dev *d, const void *nib, const void *scale, int n_tok, const float *const *x, float *const *y,
                             uint32_t n_out, uint32_t n_in, uint32_t flags) {
    mxfp4_io io;
    if ((n_in & 1023u) || (n_out % MXFP4_ROWS) || n_tok < 1 || n_tok > EG_EXPERT_TOK || ((uintptr_t)nib & 15u))
        fail("eg_mxfp4_tok: %u inputs, %u outputs, %d vectors", n_in, n_out, n_tok);
    memset(&io, 0, sizeof(io));
    for (int i = 0; i < n_tok; i++) {
        if ((uintptr_t)x[i] & 15u) fail("eg_mxfp4_tok: an address not on 16 bytes");
        io.x[i] = x[i];
        io.y[i] = y[i];
    }
    const unsigned rows_per_block = ROWS_PER_BLOCK * MXFP4_ROWS;
    const dim3 grid((n_out + rows_per_block - 1) / rows_per_block), block(ROWS_PER_BLOCK * 32);
    const uint4 *np = (const uint4 *)nib;
    const uint8_t *sp = (const uint8_t *)scale;
    ON(d);
#define LAUNCH(T) case T: matvec_mxfp4_tok<T><<<grid, block, 0, d->work>>>(np, sp, io, n_in, n_out, flags); break
    switch (n_tok) {
        LAUNCH(1); LAUNCH(2); LAUNCH(3); LAUNCH(4); LAUNCH(5); LAUNCH(6); LAUNCH(7); LAUNCH(8);
        LAUNCH(9); LAUNCH(10); LAUNCH(11); LAUNCH(12); LAUNCH(13); LAUNCH(14); LAUNCH(15); LAUNCH(16);
    }
#undef LAUNCH
    CK(d, cudaGetLastError());
}

extern "C" void eg_q2(eg_dev *d, int type, int n, const void *const *w, const float *const *x, float *const *y, uint32_t n_out,
                      uint32_t n_in, uint32_t flags) {
    q2_jobs jobs;
    if ((n_in & 1023u) || (n_out % MXFP4_ROWS) || n < 1 || n > EG_MAX_TOK || (type != EGT_IQ2_XXS && type != EGT_Q2_K))
        fail("eg_q2: type %d, %u inputs, %u outputs, %d products", type, n_in, n_out, n);
    memset(&jobs, 0, sizeof(jobs));
    for (int i = 0; i < n; i++) {
        if (((uintptr_t)w[i] & 15u) || ((uintptr_t)x[i] & 15u)) fail("eg_q2: an address not on 16 bytes");
        jobs.w[i] = (const uint8_t *)w[i];
        jobs.x[i] = x[i];
        jobs.y[i] = y[i];
    }
    const uint32_t row_bytes = (uint32_t)egt_row_bytes(type, n_in);
    const unsigned rows_per_block = ROWS_PER_BLOCK * MXFP4_ROWS;
    const dim3 grid((n_out + rows_per_block - 1) / rows_per_block, (unsigned)n), block(ROWS_PER_BLOCK * 32);
    ON(d);
    if (type == EGT_IQ2_XXS) matvec_q2<iq2_g><<<grid, block, 0, d->work>>>(jobs, n_in, n_out, row_bytes, flags);
    else matvec_q2<q2k_g><<<grid, block, 0, d->work>>>(jobs, n_in, n_out, row_bytes, flags);
    CK(d, cudaGetLastError());
}

extern "C" void eg_q2_tok(eg_dev *d, int type, const void *w, int n_tok, const float *const *x, float *const *y, uint32_t n_out,
                          uint32_t n_in, uint32_t flags) {
    mxfp4_io io;
    if ((n_in & 1023u) || (n_out % MXFP4_ROWS) || n_tok < 1 || n_tok > EG_EXPERT_TOK || ((uintptr_t)w & 15u) ||
        (type != EGT_IQ2_XXS && type != EGT_Q2_K))
        fail("eg_q2_tok: type %d, %u inputs, %u outputs, %d vectors", type, n_in, n_out, n_tok);
    memset(&io, 0, sizeof(io));
    for (int i = 0; i < n_tok; i++) {
        if ((uintptr_t)x[i] & 15u) fail("eg_q2_tok: an address not on 16 bytes");
        io.x[i] = x[i];
        io.y[i] = y[i];
    }
    const uint32_t row_bytes = (uint32_t)egt_row_bytes(type, n_in);
    const unsigned rows_per_block = ROWS_PER_BLOCK * MXFP4_ROWS;
    const dim3 grid((n_out + rows_per_block - 1) / rows_per_block), block(ROWS_PER_BLOCK * 32);
    const uint8_t *wp = (const uint8_t *)w;
    ON(d);
#define Q2LAUNCH(T) case T: if (type == EGT_IQ2_XXS) matvec_q2_tok<iq2_g, T><<<grid, block, 0, d->work>>>(wp, io, n_in, n_out, row_bytes, flags); \
                            else matvec_q2_tok<q2k_g, T><<<grid, block, 0, d->work>>>(wp, io, n_in, n_out, row_bytes, flags); break
    switch (n_tok) {
        Q2LAUNCH(1); Q2LAUNCH(2); Q2LAUNCH(3); Q2LAUNCH(4); Q2LAUNCH(5); Q2LAUNCH(6); Q2LAUNCH(7); Q2LAUNCH(8);
        Q2LAUNCH(9); Q2LAUNCH(10); Q2LAUNCH(11); Q2LAUNCH(12); Q2LAUNCH(13); Q2LAUNCH(14); Q2LAUNCH(15); Q2LAUNCH(16);
    }
#undef Q2LAUNCH
    CK(d, cudaGetLastError());
}
