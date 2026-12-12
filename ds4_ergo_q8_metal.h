/* ds4_ergo_q8_metal.h: the optional 8-bit spine's matrices (ds4_ergo_q8.h, Q8_0 with the planes apart) on Apple Metal,
 * for the engine (ds4_ergo_metal.m, `--spine q8`, a labelled NON-EXACT option, off by default) and the kernels' test
 * (tools/ergo/ergo_q8_metal_test.m). Objective-C; include once, after ds4_ergo_q8.h.
 *
 * The products add in the order ds4_ergo_q8.h documents and computes on the CPU (q8_lane, q8_row), the order of
 * ds4_ergo_cuda.cu's matvec_q8: a row is the work of one simdgroup of 32 threads; lane l owns the row's blocks of 32
 * inputs b = 32 c + l, c ascending, its sum from +0; in a block four sums a[0..3] from +0,
 * a[i mod 4] = fma(q_i, x_i, a[i mod 4]) for i = 0..31 ascending; sum = fma((a[0] + a[1]) + (a[2] + a[3]), d_b, sum);
 * then the 32 lane sums as a tree: v[i] += v[i + 16], then + 8, 4, 2, 1 (lane 0 ends with the row's sum).
 * The codes and inputs are loaded four at a time (packed_char4 / packed_float4); component j of a load is element
 * 4 k + j, so it goes to a[j]: the same additions in the same order. Every product-and-add is metal::fma; the library
 * is built with MTLMathModeSafe. The result gets the engine's flags: 1 = rounded to bfloat16, 2 = then relu(x)^2,
 * rounded again. tools/ergo/ergo_q8_metal_test.m checks every result to the bit against q8_row().
 *
 * Two kernels: matvec_q8 (one vector) and matvec_q8_tok (up to Q8M_MAX_TOK vectors at once, each added exactly as the
 * one-vector kernel adds it). A matrix is two buffers-with-offsets: the codes [n_out][n_in] (int8) and the scales
 * [n_out][n_in / 32] (float16); any contiguous range of rows is a matrix of its own.
 */
#ifndef DS4_ERGO_Q8_METAL_H
#define DS4_ERGO_Q8_METAL_H
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include "ds4_ergo_q8.h"

enum { Q8M_ROWS_PER_GROUP = 8, Q8M_SIMD_WIDTH = 32, Q8M_MAX_TOK = 8 };

static const char *const Q8M_SOURCE =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct Q8Args { uint n_in; uint n_out; uint flags; uint n_tok; };\n"
"#define ROWS_PER_GROUP 8\n"
"#define MAX_TOK 8\n"
"struct TokAt { uint at[2 * MAX_TOK]; };\n"
"static inline float q8_round_bf16(float f) {\n"
"    uint u = as_type<uint>(f);\n"
"    if ((u & 0x7fffffffu) > 0x7f800000u) return f;\n"
"    u += 0x7fffu + ((u >> 16) & 1u);\n"
"    return as_type<float>(u & 0xffff0000u);\n"
"}\n"
"static inline float q8_finish(float v, uint flags) {\n"
"    if ((flags & 1u) != 0u) v = q8_round_bf16(v);\n"
"    if ((flags & 2u) != 0u) { const float r = v > 0.0f ? v : 0.0f; v = q8_round_bf16(r * r); }\n"
"    return v;\n"
"}\n"
"/* float16 bits to float32, exactly (ds4_ergo_q8.h's sp_half) */\n"
"static inline float q8_half(uint h) {\n"
"    const uint sign = (h & 0x8000u) << 16, e = (h >> 10) & 31u, man = h & 1023u;\n"
"    uint bits;\n"
"    if (e == 0u) bits = man == 0u ? sign : (as_type<uint>((float)man * 5.9604644775390625e-8f) | sign);\n"
"    else if (e == 31u) bits = sign | 0x7f800000u | (man << 13);\n"
"    else bits = sign | ((e + 112u) << 23) | (man << 13);\n"
"    return as_type<float>(bits);\n"
"}\n"
"/* one block of 32: the four sums in the documented order, then the block's sum */\n"
"static inline float q8_block(const device char *q, const device float *x) {\n"
"    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
"    for (uint k = 0; k < 8u; k++) {\n"
"        const char4 c = char4(((const device packed_char4 *)q)[k]);\n"
"        const float4 v = float4(((const device packed_float4 *)x)[k]);\n"
"        a0 = fma((float)c.x, v.x, a0);\n"
"        a1 = fma((float)c.y, v.y, a1);\n"
"        a2 = fma((float)c.z, v.z, a2);\n"
"        a3 = fma((float)c.w, v.w, a3);\n"
"    }\n"
"    return (a0 + a1) + (a2 + a3);\n"
"}\n"
"/* the 32 lane sums as the documented tree; lane 0 holds the row's sum */\n"
"static inline float q8_tree(float s) {\n"
"    s = s + simd_shuffle_xor(s, (ushort)16);\n"
"    s = s + simd_shuffle_xor(s, (ushort)8);\n"
"    s = s + simd_shuffle_xor(s, (ushort)4);\n"
"    s = s + simd_shuffle_xor(s, (ushort)2);\n"
"    s = s + simd_shuffle_xor(s, (ushort)1);\n"
"    return s;\n"
"}\n"
"/* y = W x; W: codes [n_out][n_in] (int8), scales [n_out][n_in / 32] (float16); n_in a multiple of 1024 */\n"
"kernel void matvec_q8(const device char *codes [[buffer(0)]], const device ushort *scales [[buffer(1)]],\n"
"                      const device float *x [[buffer(2)]], device float *y [[buffer(3)]],\n"
"                      constant Q8Args &a [[buffer(4)]],\n"
"                      uint3 group [[threadgroup_position_in_grid]],\n"
"                      ushort lane [[thread_index_in_simdgroup]],\n"
"                      ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
"    const uint row = group.x * ROWS_PER_GROUP + sg;\n"
"    if (row >= a.n_out) return;\n"
"    const device char *qr = codes + (ulong)row * (ulong)a.n_in;\n"
"    const device ushort *dr = scales + (ulong)row * (ulong)(a.n_in / 32u);\n"
"    float sum = 0.0f;\n"
"    for (uint c = 0; c < a.n_in / 1024u; c++) {\n"
"        const uint b = c * 32u + lane;\n"
"        sum = fma(q8_block(qr + b * 32u, x + b * 32u), q8_half(dr[b]), sum);\n"
"    }\n"
"    const float s = q8_tree(sum);\n"
"    if (lane == 0) y[row] = q8_finish(s, a.flags);\n"
"}\n"
"/* the same for a.n_tok vectors in the buffer v: at[2 t] is where vector t starts, at[2 t + 1] where its result goes */\n"
"kernel void matvec_q8_tok(const device char *codes [[buffer(0)]], const device ushort *scales [[buffer(1)]],\n"
"                          device float *v [[buffer(2)]], constant Q8Args &a [[buffer(3)]],\n"
"                          constant TokAt &where [[buffer(4)]],\n"
"                          uint3 group [[threadgroup_position_in_grid]],\n"
"                          ushort lane [[thread_index_in_simdgroup]],\n"
"                          ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
"    const uint row = group.x * ROWS_PER_GROUP + sg;\n"
"    if (row >= a.n_out) return;\n"
"    const uint n_tok = a.n_tok;\n"
"    const device char *qr = codes + (ulong)row * (ulong)a.n_in;\n"
"    const device ushort *dr = scales + (ulong)row * (ulong)(a.n_in / 32u);\n"
"    float sum[MAX_TOK];\n"
"    for (uint t = 0; t < n_tok; t++) sum[t] = 0.0f;\n"
"    for (uint c = 0; c < a.n_in / 1024u; c++) {\n"
"        const uint b = c * 32u + lane;\n"
"        const float d = q8_half(dr[b]);\n"
"        for (uint t = 0; t < n_tok; t++) sum[t] = fma(q8_block(qr + b * 32u, v + where.at[2 * t] + b * 32u), d, sum[t]);\n"
"    }\n"
"    for (uint t = 0; t < n_tok; t++) {\n"
"        const float s = q8_tree(sum[t]);\n"
"        if (lane == 0) v[where.at[2 * t + 1] + row] = q8_finish(s, a.flags);\n"
"    }\n"
"}\n";

typedef struct { uint32_t n_in, n_out, flags, n_tok; } q8m_args;
static id<MTLComputePipelineState> g_q8m, g_q8m_tok;

/* builds the two kernels; opt must be MTLMathModeSafe (the order of additions is the one written) */
static void q8m_init(id<MTLDevice> dev, MTLCompileOptions *opt) {
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:Q8M_SOURCE] options:opt error:&err];
    if (!lib) die("8-bit kernels: %s", err.localizedDescription.UTF8String);
    g_q8m = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"matvec_q8"] error:&err];
    if (g_q8m) g_q8m_tok = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"matvec_q8_tok"] error:&err];
    if (!g_q8m || !g_q8m_tok) die("8-bit kernels: %s", err.localizedDescription.UTF8String);
    if (g_q8m.threadExecutionWidth != Q8M_SIMD_WIDTH || g_q8m.maxTotalThreadsPerThreadgroup < Q8M_ROWS_PER_GROUP * Q8M_SIMD_WIDTH ||
        g_q8m_tok.maxTotalThreadsPerThreadgroup < Q8M_ROWS_PER_GROUP * Q8M_SIMD_WIDTH)
        die("8-bit kernels: this GPU runs %lu threads a simdgroup and %lu a threadgroup; the kernels are written for %d and %d",
            (unsigned long)g_q8m.threadExecutionWidth, (unsigned long)g_q8m.maxTotalThreadsPerThreadgroup, Q8M_SIMD_WIDTH, Q8M_ROWS_PER_GROUP * Q8M_SIMD_WIDTH);
}

static void q8m_rows(id<MTLComputeCommandEncoder> enc, NSUInteger n) {
    [enc dispatchThreadgroups:MTLSizeMake((n + Q8M_ROWS_PER_GROUP - 1) / Q8M_ROWS_PER_GROUP, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(Q8M_ROWS_PER_GROUP * Q8M_SIMD_WIDTH, 1, 1)];
}

/* v[y] = W v[x]; W's codes at (qb, q_off), its scales at (db, d_off); x and y are float32 slots of v */
static void q8m_enc(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> qb, NSUInteger q_off, id<MTLBuffer> db, NSUInteger d_off,
                    id<MTLBuffer> v, size_t x, size_t y, uint32_t n_out, uint32_t n_in, uint32_t flags) {
    if (n_in & 1023u) die("8-bit product: %u inputs (a multiple of 1024 is needed)", n_in);
    q8m_args a = {n_in, n_out, flags, 1};
    [enc setComputePipelineState:g_q8m];
    [enc setBuffer:qb offset:q_off atIndex:0];
    [enc setBuffer:db offset:d_off atIndex:1];
    [enc setBuffer:v offset:(NSUInteger)x * sizeof(float) atIndex:2];
    [enc setBuffer:v offset:(NSUInteger)y * sizeof(float) atIndex:3];
    [enc setBytes:&a length:sizeof(a) atIndex:4];
    q8m_rows(enc, n_out);
}

/* the same for n_tok vectors of the buffer v (Q8M_MAX_TOK at most): at[2 t] is vector t's slot, at[2 t + 1] its result's */
static void q8m_enc_tok(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> qb, NSUInteger q_off, id<MTLBuffer> db, NSUInteger d_off,
                        id<MTLBuffer> v, const uint32_t *at, int n_tok, uint32_t n_out, uint32_t n_in, uint32_t flags) {
    if (n_in & 1023u) die("8-bit product: %u inputs (a multiple of 1024 is needed)", n_in);
    if (n_tok < 1 || n_tok > Q8M_MAX_TOK) die("8-bit product: %d vectors at once", n_tok);
    q8m_args a = {n_in, n_out, flags, (uint32_t)n_tok};
    uint32_t where[2 * Q8M_MAX_TOK] = {0};
    memcpy(where, at, (size_t)n_tok * 2 * sizeof(uint32_t));
    [enc setComputePipelineState:g_q8m_tok];
    [enc setBuffer:qb offset:q_off atIndex:0];
    [enc setBuffer:db offset:d_off atIndex:1];
    [enc setBuffer:v offset:0 atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc setBytes:where length:sizeof(where) atIndex:4];
    q8m_rows(enc, n_out);
}
#endif
