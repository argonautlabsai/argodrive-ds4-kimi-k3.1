/* ds4_ergo_q2_metal.h: the 2-bit variant's two matrix types (ds4_ergo_q2.h) on Apple Metal, for the engine
 * (ds4_ergo_metal.m) and the kernels' test (tools/ergo/ergo_q2_metal_test.m). Objective-C; include once.
 *
 * The products add in the order that ds4_ergo_q2.h documents and computes on the CPU (q2_lane, q2_row), the order of
 * ds4_ergo_cuda.cu's matvec_q2: a row is the work of one simdgroup of 32 threads; lane l owns the row's groups of 32
 * elements b = 32 c + l, c ascending, its sum from +0;
 *   IQ2_XXS: four sums a[0..3] from +0, a[j mod 4] = fma(+-magnitude, x, a[j mod 4]) for the group's four grid
 *            indices k and their eight elements j in that order; sum = fma((a[0] + a[1]) + (a[2] + a[3]), scale, sum),
 *            scale = (d * (2 s + 1)) * 0.125;
 *   Q2_K:    for each half h = 0, 1 of the group (its own scale byte sc): aq[i mod 4] = fma(code_i, x_i, aq[i mod 4])
 *            and ax[i mod 4] = ax[i mod 4] + x_i for i = 0..15; sq = (aq[0] + aq[1]) + (aq[2] + aq[3]), sx likewise;
 *            sum = fma(d * (sc & 15), sq, sum); sum = fma(-(dmin * (sc >> 4)), sx, sum);
 * then the 32 lane sums as a tree: v[i] += v[i + 16], then + 8, 4, 2, 1 (lane 0 ends with the row's sum).
 * Every product-and-add is metal::fma (one rounding); the library is built with MTLMathModeSafe, so nothing else is
 * fused or reordered. The result gets the flags: 1 = rounded to bfloat16, 2 = then relu(x)^2, rounded again.
 * tools/ergo/ergo_q2_metal_test.m checks every result to the bit against q2_row().
 *
 * Two kernels: matvec_q2 (one vector) and matvec_q2_tok (up to Q2M_MAX_TOK vectors, the rows' groups read once for
 * all of them; each vector's sums are added exactly as the one-vector kernel adds them).
 */
#ifndef DS4_ERGO_Q2_METAL_H
#define DS4_ERGO_Q2_METAL_H
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include "ds4_ergo_q2.h"

enum { Q2M_ROWS_PER_GROUP = 8, Q2M_SIMD_WIDTH = 32, Q2M_MAX_TOK = 8 };

static const char *const Q2M_SOURCE_HEAD =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct Q2Args { uint n_in; uint n_out; uint flags; uint type; uint n_tok; uint pad[3]; };\n"
"#define ROWS_PER_GROUP 8\n"
"#define MAX_TOK 8\n"
"struct TokAt { uint at[2 * MAX_TOK]; };\n"
"enum { T_IQ2_XXS = 1, T_Q2_K = 2 };\n"
"static inline float q2_round_bf16(float f) {\n"
"    uint u = as_type<uint>(f);\n"
"    if ((u & 0x7fffffffu) > 0x7f800000u) return f;\n"
"    u += 0x7fffu + ((u >> 16) & 1u);\n"
"    return as_type<float>(u & 0xffff0000u);\n"
"}\n"
"static inline float q2_finish(float v, uint flags) {\n"
"    if ((flags & 1u) != 0u) v = q2_round_bf16(v);\n"
"    if ((flags & 2u) != 0u) { const float r = v > 0.0f ? v : 0.0f; v = q2_round_bf16(r * r); }\n"
"    return v;\n"
"}\n"
"/* float16 bits to float32, exactly (ds4_ergo_q2.h's q2_half) */\n"
"static inline float q2_half(uint h) {\n"
"    const uint sign = (h & 0x8000u) << 16, e = (h >> 10) & 31u, man = h & 1023u;\n"
"    uint bits;\n"
"    if (e == 0u) bits = man == 0u ? sign : (as_type<uint>((float)man * 5.9604644775390625e-8f) | sign);\n"
"    else if (e == 31u) bits = sign | 0x7f800000u | (man << 13);\n"
"    else bits = sign | ((e + 112u) << 23) | (man << 13);\n"
"    return as_type<float>(bits);\n"
"}\n"
"/* the tables KSIGNS[128] and GRID[256] (ds4_ergo_q2.h's Q2_KSIGNS and Q2_IQ2XXS_GRID) are put here by q2m_init */\n";

static const char *const Q2M_SOURCE_BODY =
"/* a row's group b of IQ2_XXS (block b / 8, its group b % 8): the four grid indices, the signs-and-scale word, and\n"
"   the scale (d * (2 s + 1)) * 0.125 */\n"
"struct IqG { uint g; uint aux; float scale; };\n"
"static inline IqG iq_load(const device uchar *row, uint b) {\n"
"    const device uchar *blk = row + (b >> 3) * 66u;\n"
"    const device ushort *q = (const device ushort *)(blk + 2u + 8u * (b & 7u));\n"
"    IqG o;\n"
"    o.g = (uint)q[0] | ((uint)q[1] << 16);\n"
"    o.aux = (uint)q[2] | ((uint)q[3] << 16);\n"
"    o.scale = q2_half((uint)*(const device ushort *)blk) * (float)(2u * (o.aux >> 28) + 1u) * 0.125f;\n"
"    return o;\n"
"}\n"
"static inline float iq_v(ulong gv, uint sg, uint j) {\n"
"    const float m = (float)(uint)((gv >> (8u * j)) & 255ul);\n"
"    return ((sg >> j) & 1u) != 0u ? -m : m;\n"
"}\n"
"static inline float iq_group(IqG o, const device float *xb, threadgroup const ulong *grid, threadgroup const uchar *signs, float sum) {\n"
"    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
"    for (uint k = 0; k < 4u; k++) {\n"
"        const ulong gv = grid[(o.g >> (8u * k)) & 255u];\n"
"        const uint sg = signs[(o.aux >> (7u * k)) & 127u];\n"
"        const float4 xa = float4(*(const device packed_float4 *)(xb + 8u * k));\n"
"        const float4 xc = float4(*(const device packed_float4 *)(xb + 8u * k + 4u));\n"
"        a0 = fma(iq_v(gv, sg, 0u), xa.x, a0);\n"
"        a1 = fma(iq_v(gv, sg, 1u), xa.y, a1);\n"
"        a2 = fma(iq_v(gv, sg, 2u), xa.z, a2);\n"
"        a3 = fma(iq_v(gv, sg, 3u), xa.w, a3);\n"
"        a0 = fma(iq_v(gv, sg, 4u), xc.x, a0);\n"
"        a1 = fma(iq_v(gv, sg, 5u), xc.y, a1);\n"
"        a2 = fma(iq_v(gv, sg, 6u), xc.z, a2);\n"
"        a3 = fma(iq_v(gv, sg, 7u), xc.w, a3);\n"
"    }\n"
"    return fma((a0 + a1) + (a2 + a3), o.scale, sum);\n"
"}\n"
"/* a row's group b of Q2_K (block b / 8; c = b % 8: half c / 4 of the block's codes, bit pair c % 4): its 32 codes\n"
"   as eight words, its two scale bytes, d and dmin */\n"
"struct QkG { uint q[8]; uint sc2; uint shift; float d; float dmin; };\n"
"static inline QkG qk_load(const device uchar *row, uint b) {\n"
"    const device uchar *blk = row + (b >> 3) * 84u;\n"
"    const uint ci = b & 7u, hf = ci >> 2, j = ci & 3u;\n"
"    const device uint *qw = (const device uint *)(blk + 16u + 32u * hf);\n"
"    QkG o;\n"
"    for (uint i = 0; i < 8u; i++) o.q[i] = qw[i];\n"
"    o.sc2 = (uint)blk[8u * hf + 2u * j] | ((uint)blk[8u * hf + 2u * j + 1u] << 8);\n"
"    o.shift = 2u * j;\n"
"    const uint dd = *(const device uint *)(blk + 80u);\n"
"    o.d = q2_half(dd & 0xffffu);\n"
"    o.dmin = q2_half(dd >> 16);\n"
"    return o;\n"
"}\n"
"static inline float qk_group(thread const QkG &o, const device float *xb, float sum) {\n"
"    for (uint h = 0; h < 2u; h++) {\n"
"        const uint sc = (o.sc2 >> (8u * h)) & 255u;\n"
"        float aq0 = 0.0f, aq1 = 0.0f, aq2 = 0.0f, aq3 = 0.0f, ax0 = 0.0f, ax1 = 0.0f, ax2 = 0.0f, ax3 = 0.0f;\n"
"        for (uint w = 0; w < 4u; w++) {\n"
"            const uint word = o.q[4u * h + w] >> o.shift;\n"
"            const float4 xx = float4(*(const device packed_float4 *)(xb + 16u * h + 4u * w));\n"
"            aq0 = fma((float)(word & 3u), xx.x, aq0);\n"
"            ax0 = ax0 + xx.x;\n"
"            aq1 = fma((float)((word >> 8) & 3u), xx.y, aq1);\n"
"            ax1 = ax1 + xx.y;\n"
"            aq2 = fma((float)((word >> 16) & 3u), xx.z, aq2);\n"
"            ax2 = ax2 + xx.z;\n"
"            aq3 = fma((float)((word >> 24) & 3u), xx.w, aq3);\n"
"            ax3 = ax3 + xx.w;\n"
"        }\n"
"        const float sq = (aq0 + aq1) + (aq2 + aq3), sx = (ax0 + ax1) + (ax2 + ax3);\n"
"        sum = fma(o.d * (float)(sc & 15u), sq, sum);\n"
"        sum = fma(-(o.dmin * (float)(sc >> 4)), sx, sum);\n"
"    }\n"
"    return sum;\n"
"}\n"
"/* the 32 lane sums as the documented tree; lane 0 holds the row's sum */\n"
"static inline float q2_tree(float s) {\n"
"    s = s + simd_shuffle_xor(s, (ushort)16);\n"
"    s = s + simd_shuffle_xor(s, (ushort)8);\n"
"    s = s + simd_shuffle_xor(s, (ushort)4);\n"
"    s = s + simd_shuffle_xor(s, (ushort)2);\n"
"    s = s + simd_shuffle_xor(s, (ushort)1);\n"
"    return s;\n"
"}\n"
"static inline void q2_tables(threadgroup ulong *grid, threadgroup uchar *signs, uint tid, uint n) {\n"
"    for (uint i = tid; i < 256u; i += n) grid[i] = GRID[i];\n"
"    for (uint i = tid; i < 128u; i += n) signs[i] = KSIGNS[i];\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"}\n"
"/* y = W x, W [n_out][n_in] of type a.type; n_in a multiple of 1024 */\n"
"kernel void matvec_q2(const device uchar *w [[buffer(0)]], const device float *x [[buffer(1)]],\n"
"                      device float *y [[buffer(2)]], constant Q2Args &a [[buffer(3)]],\n"
"                      uint3 group [[threadgroup_position_in_grid]],\n"
"                      ushort tid [[thread_index_in_threadgroup]],\n"
"                      ushort lane [[thread_index_in_simdgroup]],\n"
"                      ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
"    threadgroup ulong grid[256];\n"
"    threadgroup uchar signs[128];\n"
"    if (a.type == T_IQ2_XXS) q2_tables(grid, signs, tid, ROWS_PER_GROUP * 32);\n"
"    const uint row = group.x * ROWS_PER_GROUP + sg;\n"
"    if (row >= a.n_out) return;\n"
"    const uint row_bytes = (a.n_in / 256u) * (a.type == T_IQ2_XXS ? 66u : 84u);\n"
"    const device uchar *wr = w + (ulong)row * (ulong)row_bytes;\n"
"    float sum = 0.0f;\n"
"    for (uint c = 0; c < a.n_in / 1024u; c++) {\n"
"        const uint b = c * 32u + lane;\n"
"        const device float *xb = x + b * 32u;\n"
"        if (a.type == T_IQ2_XXS) sum = iq_group(iq_load(wr, b), xb, grid, signs, sum);\n"
"        else { const QkG o = qk_load(wr, b); sum = qk_group(o, xb, sum); }\n"
"    }\n"
"    const float s = q2_tree(sum);\n"
"    if (lane == 0) y[row] = q2_finish(s, a.flags);\n"
"}\n"
"/* the same for a.n_tok vectors in the buffer v: at[2 t] is where vector t starts, at[2 t + 1] where its result goes */\n"
"kernel void matvec_q2_tok(const device uchar *w [[buffer(0)]], device float *v [[buffer(1)]],\n"
"                          constant Q2Args &a [[buffer(2)]], constant TokAt &where [[buffer(3)]],\n"
"                          uint3 group [[threadgroup_position_in_grid]],\n"
"                          ushort tid [[thread_index_in_threadgroup]],\n"
"                          ushort lane [[thread_index_in_simdgroup]],\n"
"                          ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
"    threadgroup ulong grid[256];\n"
"    threadgroup uchar signs[128];\n"
"    if (a.type == T_IQ2_XXS) q2_tables(grid, signs, tid, ROWS_PER_GROUP * 32);\n"
"    const uint row = group.x * ROWS_PER_GROUP + sg;\n"
"    if (row >= a.n_out) return;\n"
"    const uint n_tok = a.n_tok;\n"
"    const uint row_bytes = (a.n_in / 256u) * (a.type == T_IQ2_XXS ? 66u : 84u);\n"
"    const device uchar *wr = w + (ulong)row * (ulong)row_bytes;\n"
"    float sum[MAX_TOK];\n"
"    for (uint t = 0; t < n_tok; t++) sum[t] = 0.0f;\n"
"    for (uint c = 0; c < a.n_in / 1024u; c++) {\n"
"        const uint b = c * 32u + lane;\n"
"        if (a.type == T_IQ2_XXS) {\n"
"            const IqG o = iq_load(wr, b);\n"
"            for (uint t = 0; t < n_tok; t++) sum[t] = iq_group(o, v + where.at[2 * t] + b * 32u, grid, signs, sum[t]);\n"
"        } else {\n"
"            const QkG o = qk_load(wr, b);\n"
"            for (uint t = 0; t < n_tok; t++) sum[t] = qk_group(o, v + where.at[2 * t] + b * 32u, sum[t]);\n"
"        }\n"
"    }\n"
"    for (uint t = 0; t < n_tok; t++) {\n"
"        const float s = q2_tree(sum[t]);\n"
"        if (lane == 0) v[where.at[2 * t + 1] + row] = q2_finish(s, a.flags);\n"
"    }\n"
"}\n";

typedef struct { uint32_t n_in, n_out, flags, type, n_tok, pad[3]; } q2m_args;
static id<MTLComputePipelineState> g_q2m, g_q2m_tok;

/* the kernels' source: the two parts above with the CPU's own tables between them, so that the GPU's are the same */
static NSString *q2m_source(void) {
    NSMutableString *s = [NSMutableString stringWithUTF8String:Q2M_SOURCE_HEAD];
    [s appendString:@"constant uchar KSIGNS[128] = {"];
    for (int i = 0; i < 128; i++) [s appendFormat:@"%s%u", i ? ", " : "", (unsigned)Q2_KSIGNS[i]];
    [s appendString:@"};\nconstant ulong GRID[256] = {"];
    for (int i = 0; i < 256; i++) [s appendFormat:@"%s0x%016llxul", i ? ", " : "", (unsigned long long)Q2_IQ2XXS_GRID[i]];
    [s appendString:@"};\n"];
    [s appendString:[NSString stringWithUTF8String:Q2M_SOURCE_BODY]];
    return s;
}

/* builds the two kernels; opt must be MTLMathModeSafe (the order of additions is the one written) */
static void q2m_init(id<MTLDevice> dev, MTLCompileOptions *opt) {
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:q2m_source() options:opt error:&err];
    if (!lib) die("2-bit kernels: %s", err.localizedDescription.UTF8String);
    g_q2m = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"matvec_q2"] error:&err];
    if (g_q2m) g_q2m_tok = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"matvec_q2_tok"] error:&err];
    if (!g_q2m || !g_q2m_tok) die("2-bit kernels: %s", err.localizedDescription.UTF8String);
    if (g_q2m.threadExecutionWidth != Q2M_SIMD_WIDTH || g_q2m.maxTotalThreadsPerThreadgroup < Q2M_ROWS_PER_GROUP * Q2M_SIMD_WIDTH ||
        g_q2m_tok.maxTotalThreadsPerThreadgroup < Q2M_ROWS_PER_GROUP * Q2M_SIMD_WIDTH)
        die("2-bit kernels: this GPU runs %lu threads a simdgroup and %lu a threadgroup; the kernels are written for %d and %d",
            (unsigned long)g_q2m.threadExecutionWidth, (unsigned long)g_q2m.maxTotalThreadsPerThreadgroup, Q2M_SIMD_WIDTH, Q2M_ROWS_PER_GROUP * Q2M_SIMD_WIDTH);
}

static void q2m_rows(id<MTLComputeCommandEncoder> enc, NSUInteger n) {
    [enc dispatchThreadgroups:MTLSizeMake((n + Q2M_ROWS_PER_GROUP - 1) / Q2M_ROWS_PER_GROUP, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(Q2M_ROWS_PER_GROUP * Q2M_SIMD_WIDTH, 1, 1)];
}

static void q2m_check(int type, uint32_t n_in) {
    if ((type != EGT_IQ2_XXS && type != EGT_Q2_K) || (n_in & 1023u)) die("2-bit product: type %d, %u inputs", type, n_in);
}

/* v[y] = W v[x], W [n_out][n_in] of type (EGT_IQ2_XXS or EGT_Q2_K) at w + w_off; x and y are float32 slots of v */
static void q2m_enc(id<MTLComputeCommandEncoder> enc, int type, id<MTLBuffer> w, NSUInteger w_off, id<MTLBuffer> v, size_t x, size_t y,
                    uint32_t n_out, uint32_t n_in, uint32_t flags) {
    q2m_check(type, n_in);
    q2m_args a = {n_in, n_out, flags, (uint32_t)type, 1, {0, 0, 0}};
    [enc setComputePipelineState:g_q2m];
    [enc setBuffer:w offset:w_off atIndex:0];
    [enc setBuffer:v offset:(NSUInteger)x * sizeof(float) atIndex:1];
    [enc setBuffer:v offset:(NSUInteger)y * sizeof(float) atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    q2m_rows(enc, n_out);
}

/* the same for n_tok vectors of the buffer v (Q2M_MAX_TOK at most): at[2 t] is vector t's slot, at[2 t + 1] its result's */
static void q2m_enc_tok(id<MTLComputeCommandEncoder> enc, int type, id<MTLBuffer> w, NSUInteger w_off, id<MTLBuffer> v,
                        const uint32_t *at, int n_tok, uint32_t n_out, uint32_t n_in, uint32_t flags) {
    q2m_check(type, n_in);
    if (n_tok < 1 || n_tok > Q2M_MAX_TOK) die("2-bit product: %d vectors at once", n_tok);
    q2m_args a = {n_in, n_out, flags, (uint32_t)type, (uint32_t)n_tok, {0, 0, 0}};
    uint32_t where[2 * Q2M_MAX_TOK] = {0};
    memcpy(where, at, (size_t)n_tok * 2 * sizeof(uint32_t));
    [enc setComputePipelineState:g_q2m_tok];
    [enc setBuffer:w offset:w_off atIndex:0];
    [enc setBuffer:v offset:0 atIndex:1];
    [enc setBytes:&a length:sizeof(a) atIndex:2];
    [enc setBytes:where length:sizeof(where) atIndex:3];
    q2m_rows(enc, n_out);
}
#endif
