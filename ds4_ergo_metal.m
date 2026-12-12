/* ds4_ergo_metal.m: Amazon Ergo on Apple Metal, one token at a time, straight from the released safetensors shards.
 *
 * The matrix products run on the GPU; the small arithmetic between them (norms, rotary positions, the attention
 * over the cached keys and values, the router's choice) runs on the CPU, in the stages of ds4_ergo.h, which the
 * CPU reference (tools/ergo/ergo_ref.c) shares. The two programs round at the same places and differ only in the
 * order in which a product's terms are added.
 *
 * The weights every token needs (47 GiB) are not copied: a Metal buffer is laid over the pages of the mapped shard
 * that hold each tensor. The routed experts (535 GiB, 34 MiB each in four planes) cannot all be in memory: an
 * expert is read from its shard into a slab of a Metal buffer when the router first picks it, by parallel
 * uncached reads, and keeps the slab until it is the least recently used of more than --experts-gib worth.
 *
 * Three matrices of each layer are stored input-major ([in][out]: the shared expert's two and the router). A
 * kernel would have to walk them column by column, so they are written once, transposed, to a side file next to
 * the model (ergo-transposed.bin, 16 GiB) and used from there.
 *
 * The 2-bit variant (tools/ergo/README.md, "The 2-bit variant": MODEL_DIR/experts/index.json) is recognised by its
 * index: each expert is read from where the index says, and each of its two matrices is used in its own type
 * (MXFP4 as released, or IQ2_XXS / Q2_K with the kernels of ds4_ergo_q2_metal.h). A slab is then the smaller
 * expert's size (18.75 MiB): a 2-bit expert takes one, an MXFP4 expert an aligned pair, as on the CUDA engine. With
 * the released shards nothing of this is used: slabs, reads and kernels are as before.
 *
 *   clang -O2 -fobjc-arc -I. -o ds4-ergo ds4_ergo_metal.m -framework Metal -framework Foundation -lm
 *   ./ds4-ergo MODEL_DIR --ids 4536,7,... [--gen N] [--experts-gib G] [--repeat N] [--check PREFIX] [--routes FILE]
 *
 * --ids          the prompt's token ids (tools/ergo/ergo_tok.py writes them)
 * --gen N        greedy tokens to generate (default 16; stops at <eos> or <ctrl100>)
 * --experts-gib  memory for expert slabs (default: the machine's memory less 72 GiB, 56 at most)
 * --repeat N     run the same prompt and generation N times; from the second pass on, its experts are in memory
 * --mirror DIR   another copy of the shards on another drive (up to 3 of them): the drives read each layer's
 *                experts together
 * --check P      compare the stream after every layer with P.hidden.f32 of a reference run on the same ids
 * --routes FILE  write every token's experts and weights per layer
 * --dump P       write P.hidden.f32: for every position its embedding and its stream after each of the 64 layers
 *                (65 records of 8192 float32, the form tools/ergo/ergo_ref.c --dump writes)
 * --spine q8     NOT EXACT, a labelled option, off by default (--spine bf16): the big matrices of the spine (attention,
 *                shared experts, layer 0's MLP, output head) in 8 bits (Q8_0, ds4_ergo_q8.h, ds4_ergo_q8_metal.h) from
 *                the file tools/ergo/ergo_spine8.c writes (MODEL_DIR/ergo-spine-q8.bin, or --spine-file F); their
 *                bfloat16 originals are no longer kept in memory and the memory that frees goes to the experts (the
 *                default --experts-gib grows by it). --spine-keep LIST: these at released precision as well;
 *                --spine-use LIST: only these in 8 bits (groups qkv wo attn sup sdown shared up0 down0 mlp0 head all,
 *                each with an optional :L or :A-B). Without it every result is the released model's, to the bit.
 * --stream       print each generated id on its own line as soon as it is known (tools/ergo/ergo_chat.py reads them)
 * --serve        stay up: every line "gen N ids 1,2,3" on standard input is a request (the whole conversation so
 *                far); what an earlier request already computed is kept. --ctx N: positions held (default 4096)
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include "ds4_ergo.h"
#include "ds4_ergo_q2.h"
#include "ds4_ergo_q2_metal.h"
#include "ds4_ergo_q8.h"
#include "ds4_ergo_q8_metal.h"

static NSString *const kKernels = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"/* flags: 1 = round the result to bfloat16; 2 = then relu(x)^2, rounded again */\n"
"struct Args { uint n_in; uint n_out; uint flags; uint pad; };\n"
"/* Which terms of a row a lane adds. By default lane l adds the l-th 32nd of the row, in order. With\n"
"   LANES_INTERLEAVED (DS4_ERGO_LANES=interleaved, an experiment) of every 256 elements (bfloat16) lane l takes 8,\n"
"   the l-th eight, and of every 32 blocks of 32 elements (MXFP4) the l-th block, so that the 32 threads of a row\n"
"   read one contiguous stretch of memory at every step: 15 to 25 % less GPU time, but the sums are added in another\n"
"   order, so results differ in the last bit from the default and a reply can take another wording. */\n"
"static inline float round_bf16(float f) {\n"
"    uint u = as_type<uint>(f);\n"
"    u += 0x7fffu + ((u >> 16) & 1u);\n"
"    return as_type<float>(u & 0xffff0000u);\n"
"}\n"
"static inline float finish(float v, uint flags) {\n"
"    if ((flags & 1u) != 0u) v = round_bf16(v);\n"
"    if ((flags & 2u) != 0u) { const float r = max(v, 0.0f); v = round_bf16(r * r); }\n"
"    return v;\n"
"}\n"
"/* Arithmetic only, no memory traffic: keeps the GPU's clocks up between a token's pieces of work. */\n"
"kernel void keep_alive(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]],\n"
"                       uint tid [[thread_position_in_grid]]) {\n"
"    float a = out[tid];\n"
"    const float b = 1.000001f;\n"
"    for (uint i = 0; i < iters; i++) {\n"
"        a = fma(a, b, 0.000001f);\n"
"        a = fma(a, b, -0.000001f);\n"
"    }\n"
"    out[tid] = a;\n"
"}\n"
"/* A row is one simdgroup's work: each of its 32 threads adds up a 32nd of the row and the group sums them.\n"
"   ROWS_PER_GROUP simdgroups make a threadgroup. */\n"
"#define ROWS_PER_GROUP 8\n"
"/* y = W x, W bfloat16 [n_out][n_in]; n_in is a multiple of 256 */\n"
"kernel void matvec_bf16(const device ushort *w [[buffer(0)]], const device float *x [[buffer(1)]],\n"
"                        device float *y [[buffer(2)]], constant Args &a [[buffer(3)]],\n"
"                        uint3 group [[threadgroup_position_in_grid]],\n"
"                        ushort lane [[thread_index_in_simdgroup]],\n"
"                        ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
"    const uint row = group.x * ROWS_PER_GROUP + sg;\n"
"    if (row >= a.n_out) return;\n"
"#ifndef LANES_INTERLEAVED\n"
"    const uint per = a.n_in / 32, step = 8, first = lane * per;\n"
"#else\n"
"    const uint per = a.n_in, step = 256, first = lane * 8;\n"
"#endif\n"
"    const device ushort *p = w + (ulong)row * (ulong)a.n_in + first;\n"
"    const device float *xp = x + first;\n"
"    float4 s0 = 0.0f, s1 = 0.0f;\n"
"    for (uint i = 0; i < per; i += step) {\n"
"        const uint4 u0 = uint4(((const device packed_ushort4 *)(p + i))[0]) << 16;\n"
"        const uint4 u1 = uint4(((const device packed_ushort4 *)(p + i + 4))[0]) << 16;\n"
"        s0 += as_type<float4>(u0) * float4(((const device packed_float4 *)(xp + i))[0]);\n"
"        s1 += as_type<float4>(u1) * float4(((const device packed_float4 *)(xp + i + 4))[0]);\n"
"    }\n"
"    const float4 s = s0 + s1;\n"
"    const float total = simd_sum((s.x + s.y) + (s.z + s.w));\n"
"    if (lane == 0) y[row] = finish(total, a.flags);\n"
"}\n"
"/* twice the sixteen E2M1 values; the scale 2^(e - 127) is halved to match: 2^(e - 128) */\n"
"constant float MXFP4_TWICE[16] = {0, 1, 2, 3, 4, 6, 8, 12, -0.0f, -1, -2, -3, -4, -6, -8, -12};\n"
"/* y = W x, W MXFP4: nib [n_out][n_in/2] (element 2i low, 2i+1 high), scale [n_out][n_in/32]; n_in is a multiple of 1024 */\n"
"kernel void matvec_mxfp4(const device uchar *nib [[buffer(0)]], const device uchar *scale [[buffer(1)]],\n"
"                         const device float *x [[buffer(2)]], device float *y [[buffer(3)]],\n"
"                         constant Args &a [[buffer(4)]],\n"
"                         uint3 group [[threadgroup_position_in_grid]],\n"
"                         ushort lane [[thread_index_in_simdgroup]],\n"
"                         ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
"    const uint row = group.x * ROWS_PER_GROUP + sg;\n"
"    if (row >= a.n_out) return;\n"
"    const uint blocks = a.n_in / 1024;                     /* 32-element blocks a thread */\n"
"#ifndef LANES_INTERLEAVED\n"
"    const uint first = lane * blocks, stride = 1;\n"
"#else\n"
"    const uint first = lane, stride = 32;\n"
"#endif\n"
"    const device uchar *q = nib + (ulong)row * (ulong)(a.n_in / 2) + first * 16;\n"
"    const device uchar *srow = scale + (ulong)row * (ulong)(a.n_in / 32) + first;\n"
"    const device float *xp = x + first * 32;\n"
"    float sum = 0.0f;\n"
"    for (uint bb = 0; bb < blocks; bb++) {\n"
"        const uint b = bb * stride;\n"
"        float4 acc = 0.0f;\n"
"        for (uint j = 0; j < 16; j += 2) {\n"
"            const uint v0 = q[b * 16 + j], v1 = q[b * 16 + j + 1];\n"
"            const float4 wv = float4(MXFP4_TWICE[v0 & 15u], MXFP4_TWICE[v0 >> 4], MXFP4_TWICE[v1 & 15u], MXFP4_TWICE[v1 >> 4]);\n"
"            acc += wv * float4(((const device packed_float4 *)(xp + b * 32 + 2 * j))[0]);\n"
"        }\n"
"        sum += ((acc.x + acc.y) + (acc.z + acc.w)) * as_type<float>(((uint)srow[b] - 1u) << 23);\n"
"    }\n"
"    const float total = simd_sum(sum);\n"
"    if (lane == 0) y[row] = finish(total, a.flags);\n"
"}\n"
"/* The same two products for up to MAX_TOK tokens at once: a row of the weights is read once and multiplied with\n"
"   every token's vector. Each token's sum is added up exactly as the one-token kernel adds it. The vectors live in\n"
"   one buffer v; at[2 t] is where token t's input starts and at[2 t + 1] where its output goes (float32 slots);\n"
"   a.pad is the number of tokens. */\n"
"#define MAX_TOK 8\n"
"struct TokAt { uint at[2 * MAX_TOK]; };\n"
"kernel void matvec_bf16_tok(const device ushort *w [[buffer(0)]], device float *v [[buffer(1)]],\n"
"                            constant Args &a [[buffer(2)]], constant TokAt &where [[buffer(3)]],\n"
"                            uint3 group [[threadgroup_position_in_grid]],\n"
"                            ushort lane [[thread_index_in_simdgroup]],\n"
"                            ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
"    const uint row = group.x * ROWS_PER_GROUP + sg;\n"
"    if (row >= a.n_out) return;\n"
"#ifndef LANES_INTERLEAVED\n"
"    const uint per = a.n_in / 32, step = 8, first = lane * per;\n"
"#else\n"
"    const uint per = a.n_in, step = 256, first = lane * 8;\n"
"#endif\n"
"    const uint n_tok = a.pad;\n"
"    const device ushort *p = w + (ulong)row * (ulong)a.n_in + first;\n"
"    float4 s0[MAX_TOK], s1[MAX_TOK];\n"
"    for (uint t = 0; t < n_tok; t++) { s0[t] = 0.0f; s1[t] = 0.0f; }\n"
"    for (uint i = 0; i < per; i += step) {\n"
"        const float4 w0 = as_type<float4>(uint4(((const device packed_ushort4 *)(p + i))[0]) << 16);\n"
"        const float4 w1 = as_type<float4>(uint4(((const device packed_ushort4 *)(p + i + 4))[0]) << 16);\n"
"        for (uint t = 0; t < n_tok; t++) {\n"
"            const device float *xp = v + where.at[2 * t] + first;\n"
"            s0[t] += w0 * float4(((const device packed_float4 *)(xp + i))[0]);\n"
"            s1[t] += w1 * float4(((const device packed_float4 *)(xp + i + 4))[0]);\n"
"        }\n"
"    }\n"
"    for (uint t = 0; t < n_tok; t++) {\n"
"        const float4 s = s0[t] + s1[t];\n"
"        const float total = simd_sum((s.x + s.y) + (s.z + s.w));\n"
"        if (lane == 0) v[where.at[2 * t + 1] + row] = finish(total, a.flags);\n"
"    }\n"
"}\n"
"kernel void matvec_mxfp4_tok(const device uchar *nib [[buffer(0)]], const device uchar *scale [[buffer(1)]],\n"
"                             device float *v [[buffer(2)]], constant Args &a [[buffer(3)]],\n"
"                             constant TokAt &where [[buffer(4)]],\n"
"                             uint3 group [[threadgroup_position_in_grid]],\n"
"                             ushort lane [[thread_index_in_simdgroup]],\n"
"                             ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
"    const uint row = group.x * ROWS_PER_GROUP + sg;\n"
"    if (row >= a.n_out) return;\n"
"    const uint blocks = a.n_in / 1024;\n"
"    const uint n_tok = a.pad;\n"
"#ifndef LANES_INTERLEAVED\n"
"    const uint first = lane * blocks, stride = 1;\n"
"#else\n"
"    const uint first = lane, stride = 32;\n"
"#endif\n"
"    const device uchar *q = nib + (ulong)row * (ulong)(a.n_in / 2) + first * 16;\n"
"    const device uchar *srow = scale + (ulong)row * (ulong)(a.n_in / 32) + first;\n"
"    float sum[MAX_TOK];\n"
"    for (uint t = 0; t < n_tok; t++) sum[t] = 0.0f;\n"
"    for (uint bb = 0; bb < blocks; bb++) {\n"
"        const uint b = bb * stride;\n"
"        float4 acc[MAX_TOK];\n"
"        for (uint t = 0; t < n_tok; t++) acc[t] = 0.0f;\n"
"        for (uint j = 0; j < 16; j += 2) {\n"
"            const uint v0 = q[b * 16 + j], v1 = q[b * 16 + j + 1];\n"
"            const float4 wv = float4(MXFP4_TWICE[v0 & 15u], MXFP4_TWICE[v0 >> 4], MXFP4_TWICE[v1 & 15u], MXFP4_TWICE[v1 >> 4]);\n"
"            for (uint t = 0; t < n_tok; t++)\n"
"                acc[t] += wv * float4(((const device packed_float4 *)(v + where.at[2 * t] + first * 32 + b * 32 + 2 * j))[0]);\n"
"        }\n"
"        const float sc = as_type<float>(((uint)srow[b] - 1u) << 23);\n"
"        for (uint t = 0; t < n_tok; t++) sum[t] += ((acc[t].x + acc[t].y) + (acc[t].z + acc[t].w)) * sc;\n"
"    }\n"
"    for (uint t = 0; t < n_tok; t++) {\n"
"        const float total = simd_sum(sum[t]);\n"
"        if (lane == 0) v[where.at[2 * t + 1] + row] = finish(total, a.flags);\n"
"    }\n"
"}\n";

enum { F_ROUND = 1, F_RELU2 = 2 };
typedef struct { uint32_t n_in, n_out, flags, pad; } kernel_args;

/* the scratch buffer the CPU and the GPU share, in float32 slots */
enum {
    S_X = 0,                                /* a product's input */
    S_QKV = S_X + DENSE_FF,
    S_MIX = S_QKV + QKV_OUT,                /* the heads' mixed values */
    S_PROJ = S_MIX + HID,                   /* the attention's or the dense MLP's output */
    S_DMID = S_PROJ + HID,                  /* the dense MLP's middle */
    S_MID = S_DMID + DENSE_FF,              /* the 8 experts' middles */
    S_SMID = S_MID + TOP_K * EXPERT_FF,     /* the shared expert's middle */
    S_Y = S_SMID + SHARED_FF,               /* the 8 experts' outputs */
    S_SH = S_Y + TOP_K * HID,               /* the shared expert's output */
    S_LOGITS = S_SH + HID,
    S_TOTAL = S_LOGITS + VOCAB
};

static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_queue;
static id<MTLComputePipelineState> g_bf16, g_mxfp4, g_bf16_tok, g_mxfp4_tok;
static id<MTLBuffer> g_s;
static uintptr_t g_page;
static double g_t_gpu, g_t_read;

static id<MTLBuffer> g_wqkv[N_LAYER], g_wo[N_LAYER], g_up0, g_down0, g_head;
static NSUInteger g_wqkv_off[N_LAYER], g_wo_off[N_LAYER], g_up0_off, g_down0_off, g_head_off;
static id<MTLBuffer> g_side;                                    /* the transposed matrices, one buffer */
static const uint16_t *g_side_map;

/* the expert cache: slabs of one expert each (its four planes) in Metal buffers that the CPU reads the shards into */
enum {
    EXPERT_BYTES = UP_NIB_BYTES + UP_SCALE_BYTES + DOWN_NIB_BYTES + DOWN_SCALE_BYTES,
    SLABS_PER_BUFFER = 32, MAX_SLAB_BUFFERS = 192
};
static const size_t PLANE_BYTES[4] = {UP_NIB_BYTES, UP_SCALE_BYTES, DOWN_NIB_BYTES, DOWN_SCALE_BYTES};
static id<MTLBuffer> g_slab_buf[MAX_SLAB_BUFFERS];
static int g_n_slabs, g_slabs_used;
static int32_t g_slab_of[N_LAYER][N_EXPERT];                    /* slab + 1; 0: the expert is not in memory */
static int32_t *g_slab_owner;                                   /* layer * N_EXPERT + expert; -1: free */
static uint64_t *g_slab_tick, g_tick;
/* Where each expert's bytes are and of which types its two matrices are, as ds4_ergo_cuda_host.c keeps them. The
 * released model: four parts (up codes, up scales, down codes, down scales) in the shards, MXFP4, one slab. The 2-bit
 * variant: one to four parts in the files its index names; the slab holds the parts one after the other, which is
 * the up matrix and then the down matrix. A slab is g_unit bytes: an expert takes one, or two side by side
 * (an aligned pair 2 u, 2 u + 1) if it is larger. */
typedef struct { int shard; uint64_t off; uint32_t len; } xpart;
typedef struct { uint8_t up, down, n_parts, units; uint32_t bytes; xpart part[4]; } xdesc;
static xdesc g_x[N_LAYER][N_EXPERT];
static int g_q2;                                                /* the model directory is the 2-bit variant's */
static int g_n_model_shards;                                    /* the shards; the index's files come after them in g_shards */
static size_t g_unit = EXPERT_BYTES;                            /* bytes of a slab */
static uint8_t *g_slab_units;                                   /* of an expert's first slab: its slabs (1 or 2); of the second of two: 0; free: 1 */
static int g_n_holes;                                           /* free slabs below g_slabs_used (left by a pair that went) */
static int *g_fd;                                               /* the shards once more, opened for uncached reads */
/* --mirror DIR: further copies of the shards on other drives. A layer's reads are one list of pieces, and every
 * drive has reader threads of its own that take the next piece off it: each drive reads as fast as it can at that
 * moment and all finish together. (The Kimi K3 path cuts a layer's bytes between its drives by rates given
 * beforehand, to the same end.) Drive 0 is the model directory's. */
enum { MAX_DRIVES = 4 };
static int g_n_drives = 1;
static int *g_fd_on[MAX_DRIVES];                                /* [shard], -1: that copy lacks the shard; [0] is g_fd */
static _Atomic int g_drive_lost[MAX_DRIVES];                    /* a copy failed a read: the first drive serves its part from then on */
static _Atomic uint64_t g_bytes_from[MAX_DRIVES];
static uint64_t g_hits, g_misses, g_evictions, g_bytes_read;
static uint32_t g_uses[N_LAYER][N_EXPERT];                      /* how often each expert was picked, in memory or not */
static int g_cache_lru = -1;                                    /* DS4_ERGO_CACHE=lru: least recently used out, as a comparison */

static size_t g_pinned;

/* Locks pages in memory. The weights every token needs: the system does not see the GPU's use of a mapped file and
 * would give its pages away between tokens, to be read from the drive again. */
static void pin(const void *p, size_t len) {
    const uintptr_t a = (uintptr_t)p & ~(g_page - 1);
    const uintptr_t e = ((uintptr_t)p + len + g_page - 1) & ~(g_page - 1);
    static int told;
    if (mlock((void *)a, (size_t)(e - a)) == 0) g_pinned += (size_t)(e - a);
    else if (!told) { told = 1; fprintf(stderr, "ds4-ergo: cannot keep weights in memory (mlock: %s); they may be read again between tokens\n", strerror(errno)); }
}

static id<MTLBuffer> buffer_over(const void *p, size_t len, NSUInteger *offset) {
    const uintptr_t a = (uintptr_t)p & ~(g_page - 1);
    const uintptr_t e = ((uintptr_t)p + len + g_page - 1) & ~(g_page - 1);
    id<MTLBuffer> b = [g_dev newBufferWithBytesNoCopy:(void *)a length:(NSUInteger)(e - a) options:MTLResourceStorageModeShared deallocator:nil];
    if (!b) die("Metal refused a buffer of %zu bytes over the mapped file", (size_t)(e - a));
    *offset = (NSUInteger)((uintptr_t)p - a);
    return b;
}

/* ---- the transposed side file ---- */

enum { SIDE_HEADER = 16384, SIDE_SQUARE = HID * HID * 2, SIDE_GATE = N_EXPERT * HID * 2, SIDE_LAYER = 2 * SIDE_SQUARE + SIDE_GATE };
static const char SIDE_MAGIC[16] = "ERGO-TRANSPOSE1";

typedef struct { uint16_t *dst; const uint16_t *src; size_t n_in, n_out; } transpose_job;
static void transpose_rows(void *p, size_t b, size_t e) {
    const transpose_job *t = p;
    for (size_t ib = 0; ib < t->n_in; ib += 64)
        for (size_t o = b; o < e; o++)
            for (size_t i = ib; i < ib + 64; i++) t->dst[o * t->n_in + i] = t->src[i * t->n_out + o];
}
/* dst [n_out][n_in] from src [n_in][n_out] */
static void transpose_u16(uint16_t *dst, const uint16_t *src, size_t n_in, size_t n_out) {
    transpose_job t = {dst, src, n_in, n_out};
    parallel_for(n_out, 64, transpose_rows, &t);
}

static const uint16_t *side_shared_up(int il) { return (const uint16_t *)((const uint8_t *)g_side_map + SIDE_HEADER + (size_t)(il - 1) * SIDE_LAYER); }
static const uint16_t *side_gate(int il) { return (const uint16_t *)((const uint8_t *)side_shared_up(il) + 2 * (size_t)SIDE_SQUARE); }

static void open_side_file(const char *dir, const model *m) {
    char path[1300], tmp[1300];
    snprintf(path, sizeof(path), "%s/ergo-transposed.bin", dir);
    snprintf(tmp, sizeof(tmp), "%s/ergo-transposed.bin.partial", dir);
    const size_t total = SIDE_HEADER + (size_t)(N_LAYER - 1) * SIDE_LAYER;
    struct stat st;
    int fd = open(path, O_RDONLY);
    if (fd >= 0 && (fstat(fd, &st) != 0 || (size_t)st.st_size != total)) { close(fd); fd = -1; }
    if (fd < 0) {
        fprintf(stderr, "ds4-ergo: writing %s (%.1f GiB, once): the shared experts and routers, transposed\n", path, (double)total / 1073741824.0);
        const double t0 = now_s();
        const int out = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (out < 0) die("cannot write %s: %s", tmp, strerror(errno));
        uint16_t *layer = xmalloc(SIDE_LAYER);
        for (int il = 1; il < N_LAYER; il++) {
            const layer_w *L = &m->layers[il];
            transpose_u16(layer, L->shared_up, HID, SHARED_FF);
            transpose_u16((uint16_t *)((uint8_t *)layer + SIDE_SQUARE), L->shared_down, SHARED_FF, HID);
            transpose_u16((uint16_t *)((uint8_t *)layer + 2 * (size_t)SIDE_SQUARE), L->gate, HID, N_EXPERT);
            size_t done = 0;
            while (done < SIDE_LAYER) {
                const ssize_t w = pwrite(out, (const uint8_t *)layer + done, SIDE_LAYER - done, (off_t)(SIDE_HEADER + (size_t)(il - 1) * SIDE_LAYER + done));
                if (w <= 0) die("writing %s: %s", tmp, strerror(errno));
                done += (size_t)w;
            }
        }
        uint8_t header[SIDE_HEADER] = {0};
        memcpy(header, SIDE_MAGIC, sizeof(SIDE_MAGIC));
        if (pwrite(out, header, SIDE_HEADER, 0) != SIDE_HEADER || fsync(out) != 0) die("writing %s: %s", tmp, strerror(errno));
        close(out);
        free(layer);
        if (rename(tmp, path) != 0) die("cannot rename %s: %s", tmp, strerror(errno));
        fprintf(stderr, "ds4-ergo: written in %.1f s\n", now_s() - t0);
        fd = open(path, O_RDONLY);
        if (fd < 0) die("cannot open %s: %s", path, strerror(errno));
    }
    void *map = mmap(NULL, total, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) die("cannot map %s: %s", path, strerror(errno));
    close(fd);
    if (memcmp(map, SIDE_MAGIC, sizeof(SIDE_MAGIC)) != 0) die("%s is not a transposed side file of this version: delete it", path);
    g_side_map = map;
    g_side = [g_dev newBufferWithBytesNoCopy:map length:total options:MTLResourceStorageModeShared deallocator:nil];
    if (!g_side) die("Metal refused a buffer over %s", path);
}

/* ---- experts ---- */

static void gpu_busy_begin(void);
static void gpu_busy_end(void);

typedef struct { int shard, owner, half; off_t off; uint8_t *dst; size_t len; } read_piece;   /* owner: which of the list's experts; half: 0 its up projection, 1 its down projection */

static void read_piece_from(const read_piece *r, int drive) {
    if (g_fd_on[drive][r->shard] < 0 || atomic_load_explicit(&g_drive_lost[drive], memory_order_relaxed)) drive = 0;
    size_t done = 0;
    while (done < r->len) {
        const ssize_t n = pread(g_fd_on[drive][r->shard], r->dst + done, r->len - done, r->off + (off_t)done);
        if (n <= 0 && drive != 0) {                         /* that copy went away: the piece again from the first drive */
            if (!atomic_exchange(&g_drive_lost[drive], 1))
                fprintf(stderr, "ds4-ergo: copy %d of the shards cannot be read (%s); going on without it\n", drive + 1, n < 0 ? strerror(errno) : "short file");
            drive = 0;
            done = 0;
            continue;
        }
        if (n <= 0) die("reading an expert: %s", n < 0 ? strerror(errno) : "the shard ends early");
        done += (size_t)n;
    }
    atomic_fetch_add_explicit(&g_bytes_from[drive], r->len, memory_order_relaxed);
}

/* The readers: threads that stay for the run, each belonging to one drive. */
static struct {
    pthread_mutex_t mu;
    pthread_cond_t go, done;
    const read_piece *list;
    size_t next, n;                                         /* pieces [next, n) are not taken yet */
    int busy;                                               /* readers inside a read */
    int left[N_EXPERT];                                     /* pieces still to read, for each expert of the list */
    int left_half[N_EXPERT][2];                             /* the same for its up and its down projection */
    double t_half[N_EXPERT][2];                             /* when each of them was all read */
    double t_give, t_first, t_done;                         /* when the list was given, first taken, all read */
    size_t bytes;
    pthread_cond_t one;                                     /* an expert of the list is all read */
    int per_drive[MAX_DRIVES];
} g_rd = {.mu = PTHREAD_MUTEX_INITIALIZER, .go = PTHREAD_COND_INITIALIZER, .done = PTHREAD_COND_INITIALIZER, .one = PTHREAD_COND_INITIALIZER};

static void *reader(void *arg) {
    const int drive = (int)(intptr_t)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    pthread_mutex_lock(&g_rd.mu);
    for (;;) {
        while (g_rd.next >= g_rd.n) pthread_cond_wait(&g_rd.go, &g_rd.mu);
        const read_piece *r = &g_rd.list[g_rd.next++];
        if (g_rd.next == 1) g_rd.t_first = now_s();
        g_rd.busy++;
        pthread_mutex_unlock(&g_rd.mu);
        read_piece_from(r, drive);
        pthread_mutex_lock(&g_rd.mu);
        if (--g_rd.left_half[r->owner][r->half] == 0) g_rd.t_half[r->owner][r->half] = now_s();
        if (--g_rd.left[r->owner] == 0) pthread_cond_broadcast(&g_rd.one);
        if (--g_rd.busy == 0 && g_rd.next >= g_rd.n) { g_rd.t_done = now_s(); pthread_cond_broadcast(&g_rd.done); }
    }
    return NULL;
}

static void readers_start(void) {
    for (int d = 0; d < g_n_drives; d++)
        for (int i = 0; i < g_rd.per_drive[d]; i++) {
            pthread_t t;
            if (pthread_create(&t, NULL, reader, (void *)(intptr_t)d) != 0) die("cannot start a reader thread");
            pthread_detach(t);
        }
}

/* hands the readers a list; readers_wait() returns when all of it is read, readers_wait_one(k) when its expert k is */
static void readers_give(const read_piece *list, size_t n) {
    pthread_mutex_lock(&g_rd.mu);
    memset(g_rd.left, 0, sizeof(g_rd.left));
    memset(g_rd.left_half, 0, sizeof(g_rd.left_half));
    g_rd.bytes = 0;
    for (size_t i = 0; i < n; i++) { g_rd.left[list[i].owner]++; g_rd.left_half[list[i].owner][list[i].half]++; g_rd.bytes += list[i].len; }
    g_rd.t_give = now_s();
    g_rd.list = list;
    g_rd.next = 0;
    g_rd.n = n;
    pthread_cond_broadcast(&g_rd.go);
    pthread_mutex_unlock(&g_rd.mu);
}

static FILE *g_read_trace;                                      /* DS4_ERGO_READ_TRACE=FILE: a line for every list of reads */
static void readers_wait(void) {
    pthread_mutex_lock(&g_rd.mu);
    while (g_rd.next < g_rd.n || g_rd.busy) pthread_cond_wait(&g_rd.done, &g_rd.mu);
    const double woke = now_s();
    if (g_read_trace)                                       /* bytes; microseconds: given -> first piece taken -> all read -> the waiter runs */
        fprintf(g_read_trace, "%zu %.0f %.0f %.0f\n", g_rd.bytes, (g_rd.t_first - g_rd.t_give) * 1e6, (g_rd.t_done - g_rd.t_first) * 1e6, (woke - g_rd.t_done) * 1e6);
    pthread_mutex_unlock(&g_rd.mu);
}

static void readers_wait_one(int k) {
    pthread_mutex_lock(&g_rd.mu);
    while (g_rd.left[k] > 0) pthread_cond_wait(&g_rd.one, &g_rd.mu);
    pthread_mutex_unlock(&g_rd.mu);
}

/* which shard a mapped address is in, and where */
static int locate(const uint8_t *p, off_t *off) {
    for (int i = 0; i < g_n_shards; i++)
        if (g_shards[i].map && p >= g_shards[i].map && p < g_shards[i].map + g_shards[i].size) {
            *off = (off_t)(p - g_shards[i].map);
            return i;
        }
    die("an expert's address is in no shard");
    return -1;
}

/* ---- where the experts are: the released shards, or the 2-bit variant's index ----
 *
 * MODEL_DIR/experts/index.json (tools/ergo/README.md, "The 2-bit variant", says it in full): an object with
 * "format": "ergo-argodrive-experts", "version": 1, "files": [names, relative to the index's directory], and
 * "experts": [one object for every expert of layers 1-63: "layer", "expert", "up" and "down" (the matrices' types:
 * "mxfp4", "iq2_xxs" or "q2_k"), "parts": [[file, offset, bytes], ...] (one to four ranges whose bytes, one after
 * the other, are the expert's up matrix and then its down matrix)]; other keys are not read. The reader is the CUDA
 * engine's (ds4_ergo_cuda_host.c, experts_setup), the index's files are added to g_shards after the model's shards
 * (not mapped: they are only read), so that the readers and --mirror treat them as shards. */
static int64_t ix_int(js *s) {
    js_ws(s);
    char *endp;
    const long long v = strtoll(s->p, &endp, 10);
    if (endp == s->p) die("experts/index.json: a number was expected at \"%.30s\"", s->p);
    s->p = endp;
    return v;
}
static int ix_more(js *s, char close) {                 /* after an element: 1 if another follows, 0 at the end */
    js_ws(s);
    if (s->p < s->end && *s->p == ',') { s->p++; return 1; }
    js_expect(s, close);
    return 0;
}
static int ix_empty(js *s, char close) {                /* an empty list or object: consumes it */
    js_ws(s);
    if (s->p < s->end && *s->p == close) { s->p++; return 1; }
    return 0;
}

static void experts_setup(const model *m, const char *dir) {
    g_n_model_shards = g_n_shards;
    if (!g_q2) {                                        /* the released shards: four planes, MXFP4, one slab each */
        for (int il = 1; il < N_LAYER; il++)
            for (int e = 0; e < N_EXPERT; e++) {
                xdesc *x = &g_x[il][e];
                const expert_planes pl = expert_at(&m->layers[il], e);
                const uint8_t *src[4] = {pl.up_nib, pl.up_scale, pl.down_nib, pl.down_scale};
                x->up = x->down = EGT_MXFP4;
                x->n_parts = 4;
                x->units = 1;
                x->bytes = EXPERT_BYTES;
                for (int p = 0; p < 4; p++) {
                    off_t off;
                    x->part[p].shard = locate(src[p], &off);
                    x->part[p].off = (uint64_t)off;
                    x->part[p].len = (uint32_t)PLANE_BYTES[p];
                }
            }
        g_unit = EXPERT_BYTES;
        return;
    }
    char path[1400];
    snprintf(path, sizeof(path), "%s/experts/index.json", dir);
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot read %s: %s", path, strerror(errno));
    fseek(f, 0, SEEK_END);
    const long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *text = xmalloc((size_t)len + 1);
    if (fread(text, 1, (size_t)len, f) != (size_t)len) die("cannot read %s", path);
    fclose(f);
    text[len] = 0;
    char (*files)[600] = NULL;
    int n_files = 0, cap_files = 0, ok_format = 0;
    static uint8_t seen[N_LAYER][N_EXPERT];
    static int16_t file_of[N_LAYER][N_EXPERT][4];
    js s = {text, text + len};
    js_expect(&s, '{');
    if (!ix_empty(&s, '}')) for (;;) {
        char key[64];
        js_string(&s, key, sizeof(key));
        js_expect(&s, ':');
        if (!strcmp(key, "format")) {
            char v[64];
            js_string(&s, v, sizeof(v));
            ok_format |= !strcmp(v, "ergo-argodrive-experts");
        } else if (!strcmp(key, "version")) {
            if (ix_int(&s) != 1) die("%s: version is not 1", path);
            ok_format |= 2;
        } else if (!strcmp(key, "files")) {
            js_expect(&s, '[');
            if (!ix_empty(&s, ']')) do {
                if (n_files == cap_files) { cap_files = cap_files ? 2 * cap_files : 64; files = realloc(files, (size_t)cap_files * sizeof(*files)); if (!files) die("out of memory"); }
                js_string(&s, files[n_files++], sizeof(files[0]));
            } while (ix_more(&s, ']'));
        } else if (!strcmp(key, "experts")) {
            js_expect(&s, '[');
            if (!ix_empty(&s, ']')) do {
                int il = -1, e = -1, up = -1, down = -1, n_parts = 0;
                int64_t part[4][3];
                js_expect(&s, '{');
                if (!ix_empty(&s, '}')) for (;;) {
                    char k2[32];
                    js_string(&s, k2, sizeof(k2));
                    js_expect(&s, ':');
                    if (!strcmp(k2, "layer")) il = (int)ix_int(&s);
                    else if (!strcmp(k2, "expert")) e = (int)ix_int(&s);
                    else if (!strcmp(k2, "up") || !strcmp(k2, "down")) {
                        char v[32];
                        js_string(&s, v, sizeof(v));
                        if (k2[0] == 'u') up = egt_of_name(v); else down = egt_of_name(v);
                    } else if (!strcmp(k2, "parts")) {
                        js_expect(&s, '[');
                        if (!ix_empty(&s, ']')) do {
                            if (n_parts == 4) die("%s: an expert has more than 4 parts", path);
                            js_expect(&s, '[');
                            part[n_parts][0] = ix_int(&s);
                            js_expect(&s, ',');
                            part[n_parts][1] = ix_int(&s);
                            js_expect(&s, ',');
                            part[n_parts][2] = ix_int(&s);
                            js_expect(&s, ']');
                            n_parts++;
                        } while (ix_more(&s, ']'));
                    } else js_skip(&s);
                    if (!ix_more(&s, '}')) break;
                }
                if (il < 1 || il >= N_LAYER || e < 0 || e >= N_EXPERT || up < 0 || down < 0 || !n_parts)
                    die("%s: an expert entry lacks a layer (1-63), an expert (0-255), a type (mxfp4, iq2_xxs, q2_k) or its parts", path);
                if (seen[il][e]++) die("%s: layer %d expert %d is there twice", path, il, e);
                xdesc *x = &g_x[il][e];
                x->up = (uint8_t)up;
                x->down = (uint8_t)down;
                x->n_parts = (uint8_t)n_parts;
                uint64_t total = 0;
                for (int p = 0; p < n_parts; p++) {
                    if (part[p][0] < 0 || part[p][1] < 0 || part[p][2] <= 0 || part[p][2] > ((int64_t)1 << 31)) die("%s: layer %d expert %d: a part is out of range", path, il, e);
                    file_of[il][e][p] = (int16_t)part[p][0];
                    x->part[p].off = (uint64_t)part[p][1];
                    x->part[p].len = (uint32_t)part[p][2];
                    total += (uint64_t)part[p][2];
                }
                const uint64_t want = egt_bytes(up, EXPERT_FF, HID) + egt_bytes(down, HID, EXPERT_FF);
                if (total != want) die("%s: layer %d expert %d: its parts are %llu bytes, its types %s/%s need %llu", path, il, e,
                                       (unsigned long long)total, EGT_NAME[up], EGT_NAME[down], (unsigned long long)want);
                x->bytes = (uint32_t)total;
            } while (ix_more(&s, ']'));
        } else js_skip(&s);
        if (!ix_more(&s, '}')) break;
    }
    free(text);
    if (ok_format != 3) die("%s is not an index of the format ergo-argodrive-experts, version 1", path);
    g_shards = realloc(g_shards, (size_t)(g_n_shards + n_files) * sizeof(shard));
    if (!g_shards) die("out of memory");
    for (int i = 0; i < n_files; i++) {
        shard *sh = &g_shards[g_n_shards + i];
        if (files[i][0] == '/') snprintf(sh->path, sizeof(sh->path), "%s", files[i]);
        else snprintf(sh->path, sizeof(sh->path), "%s/experts/%s", dir, files[i]);
        struct stat st;
        if (stat(sh->path, &st) != 0) die("cannot open %s: %s", sh->path, strerror(errno));
        sh->size = (uint64_t)st.st_size;
        sh->map = NULL;
        sh->data0 = 0;
    }
    size_t least = 0, most = 0;
    for (int il = 1; il < N_LAYER; il++)
        for (int e = 0; e < N_EXPERT; e++) {
            xdesc *x = &g_x[il][e];
            if (!seen[il][e]) die("%s: layer %d expert %d is missing", path, il, e);
            for (int p = 0; p < x->n_parts; p++) {
                const int fi = file_of[il][e][p];
                if (fi < 0 || fi >= n_files) die("%s: layer %d expert %d names file %d of %d", path, il, e, fi, n_files);
                x->part[p].shard = g_n_shards + fi;
                if (x->part[p].off + x->part[p].len > g_shards[x->part[p].shard].size) die("%s: layer %d expert %d runs past the end of %s", path, il, e, files[fi]);
            }
            if (!least || x->bytes < least) least = x->bytes;
            if (x->bytes > most) most = x->bytes;
        }
    g_n_shards += n_files;
    free(files);
    /* a slab: the smallest expert, or half the largest if that is more; the larger experts take two */
    g_unit = least > (most + 1) / 2 ? least : (most + 1) / 2;
    g_unit = (g_unit + 4095) & ~(size_t)4095;
    int n_type[EGT_TYPES][EGT_TYPES] = {{0}};
    double bytes = 0;
    for (int il = 1; il < N_LAYER; il++)
        for (int e = 0; e < N_EXPERT; e++) {
            xdesc *x = &g_x[il][e];
            x->units = x->bytes <= g_unit ? 1 : 2;
            n_type[x->up][x->down]++;
            bytes += x->bytes;
        }
    fprintf(stderr, "ds4-ergo: the 2-bit variant: %d expert files, %.1f GiB of experts:", n_files, bytes / 1073741824.0);
    for (int u = 0; u < EGT_TYPES; u++)
        for (int d = 0; d < EGT_TYPES; d++)
            if (n_type[u][d]) fprintf(stderr, " %d up %s / down %s;", n_type[u][d], EGT_NAME[u], EGT_NAME[d]);
    fprintf(stderr, " a slab %.2f MiB\n", (double)g_unit / 1048576.0);
}

static uint8_t *slab_bytes(int slab) {
    return (uint8_t *)g_slab_buf[slab / SLABS_PER_BUFFER].contents + (size_t)(slab % SLABS_PER_BUFFER) * g_unit;
}

/* The rule for which expert gives up its slab: the least sqrt(uses) / (1 + age in tokens / 4), an expert picked often
 * keeping its slab longer than one picked once (a tick is one layer of one token). On the test chat this reads 7 %
 * fewer experts than putting out the least recently used. Slab s is an expert's first. */
static float slab_score(int s) {
    const float age = (float)(g_tick - g_slab_tick[s]);
    return g_cache_lru ? -age
        : sqrtf((float)g_uses[g_slab_owner[s] / N_EXPERT][g_slab_owner[s] % N_EXPERT]) / (1.0f + age / (4.0f * (N_LAYER - 1)));
}

/* the expert whose first slab is `slab` gives it up (and its second, if it has two) */
static void slab_free(int slab) {
    const int32_t old = g_slab_owner[slab];
    const int units = g_slab_units[slab];
    g_slab_of[old / N_EXPERT][old % N_EXPERT] = 0;
    g_evictions++;
    for (int u = 0; u < units; u++) {
        g_slab_owner[slab + u] = -1;
        g_slab_units[slab + u] = 1;
    }
    g_n_holes += units;
}

/* A place for an expert of `units` slabs (1, or 2: an aligned pair 2 u, 2 u + 1), as the CUDA engine places it on
 * one card: a free slab left by a pair (the 2-bit variant), else a slab never used yet, else the slab(s) whose
 * experts are worth least by the rule (for a pair: the larger worth of its two), never one of the list being
 * planned. With every expert one slab (the released model) this is the engine's rule as it was. */
static int slab_place(int units) {
    if (g_n_holes >= units)
        for (int s = 0; s + units <= g_slabs_used; s += units)
            if (g_slab_owner[s] < 0 && (units == 1 || g_slab_owner[s + 1] < 0)) { g_n_holes -= units; return s; }
    const int first = units == 2 ? (g_slabs_used + 1) & ~1 : g_slabs_used;
    if (g_n_slabs - first >= units) {
        if (first > g_slabs_used) {                         /* the odd one before the pair stays free */
            g_slab_owner[g_slabs_used] = -1;
            g_slab_units[g_slabs_used] = 1;
            g_n_holes++;
        }
        g_slabs_used = first + units;
        return first;
    }
    float least = INFINITY;
    int slab = -1;
    if (units == 1) {
        for (int s = 0; s < g_n_slabs; s++) {
            if (g_slab_tick[s] == g_tick) continue;         /* this layer's own */
            if (!g_slab_units[s] || g_slab_owner[s] < 0) continue;   /* a pair's second slab counts with its first */
            const float score = slab_score(s);
            if (score < least) { least = score; slab = s; }
        }
    } else {
        for (int s = 0; s + 1 < g_n_slabs; s += 2) {
            float cost = -INFINITY;
            int ok = 1;
            for (int u = 0; u < 2 && ok; u++) {
                const int su = s + u;
                if (su >= g_slabs_used || g_slab_owner[su] < 0 || !g_slab_units[su]) continue;
                if (g_slab_tick[su] == g_tick) { ok = 0; break; }
                const float score = slab_score(su);
                if (score > cost) cost = score;
            }
            if (ok && cost < least) { least = cost; slab = s; }
        }
    }
    if (slab < 0) die("no place for an expert of %d slabs beside the other experts of the list: raise --experts-gib", units);
    for (int u = 0; u < units; u++) {
        const int su = slab + u;
        if (su < g_slabs_used && g_slab_owner[su] >= 0 && g_slab_units[su]) slab_free(su);
    }
    for (int u = 0; u < units; u++) {
        if (slab + u >= g_slabs_used) g_slabs_used = slab + u + 1;
        else g_n_holes--;
    }
    return slab;
}

static size_t g_read_n;

/* Gives n_pick different experts of a layer slabs and starts reading those that were not in memory (all planes at
 * once, in the background). was_in[k] says which were: their slabs can be used at once, the others after
 * experts_end(). A token's 8, or all the experts a layer needs for a whole prompt. */
static int experts_begin(const layer_w *L, int il, const int *pick, int n_pick, int *was_in) {
    static read_piece *pieces;
    static size_t pieces_cap;
    static size_t PIECE;                                    /* bytes one read asks for; DS4_ERGO_READ_KB (256 or more) */
    if (!PIECE) {
        const char *kb = getenv("DS4_ERGO_READ_KB");
        /* 512 KiB: with one drive 256 KiB to 16 MiB are within a tenth of each other; with three drives sharing
         * a layer's list, 512 KiB gave 2.2 tok/s on the test chat, 2 MiB 1.9 and 256 KiB 2.0 */
        PIECE = kb && atoi(kb) >= 256 ? (size_t)atoi(kb) << 10 : (size_t)512 << 10;
    }
    (void)L;                                                /* where the experts are is in g_x */
    int units_needed = 0;
    for (int k = 0; k < n_pick; k++) units_needed += g_x[il][pick[k]].units;
    if (units_needed > g_n_slabs) die("%d experts of one layer (%d slabs) are needed at once and there is room for %d: raise --experts-gib", n_pick, units_needed, g_n_slabs);
    const size_t need = (size_t)n_pick * (EXPERT_BYTES / PIECE + 8);
    if (need > pieces_cap) {
        pieces = realloc(pieces, need * sizeof(read_piece));
        if (!pieces) die("out of memory for the read list");
        pieces_cap = need;
    }
    size_t n = 0;
    int n_miss = 0;
    const double t0 = now_s();
    g_tick++;
    if (g_cache_lru < 0) { const char *c = getenv("DS4_ERGO_CACHE"); g_cache_lru = c && !strcmp(c, "lru"); }
    for (int k = 0; k < n_pick; k++) {                      /* first, so that none of them is the one to go */
        was_in[k] = g_slab_of[il][pick[k]] != 0;
        if (was_in[k]) { g_slab_tick[g_slab_of[il][pick[k]] - 1] = g_tick; g_hits++; }
    }
    /* with the 2-bit variant in two passes: the experts that take two slabs first, while pairs are easiest to find */
    for (int pass = g_q2 ? 0 : 1; pass < 2; pass++)
    for (int k = 0; k < n_pick; k++) {
        const int e = pick[k];
        if (was_in[k]) continue;
        const xdesc *xd = &g_x[il][e];
        if ((pass == 0) != (xd->units == 2)) continue;
        const int slab = slab_place(xd->units);
        if (!g_slab_buf[slab / SLABS_PER_BUFFER]) {             /* a pair is never split between two buffers */
            g_slab_buf[slab / SLABS_PER_BUFFER] = [g_dev newBufferWithLength:(NSUInteger)SLABS_PER_BUFFER * g_unit options:MTLResourceStorageModeShared];
            if (!g_slab_buf[slab / SLABS_PER_BUFFER]) die("Metal refused a buffer for expert slabs");
            /* locked like the mapped weights: under memory pressure the system otherwise compresses slabs
             * between tokens and a token whose experts are all in memory takes seconds */
            pin(g_slab_buf[slab / SLABS_PER_BUFFER].contents, (size_t)SLABS_PER_BUFFER * g_unit);
        }
        for (int u = 0; u < xd->units; u++) {
            g_slab_owner[slab + u] = il * N_EXPERT + e;
            g_slab_units[slab + u] = u ? 0 : xd->units;
            g_slab_tick[slab + u] = g_tick;
        }
        g_slab_of[il][e] = slab + 1;
        g_misses++;
        n_miss++;
        /* the parts one after the other into the slab, in pieces of PIECE bytes; a piece is all of the up matrix or
         * all of the down matrix (the half it belongs to) */
        const size_t up_bytes = egt_bytes(xd->up, EXPERT_FF, HID);
        uint8_t *base = slab_bytes(slab);
        size_t at = 0;
        for (int p = 0; p < xd->n_parts; p++) {
            const xpart *pt = &xd->part[p];
            for (size_t o = 0; o < pt->len;) {
                size_t len = pt->len - o < PIECE ? pt->len - o : PIECE;
                if (at + o < up_bytes && at + o + len > up_bytes) len = up_bytes - (at + o);
                pieces[n].shard = pt->shard;
                pieces[n].owner = k;
                pieces[n].half = at + o >= up_bytes;
                pieces[n].off = (off_t)(pt->off + o);
                pieces[n].dst = base + at + o;
                pieces[n].len = len;
                n++;
                o += len;
            }
            at += pt->len;
        }
        g_bytes_read += xd->bytes;
    }
    g_read_n = n;
    if (n) {
        gpu_busy_begin();
        readers_give(pieces, n);
    } else {
        /* diagnostic: DS4_ERGO_TEST_GAP_US puts a pause where a read would be, to see what waits alone cost the GPU */
        static int gap_us = -1;
        if (gap_us < 0) gap_us = getenv("DS4_ERGO_TEST_GAP_US") ? atoi(getenv("DS4_ERGO_TEST_GAP_US")) : 0;
        if (gap_us) {
            gpu_busy_begin();
            usleep((useconds_t)gap_us);
            gpu_busy_end();
        }
    }
    g_t_read += now_s() - t0;
    return n_miss;
}

/* waits until the k-th expert given to experts_begin() is in its slab (at once if it was in memory) */
static void experts_wait_one(int k) {
    if (!g_read_n) return;
    const double t0 = now_s();
    readers_wait_one(k);
    g_t_read += now_s() - t0;
}

/* waits for the reads experts_begin() started */
static void experts_end(void) {
    if (!g_read_n) return;
    const double t0 = now_s();
    readers_wait();
    gpu_busy_end();
    g_read_n = 0;
    g_t_read += now_s() - t0;
}

/* ---- GPU work ---- */

/* n rows: a simdgroup of 32 threads a row, ROWS_PER_GROUP rows a threadgroup (the kernels' constant) */
enum { ROWS_PER_GROUP = 8, SIMD_WIDTH = 32 };
static void rows(id<MTLComputeCommandEncoder> enc, NSUInteger n) {
    [enc dispatchThreadgroups:MTLSizeMake((n + ROWS_PER_GROUP - 1) / ROWS_PER_GROUP, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(ROWS_PER_GROUP * SIMD_WIDTH, 1, 1)];
}

/* v[y] = W v[x], W bfloat16 [n_out][n_in]; x and y are float32 slots of the buffer v */
static void enc_bf16_in(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> w, NSUInteger w_off, id<MTLBuffer> v, size_t x, size_t y, uint32_t n_out, uint32_t n_in, uint32_t flags) {
    kernel_args a = {n_in, n_out, flags, 0};
    [enc setComputePipelineState:g_bf16];
    [enc setBuffer:w offset:w_off atIndex:0];
    [enc setBuffer:v offset:(NSUInteger)x * sizeof(float) atIndex:1];
    [enc setBuffer:v offset:(NSUInteger)y * sizeof(float) atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    rows(enc, n_out);
}

static void enc_mxfp4_in(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> nib, NSUInteger nib_off, id<MTLBuffer> sc, NSUInteger sc_off, id<MTLBuffer> v, size_t x, size_t y, uint32_t n_out, uint32_t n_in, uint32_t flags) {
    kernel_args a = {n_in, n_out, flags, 0};
    [enc setComputePipelineState:g_mxfp4];
    [enc setBuffer:nib offset:nib_off atIndex:0];
    [enc setBuffer:sc offset:sc_off atIndex:1];
    [enc setBuffer:v offset:(NSUInteger)x * sizeof(float) atIndex:2];
    [enc setBuffer:v offset:(NSUInteger)y * sizeof(float) atIndex:3];
    [enc setBytes:&a length:sizeof(a) atIndex:4];
    rows(enc, n_out);
}

/* The same products for n_tok tokens at once (MAX_TOK at most): at[2 t] is token t's input and at[2 t + 1] its
 * output, float32 slots of the buffer v. */
enum { MAX_TOK = 8 };
typedef struct { uint32_t at[2 * MAX_TOK]; } tok_at;
static void enc_bf16_tok(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> w, NSUInteger w_off, id<MTLBuffer> v, const tok_at *where, int n_tok, uint32_t n_out, uint32_t n_in, uint32_t flags) {
    kernel_args a = {n_in, n_out, flags, (uint32_t)n_tok};
    [enc setComputePipelineState:g_bf16_tok];
    [enc setBuffer:w offset:w_off atIndex:0];
    [enc setBuffer:v offset:0 atIndex:1];
    [enc setBytes:&a length:sizeof(a) atIndex:2];
    [enc setBytes:where length:sizeof(*where) atIndex:3];
    rows(enc, n_out);
}

static void enc_mxfp4_tok(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> nib, NSUInteger nib_off, id<MTLBuffer> sc, NSUInteger sc_off, id<MTLBuffer> v, const tok_at *where, int n_tok, uint32_t n_out, uint32_t n_in, uint32_t flags) {
    kernel_args a = {n_in, n_out, flags, (uint32_t)n_tok};
    [enc setComputePipelineState:g_mxfp4_tok];
    [enc setBuffer:nib offset:nib_off atIndex:0];
    [enc setBuffer:sc offset:sc_off atIndex:1];
    [enc setBuffer:v offset:0 atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc setBytes:where length:sizeof(*where) atIndex:4];
    rows(enc, n_out);
}

/* the same in the token-at-a-time scratch buffer */
static void enc_bf16(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> w, NSUInteger w_off, int x, int y, uint32_t n_out, uint32_t n_in, uint32_t flags) {
    enc_bf16_in(enc, w, w_off, g_s, (size_t)x, (size_t)y, n_out, n_in, flags);
}

/* --spine q8 (a labelled NON-EXACT option, off by default; ds4_ergo_q8.h): the matrices of the spine file used in 8
 * bits, by kind and layer (NULL: released bfloat16), each a buffer laid over the mapped file (codes, then scales).
 * Without the switch every entry is NULL and every product below is the released model's. */
static int g_spine;
static const sp_entry *g_sp[SP_KINDS][N_LAYER];
static id<MTLBuffer> g_spb[SP_KINDS][N_LAYER];
static NSUInteger g_spo[SP_KINDS][N_LAYER];
static uint8_t *g_sp_map;
static double g_sp_freed;                                       /* bytes of bfloat16 no longer kept in memory, less the 8-bit ones */

/* opens the spine file, checks that it was made from this model's weights (every matrix's name, shape and the hash
 * of its source bytes), and picks the matrices to use in 8 bits: those of the file, only those of `use_text` if it is
 * given, less those of `keep_text` (the lists' syntax: sp_parse_list). As the CUDA engine's spine_open. */
static void spine_open(const model *m, const char *path, const char *use_text, const char *keep_text) {
    static uint8_t use[SP_KINDS][SP_LAYERS], keep[SP_KINDS][SP_LAYERS];
    char err[200];
    if (use_text && sp_parse_list(use_text, use, err, sizeof(err))) die("--spine-use: %s", err);
    if (keep_text && sp_parse_list(keep_text, keep, err, sizeof(err))) die("--spine-keep: %s", err);
    const int fd = open(path, O_RDONLY);
    if (fd < 0) die("--spine q8: cannot open %s (%s); make it with ergo-spine8 MODEL_DIR [--out FILE]", path, strerror(errno));
    struct stat st;
    if (fstat(fd, &st) != 0) die("--spine q8: cannot read %s", path);
    g_sp_map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (g_sp_map == MAP_FAILED) die("--spine q8: cannot map %s: %s", path, strerror(errno));
    uint32_t hv[4];
    uint64_t size;
    memcpy(hv, g_sp_map + 8, sizeof(hv));
    memcpy(&size, g_sp_map + 24, 8);
    if ((uint64_t)st.st_size < SP_TABLE || memcmp(g_sp_map, "ERGOSPN1", 8) || hv[0] != 1 || hv[2] != SP_BLOCK || hv[3] != SP_ENTRY ||
        size != (uint64_t)st.st_size || !hv[1] || hv[1] > 4096 || SP_TABLE + (uint64_t)hv[1] * SP_ENTRY > size)
        die("--spine q8: %s is not a whole spine file of version 1 (ergo-spine8 writes it)", path);
    const int n = (int)hv[1];
    const sp_entry *ent = (const sp_entry *)(g_sp_map + SP_TABLE);
    int used = 0, by_kind[SP_KINDS] = {0};
    double q_bytes = 0, bf_bytes = 0;
    for (int i = 0; i < n; i++) {
        const sp_entry *e = &ent[i];
        const int k = e->kind, il = e->layer;
        if (k >= SP_KINDS || k == SP_GATE || il >= N_LAYER || e->type != 1) die("--spine q8: %s: entry %d is of no kind this engine knows", path, i);
        if ((k == SP_UP0 || k == SP_DOWN0 || k == SP_HEAD) && il != 0) die("--spine q8: %s: entry %d has a layer", path, i);
        char want[160];
        const void *src = NULL;
        uint32_t n_out = 0, n_in = 0, turned = 0;
        const layer_w *L = &m->layers[il];
        switch (k) {
        case SP_WQKV: snprintf(want, sizeof(want), "layers.%d.attention.wqkv.weight", il); src = L->wqkv; n_out = QKV_OUT; n_in = HID; break;
        case SP_WO: snprintf(want, sizeof(want), "layers.%d.attention.wo.weight", il); src = L->wo; n_out = HID; n_in = HID; break;
        case SP_SUP: snprintf(want, sizeof(want), "layers.%d.feed_forward.shared_up_proj", il); src = L->shared_up; n_out = SHARED_FF; n_in = HID; turned = 1; break;
        case SP_SDOWN: snprintf(want, sizeof(want), "layers.%d.feed_forward.shared_down_proj", il); src = L->shared_down; n_out = HID; n_in = SHARED_FF; turned = 1; break;
        case SP_UP0: snprintf(want, sizeof(want), "layers.0.feed_forward.up.weight"); src = m->layers[0].up; n_out = DENSE_FF; n_in = HID; break;
        case SP_DOWN0: snprintf(want, sizeof(want), "layers.0.feed_forward.down.weight"); src = m->layers[0].down; n_out = HID; n_in = DENSE_FF; break;
        default: snprintf(want, sizeof(want), "output.weight"); src = m->head; n_out = VOCAB; n_in = HID; break;
        }
        if (!src || strncmp(e->name, want, sizeof(e->name)) || e->n_out != n_out || e->n_in != n_in || e->transposed != turned)
            die("--spine q8: %s: entry %d (%.80s) is not %s of %u x %u", path, i, e->name, want, n_out, n_in);
        const uint64_t bytes = sp_codes_bytes(n_out, n_in) + sp_scale_bytes(n_out, n_in);
        if ((e->offset & (SP_ALIGN - 1)) || e->offset + bytes > size) die("--spine q8: %s: %s lies outside the file", path, want);
        if (sp_hash(src, (uint64_t)n_out * n_in * 2) != e->src_hash)
            die("--spine q8: %s was not made from this model's %s (its bytes differ): make it again with ergo-spine8", path, want);
        if (g_sp[k][il]) die("--spine q8: %s holds %s twice", path, want);
        if ((use_text && !use[k][il]) || keep[k][il]) continue;
        g_sp[k][il] = e;
        used++;
        by_kind[k]++;
        q_bytes += (double)bytes;
        bf_bytes += (double)n_out * n_in * 2;
    }
    g_sp_freed = bf_bytes - q_bytes;
    fprintf(stderr, "ds4-ergo: --spine q8, NOT the released weights' results: %d of the %d matrices of %s in 8 bits (", used, n, path);
    for (int k = 0, first = 1; k < SP_KINDS; k++)
        if (by_kind[k]) { fprintf(stderr, "%s%s %d", first ? "" : ", ", SP_KIND_NAME[k], by_kind[k]); first = 0; }
    fprintf(stderr, "), %.2f GiB in place of %.2f GiB\n", q_bytes / 1073741824.0, bf_bytes / 1073741824.0);
}

/* --spine q8: a buffer over each matrix used in 8 bits (once the Metal device exists) */
static void spine_buffers(void) {
    for (int k = 0; k < SP_KINDS; k++)
        for (int il = 0; il < N_LAYER; il++) {
            const sp_entry *e = g_sp[k][il];
            if (e) g_spb[k][il] = buffer_over(g_sp_map + e->offset, (size_t)(sp_codes_bytes(e->n_out, e->n_in) + sp_scale_bytes(e->n_out, e->n_in)), &g_spo[k][il]);
        }
}

/* a product of the spine in the token-at-a-time scratch buffer: with --spine q8 for a matrix of the spine file the
 * 8-bit kernel, else the released bfloat16 one (w at w_off) */
static void enc_spine(id<MTLComputeCommandEncoder> enc, int kind, int il, id<MTLBuffer> w, NSUInteger w_off, int x, int y,
                      uint32_t n_out, uint32_t n_in, uint32_t flags) {
    if (g_sp[kind][il])
        q8m_enc(enc, g_spb[kind][il], g_spo[kind][il], g_spb[kind][il], g_spo[kind][il] + (NSUInteger)sp_codes_bytes(n_out, n_in),
                g_s, (size_t)x, (size_t)y, n_out, n_in, flags);
    else enc_bf16(enc, w, w_off, x, y, n_out, n_in, flags);
}

/* where expert e of layer il is in memory: its buffer, and where its up and its down matrix begin there */
static id<MTLBuffer> expert_in_memory(int il, int e, NSUInteger *up_at, NSUInteger *down_at) {
    const int slab = g_slab_of[il][e] - 1;
    *up_at = (NSUInteger)(slab % SLABS_PER_BUFFER) * g_unit;
    *down_at = *up_at + egt_bytes(g_x[il][e].up, EXPERT_FF, HID);
    return g_slab_buf[slab / SLABS_PER_BUFFER];
}

/* expert e of layer il from its slab: up (rounded, relu^2) from slot x to mid, then down (rounded) to y; each matrix
 * with the kernel of its type (an MXFP4 matrix: its codes, then its scales) */
static void enc_expert_in(id<MTLComputeCommandEncoder> enc, int il, int e, id<MTLBuffer> v, size_t x, size_t mid, size_t y) {
    NSUInteger up_at, down_at;
    id<MTLBuffer> b = expert_in_memory(il, e, &up_at, &down_at);
    const xdesc *xd = &g_x[il][e];
    if (xd->up == EGT_MXFP4) enc_mxfp4_in(enc, b, up_at, b, up_at + UP_NIB_BYTES, v, x, mid, EXPERT_FF, HID, F_ROUND | F_RELU2);
    else q2m_enc(enc, xd->up, b, up_at, v, x, mid, EXPERT_FF, HID, F_ROUND | F_RELU2);
    if (xd->down == EGT_MXFP4) enc_mxfp4_in(enc, b, down_at, b, down_at + DOWN_NIB_BYTES, v, mid, y, HID, EXPERT_FF, F_ROUND);
    else q2m_enc(enc, xd->down, b, down_at, v, mid, y, HID, EXPERT_FF, F_ROUND);
}

/* as the token's k-th expert, in the token-at-a-time scratch buffer */
static void enc_expert(id<MTLComputeCommandEncoder> enc, int il, int e, int k) {
    enc_expert_in(enc, il, e, g_s, S_X, (size_t)S_MID + (size_t)k * EXPERT_FF, (size_t)S_Y + (size_t)k * HID);
}

/* where the GPU's time goes: the four kinds of work a token gives it */
enum { W_QKV, W_OUT, W_FFN, W_HEAD, W_KINDS };
static double g_t_kind[W_KINDS];

static void run(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> enc, int kind) {
    const double t0 = now_s();
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) die("Metal: %s", cb.error.localizedDescription.UTF8String);
    g_t_gpu += now_s() - t0;
    g_t_kind[kind] += now_s() - t0;
}

/* Work handed to the GPU without waiting for it: send() commits, sent_wait() waits for all of it (the queue runs
 * its buffers in the order they were committed). */
static NSMutableArray<id<MTLCommandBuffer>> *g_sent;
static void send(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> enc) {
    [enc endEncoding];
    [cb commit];
    if (!g_sent) g_sent = [NSMutableArray new];
    [g_sent addObject:cb];
}
static void sent_wait(int kind) {
    const double t0 = now_s();
    for (id<MTLCommandBuffer> cb in g_sent) {
        [cb waitUntilCompleted];
        if (cb.error) die("Metal: %s", cb.error.localizedDescription.UTF8String);
    }
    [g_sent removeAllObjects];
    g_t_gpu += now_s() - t0;
    g_t_kind[kind] += now_s() - t0;
}

/* A GPU whose work comes in pieces with waits between them is taken for idle by its power manager, which lowers
 * its clocks: with a 10 ms pause a layer and no reads at all, a token's GPU time went from 0.18 s to 1.0 s, whether
 * the CPU slept or span in the pause. As the Kimi K3 Metal path does, a thread keeps one threadgroup of
 * arithmetic-only work running on a queue of its own (no memory traffic, a few watts). DS4_ERGO_KEEPALIVE=0 turns
 * it off, =1 runs it only while experts are read, =2 (the default) for the whole run. */
static id<MTLCommandQueue> g_alive_queue;
static id<MTLBuffer> g_alive_buffer;
static id<MTLComputePipelineState> g_alive;
static int g_alive_mode;
static _Atomic int g_alive_on, g_alive_stop;
static dispatch_semaphore_t g_alive_done;

static void keep_alive_start(void) {
    const char *e = getenv("DS4_ERGO_KEEPALIVE");
    g_alive_mode = e ? atoi(e) : 2;
    if (g_alive_mode <= 0 || !g_alive) { g_alive_mode = 0; return; }
    const char *it = getenv("DS4_ERGO_KEEPALIVE_ITERS");
    const uint32_t iters = it ? (uint32_t)atoi(it) : 1200000u;
    const char *tg = getenv("DS4_ERGO_KEEPALIVE_TGS");
    const NSUInteger groups = tg && atoi(tg) > 0 ? (NSUInteger)atoi(tg) : 1;
    g_alive_queue = [g_dev newCommandQueueWithMaxCommandBufferCount:1];
    g_alive_buffer = [g_dev newBufferWithLength:groups * 256 * sizeof(float) options:MTLResourceStorageModeShared];
    memset(g_alive_buffer.contents, 0, g_alive_buffer.length);
    g_alive_done = dispatch_semaphore_create(0);
    g_alive_on = g_alive_mode == 2;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        while (!g_alive_stop) {
            if (!g_alive_on) { usleep(200); continue; }
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [g_alive_queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:g_alive];
                [enc setBuffer:g_alive_buffer offset:0 atIndex:0];
                [enc setBytes:&iters length:sizeof(iters) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        }
        dispatch_semaphore_signal(g_alive_done);
    });
}

static void keep_alive_end(void) {
    if (!g_alive_mode) return;
    g_alive_stop = 1;
    dispatch_semaphore_wait(g_alive_done, DISPATCH_TIME_FOREVER);
}

/* mode 1: on only while experts are read */
static void gpu_busy_begin(void) { if (g_alive_mode == 1) g_alive_on = 1; }
static void gpu_busy_end(void) { if (g_alive_mode == 1) g_alive_on = 0; }

/* DS4_ERGO_LOOKAHEAD_STATS=1: how well a layer's experts can be told before its own router runs. Two early
 * guesses, both with the layer's own router on an earlier state of the stream: "before attention" (the layer's
 * input) and "a layer early" (after the previous layer's attention, before that layer's experts). Counted: of the
 * experts a layer had to read, how many the guess named; of the experts a guess would have had read, how many the
 * layer then used. */
static int g_look = -1;
static int g_guess[2][N_LAYER][TOP_K];
static uint64_t g_look_need[2], g_look_need_named[2], g_look_extra[2], g_look_extra_used[2];

static void look_score(int which, int il, const int *pick) {
    for (int k = 0; k < TOP_K; k++) {
        if (!g_slab_of[il][pick[k]]) {                      /* the layer has to read this one */
            g_look_need[which]++;
            for (int j = 0; j < TOP_K; j++) if (g_guess[which][il][j] == pick[k]) { g_look_need_named[which]++; break; }
        }
        const int g = g_guess[which][il][k];
        if (!g_slab_of[il][g]) {                            /* the guess would have had this one read */
            g_look_extra[which]++;
            for (int j = 0; j < TOP_K; j++) if (pick[j] == g) { g_look_extra_used[which]++; break; }
        }
    }
}

typedef struct { float *logit; const uint16_t *gate; const float *x; } router_job;
static void router_rows(void *p, size_t b, size_t e) {
    const router_job *r = p;
    for (size_t i = b; i < e; i++) r->logit[i] = dot_bf16(r->gate + i * HID, r->x, HID);
}

static void router_rows(void *p, size_t b, size_t e);

/* the experts layer il's router would pick if the stream were h */
static void guess_experts(const model *m, int il, const float *h, int *pick) {
    static float x[HID];
    float logit[N_EXPERT], weight[TOP_K];
    ffn_input(&m->layers[il], h, x);
    router_job r = {logit, side_gate(il), x};
    parallel_for(N_EXPERT, 16, router_rows, &r);
    route(&m->layers[il], logit, pick, weight);
}

/* DS4_ERGO_HALF_STATS=1: for the experts a layer had to read in generation, how long before the whole expert its up
 * projection was in memory, how long a whole expert waited before it was sent to the GPU, and how long the GPU's
 * work took after the layer's last read. */
static struct { uint64_t experts, layers; double up_before_whole, whole_to_sent, last_up_before_whole, after_reads; } g_half;

static void layer_metal(const model *m, state *st, int il, int pos, float *h) {
    static float branch[HID];
    const layer_w *L = &m->layers[il];
    float *S = g_s.contents;

    if (g_look < 0) g_look = getenv("DS4_ERGO_LOOKAHEAD_STATS") != NULL;
    if (g_look && il >= 1) guess_experts(m, il, h, g_guess[0][il]);
    attn_input(L, h, S + S_X);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        enc_spine(enc, SP_WQKV, il, g_wqkv[il], g_wqkv_off[il], S_X, S_QKV, QKV_OUT, HID, F_ROUND);
        run(cb, enc, W_QKV);
    }
    attn_mix(L, st, il, pos, S + S_QKV, S + S_MIX);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        enc_spine(enc, SP_WO, il, g_wo[il], g_wo_off[il], S_MIX, S_PROJ, HID, HID, F_ROUND);
        run(cb, enc, W_OUT);
    }
    attn_finish(L, S + S_PROJ, h);
    if (g_look && il + 1 < N_LAYER) guess_experts(m, il + 1, h, g_guess[1][il + 1]);

    ffn_input(L, h, S + S_X);
    if (L->dense) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            enc_spine(enc, SP_UP0, 0, g_up0, g_up0_off, S_X, S_DMID, DENSE_FF, HID, F_ROUND | F_RELU2);
            enc_spine(enc, SP_DOWN0, 0, g_down0, g_down0_off, S_DMID, S_PROJ, HID, DENSE_FF, F_ROUND);
            run(cb, enc, W_FFN);
        }
        memcpy(branch, S + S_PROJ, sizeof(branch));
    } else {
        float logit[N_EXPERT], weight[TOP_K];
        int pick[TOP_K];
        router_job r = {logit, side_gate(il), S + S_X};
        parallel_for(N_EXPERT, 16, router_rows, &r);
        route(L, logit, pick, weight);
        note_route(st, il, pos, pick, weight);
        if (g_look) { look_score(0, il, pick); look_score(1, il, pick); }
        for (int k = 0; k < TOP_K; k++) g_uses[il][pick[k]]++;
        int was_in[TOP_K];
        const int n_miss = experts_begin(L, il, pick, TOP_K, was_in);
        @autoreleasepool {
            /* the shared expert and the experts already in memory run while the others are read, and each of
             * those is sent as soon as its last piece is in (DS4_ERGO_WAVES=0: all of them after the last read) */
            static int waves = -1;
            if (waves < 0) waves = getenv("DS4_ERGO_WAVES") ? atoi(getenv("DS4_ERGO_WAVES")) : 1;
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            const NSUInteger side0 = (NSUInteger)((const uint8_t *)side_shared_up(il) - (const uint8_t *)g_side_map);
            for (int k = 0; k < TOP_K; k++)
                if (was_in[k]) enc_expert(enc, il, pick[k], k);
            enc_spine(enc, SP_SUP, il, g_side, side0, S_X, S_SMID, SHARED_FF, HID, F_ROUND | F_RELU2);
            enc_spine(enc, SP_SDOWN, il, g_side, side0 + SIDE_SQUARE, S_SMID, S_SH, HID, SHARED_FF, F_ROUND);
            send(cb, enc);
            if (n_miss && waves) {
                double last_gap = 0, last_whole = 0;
                for (int k = 0; k < TOP_K; k++) {
                    if (was_in[k]) continue;
                    experts_wait_one(k);
                    id<MTLCommandBuffer> cb2 = [g_queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
                    enc_expert(enc2, il, pick[k], k);
                    send(cb2, enc2);
                    const double sent = now_s(), up = g_rd.t_half[k][0], whole = g_rd.t_half[k][1] > up ? g_rd.t_half[k][1] : up;
                    g_half.experts++;
                    g_half.up_before_whole += whole - up;
                    g_half.whole_to_sent += sent - whole;
                    if (whole > last_whole) { last_whole = whole; last_gap = whole - up; }
                }
                experts_end();
                g_half.layers++;
                g_half.last_up_before_whole += last_gap;
                g_half.after_reads -= now_s();              /* until the GPU is done, added below */
            } else if (n_miss) {
                experts_end();
                id<MTLCommandBuffer> cb2 = [g_queue commandBuffer];
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
                for (int k = 0; k < TOP_K; k++)
                    if (!was_in[k]) enc_expert(enc2, il, pick[k], k);
                send(cb2, enc2);
            }
            sent_wait(W_FFN);
            if (n_miss && waves) g_half.after_reads += now_s();
        }
        moe_combine(L, pick, weight, S + S_Y, S + S_SH, branch);
    }
    ffn_finish(L, branch, h);
}

/* The prompt, a layer at a time for all its tokens. A token read on its own needs some 250 experts from disk, and
 * the next token mostly others, so a prompt read token by token reads the same experts again and again as they
 * pass through the cache. Layer by layer, an expert is read once for all the tokens that use it, and no more than
 * the layer's 256 are wanted at a time.
 *
 * The GPU gets a layer's work in batches, not a token at a time with a wait after each: all the tokens' query/key/
 * value projections, then all their attention outputs, then the experts. The experts' reads and products overlap:
 * the shared expert and the experts already in memory are sent while the reads start, and each expert that had to
 * be read is sent for all the tokens that use it as soon as its last piece is in (the Kimi K3 path's "waves").
 *
 * Every product is the one the token-by-token order does, on the same numbers (a token attends to the earlier ones
 * of the same layer, whose keys and values are stored before it), so the result is the same to the bit: both orders
 * print the same hash. The n tokens are at positions pos0 and on; the keys and values of the positions before
 * pos0 are in the state already. h_last receives the last token's stream after the last layer. */
enum {
    P_X = 0,                                /* a token's vectors in the prompt scratch: the products' input */
    P_QKV = P_X + HID,
    P_MIX = P_QKV + QKV_OUT,
    P_PROJ = P_MIX + HID,                   /* the attention's or the dense MLP's output */
    P_SMID = P_PROJ + HID,
    P_SH = P_SMID + SHARED_FF,
    P_MID = P_SH + HID,                     /* the 8 experts' middles, or the dense MLP's */
    P_Y = P_MID + TOP_K * EXPERT_FF,        /* the 8 experts' outputs */
    P_TOKEN = P_Y + TOP_K * HID,
    PROMPT_WINDOW = 1024,                   /* tokens whose vectors are held at once (0.6 MiB a token) */
    PROMPT_CB_TOKENS = 32                   /* tokens of plain products to a command buffer */
};
_Static_assert(TOP_K * EXPERT_FF == DENSE_FF, "the dense MLP's middle uses the experts' middles");
static id<MTLBuffer> g_p;
static FILE *g_dump;                        /* --dump: every position's stream, as tools/ergo/ergo_ref.c writes it */
/* Tokens a kernel takes at once in the prompt pass, 1 to MAX_TOK: DS4_ERGO_PROMPT_TOKENS for the bfloat16 products
 * (default MAX_TOK) and DS4_ERGO_PROMPT_EXPERT_TOKENS for the experts (default 1). On the 65-token test prompt 8
 * tokens at once took 13 % off the attention's products (6.5 s -> 5.7 s) and made the experts' three times
 * slower than one token at a time, so that they no longer fitted under the reads. */
static int g_prompt_tok, g_prompt_expert_tok;
/* DS4_ERGO_LOOKAHEAD_STATS, prompt pass: experts a layer had to read / of them named by the router run on the
 * layer's input (before its attention) / experts that guess would have had read / of them used */
static uint64_t g_pl_need, g_pl_need_named, g_pl_extra, g_pl_extra_used;
static double g_pl_guess_s, g_pl_attn_s;
/* where the prompt pass's own (CPU) time goes: the stages between the GPU's batches */
enum { H_INPUT, H_MIX, H_FINISH, H_ROUTE, H_PLAN, H_ENCODE, H_COMBINE, H_KINDS };
static double g_t_host[H_KINDS];
static const char *const H_NAME[H_KINDS] = {"attention input", "attention over keys and values", "attention finish and MLP input", "router", "planning the reads", "encoding GPU work", "experts' combine"};

static void prompt_by_layer(const model *m, state *st, const int *prompt, int pos0, int n, float *h_last) {
    static float branch[HID];
    const int window = n < PROMPT_WINDOW ? n : PROMPT_WINDOW;
    if (!g_prompt_tok) {
        const char *e = getenv("DS4_ERGO_PROMPT_TOKENS");
        g_prompt_tok = e && atoi(e) >= 1 && atoi(e) <= MAX_TOK ? atoi(e) : MAX_TOK;
        e = getenv("DS4_ERGO_PROMPT_EXPERT_TOKENS");
        g_prompt_expert_tok = e && atoi(e) >= 1 && atoi(e) <= MAX_TOK ? atoi(e) : 1;
    }
    if (!g_p || g_p.length < (NSUInteger)window * P_TOKEN * sizeof(float)) {
        g_p = [g_dev newBufferWithLength:(NSUInteger)window * P_TOKEN * sizeof(float) options:MTLResourceStorageModeShared];
        if (!g_p) die("Metal refused a buffer for the prompt's vectors");
    }
    float *P = g_p.contents;
    float *H = xmalloc((size_t)n * HID * sizeof(float));
    float *weight = xmalloc((size_t)window * TOP_K * sizeof(float));
    int *pick = xmalloc((size_t)window * TOP_K * sizeof(int)), *pairs = xmalloc((size_t)window * TOP_K * sizeof(int));
    for (int t = 0; t < n; t++) memcpy(H + (size_t)t * HID, m->embed + (size_t)prompt[t] * HID, HID * sizeof(float));
    float *D = NULL;                                        /* --dump: [n][1 + N_LAYER][HID] */
    if (g_dump) {
        if ((size_t)n * (N_LAYER + 1) * HID * sizeof(float) > ((size_t)8 << 30)) die("--dump: a prompt of %d tokens is too long to dump", n);
        D = xmalloc((size_t)n * (N_LAYER + 1) * HID * sizeof(float));
        for (int t = 0; t < n; t++) memcpy(D + (size_t)t * (N_LAYER + 1) * HID, H + (size_t)t * HID, HID * sizeof(float));
    }
    for (int il = 0; il < N_LAYER; il++) {
        const layer_w *L = &m->layers[il];
        if (D && il > 0)                                    /* the streams after the layer before this one */
            for (int t = 0; t < n; t++) memcpy(D + ((size_t)t * (N_LAYER + 1) + (size_t)il) * HID, H + (size_t)t * HID, HID * sizeof(float));
        for (int w0 = 0; w0 < n; w0 += window) @autoreleasepool {
            const int wn = n - w0 < window ? n - w0 : window;
            #define AT(t, slot) ((size_t)(t) * P_TOKEN + (slot))
            /* A plain product for every token of the window, PROMPT_CB_TOKENS to a command buffer. The body is
             * given a group of n_tok tokens starting at t: `where` says where each one's input (slot x) and output
             * (slot y) are; with one token to a group (DS4_ERGO_PROMPT_TOKENS=1) the one-token kernels are used. */
            #define FOR_ALL_TOKENS(x, y, body) \
                for (int t0 = 0; t0 < wn; t0 += PROMPT_CB_TOKENS) { \
                    id<MTLCommandBuffer> cb = [g_queue commandBuffer]; \
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder]; \
                    for (int t = t0; t < wn && t < t0 + PROMPT_CB_TOKENS; t += g_prompt_tok) { \
                        const int n_tok = wn - t < g_prompt_tok ? wn - t : g_prompt_tok; \
                        tok_at where = {{0}}; \
                        for (int i = 0; i < n_tok; i++) { where.at[2 * i] = (uint32_t)AT(t + i, x); where.at[2 * i + 1] = (uint32_t)AT(t + i, y); } \
                        body \
                    } \
                    send(cb, enc); \
                }
            #define BF16_ALL(w, w_off, x, y, n_out, n_in, flags) \
                FOR_ALL_TOKENS(x, y, \
                    if (g_prompt_tok > 1) enc_bf16_tok(enc, w, w_off, g_p, &where, n_tok, n_out, n_in, flags); \
                    else enc_bf16_in(enc, w, w_off, g_p, AT(t, x), AT(t, y), n_out, n_in, flags);)
            /* the same for a product of the spine: with --spine q8 for a matrix of the spine file the 8-bit kernels */
            #define SPINE_ALL(kind, sl, w, w_off, x, y, n_out, n_in, flags) \
                if (g_sp[kind][sl]) { \
                    id<MTLBuffer> qb_ = g_spb[kind][sl]; \
                    const NSUInteger qo_ = g_spo[kind][sl], so_ = qo_ + (NSUInteger)sp_codes_bytes(n_out, n_in); \
                    FOR_ALL_TOKENS(x, y, \
                        if (g_prompt_tok > 1) q8m_enc_tok(enc, qb_, qo_, qb_, so_, g_p, where.at, n_tok, n_out, n_in, flags); \
                        else q8m_enc(enc, qb_, qo_, qb_, so_, g_p, AT(t, x), AT(t, y), n_out, n_in, flags);) \
                } else { BF16_ALL(w, w_off, x, y, n_out, n_in, flags) }
            uint8_t guessed[N_EXPERT] = {0};
            if (g_look < 0) g_look = getenv("DS4_ERGO_LOOKAHEAD_STATS") != NULL;
            const double t_layer = now_s();
            if (g_look && !L->dense) {
                for (int t = 0; t < wn; t++) {
                    int g[TOP_K];
                    guess_experts(m, il, H + (size_t)(w0 + t) * HID, g);
                    for (int k = 0; k < TOP_K; k++) guessed[g[k]] = 1;
                }
                g_pl_guess_s += now_s() - t_layer;
            }
            const double t_attn = now_s();
            double th = now_s();
            #define HOST(kind) do { const double t_now = now_s(); g_t_host[kind] += t_now - th; th = t_now; } while (0)
            for (int t = 0; t < wn; t++) attn_input(L, H + (size_t)(w0 + t) * HID, P + AT(t, P_X));
            HOST(H_INPUT);
            SPINE_ALL(SP_WQKV, il, g_wqkv[il], g_wqkv_off[il], P_X, P_QKV, QKV_OUT, HID, F_ROUND)
            HOST(H_ENCODE);
            sent_wait(W_QKV);
            th = now_s();
            for (int t = 0; t < wn; t++) attn_mix(L, st, il, pos0 + w0 + t, P + AT(t, P_QKV), P + AT(t, P_MIX));
            HOST(H_MIX);
            SPINE_ALL(SP_WO, il, g_wo[il], g_wo_off[il], P_MIX, P_PROJ, HID, HID, F_ROUND)
            HOST(H_ENCODE);
            sent_wait(W_OUT);
            th = now_s();
            for (int t = 0; t < wn; t++) {
                float *h = H + (size_t)(w0 + t) * HID;
                attn_finish(L, P + AT(t, P_PROJ), h);
                ffn_input(L, h, P + AT(t, P_X));
            }
            HOST(H_FINISH);
            if (L->dense) {
                SPINE_ALL(SP_UP0, 0, g_up0, g_up0_off, P_X, P_MID, DENSE_FF, HID, F_ROUND | F_RELU2)
                SPINE_ALL(SP_DOWN0, 0, g_down0, g_down0_off, P_MID, P_PROJ, HID, DENSE_FF, F_ROUND)
                sent_wait(W_FFN);
                for (int t = 0; t < wn; t++) ffn_finish(L, P + AT(t, P_PROJ), H + (size_t)(w0 + t) * HID);
                continue;
            }
            for (int t = 0; t < wn; t++) {                  /* where each token's experts are */
                float logit[N_EXPERT];
                router_job r = {logit, side_gate(il), P + AT(t, P_X)};
                parallel_for(N_EXPERT, 16, router_rows, &r);
                route(L, logit, pick + t * TOP_K, weight + t * TOP_K);
                note_route(st, il, pos0 + w0 + t, pick + t * TOP_K, weight + t * TOP_K);
                for (int k = 0; k < TOP_K; k++) g_uses[il][pick[t * TOP_K + k]]++;
            }
            HOST(H_ROUTE);
            /* every expert the window needs, once, and which (token, place) pairs use each */
            int all[N_EXPERT], was_in[N_EXPERT], index_of[N_EXPERT], first[N_EXPERT + 1], fill[N_EXPERT], n_all = 0;
            memset(index_of, -1, sizeof(index_of));
            for (int i = 0; i < wn * TOP_K; i++)
                if (index_of[pick[i]] < 0) { index_of[pick[i]] = n_all; all[n_all++] = pick[i]; }
            memset(first, 0, sizeof(first));
            for (int i = 0; i < wn * TOP_K; i++) first[index_of[pick[i]] + 1]++;
            for (int j = 0; j < n_all; j++) first[j + 1] += first[j];
            memcpy(fill, first, sizeof(fill));
            for (int i = 0; i < wn * TOP_K; i++) pairs[fill[index_of[pick[i]]]++] = i;
            g_pl_attn_s += now_s() - t_attn;
            if (g_look) {
                uint8_t used[N_EXPERT] = {0};
                for (int j = 0; j < n_all; j++) {
                    used[all[j]] = 1;
                    if (!g_slab_of[il][all[j]]) { g_pl_need++; g_pl_need_named += guessed[all[j]]; }
                }
                for (int e = 0; e < N_EXPERT; e++)
                    if (guessed[e] && !g_slab_of[il][e]) { g_pl_extra++; g_pl_extra_used += used[e]; }
            }
            experts_begin(L, il, all, n_all, was_in);       /* the reads start */
            HOST(H_PLAN);
            const NSUInteger side0 = (NSUInteger)((const uint8_t *)side_shared_up(il) - (const uint8_t *)g_side_map);
            SPINE_ALL(SP_SUP, il, g_side, side0, P_X, P_SMID, SHARED_FF, HID, F_ROUND | F_RELU2)
            SPINE_ALL(SP_SDOWN, il, g_side, side0 + SIDE_SQUARE, P_SMID, P_SH, HID, SHARED_FF, F_ROUND)
            for (int pass = 0; pass < 2; pass++)            /* the experts in memory first, then each as it arrives */
                for (int j = 0; j < n_all; j++) {
                    if (was_in[j] != (pass == 0)) continue;
                    if (pass) experts_wait_one(j);
                    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    NSUInteger up_at, down_at;
                    id<MTLBuffer> sb = expert_in_memory(il, all[j], &up_at, &down_at);
                    const xdesc *xd = &g_x[il][all[j]];
                    for (int q = first[j]; q < first[j + 1]; q += g_prompt_expert_tok) {   /* the tokens that use it, a group at a time */
                        const int n_tok = first[j + 1] - q < g_prompt_expert_tok ? first[j + 1] - q : g_prompt_expert_tok;
                        tok_at up = {{0}}, down = {{0}};
                        for (int i = 0; i < n_tok; i++) {
                            const int t = pairs[q + i] / TOP_K, k = pairs[q + i] % TOP_K;
                            up.at[2 * i] = (uint32_t)AT(t, P_X);
                            up.at[2 * i + 1] = down.at[2 * i] = (uint32_t)(AT(t, P_MID) + (size_t)k * EXPERT_FF);
                            down.at[2 * i + 1] = (uint32_t)(AT(t, P_Y) + (size_t)k * HID);
                        }
                        if (g_prompt_expert_tok > 1) {
                            if (xd->up == EGT_MXFP4) enc_mxfp4_tok(enc, sb, up_at, sb, up_at + UP_NIB_BYTES, g_p, &up, n_tok, EXPERT_FF, HID, F_ROUND | F_RELU2);
                            else q2m_enc_tok(enc, xd->up, sb, up_at, g_p, up.at, n_tok, EXPERT_FF, HID, F_ROUND | F_RELU2);
                            if (xd->down == EGT_MXFP4) enc_mxfp4_tok(enc, sb, down_at, sb, down_at + DOWN_NIB_BYTES, g_p, &down, n_tok, HID, EXPERT_FF, F_ROUND);
                            else q2m_enc_tok(enc, xd->down, sb, down_at, g_p, down.at, n_tok, HID, EXPERT_FF, F_ROUND);
                        } else enc_expert_in(enc, il, all[j], g_p, up.at[0], up.at[1], down.at[1]);
                    }
                    send(cb, enc);
                }
            HOST(H_ENCODE);                                 /* includes the waits for experts to arrive */
            experts_end();
            sent_wait(W_FFN);
            th = now_s();
            for (int t = 0; t < wn; t++) {
                moe_combine(L, pick + t * TOP_K, weight + t * TOP_K, P + AT(t, P_Y), P + AT(t, P_SH), branch);
                ffn_finish(L, branch, H + (size_t)(w0 + t) * HID);
            }
            HOST(H_COMBINE);
            #undef HOST
            #undef BF16_ALL
            #undef FOR_ALL_TOKENS
            #undef AT
        }
    }
    memcpy(h_last, H + (size_t)(n - 1) * HID, HID * sizeof(float));
    if (D) {
        for (int t = 0; t < n; t++) {
            memcpy(D + ((size_t)t * (N_LAYER + 1) + N_LAYER) * HID, H + (size_t)t * HID, HID * sizeof(float));
            if (fwrite(D + (size_t)t * (N_LAYER + 1) * HID, sizeof(float), (size_t)(N_LAYER + 1) * HID, g_dump) != (size_t)(N_LAYER + 1) * HID) die("--dump: cannot write");
        }
        free(D);
    }
    free(H);
    free(weight);
    free(pick);
    free(pairs);
}

/* a running hash of streams: two runs that print the same value computed the same numbers to the bit */
static uint64_t g_stream_hash = 1469598103934665603ull;
static void hash_stream(const float *h) {
    const uint8_t *p = (const uint8_t *)h;
    for (size_t i = 0; i < HID * sizeof(float); i++) g_stream_hash = (g_stream_hash ^ p[i]) * 1099511628211ull;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *dir = NULL, *ids_text = NULL, *check = NULL, *routes = NULL, *dump = NULL, *mirror[MAX_DRIVES - 1] = {NULL};
        int n_mirror = 0;
        int n_gen = 16, n_repeat = 1, stream = 0, serve = 0, ctx = 4096;
        double experts_gib = 0;                             /* 0: from the machine's memory, below */
        const char *spine_file = NULL, *spine_use = NULL, *spine_keep = NULL;
        for (int i = 1; i < argc; i++) {
            if (!strcmp(argv[i], "--ids") && i + 1 < argc) ids_text = argv[++i];
            else if (!strcmp(argv[i], "--gen") && i + 1 < argc) n_gen = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--experts-gib") && i + 1 < argc) experts_gib = atof(argv[++i]);
            else if (!strcmp(argv[i], "--repeat") && i + 1 < argc) n_repeat = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--mirror") && i + 1 < argc) {
                if (n_mirror == MAX_DRIVES - 1) die("--mirror: %d further copies at most", MAX_DRIVES - 1);
                mirror[n_mirror++] = argv[++i];
            }
            else if (!strcmp(argv[i], "--stream")) stream = 1;
            else if (!strcmp(argv[i], "--serve")) serve = 1;
            else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--check") && i + 1 < argc) check = argv[++i];
            else if (!strcmp(argv[i], "--routes") && i + 1 < argc) routes = argv[++i];
            else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
            else if (!strcmp(argv[i], "--spine") && i + 1 < argc) {
                const char *v = argv[++i];
                if (!strcmp(v, "q8")) g_spine = 1;
                else if (!strcmp(v, "bf16")) g_spine = 0;
                else die("--spine is bf16 (as released, the default) or q8");
            }
            else if (!strcmp(argv[i], "--spine-file") && i + 1 < argc) spine_file = argv[++i];
            else if (!strcmp(argv[i], "--spine-use") && i + 1 < argc) spine_use = argv[++i];
            else if (!strcmp(argv[i], "--spine-keep") && i + 1 < argc) spine_keep = argv[++i];
            else if (argv[i][0] != '-' && !dir) dir = argv[i];
            else die("unknown argument %s", argv[i]);
        }
        if (!dir || (!ids_text && !serve)) die("usage: ds4-ergo MODEL_DIR --ids 1,2,3 [--gen N] [--experts-gib G] [--repeat N] [--mirror DIR] [--check PREFIX] [--routes FILE] | --serve [--ctx N]");
        if (n_gen < 1 || experts_gib < 0 || n_repeat < 1) die("--gen and --repeat are at least 1");
        if (dump && (serve || n_repeat != 1)) die("--dump is for one run: no --serve or --repeat");
        if ((spine_file || spine_use || spine_keep) && !g_spine) die("--spine-file, --spine-use and --spine-keep go with --spine q8");
        const int experts_gib_default = experts_gib == 0;
        if (serve && (ids_text || check || n_repeat != 1 || ctx < 2)) die("--serve takes its prompts from standard input: no --ids, --check or --repeat; --ctx is at least 2");
        if (experts_gib == 0) {
            /* what the machine has, less the 39 GiB every token needs and about 33 GiB for the system and other
             * programs; 56 GiB at most: all of it is locked in memory. On a 128 GiB machine 60 GiB could still be
             * locked (2.40 tok/s on the test chat against 2.32 with 56 and 2.20 with 48); 64 could not. */
            uint64_t ram = 0;
            size_t len = sizeof(ram);
            sysctlbyname("hw.memsize", &ram, &len, NULL, 0);
            experts_gib = (double)ram / 1073741824.0 - 72.0;
            if (experts_gib > 56) experts_gib = 56;
            if (experts_gib < 4) die("this machine has %.0f GiB of memory; the model needs 39 GiB in memory for every token and room for experts beside it", (double)ram / 1073741824.0);
        }
        int *prompt = NULL;
        int n_prompt = ids_text ? parse_ids(ids_text, &prompt) : 0;
        if (!n_prompt && !serve) die("--ids is empty");

        g_page = (uintptr_t)sysconf(_SC_PAGESIZE);
        double t0 = now_s();
        {                                                   /* the 2-bit variant: MODEL_DIR/experts/index.json */
            char path[1400];
            snprintf(path, sizeof(path), "%s/experts/index.json", dir);
            g_q2 = g_experts_elsewhere = access(path, R_OK) == 0;
        }
        open_shards(dir);
        static model m;
        load_model(&m);
        experts_setup(&m, dir);
        if (g_spine) {
            char path[1400];
            snprintf(path, sizeof(path), "%s/ergo-spine-q8.bin", dir);
            spine_open(&m, spine_file ? spine_file : path, spine_use, spine_keep);
            if (experts_gib_default) experts_gib += g_sp_freed / 1073741824.0;   /* the memory the 8-bit spine frees */
        }
        {                                                   /* a descriptor for every file on every drive: the 2-bit variant may have a few hundred */
            struct rlimit rl;
            if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur < 4096) {
                rl.rlim_cur = rl.rlim_max < 4096 ? rl.rlim_max : 4096;
                setrlimit(RLIMIT_NOFILE, &rl);
            }
        }
        g_fd = xmalloc((size_t)g_n_shards * sizeof(int));
        for (int i = 0; i < g_n_shards; i++) {
            g_fd[i] = open(g_shards[i].path, O_RDONLY);
            if (g_fd[i] < 0) die("cannot open %s: %s", g_shards[i].path, strerror(errno));
            fcntl(g_fd[i], F_NOCACHE, 1);                   /* an expert is kept in its slab, not a second time in the file cache */
        }
        g_fd_on[0] = g_fd;
        g_rd.per_drive[0] = (int)[NSProcessInfo processInfo].activeProcessorCount;
        for (int k = 0; k < n_mirror; k++) {
            int *fds = xmalloc((size_t)g_n_shards * sizeof(int));
            int found = 0;
            for (int i = 0; i < g_n_shards; i++) {
                char path[2300];
                const char *name = strrchr(g_shards[i].path, '/');
                struct stat st2;
                fds[i] = -1;
                if (g_q2 && i < g_n_model_shards) continue;    /* the 2-bit variant reads experts only from the index's files */
                /* the index's files of the 2-bit variant: in the copy's experts/ */
                snprintf(path, sizeof(path), "%s%s%s", mirror[k], i >= g_n_model_shards ? "/experts" : "", name ? name : g_shards[i].path);
                fds[i] = open(path, O_RDONLY);
                if (fds[i] >= 0 && (fstat(fds[i], &st2) != 0 || (uint64_t)st2.st_size != g_shards[i].size)) { close(fds[i]); fds[i] = -1; }
                if (fds[i] >= 0) { fcntl(fds[i], F_NOCACHE, 1); found++; }
            }
            if (!g_q2) fprintf(stderr, "ds4-ergo: another copy in %s: %d of %d shards%s\n", mirror[k], found, g_n_shards, found ? "" : "; not used");
            else fprintf(stderr, "ds4-ergo: another copy in %s/experts: %d of the index's %d files%s\n", mirror[k], found, g_n_shards - g_n_model_shards, found ? "" : "; not used");
            if (!found) { free(fds); continue; }
            g_fd_on[g_n_drives] = fds;
            g_rd.per_drive[g_n_drives++] = g_rd.per_drive[0] / 2;
        }
        /* DS4_ERGO_READERS=N[:N...]: reader threads of the first drive and of each further copy, in the order given */
        const char *readers = getenv("DS4_ERGO_READERS");
        for (int d = 0; readers && d < g_n_drives; d++) {
            if (atoi(readers) > 0) g_rd.per_drive[d] = atoi(readers) > 256 ? 256 : atoi(readers);
            readers = strchr(readers, ':');
            if (readers) readers++;
        }
        readers_start();
        if (getenv("DS4_ERGO_READ_TRACE")) g_read_trace = fopen(getenv("DS4_ERGO_READ_TRACE"), "w");
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) die("no Metal device");
        g_queue = [g_dev newCommandQueue];
        NSError *err = nil;
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.mathMode = MTLMathModeSafe;                     /* the sums are added in the order the kernels write them */
        if (getenv("DS4_ERGO_LANES") && !strcmp(getenv("DS4_ERGO_LANES"), "interleaved")) opt.preprocessorMacros = @{@"LANES_INTERLEAVED": @1};
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:kKernels options:opt error:&err];
        if (!lib) die("kernels: %s", err.localizedDescription.UTF8String);
        g_bf16 = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"matvec_bf16"] error:&err];
        g_mxfp4 = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"matvec_mxfp4"] error:&err];
        if (g_bf16 && g_mxfp4) g_bf16_tok = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"matvec_bf16_tok"] error:&err];
        if (g_bf16_tok) g_mxfp4_tok = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"matvec_mxfp4_tok"] error:&err];
        if (!g_bf16 || !g_mxfp4) die("kernels: %s", err.localizedDescription.UTF8String);
        g_alive = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"keep_alive"] error:&err];
        if (g_bf16.threadExecutionWidth != SIMD_WIDTH || g_mxfp4.threadExecutionWidth != SIMD_WIDTH ||
            g_bf16.maxTotalThreadsPerThreadgroup < ROWS_PER_GROUP * SIMD_WIDTH)
            die("this GPU runs %lu threads a simdgroup; the kernels are written for %d", (unsigned long)g_bf16.threadExecutionWidth, SIMD_WIDTH);
        if (g_q2) q2m_init(g_dev, opt);                     /* the 2-bit kernels (ds4_ergo_q2_metal.h), in the same safe mode */
        if (g_spine) q8m_init(g_dev, opt);                  /* --spine q8: the 8-bit kernels (ds4_ergo_q8_metal.h) */
        g_s = [g_dev newBufferWithLength:(NSUInteger)S_TOTAL * sizeof(float) options:MTLResourceStorageModeShared];
        if (!g_s) die("Metal refused the scratch buffer");
        for (int il = 0; il < N_LAYER; il++) {
            g_wqkv[il] = buffer_over(m.layers[il].wqkv, (size_t)QKV_OUT * HID * 2, &g_wqkv_off[il]);
            g_wo[il] = buffer_over(m.layers[il].wo, (size_t)HID * HID * 2, &g_wo_off[il]);
        }
        g_up0 = buffer_over(m.layers[0].up, (size_t)DENSE_FF * HID * 2, &g_up0_off);
        g_down0 = buffer_over(m.layers[0].down, (size_t)HID * DENSE_FF * 2, &g_down0_off);
        g_head = buffer_over(m.head, (size_t)VOCAB * HID * 2, &g_head_off);
        if (g_spine) spine_buffers();
        open_side_file(dir, &m);
        const double t_pin = now_s();
        for (int il = 0; il < N_LAYER; il++) {
            if (!g_sp[SP_WQKV][il]) pin(m.layers[il].wqkv, (size_t)QKV_OUT * HID * 2);
            if (!g_sp[SP_WO][il]) pin(m.layers[il].wo, (size_t)HID * HID * 2);
        }
        if (!g_sp[SP_UP0][0]) pin(m.layers[0].up, (size_t)DENSE_FF * HID * 2);
        if (!g_sp[SP_DOWN0][0]) pin(m.layers[0].down, (size_t)HID * DENSE_FF * 2);
        if (!g_sp[SP_HEAD][0]) pin(m.head, (size_t)VOCAB * HID * 2);
        if (!g_spine) pin(g_side_map, SIDE_HEADER + (size_t)(N_LAYER - 1) * SIDE_LAYER);
        else {                                              /* the side file: the routers always, a shared expert's matrices unless in 8 bits */
            pin(g_side_map, SIDE_HEADER);
            for (int il = 1; il < N_LAYER; il++) {
                if (!g_sp[SP_SUP][il]) pin(side_shared_up(il), SIDE_SQUARE);
                if (!g_sp[SP_SDOWN][il]) pin((const uint8_t *)side_shared_up(il) + SIDE_SQUARE, SIDE_SQUARE);
                pin(side_gate(il), SIDE_GATE);
            }
            for (int k = 0; k < SP_KINDS; k++)                 /* the 8-bit matrices in use */
                for (int il = 0; il < N_LAYER; il++) {
                    const sp_entry *e = g_sp[k][il];
                    if (e) pin(g_sp_map + e->offset, (size_t)(sp_codes_bytes(e->n_out, e->n_in) + sp_scale_bytes(e->n_out, e->n_in)));
                }
        }
        fprintf(stderr, "ds4-ergo: %.1f GiB of weights that every token needs brought into memory and kept there in %.1f s\n",
                (double)g_pinned / 1073741824.0, now_s() - t_pin);
        g_n_slabs = (int)(experts_gib * 1073741824.0 / (double)g_unit);
        const int least_slabs = g_q2 ? 4 * TOP_K : 2 * TOP_K;  /* the 2-bit variant: a token's 8 experts may take two slabs each */
        if (g_n_slabs < least_slabs) g_n_slabs = least_slabs;
        if (g_n_slabs > MAX_SLAB_BUFFERS * SLABS_PER_BUFFER) g_n_slabs = MAX_SLAB_BUFFERS * SLABS_PER_BUFFER;
        g_slab_owner = xmalloc((size_t)g_n_slabs * sizeof(int32_t));
        g_slab_units = xmalloc((size_t)g_n_slabs);
        for (int s = 0; s < g_n_slabs; s++) { g_slab_owner[s] = -1; g_slab_units[s] = 1; }
        g_slab_tick = calloc((size_t)g_n_slabs, sizeof(uint64_t));
        if (!g_q2)
            fprintf(stderr, "ds4-ergo: %s; %d shards mapped, kernels built and buffers laid over the weights in %.2f s; room for %d experts in memory (%.1f GiB)\n",
                    g_dev.name.UTF8String, g_n_model_shards, now_s() - t0, g_n_slabs, (double)g_n_slabs * g_unit / 1073741824.0);
        else
            fprintf(stderr, "ds4-ergo: %s; %d shards mapped, kernels built and buffers laid over the weights in %.2f s; room for %d slabs of %.2f MiB "
                    "in memory (%.1f GiB): a 2-bit expert takes one, an MXFP4 expert two\n",
                    g_dev.name.UTF8String, g_n_model_shards, now_s() - t0, g_n_slabs, (double)g_unit / 1048576.0, (double)g_n_slabs * g_unit / 1073741824.0);

        state st = {0};
        st.n_ctx = serve ? ctx : n_prompt + n_gen - 1;
        const size_t cache = (size_t)N_LAYER * (size_t)st.n_ctx * N_KV_HEAD * HEAD_DIM * sizeof(float);
        st.k = xmalloc(cache);
        st.v = xmalloc(cache);
        st.expert_seen = calloc((size_t)N_LAYER * N_EXPERT, 1);
        for (int i = 0; i < HEAD_DIM / 2; i++) st.inv_freq[i] = 1.0 / pow(ROPE_THETA, (double)(2 * i) / (double)HEAD_DIM);
        if (routes && !(st.routes = fopen(routes, "w"))) die("cannot write %s: %s", routes, strerror(errno));
        if (dump) {
            char path[1300];
            snprintf(path, sizeof(path), "%s.hidden.f32", dump);
            if (!(g_dump = fopen(path, "wb"))) die("cannot write %s: %s", path, strerror(errno));
        }
        FILE *ref = NULL;
        float *ref_h = NULL;
        if (check) {
            char path[1300];
            snprintf(path, sizeof(path), "%s.hidden.f32", check);
            if (!(ref = fopen(path, "rb"))) die("cannot read %s: %s", path, strerror(errno));
            ref_h = xmalloc(HID * sizeof(float));
        }

        keep_alive_start();
        static float h[HID];
        float *S = g_s.contents;
        const int check_layers = getenv("DS4_ERGO_CHECK_LAYERS") != NULL;   /* with --check: position 0, layer by layer */
        const int quiet = getenv("DS4_ERGO_QUIET") != NULL;                 /* no line per position */
        int *generated = xmalloc((size_t)n_gen * sizeof(int)), *first_pass = xmalloc((size_t)n_gen * sizeof(int));
        int n_generated = 0, n_first = 0;
        double worst_check = 0;
        /* --serve: a request is a line "gen N ids 1,2,3" on standard input, the whole conversation's ids each time.
         * The positions whose tokens are the same as what the state already holds (have) are not computed again:
         * their keys and values are there, and the experts they used may still be in memory. The reply's ids are
         * written one to a line as they are generated, then "end". */
        int *have = xmalloc((size_t)st.n_ctx * sizeof(int)), n_have = 0;
        char *line = NULL;
        size_t line_cap = 0;
        for (int request = 0; serve || request == 0; request++) {
        int kept = 0;                                       /* positions taken over from the request before */
        if (serve) {
            const int alive = g_alive_on;
            g_alive_on = 0;                                 /* no keep-alive while waiting for a request */
            const ssize_t got = getline(&line, &line_cap, stdin);
            g_alive_on = alive;
            if (got <= 0) break;
            int want = 0;
            const char *ids = strstr(line, "ids ");
            if (sscanf(line, "gen %d", &want) != 1 || want < 1 || !ids) { printf("error a request is: gen N ids 1,2,3\n"); fflush(stdout); continue; }
            free(prompt);
            n_prompt = parse_ids(ids + 4, &prompt);
            if (!n_prompt || n_prompt + want - 1 > st.n_ctx) {
                printf("error %d prompt tokens and %d to generate need more positions than --ctx %d\n", n_prompt, want, st.n_ctx);
                fflush(stdout);
                n_prompt = 0;
                continue;
            }
            n_gen = want;
            free(generated);
            free(first_pass);
            generated = xmalloc((size_t)n_gen * sizeof(int));
            first_pass = xmalloc((size_t)n_gen * sizeof(int));
            while (kept < n_have && kept < n_prompt - 1 && have[kept] == prompt[kept]) kept++;
        }
        /* the prompt a layer at a time, unless it is checked token by token against a reference or
         * DS4_ERGO_PROMPT_BY_TOKEN asks for the token-by-token order (the same numbers, more reads) */
        const int by_layer = !check && n_prompt - kept > 1 && getenv("DS4_ERGO_PROMPT_BY_TOKEN") == NULL;
        for (int pass = 0; pass < n_repeat; pass++) {
            int next = -1;
            double gen_time = 0, gen_gpu = 0, gen_read = 0, prompt_time = 0;
            uint64_t gen_bytes = 0, gen_hits = 0, gen_misses = 0, prompt_misses = g_misses;
            n_generated = 0;
            g_stream_hash = 1469598103934665603ull;
            if (by_layer) {
                const double t1 = now_s(), read1 = g_t_read, gpu1 = g_t_gpu;
                const uint64_t bytes1 = g_bytes_read;
                prompt_by_layer(&m, &st, prompt + kept, kept, n_prompt - kept, h);
                prompt_time = now_s() - t1;
                if (!quiet)
                    fprintf(stderr, "ds4-ergo: the prompt's %d tokens, a layer at a time: %.2f s (GPU %.2f, reading %.2f: %llu experts, %.1f GiB)\n", n_prompt - kept, prompt_time,
                            g_t_gpu - gpu1, g_t_read - read1, (unsigned long long)(g_misses - prompt_misses), (double)(g_bytes_read - bytes1) / 1073741824.0);
            }
            for (int pos = by_layer ? n_prompt - 1 : kept; pos < n_prompt + n_gen - 1; pos++) {
                const int token = pos < n_prompt ? prompt[pos] : next;
                const double t1 = now_s(), gpu1 = g_t_gpu, read1 = g_t_read;
                const uint64_t bytes1 = g_bytes_read, hits1 = g_hits, misses1 = g_misses;
                double token_check = 0;
                int check_layer = -1;
                const int layers_done = by_layer && pos == n_prompt - 1;   /* h is the prompt's last stream already */
                if (!layers_done) memcpy(h, m.embed + (size_t)token * HID, HID * sizeof(float));
                if (g_dump && !layers_done) fwrite(h, sizeof(float), HID, g_dump);
                if (ref && fread(ref_h, sizeof(float), HID, ref) != HID) { fclose(ref); ref = NULL; }
                for (int il = 0; il < N_LAYER && !layers_done; il++) {
                    layer_metal(&m, &st, il, pos, h);
                    if (g_dump) fwrite(h, sizeof(float), HID, g_dump);
                    if (ref && fread(ref_h, sizeof(float), HID, ref) == HID) {
                        double worst = 0, scale = 0;
                        for (int i = 0; i < HID; i++) {
                            const double d = fabs((double)h[i] - (double)ref_h[i]);
                            if (d > worst) worst = d;
                            if (fabs((double)ref_h[i]) > scale) scale = fabs((double)ref_h[i]);
                        }
                        if (scale > 0 && worst / scale > token_check) { token_check = worst / scale; check_layer = il; }
                        if (check_layers && pos == 0) fprintf(stderr, "ds4-ergo: position 0 after layer %d: %.3g of the largest value\n", il, scale > 0 ? worst / scale : 0.0);
                    } else if (ref) { fclose(ref); ref = NULL; }
                }
                int best = -1;
                if (pos >= n_prompt - 1) {
                    hash_stream(h);
                    rms_norm(S + S_X, h, m.norm, HID);
                    bf16_round(S + S_X, HID);
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        enc_spine(enc, SP_HEAD, 0, g_head, g_head_off, S_X, S_LOGITS, VOCAB, HID, 0);
                        run(cb, enc, W_HEAD);
                    }
                    const float *logits = S + S_LOGITS;
                    best = 0;
                    for (int i = 1; i < VOCAB; i++) if (logits[i] > logits[best]) best = i;
                }
                const double dt = now_s() - t1;
                if (!quiet) {
                    fprintf(stderr, "ds4-ergo: position %d (token %d): %.3f s (GPU %.3f, reading %.3f: %llu of %d experts, %.2f GiB)", pos, token, dt,
                            g_t_gpu - gpu1, g_t_read - read1, (unsigned long long)(g_misses - misses1), TOP_K * (N_LAYER - 1),
                            (double)(g_bytes_read - bytes1) / 1073741824.0);
                    if (check_layer >= 0) fprintf(stderr, "; furthest from the reference %.2g of the largest value, after layer %d", token_check, check_layer);
                    if (best >= 0) fprintf(stderr, "; next token %d", best);
                    fputc('\n', stderr);
                }
                if (token_check > worst_check) worst_check = token_check;
                if (pos < n_prompt) prompt_time += dt;
                else {
                    gen_time += dt; gen_gpu += g_t_gpu - gpu1; gen_read += g_t_read - read1;
                    gen_bytes += g_bytes_read - bytes1; gen_hits += g_hits - hits1; gen_misses += g_misses - misses1;
                }
                if (pos < n_prompt - 1) continue;
                next = best;
                generated[n_generated++] = best;
                if ((stream || serve) && pass == 0) { printf("%d\n", best); fflush(stdout); }
                if (best == TOKEN_EOS || best == TOKEN_END_TURN || n_generated == n_gen) break;
            }
            prompt_misses = g_misses - prompt_misses - gen_misses;
            fprintf(stderr, "ds4-ergo: pass %d: prompt %d tokens in %.2f s (%.3f tok/s, %llu experts read)", pass + 1, n_prompt - kept, prompt_time, (n_prompt - kept) / prompt_time,
                    (unsigned long long)prompt_misses);
            if (kept) fprintf(stderr, ", %d positions before them kept from the request before", kept);
            if (n_generated > 1)
                fprintf(stderr, "; generation %d tokens in %.2f s: %.3f tok/s (GPU %.2f s, reading %.2f s; %llu of %llu experts read from disk, %.1f GiB, %.2f GiB a token)",
                        n_generated - 1, gen_time, (n_generated - 1) / gen_time, gen_gpu, gen_read, (unsigned long long)gen_misses,
                        (unsigned long long)(gen_hits + gen_misses), (double)gen_bytes / 1073741824.0, (double)gen_bytes / 1073741824.0 / (n_generated - 1));
            fprintf(stderr, "; streams %016llx\n", (unsigned long long)g_stream_hash);
            fprintf(stderr, "ds4-ergo: pass %d: GPU time by work: query/key/value projections %.2f s, attention outputs %.2f s, MLP and experts %.2f s, output head %.2f s\n",
                    pass + 1, g_t_kind[W_QKV], g_t_kind[W_OUT], g_t_kind[W_FFN], g_t_kind[W_HEAD]);
            memset(g_t_kind, 0, sizeof(g_t_kind));
            if (getenv("DS4_ERGO_HOST_STATS")) {
                fprintf(stderr, "ds4-ergo: pass %d: the prompt's CPU time by work:", pass + 1);
                for (int k = 0; k < H_KINDS; k++) fprintf(stderr, "%s %s %.2f s", k ? "," : "", H_NAME[k], g_t_host[k]);
                fprintf(stderr, "\n");
            }
            memset(g_t_host, 0, sizeof(g_t_host));
            if (pass == 0) { memcpy(first_pass, generated, (size_t)n_generated * sizeof(int)); n_first = n_generated; }
            else if (n_generated != n_first || memcmp(first_pass, generated, (size_t)n_generated * sizeof(int)) != 0)
                die("pass %d generated other tokens than the first pass", pass + 1);
            if (st.routes) { fclose(st.routes); st.routes = NULL; }             /* the first pass's routes only */
        }
        /* what the state holds now: the prompt, and the generated tokens that were fed back in */
        n_have = n_prompt + (n_generated > 0 ? n_generated - 1 : 0);
        memcpy(have, prompt, (size_t)n_prompt * sizeof(int));
        for (int i = 0; i + 1 < n_generated; i++) have[n_prompt + i] = generated[i];
        if (serve) { printf("end\n"); fflush(stdout); }
        }
        keep_alive_end();
        if (g_dump && fclose(g_dump) != 0) die("--dump: cannot write");
        int distinct = 0;
        double distinct_bytes = 0;
        for (int i = 0; i < N_LAYER * N_EXPERT; i++)
            if (st.expert_seen[i]) { distinct++; distinct_bytes += g_x[i / N_EXPERT][i % N_EXPERT].bytes; }
        fprintf(stderr, "ds4-ergo: %d different experts used (%.1f GiB); %llu read from disk, %llu gave up their slab\n", distinct,
                distinct_bytes / 1073741824.0, (unsigned long long)g_misses, (unsigned long long)g_evictions);
        if (g_n_drives > 1) {
            double all = 0;
            for (int d = 0; d < g_n_drives; d++) all += (double)atomic_load(&g_bytes_from[d]);
            fprintf(stderr, "ds4-ergo: read by drive:");
            for (int d = 0; d < g_n_drives; d++)
                fprintf(stderr, " %s%.1f GiB (%.0f %%, %d readers)", d ? "+ " : "", (double)atomic_load(&g_bytes_from[d]) / 1073741824.0,
                        100.0 * (double)atomic_load(&g_bytes_from[d]) / (all > 0 ? all : 1), g_rd.per_drive[d]);
            fprintf(stderr, "\n");
        }
        for (int w = 0; g_look > 0 && w < 2; w++)
            fprintf(stderr, "ds4-ergo: guess %s: named %.0f %% of the experts a layer had to read; %.0f %% of what it would have had read was used\n",
                    w ? "a layer early" : "before attention", 100.0 * (double)g_look_need_named[w] / (double)(g_look_need[w] ? g_look_need[w] : 1),
                    100.0 * (double)g_look_extra_used[w] / (double)(g_look_extra[w] ? g_look_extra[w] : 1));
        if (getenv("DS4_ERGO_HALF_STATS") && g_half.experts)
            fprintf(stderr, "ds4-ergo: experts read in generation: %llu in %llu layers; an expert's up projection was in memory %.2f ms before the whole expert (the layer's last one: %.2f ms); "
                    "a whole expert was sent to the GPU %.3f ms after its last piece; the GPU finished %.2f ms after the layer's last read (%.1f s in all)\n",
                    (unsigned long long)g_half.experts, (unsigned long long)g_half.layers, 1e3 * g_half.up_before_whole / (double)g_half.experts,
                    1e3 * g_half.last_up_before_whole / (double)g_half.layers, 1e3 * g_half.whole_to_sent / (double)g_half.experts,
                    1e3 * g_half.after_reads / (double)g_half.layers, g_half.after_reads);
        if (g_look > 0 && g_pl_need)
            fprintf(stderr, "ds4-ergo: prompt, guess before attention: named %.0f %% of the %llu experts the layers had to read; %.0f %% of the %llu it would have had read were used; guessing took %.2f s, attention to routing %.2f s\n",
                    100.0 * (double)g_pl_need_named / (double)g_pl_need, (unsigned long long)g_pl_need,
                    100.0 * (double)g_pl_extra_used / (double)(g_pl_extra ? g_pl_extra : 1), (unsigned long long)g_pl_extra, g_pl_guess_s, g_pl_attn_s);
        if (check) fprintf(stderr, "ds4-ergo: furthest from the reference over the run: %.2g of the largest value\n", worst_check);
        for (int i = 0; i < n_generated && !stream && !serve; i++) printf("%s%d", i ? "," : "", generated[i]);
        if (!stream && !serve) printf("\n");
    }
    return 0;
}
