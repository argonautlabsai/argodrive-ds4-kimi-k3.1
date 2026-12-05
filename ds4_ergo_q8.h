/* ds4_ergo_q8.h: Ergo's optional 8-bit spine (a labelled NON-EXACT option of the CUDA engine, off by default).
 *
 * "The spine" is everything that is not a routed expert. With `--spine q8` the CUDA engine holds its big matrices
 * (attention's query/key/value and output projections, the shared experts, layer 0's dense MLP, the output head) in
 * 8 bits instead of the released bfloat16, and gives the card memory that frees to the pool of experts. The routers,
 * the norms and the embedding stay as released. Without the switch nothing here is used and every result is the
 * released model's, to the bit. Shared by the converter (tools/ergo/ergo_spine8.c), the engine
 * (ds4_ergo_cuda_host.c), the engine without a card (ds4_ergo_cuda_mock.c) and the kernel test
 * (tools/ergo/ergo_q8_test.c); ds4_ergo_cuda.cu (matvec_q8) has the same arithmetic on a card.
 *
 * THE NUMBER FORMAT: Q8_0 as GGML defines it, with the planes apart. A matrix [n_out][n_in] (rows are outputs, n_in a
 * multiple of 1024) is cut along each row into blocks of 32 inputs; a block has one scale d (float16) and 32 signed
 * 8-bit codes q (-127..127). Value: d * q. Stored as the codes [n_out][n_in] (int8), then the scales
 * [n_out][n_in / 32] (float16, little-endian): 8.5 bits a weight, against 16 for bfloat16.
 *
 * HOW A BLOCK IS QUANTIZED (q8_quantize_row): amax = the largest |w| of its 32 bfloat16 values; amax = 0 gives d = 0
 * and every q = 0. Otherwise d is amax / 127 (float32) rounded to the nearest float16, and if that is less than
 * amax / 127 the next float16 above it, so that no code needs clamping; q = the nearest integer to w / d (halves
 * away from zero, roundf), at most 127 in size.
 *
 * THE PRODUCT'S ORDER OF ADDITIONS (q8_row; matvec_q8 in ds4_ergo_cuda.cu adds in exactly this order, with --fmad=false
 * so that nothing else is fused). The input x is float32 holding bfloat16 values, as for every product of the engine.
 *   lane l of a warp (l = 0..31) owns the blocks b = 32 c + l, c = 0 .. n_in/1024 - 1, ascending. In a block it
 *   keeps four sums a[0..3] from +0: a[i mod 4] = fma(q[32 b + i], x[32 b + i], a[i mod 4]) for i = 0..31 ascending
 *   (q as a float32 is exact, and so is the product). The block's sum is (a[0] + a[1]) + (a[2] + a[3]); the lane's
 *   sum, from +0, is sum = fma(block sum, d_b, sum), c ascending, d_b the float16 scale as a float32 (exact).
 *   The 32 lane sums v[0..31] are added as a tree by lane number: v[i] += v[i + 16] for i < 16, then + 8, + 4, + 2,
 *   then v[0] + v[1]. The result is then rounded (and relu(x)^2 applied) where the bfloat16 product's would be.
 * This is the MXFP4 kernel's order with 8-bit codes and a float16 scale in place of 4-bit codes and an E8M0 scale.
 *
 * THE FILE (`ergo-spine-q8.bin`, written by `ergo-spine8 MODEL_DIR`): little-endian.
 *   bytes 0-63:    "ERGOSPN1", uint32 version (1), uint32 entries, uint32 block (32), uint32 entry size (SP_ENTRY),
 *                  uint64 bytes of the file, zeros
 *   from byte 64:  one record of SP_ENTRY bytes per matrix (sp_entry below): the source tensor's name, kind, layer,
 *                  shape, whether the source is stored input-major (the shared experts: then the matrix is its
 *                  transpose, so that the rows are outputs), where its codes begin (a multiple of 4096; the scales
 *                  follow the codes directly), and an FNV-1a hash of the source tensor's first and last 64 KiB
 *                  (the engine compares it with the model it is given)
 *   then the matrices' data, each beginning on a multiple of 4096.
 * A matrix that is not in the file stays at released precision: the converter's keep list leaves it out.
 */
#ifndef DS4_ERGO_Q8_H
#define DS4_ERGO_Q8_H
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif

/* The matrices' kinds: the CUDA engine's D_* order (ds4_ergo_cuda_host.c). SP_GATE (the router) is never in 8 bits. */
enum { SP_WQKV, SP_WO, SP_SUP, SP_SDOWN, SP_GATE, SP_UP0, SP_DOWN0, SP_HEAD, SP_KINDS };
enum { SP_BLOCK = 32, SP_ENTRY = 128, SP_TABLE = 64, SP_ALIGN = 4096, SP_HASH_BYTES = 65536, SP_LAYERS = 64 };
static const char *const SP_KIND_NAME[SP_KINDS] = {"qkv", "wo", "sup", "sdown", "gate", "up0", "down0", "head"};

typedef struct {
    char name[80];                  /* the source tensor's name in the shards */
    uint8_t kind, type;             /* type 1: Q8_0 as above */
    uint16_t layer;                 /* 0 for layer 0's MLP and for the head */
    uint32_t n_out, n_in;           /* the matrix as the engine uses it: rows are outputs */
    uint32_t transposed;            /* 1: the source is stored [n_in][n_out] */
    uint64_t offset;                /* the codes; the scales follow them */
    uint64_t src_hash;
    uint8_t pad[SP_ENTRY - 80 - 4 - 12 - 16];
} sp_entry;
_Static_assert(sizeof(sp_entry) == SP_ENTRY, "a record of the spine file is SP_ENTRY bytes");

static inline uint64_t sp_codes_bytes(uint32_t n_out, uint32_t n_in) { return (uint64_t)n_out * n_in; }
static inline uint64_t sp_scale_bytes(uint32_t n_out, uint32_t n_in) { return (uint64_t)n_out * (n_in / SP_BLOCK) * 2; }
static inline uint64_t sp_align(uint64_t n) { return (n + SP_ALIGN - 1) & ~(uint64_t)(SP_ALIGN - 1); }

/* FNV-1a over the first and the last SP_HASH_BYTES of a tensor's bytes (all of it if it is shorter than twice that) */
static uint64_t sp_hash(const uint8_t *p, uint64_t n) {
    uint64_t h = 1469598103934665603ull;
    const uint64_t a = n < 2 * SP_HASH_BYTES ? n : SP_HASH_BYTES;
    for (uint64_t i = 0; i < a; i++) h = (h ^ p[i]) * 1099511628211ull;
    for (uint64_t i = n < 2 * SP_HASH_BYTES ? n : n - SP_HASH_BYTES; i < n; i++) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

/* float16 bits to float32, exactly */
static inline float sp_half(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 31u, man = h & 1023u;
    uint32_t bits;
    if (e == 0) {
        if (!man) bits = sign;
        else { float f = (float)man * 5.9604644775390625e-8f; memcpy(&bits, &f, 4); bits |= sign; }
    } else if (e == 31) bits = sign | 0x7f800000u | (man << 13);
    else bits = sign | ((e + 112u) << 23) | (man << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

/* a positive finite float32 to the nearest float16 (ties to even); 0x7bff (65504) at most */
static uint16_t sp_to_half(float f) {
    if (!(f > 0.0f)) return 0;
    if (f >= 65504.0f) return 0x7bff;
    /* the float16 values bracket f: search the 15-bit pattern space by bisection (it is ordered like the values) */
    uint16_t lo = 0, hi = 0x7bff;
    while (hi - lo > 1) {
        const uint16_t mid = (uint16_t)((lo + hi) / 2);
        if (sp_half(mid) <= f) lo = mid; else hi = mid;
    }
    const float dl = f - sp_half(lo), dh = sp_half(hi) - f;
    if (dl < dh) return lo;
    if (dh < dl) return hi;
    return (lo & 1) ? hi : lo;
}

static inline float sp_bf16(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* one row of n_in bfloat16 values (n_in a multiple of 32) to its codes and scales, as described at the top */
static void q8_quantize_row(const uint16_t *w, size_t n_in, int8_t *q, uint16_t *d) {
    for (size_t b = 0; b < n_in / SP_BLOCK; b++) {
        float amax = 0.0f;
        for (int i = 0; i < SP_BLOCK; i++) { const float a = fabsf(sp_bf16(w[b * SP_BLOCK + i])); if (a > amax) amax = a; }
        if (!(amax > 0.0f)) { d[b] = 0; memset(q + b * SP_BLOCK, 0, SP_BLOCK); continue; }
        const float want = amax / 127.0f;
        uint16_t h = sp_to_half(want);
        if (sp_half(h) < want && h < 0x7bff) h++;
        const float df = sp_half(h);
        d[b] = h;
        for (int i = 0; i < SP_BLOCK; i++) {
            float v = roundf(sp_bf16(w[b * SP_BLOCK + i]) / df);
            if (v > 127.0f) v = 127.0f;
            if (v < -127.0f) v = -127.0f;
            q[b * SP_BLOCK + i] = (int8_t)v;
        }
    }
}

/* the product's order on the CPU (see the top): one lane's sum, and the row's */
static float q8_lane(const int8_t *q, const uint16_t *d, const float *x, size_t n_in, int lane) {
    float sum = 0.0f;
    for (size_t c = 0; c < n_in / 1024; c++) {
        const size_t b = 32 * c + (size_t)lane;
        float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < SP_BLOCK; i++) a[i & 3] = fmaf((float)q[32 * b + (size_t)i], x[32 * b + (size_t)i], a[i & 3]);
        sum = fmaf((a[0] + a[1]) + (a[2] + a[3]), sp_half(d[b]), sum);
    }
    return sum;
}

static float q8_row(const int8_t *q, const uint16_t *d, const float *x, size_t n_in) {
    float v[32];
    for (int l = 0; l < 32; l++) v[l] = q8_lane(q, d, x, n_in, l);
    for (int step = 16; step; step >>= 1)
        for (int i = 0; i < step; i++) v[i] = v[i] + v[i + step];
    return v[0];
}

/* A list of the spine's matrices: words separated by commas, each a group with an optional layer or range of layers:
 *   qkv, wo, attn (= qkv and wo), sup, sdown, shared (= sup and sdown), up0, down0, mlp0 (= up0 and down0), head,
 *   all;  e.g. "head,attn:0-3,shared:60-63".
 * Marks sel[kind][layer]. Returns 0, or -1 with a message in err. */
static int sp_parse_list(const char *text, uint8_t sel[SP_KINDS][SP_LAYERS], char *err, size_t err_cap) {
    const char *p = text;
    while (*p) {
        char word[64];
        size_t n = 0;
        while (*p && *p != ',' && n + 1 < sizeof(word)) word[n++] = *p++;
        word[n] = 0;
        while (*p == ',') p++;
        if (!n) continue;
        int lo = 0, hi = SP_LAYERS - 1;
        char *colon = strchr(word, ':');
        if (colon) {
            *colon = 0;
            char *dash = strchr(colon + 1, '-');
            lo = atoi(colon + 1);
            hi = dash ? atoi(dash + 1) : lo;
            if (lo < 0 || hi >= SP_LAYERS || lo > hi) { snprintf(err, err_cap, "layers %s in the spine list", colon + 1); return -1; }
        }
        uint32_t kinds = 0;
        if (!strcmp(word, "attn")) kinds = 1u << SP_WQKV | 1u << SP_WO;
        else if (!strcmp(word, "shared")) kinds = 1u << SP_SUP | 1u << SP_SDOWN;
        else if (!strcmp(word, "mlp0")) kinds = 1u << SP_UP0 | 1u << SP_DOWN0;
        else if (!strcmp(word, "all")) kinds = 1u << SP_WQKV | 1u << SP_WO | 1u << SP_SUP | 1u << SP_SDOWN | 1u << SP_UP0 | 1u << SP_DOWN0 | 1u << SP_HEAD;
        else for (int k = 0; k < SP_KINDS; k++) if (k != SP_GATE && !strcmp(word, SP_KIND_NAME[k])) kinds = 1u << k;
        if (!kinds) { snprintf(err, err_cap, "'%s' is not a group of the spine (qkv wo attn sup sdown shared up0 down0 mlp0 head all)", word); return -1; }
        for (int k = 0; k < SP_KINDS; k++)
            if (kinds >> k & 1)
                for (int il = 0; il < SP_LAYERS; il++)
                    if ((k == SP_UP0 || k == SP_DOWN0 || k == SP_HEAD) ? (il == 0) : (il >= lo && il <= hi)) sel[k][il] = 1;
    }
    return 0;
}

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#endif
