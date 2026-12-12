/* ergo_q8_metal_test.m: the 8-bit spine's Metal kernels (ds4_ergo_q8_metal.h) against their order on the CPU
 * (ds4_ergo_q8.h's q8_row()), to the bit. Random bfloat16 matrices of the spine's shapes (with all-zero blocks, blocks
 * whose scale is a float16 subnormal and blocks with large values), quantized by q8_quantize_row(); inputs rounded
 * to bfloat16 as the engine's are, made with integer arithmetic only (so that any C library builds the same
 * inputs). Every result of matvec_q8 (each vector) and matvec_q8_tok (1-8 vectors at once), with the flags
 * 0, 1 (rounded) and 3 (rounded, relu^2), must have the CPU's bits; also a range of rows taken from the middle of a
 * matrix (its codes and scales at offsets in their buffers). Then the time of one product of each shape.
 *
 *   make ergo-q8-metal-test && ./ergo-q8-metal-test
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static void die(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); fprintf(stderr, "ergo-q8-metal-test: "); vfprintf(stderr, fmt, ap); fprintf(stderr, "\n"); va_end(ap);
    exit(1);
}
#include "ds4_ergo_q8.h"
#include "ds4_ergo_q8_metal.h"

enum { NV = 9 };
static uint64_t g_r = 0x9E3779B97F4A7C15ull;
static uint64_t rnd(void) { g_r ^= g_r << 13; g_r ^= g_r >> 7; g_r ^= g_r << 17; return g_r; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return t.tv_sec + t.tv_nsec / 1e9; }

static uint16_t to_bf16(float f) {            /* round to nearest even, as the engine's bf16 rounding */
    uint32_t u; memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)(u >> 16);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static float bf16f(uint16_t h) { return sp_bf16(h); }
static float finish_cpu(float v, uint32_t flags) {
    if (flags & 1) v = bf16f(to_bf16(v));
    if (flags & 2) { const float r = v > 0.0f ? v : 0.0f; v = bf16f(to_bf16(r * r)); }
    return v;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        (void)argc; (void)argv;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) die("no Metal device");
        fprintf(stderr, "ergo-q8-metal-test: %s\n", dev.name.UTF8String);
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.mathMode = MTLMathModeSafe;
        q8m_init(dev, opt);
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        const uint32_t shapes[][2] = {{10240, 8192}, {8192, 8192}, {32768, 8192}, {8192, 32768}, {2048, 8192}};
        const char *names[] = {"qkv 10240 x 8192", "wo/shared 8192 x 8192", "up0 32768 x 8192", "down0 8192 x 32768", "head part 2048 x 8192"};
        long failed = 0, checked = 0;
        for (int s = 0; s < 5; s++) {
            const uint32_t n_out = shapes[s][0], n_in = shapes[s][1], nb = n_in / 32;
            uint16_t *w = malloc((size_t)n_out * n_in * 2);
            for (size_t r = 0; r < n_out; r++)
                for (uint32_t b = 0; b < nb; b++) {
                    const uint64_t kind = rnd() % 16;        /* 0: all zero, 1: subnormal scale, 2: large, else normal */
                    const float scale = kind == 0 ? 0.0f : kind == 1 ? 1e-6f : kind == 2 ? 30.0f : 0.02f;
                    for (int i = 0; i < 32; i++) {
                        const float val = scale * (float)((int64_t)(rnd() % 20001) - 10000) / 10000.0f;
                        w[r * n_in + b * 32 + i] = to_bf16(val);
                    }
                }
            id<MTLBuffer> qb = [dev newBufferWithLength:(NSUInteger)n_out * n_in options:MTLResourceStorageModeShared];
            id<MTLBuffer> db = [dev newBufferWithLength:(NSUInteger)n_out * nb * 2 options:MTLResourceStorageModeShared];
            for (size_t r = 0; r < n_out; r++)
                q8_quantize_row(w + r * n_in, n_in, (int8_t *)qb.contents + r * n_in, (uint16_t *)db.contents + r * nb);
            free(w);
            /* vectors: NV inputs then NV outputs (one vector at a time), then NV outputs of the many-vector kernel */
            const size_t slot_in = 0, slot_out = (size_t)NV * n_in, slot_tok = slot_out + (size_t)NV * n_out;
            id<MTLBuffer> v = [dev newBufferWithLength:(slot_tok + (size_t)NV * n_out) * sizeof(float) options:MTLResourceStorageModeShared];
            float *f = v.contents;
            for (int t = 0; t < NV; t++)
                for (uint32_t i = 0; i < n_in; i++) f[slot_in + (size_t)t * n_in + i] = bf16f(to_bf16((float)((int64_t)(rnd() % 4001) - 2000) / 1000.0f));
            float *ref = malloc((size_t)NV * n_out * sizeof(float));
            for (int t = 0; t < NV; t++)
                for (uint32_t r = 0; r < n_out; r++)
                    ref[(size_t)t * n_out + r] = q8_row((const int8_t *)qb.contents + (size_t)r * n_in, (const uint16_t *)db.contents + (size_t)r * nb,
                                                        f + slot_in + (size_t)t * n_in, n_in);
            const uint32_t flag_set[3] = {0, 1, 3};
            long bad = 0;
            for (int fi = 0; fi < 3; fi++) {
                const uint32_t flags = flag_set[fi];
                memset(f + slot_out, 0xff, (size_t)2 * NV * n_out * sizeof(float));
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int t = 0; t < NV; t++)
                    q8m_enc(enc, qb, 0, db, 0, v, slot_in + (size_t)t * n_in, slot_out + (size_t)t * n_out, n_out, n_in, flags);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                for (int t = 0; t < NV; t++)
                    for (uint32_t r = 0; r < n_out; r++) {
                        const float want = finish_cpu(ref[(size_t)t * n_out + r], flags), got = f[slot_out + (size_t)t * n_out + r];
                        if (memcmp(&want, &got, 4)) bad++;
                        checked++;
                    }
                for (int n = 1; n <= 8; n++) {             /* 1..8 vectors at once: vectors t..t+n-1 */
                    uint32_t at[16];
                    for (int t = 0; t < n; t++) { at[2 * t] = (uint32_t)(slot_in + (size_t)t * n_in); at[2 * t + 1] = (uint32_t)(slot_tok + (size_t)t * n_out); }
                    cb = [queue commandBuffer]; enc = [cb computeCommandEncoder];
                    q8m_enc_tok(enc, qb, 0, db, 0, v, at, n, n_out, n_in, flags);
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    for (int t = 0; t < n; t++)
                        for (uint32_t r = 0; r < n_out; r++) {
                            const float want = finish_cpu(ref[(size_t)t * n_out + r], flags), got = f[slot_tok + (size_t)t * n_out + r];
                            if (memcmp(&want, &got, 4)) bad++;
                            checked++;
                        }
                }
            }
            /* a range of rows from the middle: rows [r0, r0 + nr) as a matrix of their own */
            const uint32_t r0 = n_out / 3, nr = n_out / 4;
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                q8m_enc(enc, qb, (NSUInteger)r0 * n_in, db, (NSUInteger)r0 * nb * 2, v, slot_in, slot_out, nr, n_in, 1);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                for (uint32_t r = 0; r < nr; r++) {
                    const float want = finish_cpu(ref[r0 + r], 1), got = f[slot_out + r];
                    if (memcmp(&want, &got, 4)) bad++;
                    checked++;
                }
            }
            /* time: one vector, best of 20 */
            double best = 1e9;
            for (int rep = 0; rep < 20; rep++) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                q8m_enc(enc, qb, 0, db, 0, v, slot_in, slot_out, n_out, n_in, 1);
                [enc endEncoding];
                const double t0 = now();
                [cb commit]; [cb waitUntilCompleted];
                if (now() - t0 < best) best = now() - t0;
            }
            const double bytes = (double)n_out * n_in * (1.0 + 2.0 / 32.0);
            printf("%-24s %s (%ld results differ)  one vector %.3f ms (%.0f GB/s of weights)\n", names[s], bad ? "FAILED" : "every result has the CPU's bits", bad,
                   best * 1e3, bytes / best / 1e9);
            failed += bad;
            free(ref);
        }
        printf("%ld results compared: %s\n", checked, failed ? "FAILED" : "ALL OK");
        return failed ? 1 : 0;
    }
}
