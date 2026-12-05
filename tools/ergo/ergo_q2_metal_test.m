/* ergo_q2_metal_test.m: the 2-bit variant's Metal kernels (ds4_ergo_q2_metal.h) against their order on the CPU
 * (ds4_ergo_q2.h's q2_row()), to the bit, and against the dequantized values summed in double. The Metal
 * counterpart of ergo_q2_test.c, with its inputs: the same random weights, importance and vectors (the same
 * generator and seed), quantized by gguf-tools/quants.c.
 *
 *   make ergo-q2-metal-test
 *   ./ergo-q2-metal-test [--seed S] [--expert FILE OFFSET]
 *
 * Matrices of an expert's two shapes (up 4096 x 8192, down 8192 x 4096) in IQ2_XXS and Q2_K; 16 vectors rounded to
 * bfloat16, as the engine's are. Every result of the one-vector kernel (each of the 16 vectors) and of the
 * many-vector kernel (1 to 8 vectors at once), with the flags 0, 1 (rounded) and 3 (rounded, relu^2), must have
 * the CPU's bits. --expert: also a real expert's blob of the published layout (up IQ2_XXS then down Q2_K, 19,660,800
 * bytes at OFFSET of FILE, e.g. experts/layer-NN.bin of the 2-bit model). Then the time of 8 products in one
 * command buffer (a token's experts).
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "ds4_ergo.h"
#include "ds4_ergo_q2.h"
#include "ds4_ergo_q2_metal.h"
#include "gguf-tools/quants.h"

static uint64_t g_rng = 88172645463325252ull;
static double urand(void) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return (double)(g_rng >> 11) / 9007199254740992.0; }
static double nrand(void) { double u = urand() + 1e-300, v = urand(); return sqrt(-2 * log(u)) * cos(6.283185307179586 * v); }

enum { NV = 16, F_ROUND = 1, F_RELU2 = 2 };

static float finish_cpu(float v, uint32_t flags) {
    if (flags & F_ROUND) v = bf16r(v);
    if (flags & F_RELU2) { const float r = v > 0.0f ? v : 0.0f; v = bf16r(r * r); }
    return v;
}

static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_queue;

static void gpu_run(void (^body)(id<MTLComputeCommandEncoder>)) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        body(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) die("Metal: %s", cb.error.localizedDescription.UTF8String);
    }
}

/* one matrix q (type, n_out x n_in) against the CPU on vectors x [NV][n_in]; returns the number of failures */
static int check_matrix(const char *what, int type, const uint8_t *q, uint32_t n_out, uint32_t n_in, const float *x) {
    const size_t bytes = egt_bytes(type, n_out, n_in), rb = egt_row_bytes(type, n_in);
    int failed = 0;
    /* the CPU: the kernels' order, and the dequantized values in double */
    float *want = xmalloc((size_t)NV * n_out * sizeof(float)), *row = xmalloc(n_in * sizeof(float));
    double worst = 0;
    for (uint32_t r = 0; r < n_out; r++) {
        q2_dequant_row(type, q + r * rb, row, n_in);
        for (int t = 0; t < NV; t++) {
            const float *xt = x + (size_t)t * n_in;
            want[(size_t)t * n_out + r] = q2_row(type, q + r * rb, xt, n_in);
            if (t < 2) {
                double s = 0, a = 0;
                for (uint32_t c = 0; c < n_in; c++) { s += (double)row[c] * xt[c]; a += fabs((double)row[c] * xt[c]); }
                const double err = fabs(s - want[(size_t)t * n_out + r]) / (a > 0 ? a : 1);
                if (err > worst) worst = err;
            }
        }
    }
    const int ok_double = worst < 1e-5;
    if (!ok_double) failed++;
    printf("%-8s %5u x %5u %s: the kernels' order against the dequantized values in double: %.2g of the sum of |terms| at most %s\n",
           EGT_NAME[type], n_out, n_in, what, worst, ok_double ? "ok" : "FAILED");
    /* the GPU: weights, then a buffer v of float32 slots: the NV vectors, then NV results */
    id<MTLBuffer> w = [g_dev newBufferWithBytes:q length:bytes options:MTLResourceStorageModeShared];
    const size_t y0 = (size_t)NV * n_in;
    id<MTLBuffer> v = [g_dev newBufferWithLength:(y0 + (size_t)NV * n_out) * sizeof(float) options:MTLResourceStorageModeShared];
    if (!w || !v) die("Metal refused a buffer");
    memcpy(v.contents, x, y0 * sizeof(float));
    const float *got = (const float *)v.contents + y0;
    for (uint32_t flags = 0; flags <= (F_ROUND | F_RELU2); flags += F_ROUND) {
        /* the one-vector kernel, each vector, all in one command buffer */
        memset((float *)v.contents + y0, 0xff, (size_t)NV * n_out * sizeof(float));
        gpu_run(^(id<MTLComputeCommandEncoder> enc) {
            for (int t = 0; t < NV; t++) q2m_enc(enc, type, w, 0, v, (size_t)t * n_in, y0 + (size_t)t * n_out, n_out, n_in, flags);
        });
        size_t bad = 0;
        for (size_t i = 0; i < (size_t)NV * n_out; i++) {
            const float b = finish_cpu(want[i], flags);
            if (memcmp(&got[i], &b, 4)) bad++;
        }
        if (bad) { failed++; printf("FAILED   matvec_q2 %s %u x %u %s, flags %u: %zu of %zu results differ\n", EGT_NAME[type], n_out, n_in, what, flags, bad, (size_t)NV * n_out); }
        /* the many-vector kernel, 1 to Q2M_MAX_TOK vectors at once */
        for (int n = 1; n <= Q2M_MAX_TOK; n++) {
            memset((float *)v.contents + y0, 0xff, (size_t)NV * n_out * sizeof(float));
            gpu_run(^(id<MTLComputeCommandEncoder> enc) {
                for (int t0 = 0; t0 + n <= NV; t0 += n) {             /* the vectors in groups of n, each group its own dispatch */
                    uint32_t at[2 * Q2M_MAX_TOK];
                    for (int i = 0; i < n; i++) { at[2 * i] = (uint32_t)((size_t)(t0 + i) * n_in); at[2 * i + 1] = (uint32_t)(y0 + (size_t)(t0 + i) * n_out); }
                    q2m_enc_tok(enc, type, w, 0, v, at, n, n_out, n_in, flags);
                }
            });
            bad = 0;
            const int covered = (NV / n) * n;
            for (size_t i = 0; i < (size_t)covered * n_out; i++) {
                const float b = finish_cpu(want[i], flags);
                if (memcmp(&got[i], &b, 4)) bad++;
            }
            if (bad) { failed++; printf("FAILED   matvec_q2_tok %s %u x %u %s, %d vectors, flags %u: %zu results differ\n", EGT_NAME[type], n_out, n_in, what, n, flags, bad); }
        }
    }
    printf("%-8s %5u x %5u %s: every result of matvec_q2 (%d vectors) and matvec_q2_tok (1-%d vectors at once), 3 flag settings, compared to the bit%s\n",
           EGT_NAME[type], n_out, n_in, what, NV, Q2M_MAX_TOK, failed ? ": FAILURES above" : "");
    /* time: 8 products in one command buffer, as a token's experts */
    double best = 1e9;
    for (int rep = 0; rep < 10; rep++) {
        const double t0 = now_s();
        gpu_run(^(id<MTLComputeCommandEncoder> enc) {
            for (int t = 0; t < 8; t++) q2m_enc(enc, type, w, 0, v, (size_t)t * n_in, y0 + (size_t)t * n_out, n_out, n_in, F_ROUND);
        });
        if (now_s() - t0 < best) best = now_s() - t0;
    }
    printf("%-8s %5u x %5u %s: 8 products in a command buffer %.3f ms\n", EGT_NAME[type], n_out, n_in, what, 1e3 * best);
    free(want);
    free(row);
    return failed;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *expert_file = NULL;
        long long expert_off = 0;
        for (int i = 1; i < argc; i++) {
            if (!strcmp(argv[i], "--seed") && i + 1 < argc) g_rng = (uint64_t)atoll(argv[++i]) * 2654435761ull + 1;
            else if (!strcmp(argv[i], "--expert") && i + 2 < argc) { expert_file = argv[++i]; expert_off = atoll(argv[++i]); }
            else die("usage: ergo-q2-metal-test [--seed S] [--expert FILE OFFSET]");
        }
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) die("no Metal device");
        g_queue = [g_dev newCommandQueue];
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.mathMode = MTLMathModeSafe;
        q2m_init(g_dev, opt);
        fprintf(stderr, "ergo-q2-metal-test: %s\n", g_dev.name.UTF8String);
        ds4q_quantize_init(DS4Q_TYPE_IQ2_XXS);
        int failed = 0;
        const struct { int type; uint32_t n_out, n_in; } cases[] = {
            {EGT_IQ2_XXS, 4096, 8192}, {EGT_Q2_K, 8192, 4096}, {EGT_Q2_K, 4096, 8192}, {EGT_IQ2_XXS, 8192, 4096},
        };
        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
            const int type = cases[ci].type;
            const uint32_t n_out = cases[ci].n_out, n_in = cases[ci].n_in;
            float *w = xmalloc((size_t)n_out * n_in * sizeof(float)), *imp = xmalloc(n_in * sizeof(float));
            for (size_t i = 0; i < (size_t)n_out * n_in; i++) w[i] = (float)(nrand() * 0.02 * (urand() < 0.001 ? 8.0 : 1.0));
            for (uint32_t i = 0; i < n_in; i++) imp[i] = (float)(0.1 + urand() * urand() * 10.0);
            uint8_t *q = xmalloc(egt_bytes(type, n_out, n_in));
            ds4q_quantize_chunk(type == EGT_IQ2_XXS ? DS4Q_TYPE_IQ2_XXS : DS4Q_TYPE_Q2_K, w, q, 0, n_out, n_in, imp);
            float *x = xmalloc((size_t)NV * n_in * sizeof(float));
            for (size_t i = 0; i < (size_t)NV * n_in; i++) x[i] = bf16r((float)nrand());
            failed += check_matrix("random", type, q, n_out, n_in, x);
            free(w); free(imp); free(q); free(x);
        }
        if (expert_file) {                                  /* a real expert: up IQ2_XXS [4096][8192], down Q2_K [8192][4096] */
            const size_t up = egt_bytes(EGT_IQ2_XXS, EXPERT_FF, HID), down = egt_bytes(EGT_Q2_K, HID, EXPERT_FF);
            uint8_t *blob = xmalloc(up + down);
            const int fd = open(expert_file, O_RDONLY);
            if (fd < 0 || pread(fd, blob, up + down, (off_t)expert_off) != (ssize_t)(up + down)) die("cannot read %zu bytes at %lld of %s", up + down, expert_off, expert_file);
            close(fd);
            float *x = xmalloc((size_t)NV * HID * sizeof(float));
            for (size_t i = 0; i < (size_t)NV * HID; i++) x[i] = bf16r((float)nrand());
            failed += check_matrix("expert up", EGT_IQ2_XXS, blob, EXPERT_FF, HID, x);
            for (size_t i = 0; i < (size_t)NV * EXPERT_FF; i++) {           /* a down matrix's input: relu(.)^2, rounded */
                const float r = bf16r((float)nrand());
                x[i] = bf16r((r > 0 ? r : 0) * (r > 0 ? r : 0));
            }
            failed += check_matrix("expert down", EGT_Q2_K, blob + up, HID, EXPERT_FF, x);
            free(blob);
            free(x);
        }
        printf("%s\n", failed ? "FAILED" : "ALL OK");
        return failed ? 1 : 0;
    }
}
