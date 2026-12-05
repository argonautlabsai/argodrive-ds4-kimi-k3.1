/* ergo_q8_test.c: the optional 8-bit spine's kernel (eg_q8 in ds4_ergo_cuda.cu) against its order on the CPU
 * (ds4_ergo_q8.h's q8_row()), to the bit; the quantizer's bounds; and the kernel's time beside the bfloat16 one's.
 *
 *   make ergo-q8-test          (with the card's kernel; ergo-q8-test-mock: with the mock's)
 *   ./ergo-q8-test [--gpu N] [--seed S] [--model MODEL_DIR]
 *
 * Matrices of the spine's shapes with random bfloat16 weights (normal, a few large ones, and some blocks of zeros
 * and of tiny values), or with --model the released layer 1 output projection and layer 0's down matrix, are
 * quantized by q8_quantize_row; the inputs are random values rounded to bfloat16, as the engine's are. Every result
 * of 1 to 9 vectors (with strides), with and without the rounding flags, for all the rows and for the second half
 * of them alone (a card's share with --tp-dense own), must have the CPU's bits.
 */
#include "ds4_ergo.h"
#include "ds4_ergo_cuda.h"
#include "ds4_ergo_q8.h"

static uint64_t g_rng = 88172645463325252ull;
static double urand(void) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return (double)(g_rng >> 11) / 9007199254740992.0; }
static double nrand(void) { double u = urand() + 1e-300, v = urand(); return sqrt(-2 * log(u)) * cos(6.283185307179586 * v); }

static float finish_cpu(float v, uint32_t flags) {
    if (flags & EG_ROUND) v = bf16r(v);
    if (flags & EG_RELU2) { const float r = v > 0.0f ? v : 0.0f; v = bf16r(r * r); }
    return v;
}

static uint16_t to_bf16(float f) { const float r = bf16r(f); uint32_t u; memcpy(&u, &r, 4); return (uint16_t)(u >> 16); }

int main(int argc, char **argv) {
    int gpu = 0;
    const char *model_dir = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--gpu") && i + 1 < argc) gpu = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) g_rng = (uint64_t)atoll(argv[++i]) * 2654435761ull + 1;
        else if (!strcmp(argv[i], "--model") && i + 1 < argc) model_dir = argv[++i];
        else die("usage: ergo-q8-test [--gpu N] [--seed S] [--model MODEL_DIR]");
    }
    eg_dev *d = eg_open(gpu);
    fprintf(stderr, "ergo-q8-test: card %d (%s)\n", gpu, eg_name(d));
    if (model_dir) { g_layers_needed = 2; g_experts_elsewhere = 1; open_shards(model_dir); }
    int failed = 0;
    const struct { uint32_t n_out, n_in; const char *real; } cases[] = {
        {4096, 8192, NULL}, {1024, 32768, NULL}, {10240, 8192, NULL},
        {8192, 8192, "layers.1.attention.wo.weight"}, {8192, 32768, "layers.0.feed_forward.down.weight"},
    };
    enum { NV = 9 };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const uint32_t n_out = cases[ci].n_out, n_in = cases[ci].n_in, sb = n_in / SP_BLOCK;
        if (cases[ci].real && !model_dir) continue;
        uint16_t *w = xmalloc((size_t)n_out * n_in * 2);
        if (cases[ci].real) {
            const tensor *t = find_tensor(cases[ci].real);
            if (!t || t->end - t->begin != (uint64_t)n_out * n_in * 2) die("%s: not found or not %u x %u", cases[ci].real, n_out, n_in);
            memcpy(w, g_shards[t->shard].map + g_shards[t->shard].data0 + t->begin, (size_t)n_out * n_in * 2);
        } else
            for (size_t i = 0; i < (size_t)n_out * n_in; i++) {
                const size_t blk = i / SP_BLOCK;
                double v = nrand() * 0.02 * (urand() < 0.001 ? 8.0 : 1.0);
                if (blk % 97 == 5) v = 0;                       /* blocks of zeros */
                if (blk % 89 == 7) v *= 1e-4;                   /* blocks whose scale is a float16 subnormal */
                w[i] = to_bf16((float)v);
            }
        int8_t *q = xmalloc((size_t)n_out * n_in);
        uint16_t *s = xmalloc((size_t)n_out * sb * 2);
        for (uint32_t r = 0; r < n_out; r++) q8_quantize_row(w + (size_t)r * n_in, n_in, q + (size_t)r * n_in, s + (size_t)r * sb);
        /* the quantizer: |q| <= 127, the scale is at least amax / 127, every value within half a step */
        size_t bad_q = 0;
        double se = 0, sw = 0;
        for (size_t b = 0; b < (size_t)n_out * sb; b++) {
            float amax = 0;
            for (int i = 0; i < SP_BLOCK; i++) { const float a = fabsf(sp_bf16(w[b * SP_BLOCK + i])); if (a > amax) amax = a; }
            const float df = sp_half(s[b]);
            if (amax > 0 && df * 127.0f < amax * (1.0f - 1e-6f)) bad_q++;
            for (int i = 0; i < SP_BLOCK; i++) {
                const float x = sp_bf16(w[b * SP_BLOCK + i]), y = df * (float)q[b * SP_BLOCK + i];
                if (q[b * SP_BLOCK + i] < -127 || fabsf(x - y) > df * 0.5f * (1.0f + 1e-5f)) bad_q++;
                se += ((double)x - y) * ((double)x - y);
                sw += (double)x * x;
            }
        }
        if (bad_q) failed++;
        printf("%5u x %5u%s: quantizer: %zu blocks or values out of bounds %s; weight error sqrt(sum (w - w')^2 / sum w^2) = %.5f\n",
               n_out, n_in, cases[ci].real ? " (released)" : "", bad_q, bad_q ? "FAILED" : "ok", sqrt(se / sw));
        /* the inputs: NV vectors with a stride, rounded to bfloat16; outputs with a stride */
        const uint32_t xs = n_in + 64, ys = n_out + 32;
        float *x = xmalloc((size_t)NV * xs * sizeof(float)), *want = xmalloc((size_t)NV * n_out * sizeof(float));
        for (size_t i = 0; i < (size_t)NV * xs; i++) x[i] = bf16r((float)(nrand() * (urand() < 0.01 ? 6.0 : 1.0)));
        float *got = eg_host_alloc((size_t)NV * ys * sizeof(float)), *hx = eg_host_alloc((size_t)NV * xs * sizeof(float));
        uint8_t *hq = eg_host_alloc((size_t)n_out * n_in + (size_t)n_out * sb * 2);
        memcpy(hx, x, (size_t)NV * xs * sizeof(float));
        memcpy(hq, q, (size_t)n_out * n_in);
        memcpy(hq + (size_t)n_out * n_in, s, (size_t)n_out * sb * 2);
        uint8_t *dq = eg_alloc(d, (size_t)n_out * n_in + (size_t)n_out * sb * 2);
        float *dx = eg_alloc(d, (size_t)NV * xs * sizeof(float)), *dy = eg_alloc(d, (size_t)NV * ys * sizeof(float));
        if (!dq || !dx || !dy) die("no room on the card");
        const uint8_t *dsc = dq + (size_t)n_out * n_in;
        eg_put(d, dq, hq, (size_t)n_out * n_in + (size_t)n_out * sb * 2);
        eg_put(d, dx, hx, (size_t)NV * xs * sizeof(float));
        /* the CPU: the kernel's order, and the dequantized values in double */
        double worst = 0;
        float *row = xmalloc(n_in * sizeof(float));
        for (uint32_t r = 0; r < n_out; r++) {
            for (uint32_t c = 0; c < n_in; c++) row[c] = sp_half(s[(size_t)r * sb + c / SP_BLOCK]) * (float)q[(size_t)r * n_in + c];
            for (int t = 0; t < NV; t++) {
                const float *xt = x + (size_t)t * xs;
                want[(size_t)t * n_out + r] = q8_row(q + (size_t)r * n_in, s + (size_t)r * sb, xt, n_in);
                if (t < 2) {
                    double sum = 0, a = 0;
                    for (uint32_t c = 0; c < n_in; c++) { sum += (double)row[c] * xt[c]; a += fabs((double)row[c] * xt[c]); }
                    const double err = fabs(sum - want[(size_t)t * n_out + r]) / (a > 0 ? a : 1);
                    if (err > worst) worst = err;
                }
            }
        }
        const int ok_double = worst < 1e-5;
        if (!ok_double) failed++;
        printf("%5u x %5u: the kernel's order against the dequantized values in double: %.2g of the sum of |terms| at most %s\n", n_out, n_in, worst, ok_double ? "ok" : "FAILED");
        size_t compared = 0;
        for (int half = 0; half < 2; half++) {
            const uint32_t r0 = half ? n_out / 2 : 0;           /* the second half alone: a card's rows with --tp-dense own */
            for (uint32_t flags = 0; flags <= (EG_ROUND | EG_RELU2); flags += EG_ROUND)
                for (int n = 1; n <= EG_MAX_TOK; n++) {
                    eg_q8(d, dq + (size_t)r0 * n_in, dsc + (size_t)r0 * sb * 2, dx, dy, n_out - r0, n_in, flags, n, xs, ys);
                    eg_get(d, got, dy, (size_t)n * ys * sizeof(float));
                    eg_wait(d);
                    size_t bad = 0;
                    for (int t = 0; t < n; t++)
                        for (uint32_t r = r0; r < n_out; r++) {
                            const float a = got[(size_t)t * ys + (r - r0)], b = finish_cpu(want[(size_t)t * n_out + r], flags);
                            if (memcmp(&a, &b, 4)) bad++;
                            compared++;
                        }
                    if (bad) { failed++; printf("FAILED   eg_q8 %u x %u from row %u, %d vectors, flags %u: %zu results differ\n", n_out, n_in, r0, n, flags, bad); }
                }
        }
        printf("%5u x %5u: %zu results of eg_q8 (1-%d vectors, all rows and the second half, 3 flag settings) compared to the bit\n", n_out, n_in, compared, EG_MAX_TOK);
        /* time: one vector and 9, beside the bfloat16 kernel on the same shape */
        {
            uint8_t *dw = eg_alloc(d, (size_t)n_out * n_in * 2);
            uint16_t *hw = eg_host_alloc((size_t)n_out * n_in * 2);
            memcpy(hw, w, (size_t)n_out * n_in * 2);
            eg_put(d, dw, hw, (size_t)n_out * n_in * 2);
            double tm[4];
            for (int k = 0; k < 4; k++) {
                const int nt = k & 1 ? NV : 1;
                eg_wait(d);
                const double t0 = now_s();
                for (int rep = 0; rep < 20; rep++) {
                    if (k < 2) eg_q8(d, dq, dsc, dx, dy, n_out, n_in, EG_ROUND, nt, xs, ys);
                    else eg_bf16(d, dw, dx, dy, n_out, n_in, EG_ROUND, nt, xs, ys);
                }
                eg_wait(d);
                tm[k] = (now_s() - t0) / 20;
            }
            const double gb = (double)n_out * n_in / 1e9;
            printf("%5u x %5u: 1 vector %.3f ms (%.0f GB/s of weights; bfloat16 %.3f ms, %.0f GB/s), %d vectors %.3f ms (bfloat16 %.3f ms)\n", n_out, n_in,
                   1e3 * tm[0], gb * 1.0625 / tm[0], 1e3 * tm[2], gb * 2 / tm[2], NV, 1e3 * tm[1], 1e3 * tm[3]);
            eg_free(d, dw);
            eg_host_free(hw);
        }
        eg_free(d, dq); eg_free(d, dx); eg_free(d, dy);
        eg_host_free(got); eg_host_free(hx); eg_host_free(hq);
        free(w); free(q); free(s); free(x); free(want); free(row);
    }
    printf("%s\n", failed ? "FAILED" : "ALL OK");
    return failed ? 1 : 0;
}
