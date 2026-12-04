/* ergo_q2_test.c: the 2-bit variant's kernels (eg_q2, eg_q2_tok in ds4_ergo_cuda.cu) against their order on the
 * CPU (ds4_ergo_q2.h's q2_row()), to the bit, and against the dequantized values summed in double.
 *
 *   make ergo-q2-test          (with the card's kernels; ergo-q2-test-mock: with the mock's)
 *   ./ergo-q2-test [--gpu N] [--seed S]
 *
 * Matrices of an expert's two shapes (up 4096 x 8192, down 8192 x 4096) with random weights (normal, with a few
 * large ones) are quantized by gguf-tools/quants.c to IQ2_XXS and Q2_K with random importance; the inputs are
 * random values rounded to bfloat16, as the engine's are. Every product of a launch of 1 to 9 products (eg_q2) and
 * of 1 to 16 vectors (eg_q2_tok), with and without the rounding flags, must have the CPU's bits. Then the time of
 * one launch of each kind beside the MXFP4 kernel's for the same shape.
 */
#include "ds4_ergo.h"
#include "ds4_ergo_cuda.h"
#include "ds4_ergo_q2.h"
#include "gguf-tools/quants.h"

static uint64_t g_rng = 88172645463325252ull;
static double urand(void) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return (double)(g_rng >> 11) / 9007199254740992.0; }
static double nrand(void) { double u = urand() + 1e-300, v = urand(); return sqrt(-2 * log(u)) * cos(6.283185307179586 * v); }

static float finish_cpu(float v, uint32_t flags) {
    if (flags & EG_ROUND) v = bf16r(v);
    if (flags & EG_RELU2) { const float r = v > 0.0f ? v : 0.0f; v = bf16r(r * r); }
    return v;
}

int main(int argc, char **argv) {
    int gpu = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--gpu") && i + 1 < argc) gpu = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) g_rng = (uint64_t)atoll(argv[++i]) * 2654435761ull + 1;
        else die("usage: ergo-q2-test [--gpu N] [--seed S]");
    }
    eg_dev *d = eg_open(gpu);
    fprintf(stderr, "ergo-q2-test: card %d (%s)\n", gpu, eg_name(d));
    ds4q_quantize_init(DS4Q_TYPE_IQ2_XXS);
    int failed = 0;
    const struct { int type; uint32_t n_out, n_in; } cases[] = {
        {EGT_IQ2_XXS, 4096, 8192}, {EGT_Q2_K, 8192, 4096}, {EGT_Q2_K, 4096, 8192}, {EGT_IQ2_XXS, 8192, 4096},
    };
    enum { NV = 16 };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const int type = cases[ci].type;
        const uint32_t n_out = cases[ci].n_out, n_in = cases[ci].n_in;
        const size_t bytes = egt_bytes(type, n_out, n_in), rb = egt_row_bytes(type, n_in);
        float *w = xmalloc((size_t)n_out * n_in * sizeof(float)), *imp = xmalloc(n_in * sizeof(float));
        for (size_t i = 0; i < (size_t)n_out * n_in; i++) w[i] = (float)(nrand() * 0.02 * (urand() < 0.001 ? 8.0 : 1.0));
        for (uint32_t i = 0; i < n_in; i++) imp[i] = (float)(0.1 + urand() * urand() * 10.0);
        uint8_t *q = xmalloc(bytes);
        ds4q_quantize_chunk(type == EGT_IQ2_XXS ? DS4Q_TYPE_IQ2_XXS : DS4Q_TYPE_Q2_K, w, q, 0, n_out, n_in, imp);
        float *x = xmalloc((size_t)NV * n_in * sizeof(float)), *want = xmalloc((size_t)NV * n_out * sizeof(float));
        float *got = eg_host_alloc((size_t)NV * n_out * sizeof(float)), *hx = eg_host_alloc((size_t)NV * n_in * sizeof(float));
        uint8_t *hq = eg_host_alloc(bytes);
        for (size_t i = 0; i < (size_t)NV * n_in; i++) x[i] = bf16r((float)nrand());
        memcpy(hx, x, (size_t)NV * n_in * sizeof(float));
        memcpy(hq, q, bytes);
        uint8_t *dq = eg_alloc(d, bytes);
        float *dx = eg_alloc(d, (size_t)NV * n_in * sizeof(float)), *dy = eg_alloc(d, (size_t)NV * n_out * sizeof(float));
        if (!dq || !dx || !dy) die("no room on the card");
        eg_put(d, dq, hq, bytes);
        eg_put(d, dx, hx, (size_t)NV * n_in * sizeof(float));
        /* the CPU: the kernels' order, and the dequantized values in double */
        float *row = xmalloc(n_in * sizeof(float));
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
        printf("%-8s %5u x %5u: the kernels' order against the dequantized values in double: %.2g of the sum of |terms| at most %s\n",
               EGT_NAME[type], n_out, n_in, worst, ok_double ? "ok" : "FAILED");
        for (uint32_t flags = 0; flags <= (EG_ROUND | EG_RELU2); flags += EG_ROUND) {
            for (int n = 1; n <= EG_MAX_TOK; n++) {           /* eg_q2: n products, each its own vector, all of this matrix */
                const void *wp[EG_MAX_TOK];
                const float *xp[EG_MAX_TOK];
                float *yp[EG_MAX_TOK];
                for (int i = 0; i < n; i++) { wp[i] = dq; xp[i] = dx + (size_t)i * n_in; yp[i] = dy + (size_t)i * n_out; }
                eg_q2(d, type, n, wp, xp, yp, n_out, n_in, flags);
                eg_get(d, got, dy, (size_t)n * n_out * sizeof(float));
                eg_wait(d);
                size_t bad = 0;
                for (int i = 0; i < n; i++)
                    for (uint32_t r = 0; r < n_out; r++) {
                        const float a = got[(size_t)i * n_out + r], b = finish_cpu(want[(size_t)i * n_out + r], flags);
                        if (memcmp(&a, &b, 4)) bad++;
                    }
                if (bad) { failed++; printf("FAILED   eg_q2 %s %u x %u, %d products, flags %u: %zu results differ\n", EGT_NAME[type], n_out, n_in, n, flags, bad); }
            }
            for (int n = 1; n <= EG_EXPERT_TOK; n++) {        /* eg_q2_tok: one matrix, n vectors */
                const float *xp[EG_EXPERT_TOK];
                float *yp[EG_EXPERT_TOK];
                for (int i = 0; i < n; i++) { xp[i] = dx + (size_t)i * n_in; yp[i] = dy + (size_t)i * n_out; }
                eg_q2_tok(d, type, dq, n, xp, yp, n_out, n_in, flags);
                eg_get(d, got, dy, (size_t)n * n_out * sizeof(float));
                eg_wait(d);
                size_t bad = 0;
                for (int i = 0; i < n; i++)
                    for (uint32_t r = 0; r < n_out; r++) {
                        const float a = got[(size_t)i * n_out + r], b = finish_cpu(want[(size_t)i * n_out + r], flags);
                        if (memcmp(&a, &b, 4)) bad++;
                    }
                if (bad) { failed++; printf("FAILED   eg_q2_tok %s %u x %u, %d vectors, flags %u: %zu results differ\n", EGT_NAME[type], n_out, n_in, n, flags, bad); }
            }
        }
        printf("%-8s %5u x %5u: every result of eg_q2 (1-%d products) and eg_q2_tok (1-%d vectors), 3 flag settings, compared to the bit\n",
               EGT_NAME[type], n_out, n_in, EG_MAX_TOK, EG_EXPERT_TOK);
        /* time: 8 products in a launch (a token's experts), and one matrix for 16 vectors, beside MXFP4 of this shape */
        {
            const void *wp[8];
            const float *xp[16];
            float *yp[16];
            for (int i = 0; i < 16; i++) { if (i < 8) wp[i] = dq; xp[i] = dx + (size_t)i * n_in; yp[i] = dy + (size_t)i * n_out; }
            const size_t mx = egt_bytes(EGT_MXFP4, n_out, n_in);
            uint8_t *dm = eg_alloc(d, mx);
            uint8_t *hm = eg_host_alloc(mx);
            for (size_t i = 0; i < mx; i++) hm[i] = (uint8_t)(urand() * 256) & (i < (size_t)n_out * n_in / 2 ? 0xff : 0x7f);
            eg_put(d, dm, hm, mx);
            const void *nib[8], *sc[8];
            for (int i = 0; i < 8; i++) { nib[i] = dm; sc[i] = dm + (size_t)n_out * n_in / 2; }
            double t[4];
            for (int k = 0; k < 4; k++) {
                eg_wait(d);
                const double t0 = now_s();
                for (int rep = 0; rep < 20; rep++) {
                    if (k == 0) eg_q2(d, type, 8, wp, xp, yp, n_out, n_in, EG_ROUND);
                    else if (k == 1) eg_mxfp4(d, 8, nib, sc, xp, yp, n_out, n_in, EG_ROUND);
                    else if (k == 2) eg_q2_tok(d, type, dq, 16, xp, yp, n_out, n_in, EG_ROUND);
                    else eg_mxfp4_tok(d, dm, (const uint8_t *)dm + (size_t)n_out * n_in / 2, 16, xp, yp, n_out, n_in, EG_ROUND);
                }
                eg_wait(d);
                t[k] = (now_s() - t0) / 20;
            }
            printf("%-8s %5u x %5u: 8 products %.3f ms (MXFP4 %.3f ms); one matrix for 16 vectors %.3f ms (MXFP4 %.3f ms)\n",
                   EGT_NAME[type], n_out, n_in, 1e3 * t[0], 1e3 * t[1], 1e3 * t[2], 1e3 * t[3]);
            eg_free(d, dm);
            eg_host_free(hm);
        }
        eg_free(d, dq); eg_free(d, dx); eg_free(d, dy);
        eg_host_free(got); eg_host_free(hx); eg_host_free(hq);
        free(w); free(imp); free(q); free(x); free(want); free(row);
    }
    printf("%s\n", failed ? "FAILED" : "ALL OK");
    return failed ? 1 : 0;
}
