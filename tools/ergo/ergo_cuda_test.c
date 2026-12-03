/* ergo_cuda_test.c: the CUDA kernels of ds4_ergo_cuda.cu against the CPU, on real tensors of the model.
 *
 * Each kernel's result must equal, to the bit, the same sum added on the CPU in the order ds4_ergo_cuda.cu
 * documents (the functions kernel_order_* below are that order, written out); it is also compared with
 * ds4_ergo.h's own CPU product, which adds in another order and so differs by rounding. Needs only the shards of
 * the first LAYER + 1 layers (a directory with links to them will do).
 *
 *   make ergo-cuda-test
 *   ./ergo-cuda-test MODEL_DIR [--gpu N] [--layer L] [--expert E]        (L from 1; default layer 1, expert 0)
 */
#include "ds4_ergo.h"
#include "ds4_ergo_cuda.h"

static float kernel_order_tree(float *v) {
    for (int step = 16; step; step >>= 1)
        for (int i = 0; i < step; i++) v[i] = v[i] + v[i + step];
    return v[0];
}

static float kernel_order_bf16(const uint16_t *w, const float *x, size_t n_in) {
    float v[32];
    for (size_t l = 0; l < 32; l++) {
        float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (size_t c = 0; c < n_in / 256; c++)
            for (size_t j = 0; j < 8; j++) {
                const size_t e = 256 * c + 8 * l + j;
                a[j] = fmaf(bf16_to_f32(w[e]), x[e], a[j]);
            }
        v[l] = ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]));
    }
    return kernel_order_tree(v);
}

static float kernel_order_mxfp4(const uint8_t *nib, const uint8_t *scale, const float *x, size_t n_in) {
    float v[32];
    for (size_t l = 0; l < 32; l++) {
        float sum = 0;
        for (size_t c = 0; c < n_in / 1024; c++) {
            const size_t b = 32 * c + l;
            float a[4] = {0, 0, 0, 0};
            for (size_t i = 0; i < 32; i++) {
                const uint8_t byte = nib[b * 16 + i / 2];
                a[i & 3] = fmaf((float)MXFP4_TWICE[(i & 1) ? byte >> 4 : byte & 15], x[32 * b + i], a[i & 3]);
            }
            sum = fmaf((a[0] + a[1]) + (a[2] + a[3]), e8m0(scale[b]) * 0.5f, sum);
        }
        v[l] = sum;
    }
    return kernel_order_tree(v);
}

static float finish(float v, uint32_t flags) {
    if (flags & EG_ROUND) v = bf16r(v);
    if (flags & EG_RELU2) { const float r = v > 0.0f ? v : 0.0f; v = bf16r(r * r); }
    return v;
}

typedef struct { float *y; const uint16_t *w; const uint8_t *nib, *scale; const float *x; size_t n_in; uint32_t flags; } rows_job;
static void rows_bf16_kernel_order(void *p, size_t b, size_t e) {
    const rows_job *c = p;
    for (size_t o = b; o < e; o++) c->y[o] = finish(kernel_order_bf16(c->w + o * c->n_in, c->x, c->n_in), c->flags);
}
static void rows_mxfp4_kernel_order(void *p, size_t b, size_t e) {
    const rows_job *c = p;
    for (size_t o = b; o < e; o++) c->y[o] = finish(kernel_order_mxfp4(c->nib + o * (c->n_in / 2), c->scale + o * (c->n_in / 32), c->x, c->n_in), c->flags);
}

/* a vector like a normalized stream, rounded to bfloat16; the same for the same seed */
static void test_vector(float *x, size_t n, uint64_t seed) {
    for (size_t i = 0; i < n; i++) {
        float s = 0;
        for (int k = 0; k < 4; k++) {
            seed = seed * 6364136223846793005ull + 1442695040888963407ull;
            s += (float)(seed >> 40) / 16777216.0f - 0.5f;
        }
        x[i] = bf16r(s * 1.7f);
    }
}

static int g_failed;

/* how far b is from a: bits that differ, and the largest difference as a share of a's largest value */
static void compare(const char *what, const float *a, const float *b, size_t n, int must_equal) {
    size_t differ = 0;
    double worst = 0, scale = 0;
    for (size_t i = 0; i < n; i++) {
        if (memcmp(&a[i], &b[i], 4) != 0) differ++;
        const double d = fabs((double)a[i] - (double)b[i]);
        if (d > worst) worst = d;
        if (fabs((double)a[i]) > scale) scale = fabs((double)a[i]);
    }
    const int bad = must_equal && differ;
    if (bad) g_failed++;
    printf("%-74s %zu of %zu values differ, largest difference %.3g of the largest value%s\n", what, differ, n, scale > 0 ? worst / scale : 0.0,
           must_equal ? (bad ? "   FAILED" : "   ok") : "");
}

int main(int argc, char **argv) {
    const char *dir = NULL;
    int gpu = 0, il = 1, ex = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--gpu") && i + 1 < argc) gpu = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--layer") && i + 1 < argc) il = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--expert") && i + 1 < argc) ex = atoi(argv[++i]);
        else if (argv[i][0] != '-' && !dir) dir = argv[i];
        else die("unknown argument %s", argv[i]);
    }
    if (!dir || il < 1 || il >= N_LAYER || ex < 0 || ex >= N_EXPERT) die("usage: ergo-cuda-test MODEL_DIR [--gpu N] [--layer 1..63] [--expert 0..255]");
    g_layers_needed = il + 1;
    open_shards(dir);
    static model m;
    load_model(&m);
    const layer_w *L = &m.layers[il];
    eg_dev *g = eg_open(gpu);
    printf("card %d: %s; layer %d, expert %d\n", gpu, eg_name(g), il, ex);

    enum { X_MAX = DENSE_FF, Y_MAX = DENSE_FF, T = EG_MAX_TOK, TX = EG_EXPERT_TOK };
    float *hx = eg_host_alloc((size_t)TX * X_MAX * sizeof(float)), *hy = eg_host_alloc((size_t)TX * Y_MAX * sizeof(float));
    float *dx = eg_alloc(g, (size_t)TX * X_MAX * sizeof(float)), *dy = eg_alloc(g, (size_t)TX * Y_MAX * sizeof(float));
    uint8_t *hw = eg_host_alloc((size_t)DENSE_FF * HID * 2);
    uint8_t *dw = eg_alloc(g, (size_t)DENSE_FF * HID * 2), *dw2 = eg_alloc(g, (size_t)HID * HID * 2);
    float *cpu = xmalloc((size_t)Y_MAX * sizeof(float)), *ref = xmalloc((size_t)Y_MAX * sizeof(float));
    if (!dx || !dy || !dw || !dw2) die("the card has no room for the test");
    for (int t = 0; t < TX; t++) test_vector(hx + (size_t)t * X_MAX, X_MAX, 1000 + (uint64_t)t);
    eg_put(g, dx, hx, (size_t)TX * X_MAX * sizeof(float));

    /* bfloat16: the query/key/value projection, the attention's output, layer 0's MLP (the widest rows) */
    struct { const char *name; const uint16_t *w; uint32_t n_out, n_in; } dense[4] = {
        {"attention.wqkv", L->wqkv, QKV_OUT, HID}, {"attention.wo", L->wo, HID, HID},
        {"layer 0 feed_forward.up", m.layers[0].up, DENSE_FF, HID}, {"layer 0 feed_forward.down", m.layers[0].down, HID, DENSE_FF}};
    for (int k = 0; k < 4; k++) {
        const size_t bytes = (size_t)dense[k].n_out * dense[k].n_in * 2;
        char what[200];
        memcpy(hw, dense[k].w, bytes);
        eg_put(g, dw, hw, bytes);
        for (uint32_t flags = 0; flags <= 3; flags += flags ? 2 : 1) {
            eg_bf16(g, dw, dx, dy, dense[k].n_out, dense[k].n_in, flags, 1, 0, 0);
            eg_get(g, hy, dy, dense[k].n_out * sizeof(float));
            eg_wait(g);
            rows_job j = {cpu, dense[k].w, NULL, NULL, hx, dense[k].n_in, flags};
            parallel_for(dense[k].n_out, 64, rows_bf16_kernel_order, &j);
            snprintf(what, sizeof(what), "bf16 %s, flags %u: card against the documented order on the CPU", dense[k].name, flags);
            compare(what, cpu, hy, dense[k].n_out, 1);
            if (flags == 1) {
                matvec_bf16(ref, dense[k].w, hx, dense[k].n_out, dense[k].n_in);
                bf16_round(ref, dense[k].n_out);
                snprintf(what, sizeof(what), "bf16 %s, rounded: card against ds4_ergo.h's CPU product", dense[k].name);
                compare(what, ref, hy, dense[k].n_out, 0);
            }
        }
        /* several tokens to a kernel: each token's result as the one-token kernel gives it */
        for (int n_tok = 2; n_tok <= T; n_tok += n_tok == 2 ? 1 : n_tok == 3 ? 2 : n_tok == 5 ? 3 : 1) {
            eg_bf16(g, dw, dx, dy, dense[k].n_out, dense[k].n_in, EG_ROUND, n_tok, X_MAX, Y_MAX);
            eg_get(g, hy, dy, (size_t)n_tok * Y_MAX * sizeof(float));
            eg_wait(g);
            int same = 1;
            for (int t = 0; t < n_tok; t++) {
                rows_job j = {cpu, dense[k].w, NULL, NULL, hx + (size_t)t * X_MAX, dense[k].n_in, EG_ROUND};
                parallel_for(dense[k].n_out, 64, rows_bf16_kernel_order, &j);
                same &= memcmp(cpu, hy + (size_t)t * Y_MAX, dense[k].n_out * sizeof(float)) == 0;
            }
            if (!same) g_failed++;
            printf("bf16 %s, %d tokens to a kernel: %s\n", dense[k].name, n_tok, same ? "every token's result equal to the documented order   ok" : "FAILED");
        }
        double t0 = now_s();
        for (int r = 0; r < 20; r++) eg_bf16(g, dw, dx, dy, dense[k].n_out, dense[k].n_in, EG_ROUND, 1, 0, 0);
        eg_wait(g);
        const double one = (now_s() - t0) / 20;
        t0 = now_s();
        for (int r = 0; r < 20; r++) eg_bf16(g, dw, dx, dy, dense[k].n_out, dense[k].n_in, EG_ROUND, T, X_MAX, Y_MAX);
        eg_wait(g);
        printf("bf16 %s: %.3f ms a product (%.0f GiB/s of weights); %d tokens to a kernel: %.3f ms a token\n", dense[k].name, one * 1e3,
               (double)bytes / one / 1073741824.0, T, (now_s() - t0) / 20 / T * 1e3);
    }

    /* the matrices stored input-major, turned on the card: the shared expert's up projection and the router */
    {
        const size_t bytes = (size_t)HID * SHARED_FF * 2;
        uint16_t *turned = xmalloc(bytes);
        memcpy(hw, L->shared_up, bytes);
        eg_put(g, dw2, hw, bytes);
        eg_transpose_u16(g, dw, dw2, HID, SHARED_FF, 0, SHARED_FF);
        eg_get(g, hw, dw, bytes);
        eg_bf16(g, dw, dx, dy, SHARED_FF, HID, EG_ROUND, 1, 0, 0);
        eg_get(g, hy, dy, SHARED_FF * sizeof(float));
        eg_wait(g);
        for (size_t o = 0; o < SHARED_FF; o++)
            for (size_t i = 0; i < HID; i++) turned[o * HID + i] = L->shared_up[i * SHARED_FF + o];
        const int same = memcmp(turned, hw, bytes) == 0;
        if (!same) g_failed++;
        printf("shared_up_proj turned on the card: %s\n", same ? "equal to the CPU's transpose   ok" : "FAILED");
        vecmat_bf16(ref, L->shared_up, hx, HID, SHARED_FF);
        bf16_round(ref, SHARED_FF);
        compare("bf16 shared_up_proj, rounded: card against ds4_ergo.h's CPU product", ref, hy, SHARED_FF, 0);

        const size_t gate_bytes = (size_t)HID * N_EXPERT * 2;
        memcpy(hw, L->gate, gate_bytes);
        eg_put(g, dw2, hw, gate_bytes);
        eg_transpose_u16(g, dw, dw2, HID, N_EXPERT, 0, N_EXPERT);
        eg_bf16(g, dw, dx, dy, N_EXPERT, HID, 0, 1, 0, 0);
        eg_get(g, hy, dy, N_EXPERT * sizeof(float));
        eg_wait(g);
        vecmat_bf16(ref, L->gate, hx, HID, N_EXPERT);
        compare("router's sums (not rounded): card against ds4_ergo.h's CPU product", ref, hy, N_EXPERT, 0);
        int pick_a[TOP_K], pick_b[TOP_K];
        float weight[TOP_K];
        route(L, ref, pick_a, weight);
        route(L, hy, pick_b, weight);
        printf("the router's choice from the two:");
        for (int k = 0; k < TOP_K; k++) printf(" %d%s", pick_b[k], pick_a[k] == pick_b[k] ? "" : "(CPU other)");
        printf("\n");
        free(turned);
    }

    /* MXFP4: eight experts' two projections, from slabs laid out as the engine's; alone and eight to a launch */
    {
        enum { N = EG_MAX_TOK, SLAB = UP_NIB_BYTES + UP_SCALE_BYTES + DOWN_NIB_BYTES + DOWN_SCALE_BYTES };
        const size_t at[4] = {0, UP_NIB_BYTES, UP_NIB_BYTES + UP_SCALE_BYTES, UP_NIB_BYTES + UP_SCALE_BYTES + DOWN_NIB_BYTES};
        expert_planes pl[N];
        const void *up_nib[N], *up_scale[N], *down_nib[N], *down_scale[N];
        const float *xs[N], *mids[N];
        float *mid_out[N], *y_out[N];
        size_t hist[256] = {0};
        for (int i = 0; i < N; i++) {
            pl[i] = expert_at(L, (ex + i) % N_EXPERT);
            uint8_t *slab = hw + (size_t)i * SLAB;
            memcpy(slab + at[0], pl[i].up_nib, UP_NIB_BYTES);
            memcpy(slab + at[1], pl[i].up_scale, UP_SCALE_BYTES);
            memcpy(slab + at[2], pl[i].down_nib, DOWN_NIB_BYTES);
            memcpy(slab + at[3], pl[i].down_scale, DOWN_SCALE_BYTES);
            for (size_t k = 0; k < UP_SCALE_BYTES; k++) hist[pl[i].up_scale[k]]++;
            for (size_t k = 0; k < DOWN_SCALE_BYTES; k++) hist[pl[i].down_scale[k]]++;
            up_nib[i] = dw + (size_t)i * SLAB + at[0];
            up_scale[i] = dw + (size_t)i * SLAB + at[1];
            down_nib[i] = dw + (size_t)i * SLAB + at[2];
            down_scale[i] = dw + (size_t)i * SLAB + at[3];
            xs[i] = dx + (size_t)i * X_MAX;                 /* a vector of its own for each */
            mids[i] = mid_out[i] = dy + (size_t)i * Y_MAX;
            y_out[i] = dy + (size_t)i * Y_MAX + EXPERT_FF;
        }
        eg_put(g, dw, hw, (size_t)N * SLAB);
        int lo = 255, hi = 0;
        for (int e = 0; e < 256; e++) if (hist[e]) { if (e < lo) lo = e; if (e > hi) hi = e; }
        printf("the %d experts' scale bytes run from %d to %d (0: %zu, 1: %zu, 255: %zu)\n", N, lo, hi, hist[0], hist[1], hist[255]);
        for (uint32_t flags = 0; flags <= 3; flags += flags ? 2 : 1) {
            eg_mxfp4(g, 1, up_nib, up_scale, xs, mid_out, EXPERT_FF, HID, flags);
            eg_get(g, hy, dy, EXPERT_FF * sizeof(float));
            eg_wait(g);
            rows_job j = {cpu, NULL, pl[0].up_nib, pl[0].up_scale, hx, HID, flags};
            parallel_for(EXPERT_FF, 64, rows_mxfp4_kernel_order, &j);
            char what[200];
            snprintf(what, sizeof(what), "mxfp4 up_proj, flags %u: card against the documented order on the CPU", flags);
            compare(what, cpu, hy, EXPERT_FF, 1);
        }
        matvec_mxfp4(ref, pl[0].up_nib, pl[0].up_scale, hx, EXPERT_FF, HID);
        bf16_round(ref, EXPERT_FF);
        relu2_bf16(ref, EXPERT_FF);
        compare("mxfp4 up_proj, rounded, relu^2: card against ds4_ergo.h's CPU product", ref, hy, EXPERT_FF, 0);
        /* all eight in two launches, the down projection of each middle as the engine chains them on the card */
        eg_mxfp4(g, N, up_nib, up_scale, xs, mid_out, EXPERT_FF, HID, EG_ROUND | EG_RELU2);
        eg_mxfp4(g, N, down_nib, down_scale, mids, y_out, HID, EXPERT_FF, EG_ROUND);
        eg_get(g, hy, dy, (size_t)N * Y_MAX * sizeof(float));
        eg_wait(g);
        int same = 1;
        for (int i = 0; i < N; i++) {
            const float *got = hy + (size_t)i * Y_MAX;
            rows_job up = {cpu, NULL, pl[i].up_nib, pl[i].up_scale, hx + (size_t)i * X_MAX, HID, EG_ROUND | EG_RELU2};
            parallel_for(EXPERT_FF, 64, rows_mxfp4_kernel_order, &up);
            same &= memcmp(cpu, got, EXPERT_FF * sizeof(float)) == 0;
            rows_job down = {cpu, NULL, pl[i].down_nib, pl[i].down_scale, got, EXPERT_FF, EG_ROUND};
            parallel_for(HID, 64, rows_mxfp4_kernel_order, &down);
            same &= memcmp(cpu, got + EXPERT_FF, HID * sizeof(float)) == 0;
        }
        if (!same) g_failed++;
        printf("mxfp4, %d experts to a launch, up then down: %s\n", N, same ? "every expert's middle and output equal to the documented order   ok" : "FAILED");
        matvec_mxfp4(cpu, pl[0].down_nib, pl[0].down_scale, ref, HID, EXPERT_FF);
        bf16_round(cpu, HID);
        compare("an expert's output: card against ds4_ergo.h's CPU products", cpu, hy + EXPERT_FF, HID, 0);
        double t0 = now_s();
        for (int r = 0; r < 20; r++)
            for (int i = 0; i < N; i++) {
                eg_mxfp4(g, 1, up_nib + i, up_scale + i, xs + i, mid_out + i, EXPERT_FF, HID, EG_ROUND | EG_RELU2);
                eg_mxfp4(g, 1, down_nib + i, down_scale + i, mids + i, y_out + i, HID, EXPERT_FF, EG_ROUND);
            }
        eg_wait(g);
        const double one = (now_s() - t0) / 20 / N;
        t0 = now_s();
        for (int r = 0; r < 20; r++) {
            eg_mxfp4(g, N, up_nib, up_scale, xs, mid_out, EXPERT_FF, HID, EG_ROUND | EG_RELU2);
            eg_mxfp4(g, N, down_nib, down_scale, mids, y_out, HID, EXPERT_FF, EG_ROUND);
        }
        eg_wait(g);
        const double batch = (now_s() - t0) / 20 / N;
        printf("mxfp4: an expert's two products %.3f ms alone (a token's 504: %.1f ms), %.3f ms with %d to a launch (%.1f ms)\n", one * 1e3, one * 504 * 1e3,
               batch * 1e3, N, batch * 504 * 1e3);
        /* one expert for several vectors in a launch (a prompt's tokens that share it): each as the one-vector kernel */
        const float *vx[TX], *vmid[TX];
        float *vmid_out[TX], *vy[TX];
        for (int i = 0; i < TX; i++) {
            vx[i] = dx + (size_t)i * X_MAX;
            vmid[i] = vmid_out[i] = dy + (size_t)i * Y_MAX;
            vy[i] = dy + (size_t)i * Y_MAX + EXPERT_FF;
        }
        for (int n_tok = 2; n_tok <= TX; n_tok = n_tok == 2 ? 7 : n_tok == 7 ? TX : TX + 1) {
            eg_mxfp4_tok(g, up_nib[0], up_scale[0], n_tok, vx, vmid_out, EXPERT_FF, HID, EG_ROUND | EG_RELU2);
            eg_mxfp4_tok(g, down_nib[0], down_scale[0], n_tok, vmid, vy, HID, EXPERT_FF, EG_ROUND);
            eg_get(g, hy, dy, (size_t)n_tok * Y_MAX * sizeof(float));
            eg_wait(g);
            int equal = 1;
            for (int i = 0; i < n_tok; i++) {
                const float *got = hy + (size_t)i * Y_MAX;
                rows_job up = {cpu, NULL, pl[0].up_nib, pl[0].up_scale, hx + (size_t)i * X_MAX, HID, EG_ROUND | EG_RELU2};
                parallel_for(EXPERT_FF, 64, rows_mxfp4_kernel_order, &up);
                equal &= memcmp(cpu, got, EXPERT_FF * sizeof(float)) == 0;
                rows_job down = {cpu, NULL, pl[0].down_nib, pl[0].down_scale, got, EXPERT_FF, EG_ROUND};
                parallel_for(HID, 64, rows_mxfp4_kernel_order, &down);
                equal &= memcmp(cpu, got + EXPERT_FF, HID * sizeof(float)) == 0;
            }
            if (!equal) g_failed++;
            printf("mxfp4, one expert for %d vectors in a launch, up then down: %s\n", n_tok, equal ? "every vector's middle and output equal to the documented order   ok" : "FAILED");
        }
        t0 = now_s();
        for (int r = 0; r < 20; r++) {
            eg_mxfp4_tok(g, up_nib[r % N], up_scale[r % N], TX, vx, vmid_out, EXPERT_FF, HID, EG_ROUND | EG_RELU2);
            eg_mxfp4_tok(g, down_nib[r % N], down_scale[r % N], TX, vmid, vy, HID, EXPERT_FF, EG_ROUND);
        }
        eg_wait(g);
        printf("mxfp4: one expert for %d vectors: %.3f ms for a vector's two products\n", TX, (now_s() - t0) / 20 / TX * 1e3);
    }
    printf(g_failed ? "%d comparisons FAILED\n" : "every result that must be equal to the bit is\n", g_failed);
    return g_failed != 0;
}
