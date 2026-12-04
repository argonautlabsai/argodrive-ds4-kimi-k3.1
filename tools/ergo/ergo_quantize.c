/* ergo_quantize.c: Amazon Ergo's routed experts from the released MXFP4 to 2 bits, with the importance a run of the
 * CUDA engine collected (DS4_ERGO_IMATRIX). Everything else of the model is not touched.
 *
 *   make ergo-quantize
 *   ./ergo-quantize MODEL_DIR IMATRIX OUT_DIR [--layers A-B] [--threads N] [--up iq2_xxs] [--down q2_k]
 *                   [--down-weight route|plain] [--prior N] [--yield FILE] [--experts E-F]
 *
 * For every expert of the layers asked for (1-63 by default): its two matrices are read from the shards (uncached
 * reads, so that the 535 GiB do not pass through the file cache), decoded to the float32 values the engine
 * multiplies with (code * 2^(e - 127)), quantized with gguf-tools/quants.c, the importance of each input column as
 * the weights of the fit, and written to OUT_DIR/layer-NN.q2 at expert * blob bytes (the up matrix, then the down
 * matrix; ds4_ergo_q2.h says how each type is laid out). OUT_DIR/layer-NN.tsv has a line for each expert: its
 * calibration tokens, the sum of its route weights, and for each matrix the error of the new values against the
 * MXFP4 values, sqrt(sum imp_c (w - w')^2 / sum imp_c w^2) over all rows and columns (imp: the importance used),
 * and the same unweighted. OUT_DIR/layer-NN.done is written when a layer is whole; a layer with one is skipped.
 *
 * The importance of an expert's columns: (its sums + N * the layer's mean per token) / (its tokens + N), N = --prior
 * (16): an expert that calibration reached rarely or never gets the layer's average shape. --down-weight plain
 * uses the down sums without the route weight and output norm (see ds4_ergo_q2.h).
 *
 * --yield FILE: before each matrix, while FILE exists (a script writes it while another program needs the machine's
 * drives and processors), the threads wait.
 */
#include "ds4_ergo.h"
#include "ds4_ergo_q2.h"
#include "gguf-tools/quants.h"
#include <pthread.h>

enum { UP_OUT = EXPERT_FF, UP_IN = HID, DOWN_OUT = HID, DOWN_IN = EXPERT_FF };

static const char *g_out, *g_imx_path, *g_yield;
static int g_up_type = EGT_IQ2_XXS, g_down_type = EGT_Q2_K, g_down_plain, g_layer0 = 1, g_layer1 = N_LAYER - 1;
static int g_e0 = 0, g_e1 = N_EXPERT - 1;
static double g_prior = 16;
static size_t g_up_bytes, g_down_bytes, g_blob;
static int g_imx_fd;
static model g_m;
static int *g_fd;                       /* [shard] for uncached reads */

/* the layer's importance: its experts' sums, and the mean per token */
typedef struct {
    int il, done, left;                 /* experts still to finish */
    int out_fd;
    FILE *tsv;
    uint64_t count[N_EXPERT];
    double wsum[N_EXPERT];
    float *up, *down;                   /* [N_EXPERT][UP_IN], [N_EXPERT][DOWN_IN] */
    double mean_up[UP_IN], mean_down[DOWN_IN];
} layer_job;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_next_il, g_next_e;
static layer_job *g_layers[N_LAYER];
static uint64_t g_n_done, g_n_total;
static double g_t0;

static int ds4q_of(int t) { return t == EGT_IQ2_XXS ? DS4Q_TYPE_IQ2_XXS : DS4Q_TYPE_Q2_K; }

static void read_at(int fd, void *dst, uint64_t off, size_t n) {
    size_t done = 0;
    while (done < n) {
        const ssize_t r = pread(fd, (uint8_t *)dst + done, n - done, (off_t)(off + done));
        if (r <= 0) die("a read failed: %s", r < 0 ? strerror(errno) : "end of file");
        done += (size_t)r;
    }
}

/* bytes of a mapped tensor's range, by an uncached read of its shard into buf (4 KiB aligned, room for len + 8 KiB);
 * returns where the bytes are in buf */
static const uint8_t *read_mapped(const uint8_t *p, size_t len, uint8_t *buf) {
    for (int i = 0; i < g_n_shards; i++) {
        if (p < g_shards[i].map || p >= g_shards[i].map + g_shards[i].size) continue;
        const uint64_t off = (uint64_t)(p - g_shards[i].map), a0 = off & ~(uint64_t)4095;
        uint64_t e1 = (off + len + 4095) & ~(uint64_t)4095;
        if (e1 > g_shards[i].size) e1 = g_shards[i].size;
        size_t want = (size_t)(e1 - a0), got = 0;
        while (got < want) {
            const ssize_t r = pread(g_fd[i], buf + got, ((want - got) + 4095) & ~(size_t)4095, (off_t)(a0 + got));
            if (r <= 0) die("reading %s: %s", g_shards[i].path, r < 0 ? strerror(errno) : "end of file");
            got += (size_t)r;
        }
        return buf + (off - a0);
    }
    die("an address is in no shard");
    return NULL;
}

/* MXFP4 [n_out][n_in] to the float32 values the engine multiplies with */
static void mxfp4_to_f32(const uint8_t *nib, const uint8_t *scale, float *out, size_t n_out, size_t n_in) {
    for (size_t r = 0; r < n_out; r++)
        for (size_t b = 0; b < n_in / 32; b++) {
            const float s = e8m0(scale[r * (n_in / 32) + b]) * 0.5f;
            const uint8_t *q = nib + r * (n_in / 2) + b * 16;
            float *o = out + r * n_in + b * 32;
            for (int j = 0; j < 16; j++) {
                o[2 * j] = (float)MXFP4_TWICE[q[j] & 15] * s;
                o[2 * j + 1] = (float)MXFP4_TWICE[q[j] >> 4] * s;
            }
        }
}

/* the weighted and plain relative errors of a quantized matrix against its float values */
static void errors(int type, const uint8_t *q, const float *w, const float *imp, size_t n_out, size_t n_in, float *row,
                   double *werr, double *err) {
    double num_w = 0, den_w = 0, num = 0, den = 0;
    const size_t rb = egt_row_bytes(type, n_in);
    for (size_t r = 0; r < n_out; r++) {
        q2_dequant_row(type, q + r * rb, row, n_in);
        const float *wr = w + r * n_in;
        for (size_t c = 0; c < n_in; c++) {
            const double d = (double)wr[c] - (double)row[c];
            num_w += imp[c] * d * d;
            den_w += imp[c] * (double)wr[c] * (double)wr[c];
            num += d * d;
            den += (double)wr[c] * (double)wr[c];
        }
    }
    *werr = den_w > 0 ? sqrt(num_w / den_w) : 0;
    *err = den > 0 ? sqrt(num / den) : 0;
}

static layer_job *layer_open(int il) {
    layer_job *L = calloc(1, sizeof(layer_job));
    if (!L) die("out of memory");
    L->il = il;
    L->left = g_e1 - g_e0 + 1;
    L->up = xmalloc((size_t)N_EXPERT * UP_IN * sizeof(float));
    L->down = xmalloc((size_t)N_EXPERT * DOWN_IN * sizeof(float));
    uint8_t *rec = xmalloc(IMX_RECORD);
    double tokens = 0;
    for (int e = 0; e < N_EXPERT; e++) {
        read_at(g_imx_fd, rec, imx_offset(il, e), IMX_RECORD);
        memcpy(&L->count[e], rec, 8);
        memcpy(&L->wsum[e], rec + 8, 8);
        memcpy(L->up + (size_t)e * UP_IN, rec + 32, UP_IN * sizeof(float));
        memcpy(L->down + (size_t)e * DOWN_IN, rec + 32 + 4 * (g_down_plain ? UP_IN + DOWN_IN : UP_IN), DOWN_IN * sizeof(float));
        tokens += (double)L->count[e];
        for (int i = 0; i < UP_IN; i++) L->mean_up[i] += L->up[(size_t)e * UP_IN + i];
        for (int i = 0; i < DOWN_IN; i++) L->mean_down[i] += L->down[(size_t)e * DOWN_IN + i];
    }
    free(rec);
    if (tokens <= 0) die("the importance file has no tokens for layer %d", il);
    for (int i = 0; i < UP_IN; i++) L->mean_up[i] /= tokens;
    for (int i = 0; i < DOWN_IN; i++) L->mean_down[i] /= tokens;
    char path[2048];
    snprintf(path, sizeof(path), "%s/layer-%02d.q2", g_out, il);
    L->out_fd = open(path, O_WRONLY | O_CREAT, 0644);
    if (L->out_fd < 0) die("cannot write %s: %s", path, strerror(errno));
    if (ftruncate(L->out_fd, (off_t)(g_blob * N_EXPERT)) != 0) die("cannot size %s: %s", path, strerror(errno));
    snprintf(path, sizeof(path), "%s/layer-%02d.tsv", g_out, il);
    L->tsv = fopen(path, g_e0 == 0 ? "w" : "a");
    if (!L->tsv) die("cannot write %s", path);
    if (g_e0 == 0)
        fprintf(L->tsv, "expert\ttokens\tweight_sum\tup_type\tup_err_imp\tup_err\tdown_type\tdown_err_imp\tdown_err\n");
    return L;
}

/* an expert's importance for a matrix: (its sums + prior * the layer's mean) / (tokens + prior), floored */
static void importance(const float *sums, const double *mean, uint64_t count, size_t n, float *imp) {
    double top = 0;
    for (size_t i = 0; i < n; i++) {
        imp[i] = (float)(((double)sums[i] + g_prior * mean[i]) / ((double)count + g_prior));
        if (imp[i] > top) top = imp[i];
    }
    for (size_t i = 0; i < n; i++) if (imp[i] < 1e-6 * top || !(imp[i] > 0)) imp[i] = (float)(top > 0 ? 1e-6 * top : 1.0);
}

static void *worker(void *arg) {
    (void)arg;
    uint8_t *raw = NULL;
    if (posix_memalign((void **)&raw, 4096, UP_NIB_BYTES + 8192 * 2) != 0) die("out of memory");
    float *wf = xmalloc((size_t)UP_OUT * UP_IN * sizeof(float));
    uint8_t *q = xmalloc(g_blob);
    float *row = xmalloc(UP_IN * sizeof(float)), *imp = xmalloc(UP_IN * sizeof(float));
    for (;;) {
        if (g_yield) while (access(g_yield, F_OK) == 0) sleep(2);
        pthread_mutex_lock(&g_mu);
        if (g_next_il > g_layer1) { pthread_mutex_unlock(&g_mu); break; }
        const int il = g_next_il, e = g_next_e;
        if (!g_layers[il]) g_layers[il] = layer_open(il);
        layer_job *L = g_layers[il];
        if (++g_next_e > g_e1) { g_next_e = g_e0; g_next_il++; }
        while (g_next_il <= g_layer1) {             /* layers already done are skipped */
            char path[2048];
            snprintf(path, sizeof(path), "%s/layer-%02d.done", g_out, g_next_il);
            if (access(path, F_OK) != 0) break;
            g_next_il++;
        }
        pthread_mutex_unlock(&g_mu);

        const layer_w *lw = &g_m.layers[il];
        const expert_planes p = expert_at(lw, e);
        double up_w, up_e, dn_w, dn_e;
        /* up: [4096][8192] */
        {
            const uint8_t *nib = read_mapped(p.up_nib, UP_NIB_BYTES, raw);
            uint8_t *nib_copy = xmalloc(UP_NIB_BYTES);
            memcpy(nib_copy, nib, UP_NIB_BYTES);
            const uint8_t *sc = read_mapped(p.up_scale, UP_SCALE_BYTES, raw);
            mxfp4_to_f32(nib_copy, sc, wf, UP_OUT, UP_IN);
            free(nib_copy);
            importance(L->up + (size_t)e * UP_IN, L->mean_up, L->count[e], UP_IN, imp);
            ds4q_quantize_chunk(ds4q_of(g_up_type), wf, q, 0, UP_OUT, UP_IN, imp);
            errors(g_up_type, q, wf, imp, UP_OUT, UP_IN, row, &up_w, &up_e);
        }
        /* down: [8192][4096] */
        if (g_yield) while (access(g_yield, F_OK) == 0) sleep(2);
        {
            const uint8_t *nib = read_mapped(p.down_nib, DOWN_NIB_BYTES, raw);
            uint8_t *nib_copy = xmalloc(DOWN_NIB_BYTES);
            memcpy(nib_copy, nib, DOWN_NIB_BYTES);
            const uint8_t *sc = read_mapped(p.down_scale, DOWN_SCALE_BYTES, raw);
            mxfp4_to_f32(nib_copy, sc, wf, DOWN_OUT, DOWN_IN);
            free(nib_copy);
            importance(L->down + (size_t)e * DOWN_IN, L->mean_down, L->count[e], DOWN_IN, imp);
            ds4q_quantize_chunk(ds4q_of(g_down_type), wf, q + g_up_bytes, 0, DOWN_OUT, DOWN_IN, imp);
            errors(g_down_type, q + g_up_bytes, wf, imp, DOWN_OUT, DOWN_IN, row, &dn_w, &dn_e);
        }
        size_t done = 0;
        while (done < g_blob) {
            const ssize_t w = pwrite(L->out_fd, q + done, g_blob - done, (off_t)((uint64_t)e * g_blob + done));
            if (w <= 0) die("writing layer %d: %s", il, strerror(errno));
            done += (size_t)w;
        }
        pthread_mutex_lock(&g_mu);
        fprintf(L->tsv, "%d\t%llu\t%.6g\t%s\t%.6f\t%.6f\t%s\t%.6f\t%.6f\n", e, (unsigned long long)L->count[e], L->wsum[e],
                EGT_NAME[g_up_type], up_w, up_e, EGT_NAME[g_down_type], dn_w, dn_e);
        g_n_done++;
        if (--L->left == 0) {
            fclose(L->tsv);
            if (fsync(L->out_fd) != 0 || close(L->out_fd) != 0) die("writing layer %d: %s", il, strerror(errno));
            if (g_e0 == 0 && g_e1 == N_EXPERT - 1) {
                char path[2048];
                snprintf(path, sizeof(path), "%s/layer-%02d.done", g_out, il);
                FILE *f = fopen(path, "w");
                if (f) { fprintf(f, "%s %s\n", EGT_NAME[g_up_type], EGT_NAME[g_down_type]); fclose(f); }
            }
            free(L->up);
            free(L->down);
            free(L);
            g_layers[il] = NULL;
            const double dt = now_s() - g_t0;
            fprintf(stderr, "ergo-quantize: layer %d done; %llu of %llu experts in %.0f s (%.2f s an expert)\n", il,
                    (unsigned long long)g_n_done, (unsigned long long)g_n_total, dt, dt / (double)g_n_done);
        }
        pthread_mutex_unlock(&g_mu);
    }
    free(raw); free(wf); free(q); free(row); free(imp);
    return NULL;
}

static void range_arg(const char *s, int *a, int *b) {
    if (sscanf(s, "%d-%d", a, b) != 2) { *a = *b = atoi(s); }
}

int main(int argc, char **argv) {
    const char *dir = NULL;
    int threads = 16;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--layers") && i + 1 < argc) range_arg(argv[++i], &g_layer0, &g_layer1);
        else if (!strcmp(argv[i], "--experts") && i + 1 < argc) range_arg(argv[++i], &g_e0, &g_e1);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prior") && i + 1 < argc) g_prior = atof(argv[++i]);
        else if (!strcmp(argv[i], "--yield") && i + 1 < argc) g_yield = argv[++i];
        else if (!strcmp(argv[i], "--up") && i + 1 < argc) g_up_type = egt_of_name(argv[++i]);
        else if (!strcmp(argv[i], "--down") && i + 1 < argc) g_down_type = egt_of_name(argv[++i]);
        else if (!strcmp(argv[i], "--down-weight") && i + 1 < argc) {
            const char *v = argv[++i];
            if (!strcmp(v, "plain")) g_down_plain = 1;
            else if (strcmp(v, "route")) die("--down-weight is route or plain");
        } else if (argv[i][0] != '-' && !dir) dir = argv[i];
        else if (argv[i][0] != '-' && !g_imx_path) g_imx_path = argv[i];
        else if (argv[i][0] != '-' && !g_out) g_out = argv[i];
        else die("unknown argument %s", argv[i]);
    }
    if (!dir || !g_imx_path || !g_out) die("usage: ergo-quantize MODEL_DIR IMATRIX OUT_DIR [--layers A-B] [--threads N] [--up iq2_xxs|q2_k] [--down iq2_xxs|q2_k] [--down-weight route|plain] [--prior N] [--yield FILE]");
    if (g_up_type <= EGT_MXFP4 || g_down_type <= EGT_MXFP4) die("--up and --down are iq2_xxs or q2_k");
    if (g_layer0 < 1 || g_layer1 >= N_LAYER || g_layer0 > g_layer1) die("--layers is within 1-63");
    if (g_e0 < 0 || g_e1 >= N_EXPERT || g_e0 > g_e1) die("--experts is within 0-255");
    if (threads < 1 || threads > 64) die("--threads is 1 to 64");
    g_up_bytes = egt_bytes(g_up_type, UP_OUT, UP_IN);
    g_down_bytes = egt_bytes(g_down_type, DOWN_OUT, DOWN_IN);
    g_blob = g_up_bytes + g_down_bytes;
    if (g_blob % 4096) die("a blob of %zu bytes is not a multiple of 4096", g_blob);

    g_imx_fd = open(g_imx_path, O_RDONLY);
    if (g_imx_fd < 0) die("cannot read %s: %s", g_imx_path, strerror(errno));
    char head[64];
    read_at(g_imx_fd, head, 0, sizeof(head));
    int32_t hv[6];
    memcpy(hv, head + 8, sizeof(hv));
    if (memcmp(head, "ERGOIMX1", 8) || hv[0] != 1 || hv[1] != IMX_FIRST || hv[2] != N_LAYER || hv[3] != N_EXPERT || hv[4] != HID || hv[5] != EXPERT_FF)
        die("%s is not an importance file of this model (DS4_ERGO_IMATRIX)", g_imx_path);
    uint64_t positions;
    memcpy(&positions, head + 32, 8);

    g_layers_needed = g_layer1 + 1;
    open_shards(dir);
    load_model(&g_m);
    g_fd = xmalloc((size_t)g_n_shards * sizeof(int));
    for (int i = 0; i < g_n_shards; i++) {
#ifdef __linux__
        g_fd[i] = open(g_shards[i].path, O_RDONLY | O_DIRECT);
#else
        g_fd[i] = open(g_shards[i].path, O_RDONLY);
        if (g_fd[i] >= 0) fcntl(g_fd[i], F_NOCACHE, 1);
#endif
        if (g_fd[i] < 0) die("cannot open %s: %s", g_shards[i].path, strerror(errno));
    }
    if (mkdir(g_out, 0755) != 0 && errno != EEXIST) die("cannot make %s: %s", g_out, strerror(errno));
    ds4q_quantize_init(DS4Q_TYPE_IQ2_XXS);
    g_next_il = g_layer0;
    g_next_e = g_e0;
    for (int il = g_layer0; il <= g_layer1; il++) {
        char path[2048];
        snprintf(path, sizeof(path), "%s/layer-%02d.done", g_out, il);
        if (access(path, F_OK) == 0) { if (g_next_il == il) g_next_il++; continue; }
        g_n_total += (uint64_t)(g_e1 - g_e0 + 1);
    }
    fprintf(stderr, "ergo-quantize: layers %d-%d, experts %d-%d: up %s (%.2f MiB), down %s (%.2f MiB), %llu experts to do with %d threads; "
            "importance of %llu positions, prior %.0f, down weighted %s\n", g_layer0, g_layer1, g_e0, g_e1, EGT_NAME[g_up_type], g_up_bytes / 1048576.0,
            EGT_NAME[g_down_type], g_down_bytes / 1048576.0, (unsigned long long)g_n_total, threads, (unsigned long long)positions, g_prior,
            g_down_plain ? "plain" : "by route weight and output norm");
    g_t0 = now_s();
    pthread_t *t = xmalloc((size_t)threads * sizeof(pthread_t));
    for (int i = 0; i < threads; i++) if (pthread_create(&t[i], NULL, worker, NULL) != 0) die("cannot start a thread");
    for (int i = 0; i < threads; i++) pthread_join(t[i], NULL);
    fprintf(stderr, "ergo-quantize: done, %llu experts in %.0f s\n", (unsigned long long)g_n_done, now_s() - g_t0);
    return 0;
}
