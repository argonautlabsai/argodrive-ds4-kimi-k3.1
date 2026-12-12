/* ergo_spine8.c: writes the optional 8-bit spine of Ergo's CUDA engine (ds4_ergo_q8.h) from the released bytes.
 *
 *   make ergo-spine8
 *   ./ergo-spine8 MODEL_DIR [--out FILE] [--keep LIST]
 *
 * The big matrices of the spine (attention's query/key/value and output projections, the shared experts' two,
 * layer 0's dense MLP, the output head; 38.75 GiB in bfloat16) in Q8_0, 20.6 GiB, to FILE (default
 * MODEL_DIR/ergo-spine-q8.bin; written as FILE.tmp and renamed when it is whole). The shared experts are stored
 * input-major: their matrices are turned first, so that a row is an output, as the engine uses them. --keep LIST
 * leaves out matrices, which the engine then uses at released precision: groups qkv, wo, attn, sup, sdown, shared,
 * up0, down0, mlp0, head, each with an optional layer or range (e.g. "head,attn:0-3"). The routers, the norms and the
 * embedding are never in the file. The released files are read with uncached reads and not changed. At the end, the
 * weight error of each group: sqrt(sum (w - w')^2 / sum w^2) over its matrices.
 *
 * A labelled non-exact option: the engine uses the file only with --spine q8. DS4_ERGO_THREADS sets the threads.
 */
#include "ds4_ergo.h"
#include "ds4_ergo_q8.h"

#define GIB 1073741824.0

typedef struct { const char *name; int kind, layer; uint32_t n_out, n_in; int transposed; const tensor *t; } item;

static int *g_fd;                           /* [shard], O_DIRECT */

/* bytes [off, off + len) of a shard's data into buf (4096-aligned, room for len + 8192), by uncached reads; returns
 * where they begin in buf */
static uint8_t *read_range(int shard, uint64_t off, uint64_t len, uint8_t *buf) {
    const uint64_t at = g_shards[shard].data0 + off, a0 = at & ~(uint64_t)4095, e1 = (at + len + 4095) & ~(uint64_t)4095;
    uint64_t done = 0;
    while (done < e1 - a0) {
        const ssize_t n = pread(g_fd[shard], buf + done, (size_t)(e1 - a0 - done), (off_t)(a0 + done));
        if (n <= 0) {
            if (a0 + done >= g_shards[shard].size) break;   /* the last block may reach past the end */
            die("reading %s: %s", g_shards[shard].path, strerror(errno));
        }
        done += (uint64_t)n;
    }
    if (a0 + done < at + len) die("reading %s: the file ends early", g_shards[shard].path);
    return buf + (at - a0);
}

typedef struct {
    const uint16_t *src;            /* rows [n][n_in] in bfloat16, already in the matrix's own order */
    uint32_t n_in;
    int8_t *q;
    uint16_t *d;
    double *err, *ref;              /* per row: sum (w - w')^2, sum w^2 */
} quant_job;

static void quant_run(void *p, size_t b, size_t e) {
    const quant_job *J = p;
    for (size_t r = b; r < e; r++) {
        const uint16_t *w = J->src + r * J->n_in;
        int8_t *q = J->q + r * J->n_in;
        uint16_t *d = J->d + r * (J->n_in / SP_BLOCK);
        q8_quantize_row(w, J->n_in, q, d);
        double se = 0, sw = 0;
        for (uint32_t i = 0; i < J->n_in; i++) {
            const double x = sp_bf16(w[i]), y = (double)sp_half(d[i / SP_BLOCK]) * (double)q[i];
            se += (x - y) * (x - y);
            sw += x * x;
        }
        J->err[r] = se;
        J->ref[r] = sw;
    }
}

typedef struct { const uint16_t *src; uint16_t *dst; uint32_t n_in, n_out; } turn_job;   /* src [n_in][n_out] -> dst [n_out][n_in] */
static void turn_run(void *p, size_t b, size_t e) {
    const turn_job *J = p;
    for (size_t ob = b * 64; ob < e * 64 && ob < J->n_out; ob += 64)
        for (size_t ib = 0; ib < J->n_in; ib += 64)
            for (size_t o = ob; o < ob + 64 && o < J->n_out; o++)
                for (size_t i = ib; i < ib + 64 && i < J->n_in; i++) J->dst[o * J->n_in + i] = J->src[i * J->n_out + o];
}

static void pwrite_all(int fd, const void *p, uint64_t n, uint64_t off, const char *path) {
    uint64_t done = 0;
    while (done < n) {
        const ssize_t w = pwrite(fd, (const uint8_t *)p + done, (size_t)(n - done), (off_t)(off + done));
        if (w <= 0) die("writing %s: %s", path, strerror(errno));
        done += (uint64_t)w;
    }
}

int main(int argc, char **argv) {
    const char *dir = NULL, *out = NULL, *keep_text = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--keep") && i + 1 < argc) keep_text = argv[++i];
        else if (argv[i][0] != '-' && !dir) dir = argv[i];
        else die("usage: ergo-spine8 MODEL_DIR [--out FILE] [--keep LIST]");
    }
    if (!dir) die("usage: ergo-spine8 MODEL_DIR [--out FILE] [--keep LIST]");
    static uint8_t keep[SP_KINDS][SP_LAYERS];
    char err[200];
    if (keep_text && sp_parse_list(keep_text, keep, err, sizeof(err))) die("--keep: %s", err);
    char path[1400], tmp[1500];
    if (out) snprintf(path, sizeof(path), "%s", out);
    else snprintf(path, sizeof(path), "%s/ergo-spine-q8.bin", dir);
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);

    g_experts_elsewhere = 1;                /* only the spine is read */
    open_shards(dir);
    static model m;
    load_model(&m);
    g_fd = xmalloc((size_t)g_n_shards * sizeof(int));
    for (int i = 0; i < g_n_shards; i++) {
#ifdef __APPLE__
        g_fd[i] = open(g_shards[i].path, O_RDONLY);            /* macOS has no O_DIRECT: F_NOCACHE is its uncached read */
        if (g_fd[i] >= 0) fcntl(g_fd[i], F_NOCACHE, 1);
#else
        g_fd[i] = open(g_shards[i].path, O_RDONLY | O_DIRECT);
        if (g_fd[i] < 0) g_fd[i] = open(g_shards[i].path, O_RDONLY);
#endif
        if (g_fd[i] < 0) die("cannot open %s: %s", g_shards[i].path, strerror(errno));
    }

    item *items = xmalloc(300 * sizeof(item));
    int n = 0;
    static char names[300][80];
    for (int il = 0; il <= N_LAYER; il++)                   /* il == N_LAYER: the output head */
        for (int k = 0; k < SP_KINDS; k++) {
            item it = {names[n], k, il == N_LAYER ? 0 : il, 0, 0, 0, NULL};
            if (il == N_LAYER && k != SP_HEAD) continue;
            if (il < N_LAYER && (k == SP_HEAD || k == SP_GATE || ((k == SP_UP0 || k == SP_DOWN0) && il != 0) || ((k == SP_SUP || k == SP_SDOWN) && il == 0))) continue;
            switch (k) {
            case SP_WQKV: snprintf(names[n], 80, "layers.%d.attention.wqkv.weight", il); it.n_out = QKV_OUT; it.n_in = HID; break;
            case SP_WO: snprintf(names[n], 80, "layers.%d.attention.wo.weight", il); it.n_out = HID; it.n_in = HID; break;
            case SP_SUP: snprintf(names[n], 80, "layers.%d.feed_forward.shared_up_proj", il); it.n_out = SHARED_FF; it.n_in = HID; it.transposed = 1; break;
            case SP_SDOWN: snprintf(names[n], 80, "layers.%d.feed_forward.shared_down_proj", il); it.n_out = HID; it.n_in = SHARED_FF; it.transposed = 1; break;
            case SP_UP0: snprintf(names[n], 80, "layers.0.feed_forward.up.weight"); it.n_out = DENSE_FF; it.n_in = HID; break;
            case SP_DOWN0: snprintf(names[n], 80, "layers.0.feed_forward.down.weight"); it.n_out = HID; it.n_in = DENSE_FF; break;
            default: snprintf(names[n], 80, "output.weight"); it.n_out = VOCAB; it.n_in = HID; break;
            }
            if (keep[k][it.layer]) continue;
            if (!(it.t = find_tensor(names[n]))) die("%s is not in the shards", names[n]);
            items[n++] = it;
        }
    if (n < 1) die("--keep leaves nothing to write");
    for (int i = 0; i < n; i++) {
        const tensor *t = items[i].t;
        const uint64_t want = (uint64_t)items[i].n_out * items[i].n_in * 2;
        if (strcmp(t->dtype, "BF16") || t->end - t->begin != want) die("%s is not bfloat16 of %u x %u", items[i].name, items[i].n_out, items[i].n_in);
    }
    /* where everything goes */
    sp_entry *ent = calloc((size_t)n, sizeof(sp_entry));
    uint64_t at = sp_align(SP_TABLE + (uint64_t)n * SP_ENTRY);
    for (int i = 0; i < n; i++) {
        sp_entry *e = &ent[i];
        snprintf(e->name, sizeof(e->name), "%s", items[i].name);
        e->kind = (uint8_t)items[i].kind;
        e->type = 1;
        e->layer = (uint16_t)items[i].layer;
        e->n_out = items[i].n_out;
        e->n_in = items[i].n_in;
        e->transposed = (uint32_t)items[i].transposed;
        e->offset = at;
        const tensor *t = items[i].t;
        e->src_hash = sp_hash(g_shards[t->shard].map + g_shards[t->shard].data0 + t->begin, t->end - t->begin);
        at = sp_align(at + sp_codes_bytes(e->n_out, e->n_in) + sp_scale_bytes(e->n_out, e->n_in));
    }
    const uint64_t total = at;
    fprintf(stderr, "ergo-spine8: %d matrices of %s in 8 bits to %s: %.2f GiB\n", n, dir, path, (double)total / GIB);

    const int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) die("cannot write %s: %s", tmp, strerror(errno));
    if (ftruncate(fd, (off_t)total) != 0) die("cannot size %s: %s", tmp, strerror(errno));

    enum { CHUNK_ROWS = 8192 };             /* rows a pass: at most 8192 x 32768 x 2 = 512 MiB of source */
    const size_t max_src = (size_t)CHUNK_ROWS * DENSE_FF * 2;
    uint8_t *buf = NULL, *turned = NULL;
    if (posix_memalign((void **)&buf, 4096, max_src + 8192) || posix_memalign((void **)&turned, 4096, max_src)) die("out of memory");
    int8_t *q = xmalloc(max_src / 2);
    uint16_t *d = xmalloc(max_src / 2 / SP_BLOCK * 2);
    double *er = xmalloc(CHUNK_ROWS * sizeof(double)), *rf = xmalloc(CHUNK_ROWS * sizeof(double));
    double g_err[SP_KINDS] = {0}, g_ref[SP_KINDS] = {0}, g_bytes[SP_KINDS] = {0};
    const double t0 = now_s();
    for (int i = 0; i < n; i++) {
        const sp_entry *e = &ent[i];
        const tensor *t = items[i].t;
        double se = 0, sw = 0;
        if (e->transposed) {                /* the whole matrix (128 MiB), turned, then quantized row by row */
            if ((size_t)e->n_out * e->n_in > (size_t)CHUNK_ROWS * DENSE_FF) die("%s is too large to turn here", e->name);
            const uint16_t *src = (const uint16_t *)read_range(t->shard, t->begin, t->end - t->begin, buf);
            turn_job tj = {src, (uint16_t *)turned, e->n_in, e->n_out};
            parallel_for((e->n_out + 63) / 64, 1, turn_run, &tj);
        }
        for (uint32_t r0 = 0; r0 < e->n_out; r0 += CHUNK_ROWS) {
            const uint32_t rows = e->n_out - r0 < CHUNK_ROWS ? e->n_out - r0 : CHUNK_ROWS;
            const uint16_t *src = e->transposed ? (const uint16_t *)turned + (size_t)r0 * e->n_in
                                                : (const uint16_t *)read_range(t->shard, t->begin + (uint64_t)r0 * e->n_in * 2, (uint64_t)rows * e->n_in * 2, buf);
            quant_job qj = {src, e->n_in, q, d, er, rf};
            parallel_for(rows, 16, quant_run, &qj);
            for (uint32_t r = 0; r < rows; r++) { se += er[r]; sw += rf[r]; }
            pwrite_all(fd, q, (uint64_t)rows * e->n_in, e->offset + (uint64_t)r0 * e->n_in, tmp);
            pwrite_all(fd, d, (uint64_t)rows * (e->n_in / SP_BLOCK) * 2, e->offset + sp_codes_bytes(e->n_out, e->n_in) + (uint64_t)r0 * (e->n_in / SP_BLOCK) * 2, tmp);
        }
        g_err[e->kind] += se;
        g_ref[e->kind] += sw;
        g_bytes[e->kind] += (double)(t->end - t->begin);
        if (i % 16 == 15 || i == n - 1)
            fprintf(stderr, "ergo-spine8: %d of %d (%s: weight error %.5f), %.0f s\n", i + 1, n, e->name, sqrt(se / (sw > 0 ? sw : 1)), now_s() - t0);
    }
    uint8_t head[SP_TABLE];
    memset(head, 0, sizeof(head));
    memcpy(head, "ERGOSPN1", 8);
    const uint32_t hv[4] = {1, (uint32_t)n, SP_BLOCK, SP_ENTRY};
    memcpy(head + 8, hv, sizeof(hv));
    memcpy(head + 24, &total, 8);
    pwrite_all(fd, ent, (uint64_t)n * SP_ENTRY, SP_TABLE, tmp);
    if (fdatasync(fd) != 0) die("writing %s: %s", tmp, strerror(errno));
    pwrite_all(fd, head, SP_TABLE, 0, tmp);                 /* the header last: a file cut short is not taken for whole */
    if (fdatasync(fd) != 0 || close(fd) != 0) die("writing %s: %s", tmp, strerror(errno));
    if (rename(tmp, path) != 0) die("cannot rename %s: %s", tmp, strerror(errno));
    printf("ergo-spine8: %s: %d matrices, %.2f GiB, in %.0f s. Weight error by group (sqrt(sum (w - w')^2 / sum w^2)):\n", path, n, (double)total / GIB, now_s() - t0);
    for (int k = 0; k < SP_KINDS; k++)
        if (g_bytes[k] > 0) printf("  %-6s %6.2f GiB released -> %6.2f GiB: %.5f\n", SP_KIND_NAME[k], g_bytes[k] / GIB, g_bytes[k] / GIB * 17.0 / 32.0, sqrt(g_err[k] / g_ref[k]));
    return 0;
}
