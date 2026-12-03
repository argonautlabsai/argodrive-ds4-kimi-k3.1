/* ds4_ergo_dspark.h: the drafter of Amazon Ergo (Amazon-FMR/Ergo-dspark) on an NVIDIA card.
 *
 * The drafter proposes the next 8 tokens from the big model's own streams; the big model then checks them in one
 * pass. A wrong draft costs time and can never change what is generated. What it computes is in
 * ergo/dspark-ref/SPEC.md (written from the two public implementations); this file follows it stage by stage:
 *
 *   context, once for every position the big model has computed:
 *     feat = bf16(the stream after layers 1, 16, 31, 46, 61), 5 x 8192;  ctx = rms(fc . feat, hidden_norm);
 *     for each of the 5 layers: K = rope(rms(k_proj . ctx, k_norm), position), V = v_proj . ctx, kept on the card;
 *   block, once a draft: 8 rows [anchor token, mask id 4 x 7] at positions p .. p + 7, through 5 layers
 *     (RMSNorm, q/k/v projections, 64 query heads on 8 key/value heads, the context positions before p and the
 *     block's own rows up to itself, o_proj, RMSNorm, down(silu(gate) * up)), the residual rounded to bfloat16
 *     after every addition; a final RMSNorm;
 *   head and walk: base = the big model's output.weight . the 8 rows; then token by token
 *     d[j] = argmax(bf16(base[j] + bf16(markov_w2 . markov_w1[previous token]))), the lowest id among equals;
 *   confidence: sigmoid(proj . [row j, markov_w1[previous token]] + bias).
 *
 * Where the arithmetic is done. Every matrix product is ds4_ergo_cuda.cu's bfloat16 kernel on the card: bfloat16
 * operands, float32 sums in that kernel's fixed order, the result rounded once (the reference's "float32 sums").
 * The attention, silu(gate) * up and the walk's argmax are the three drafter kernels of the same file. RMSNorm,
 * the residual additions, the rotation and the confidence are computed here on the host, in double and rounded
 * to float32 and then bfloat16, as the reference's exact mode does: with the same input these stages give the
 * reference's exact values, and a product differs from them only where a sum sits on a rounding boundary.
 * Rotary positions: the first half of a head pairs with the second half, angles position * 1000000^(-2i/128).
 *
 * Include after ds4_ergo.h and ds4_ergo_cuda.h, once per program (every function is static, as in ds4_ergo.h).
 */
#ifndef DS4_ERGO_DSPARK_H
#define DS4_ERGO_DSPARK_H
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif

enum {
    DS_LAYERS = 5, DS_FFN = 16384, DS_RANK = 256, DS_BLOCK = 8, DS_MASK_ID = 4, DS_TAPS = 5, DS_WINDOW = 32768,
    DS_KV = N_KV_HEAD * HEAD_DIM, DS_FEAT = DS_TAPS * HID, DS_LOAD_BYTES = 64 << 20, DS_BLOCK_BYTES = 4096
};
static const int DS_TAP_LAYER[DS_TAPS] = {1, 16, 31, 46, 61};     /* the stream AFTER these layers, counted from 0 */

/* the working slots on the card and, page-locked, on the host (float32) */
enum {
    DSS_X = 0,                                  /* a product's input: up to 8 rows of up to 40960 */
    DSS_Y = DSS_X + DS_BLOCK * DS_FEAT,         /* [8][8192]: fc's, o_proj's or down_proj's output */
    DSS_Q = DSS_Y + DS_BLOCK * HID,             /* [8][64][128] */
    DSS_K = DSS_Q + DS_BLOCK * HID,             /* [8][8][128] */
    DSS_V = DSS_K + DS_BLOCK * DS_KV,
    DSS_MIX = DSS_V + DS_BLOCK * DS_KV,         /* [8][64][128]: the attention's mix */
    DSS_G = DSS_MIX + DS_BLOCK * HID,           /* [8][16384]: gate_proj's output */
    DSS_U = DSS_G + DS_BLOCK * DS_FFN,          /* up_proj's */
    DSS_A = DSS_U + DS_BLOCK * DS_FFN,          /* silu(gate) * up */
    DSS_KV = DSS_A + DS_BLOCK * DS_FFN,         /* [10][8][1024]: the context's projections, layer l's K at 2l, V at 2l + 1 */
    DSS_E = DSS_KV + 2 * DS_LAYERS * DS_BLOCK * DS_KV,     /* [256]: the Markov embedding of the previous token */
    DSS_BIAS = DSS_E + DS_RANK,                 /* [VOCAB] */
    DSS_BASE = DSS_BIAS + VOCAB,                /* [8][VOCAB]: the base logits */
    DSS_BEST = DSS_BASE + DS_BLOCK * VOCAB,     /* [256][2] */
    DSS_TOTAL = DSS_BEST + 2 * (VOCAB / 1024)
};

/* ---- a safetensors file read on its own (the drafter's one file; a reference trace) ---- */

typedef struct { char name[96], dtype[8]; int ndim; int64_t shape[4]; uint64_t begin, end; } st_entry;
typedef struct {
    char path[1200];
    const uint8_t *map;
    uint64_t size, data0;
    st_entry *e;
    int n, fd_direct, fd_cached;
} st_file;

static void st_open(st_file *f, const char *path) {
    memset(f, 0, sizeof(*f));
    snprintf(f->path, sizeof(f->path), "%s", path);
    f->fd_cached = open(path, O_RDONLY);
    if (f->fd_cached < 0) die("cannot open %s: %s", path, strerror(errno));
    f->fd_direct = open(path, O_RDONLY | O_DIRECT);
    struct stat st;
    if (fstat(f->fd_cached, &st) != 0) die("cannot stat %s: %s", path, strerror(errno));
    f->size = (uint64_t)st.st_size;
    void *map = mmap(NULL, (size_t)f->size, PROT_READ, MAP_PRIVATE, f->fd_cached, 0);
    if (map == MAP_FAILED) die("cannot map %s: %s", path, strerror(errno));
    f->map = map;
    uint64_t hlen;
    memcpy(&hlen, f->map, 8);
    if (f->size < 8 || hlen > f->size - 8 || hlen > (1u << 28)) die("%s: header length %llu", path, (unsigned long long)hlen);
    f->data0 = 8 + hlen;
    js s = {(const char *)f->map + 8, (const char *)f->map + 8 + hlen};
    int cap = 0;
    js_expect(&s, '{');
    for (;;) {
        char name[96];
        js_ws(&s);
        if (s.p < s.end && *s.p == '}') break;
        js_string(&s, name, sizeof(name));
        js_expect(&s, ':');
        if (!strcmp(name, "__metadata__")) js_skip(&s);
        else {
            if (f->n == cap) {
                cap = cap ? cap * 2 : 128;
                f->e = realloc(f->e, (size_t)cap * sizeof(st_entry));
                if (!f->e) die("out of memory");
            }
            st_entry *t = &f->e[f->n++];
            memset(t, 0, sizeof(*t));
            snprintf(t->name, sizeof(t->name), "%s", name);
            js_expect(&s, '{');
            for (;;) {
                char key[32];
                js_string(&s, key, sizeof(key));
                js_expect(&s, ':');
                if (!strcmp(key, "dtype")) js_string(&s, t->dtype, sizeof(t->dtype));
                else if (!strcmp(key, "shape")) { t->ndim = js_int_array(&s, t->shape, 4); if (t->ndim > 4) die("%s: %d dimensions", name, t->ndim); }
                else if (!strcmp(key, "data_offsets")) {
                    int64_t o[2];
                    if (js_int_array(&s, o, 2) != 2) die("%s: data_offsets is not a pair", name);
                    t->begin = (uint64_t)o[0];
                    t->end = (uint64_t)o[1];
                } else js_skip(&s);
                js_ws(&s);
                if (s.p < s.end && *s.p == ',') { s.p++; continue; }
                js_expect(&s, '}');
                break;
            }
            if (f->data0 + t->end > f->size || t->end < t->begin) die("%s: %s runs past the end of the file", path, name);
        }
        js_ws(&s);
        if (s.p < s.end && *s.p == ',') { s.p++; continue; }
        break;
    }
}

/* a tensor's data after checking its type and its number of values; NULL if `need` is 0 and it is not there */
static const void *st_data(const st_file *f, const char *dtype, uint64_t count, int need, const char *fmt, ...) {
    char name[96];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof(name), fmt, ap);
    va_end(ap);
    for (int i = 0; i < f->n; i++) {
        const st_entry *t = &f->e[i];
        if (strcmp(t->name, name)) continue;
        const uint64_t elem = !strcmp(dtype, "BF16") ? 2 : 4;
        if (strcmp(t->dtype, dtype) || t->end - t->begin != count * elem)
            die("%s: %s is %s with %llu bytes, expected %s with %llu values", f->path, name, t->dtype, (unsigned long long)(t->end - t->begin), dtype, (unsigned long long)count);
        return f->map + f->data0 + t->begin;
    }
    if (need) die("%s: tensor %s is not there", f->path, name);
    return NULL;
}

/* ---- the drafter ---- */

typedef struct dspark dspark;
/* The big model's output head for the drafter's 8 final rows: d->host + DSS_Y holds them (float32, bfloat16
 * values). The engine's own head serves; it leaves the 8 x VOCAB base logits (rounded to bfloat16) either on the
 * drafter's card at d->S + DSS_BASE (returns 1) or on the host at d->host + DSS_BASE (returns 0). */
typedef int (*dspark_head_fn)(dspark *d, void *arg);

struct dspark {
    eg_dev *g;
    st_file file;
    uint8_t *arena;                             /* the weights on the card */
    uint8_t *fc, *q[DS_LAYERS], *k[DS_LAYERS], *v[DS_LAYERS], *o[DS_LAYERS], *gate[DS_LAYERS], *up[DS_LAYERS], *down[DS_LAYERS], *w2;
    float *hidden_norm, *in_norm[DS_LAYERS], *post_norm[DS_LAYERS], *q_norm[DS_LAYERS], *k_norm[DS_LAYERS], *norm, *conf_w;
    float conf_b;
    const uint16_t *w1;                         /* markov_w1, mapped: [VOCAB][256] bfloat16 */
    const float *embed;                         /* the big model's tok_embeddings.weight, mapped: [VOCAB][HID] float32 */
    uint16_t *K[DS_LAYERS], *V[DS_LAYERS];      /* the context on the card: [position][8][128] bfloat16 */
    uint16_t *kv_host;                          /* page-locked: [5 layers][K, V][8 positions][1024] */
    int n_ctx, n_have;                          /* positions there is room for; positions 0 .. n_have - 1 are there */
    float *S, *host;                            /* the working slots on the card and on the host */
    float *scores;                              /* the attention's working room on the card */
    int max_keys;
    uint8_t *load_buf;
    dspark_head_fn head;
    void *head_arg;
    double inv_freq[HEAD_DIM / 2];
    size_t card_bytes;
    double t_context, t_block, t_walk;          /* seconds spent, for the engine's last lines */
    uint64_t n_context, n_blocks;
};

/* float32 from a bfloat16 */
static inline float ds_f(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* the bfloat16 of a float32 that holds a bfloat16 value */
static inline uint16_t ds_h(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

/* out = bf16(x * rsqrt(mean(x^2) + 1e-12) * w), in double inside (the reference's exact mode); x may be out */
static void ds_rms(float *out, const float *x, const float *w, size_t n) {
    double ss = 0;
    for (size_t i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    const double r = 1.0 / sqrt(ss / (double)n + 1e-12);
    for (size_t i = 0; i < n; i++) out[i] = bf16r((float)((double)x[i] * r * (double)w[i]));
}

/* the norm with the residual blended in: s = float32(h) + float32(residual); residual = bf16(s); x = bf16(rms(s)) */
static void ds_rms_residual(float *x, float *residual, const float *h, const float *w, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] = h[i] + residual[i];
    for (size_t i = 0; i < n; i++) residual[i] = bf16r(x[i]);
    ds_rms(x, x, w, n);
}

/* a head of 128 rotated to a position: x1 = x[0..63], x2 = x[64..127]; in double, rounded once */
static void ds_rope(const dspark *d, float *x, int position) {
    for (int i = 0; i < HEAD_DIM / 2; i++) {
        const double angle = (double)position * d->inv_freq[i], c = cos(angle), s = sin(angle);
        const double x1 = (double)x[i], x2 = (double)x[i + HEAD_DIM / 2];
        x[i] = bf16r((float)(x1 * c - x2 * s));
        x[i + HEAD_DIM / 2] = bf16r((float)(x2 * c + x1 * s));
    }
}

/* bytes [off, off + bytes) of a file to card memory, by uncached reads (fd_direct, or fd_cached if that fails)
 * through buf, DS_LOAD_BYTES + DS_BLOCK_BYTES of page-locked host memory */
static void ds_file_to_card(eg_dev *g, uint8_t *buf, int fd_direct, int fd_cached, uint64_t size, const char *path, void *dst, uint64_t off, size_t bytes) {
    const uint64_t end = off + bytes, align = DS_BLOCK_BYTES;
    for (uint64_t o = off & ~(align - 1); o < end; o += DS_LOAD_BYTES) {
        uint64_t len = DS_LOAD_BYTES;
        const uint64_t e1 = (end + align - 1) & ~(align - 1);
        if (o + len > e1) len = e1 - o;
        const uint64_t want = o + len > size ? size - o : len;
        uint64_t done = 0;
        int fd = fd_direct >= 0 ? fd_direct : fd_cached;
        while (done < want) {
            const ssize_t n = pread(fd, buf + done, (size_t)(len - done), (off_t)(o + done));
            if (n <= 0 && fd != fd_cached) { fd = fd_cached; done = 0; continue; }
            if (n <= 0) die("reading %s: %s", path, n < 0 ? strerror(errno) : "it ends early");
            done += (uint64_t)n;
        }
        const uint64_t from = o > off ? o : off, to = o + len < end ? o + len : end;
        eg_up_put(g, (uint8_t *)dst + (from - off), buf + (from - o), (size_t)(to - from));
        eg_up_wait(g);
    }
}

static void ds_to_card(dspark *d, void *dst, uint64_t off, size_t bytes) {
    ds_file_to_card(d->g, d->load_buf, d->file.fd_direct, d->file.fd_cached, d->file.size, d->file.path, dst, off, bytes);
}

static size_t ds_round_up(size_t n) { return (n + 4095) & ~(size_t)4095; }

/* a matrix [n_out][n_in] of the file onto the card, at the next free place of the arena */
static uint8_t *ds_matrix(dspark *d, size_t *used, uint32_t n_out, uint32_t n_in, const char *fmt, ...) {
    char name[96];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof(name), fmt, ap);
    va_end(ap);
    const size_t bytes = (size_t)n_out * n_in * 2;
    const uint8_t *mapped = st_data(&d->file, "BF16", (uint64_t)n_out * n_in, 1, "%s", name);
    uint8_t *p = d->arena + *used;
    *used += ds_round_up(bytes);
    if (*used > d->card_bytes) die("the drafter's weights were counted wrong");
    ds_to_card(d, p, (uint64_t)(mapped - d->file.map), bytes);
    return p;
}

/* a vector of the file in host memory as float32 */
static float *ds_vector(dspark *d, uint32_t n, const char *fmt, ...) {
    char name[96];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof(name), fmt, ap);
    va_end(ap);
    const uint16_t *h = st_data(&d->file, "BF16", n, 1, "%s", name);
    float *out = xmalloc((size_t)n * sizeof(float));
    for (uint32_t i = 0; i < n; i++) out[i] = ds_f(h[i]);
    return out;
}

/* card memory the drafter takes for a context of n_ctx positions, bytes */
static size_t dspark_card_bytes(int n_ctx) {
    const size_t square = ds_round_up((size_t)HID * HID * 2), kv = ds_round_up((size_t)DS_KV * HID * 2), ffn = ds_round_up((size_t)DS_FFN * HID * 2);
    const int keys = (n_ctx < DS_WINDOW - 1 ? n_ctx : DS_WINDOW - 1) + DS_BLOCK;
    return ds_round_up((size_t)HID * DS_FEAT * 2) + DS_LAYERS * (2 * square + 2 * kv + 3 * ffn) + ds_round_up((size_t)VOCAB * DS_RANK * 2)
        + (size_t)2 * DS_LAYERS * n_ctx * DS_KV * 2 + (size_t)DSS_TOTAL * sizeof(float) + (size_t)DS_BLOCK * N_HEAD * keys * sizeof(float);
}

/* Loads the drafter's file onto a card, with room for the context of n_ctx positions. embed is the big model's
 * token embedding (mapped, float32); head computes the base logits (see dspark_head_fn). */
static void dspark_open(dspark *d, eg_dev *g, const char *path, int n_ctx, const float *embed, dspark_head_fn head, void *head_arg) {
    const double t0 = now_s();
    memset(d, 0, sizeof(*d));
    d->g = g;
    d->embed = embed;
    d->head = head;
    d->head_arg = head_arg;
    d->n_ctx = n_ctx;
    st_open(&d->file, path);
    for (int i = 0; i < HEAD_DIM / 2; i++) d->inv_freq[i] = 1.0 / pow(1000000.0, (double)(2 * i) / (double)HEAD_DIM);
    const size_t square = ds_round_up((size_t)HID * HID * 2), kv = ds_round_up((size_t)DS_KV * HID * 2), ffn = ds_round_up((size_t)DS_FFN * HID * 2);
    d->card_bytes = ds_round_up((size_t)HID * DS_FEAT * 2) + DS_LAYERS * (2 * square + 2 * kv + 3 * ffn) + ds_round_up((size_t)VOCAB * DS_RANK * 2);
    d->arena = eg_alloc(g, d->card_bytes);
    d->S = eg_alloc(g, (size_t)DSS_TOTAL * sizeof(float));
    d->max_keys = (n_ctx < DS_WINDOW - 1 ? n_ctx : DS_WINDOW - 1) + DS_BLOCK;
    d->scores = eg_alloc(g, (size_t)DS_BLOCK * N_HEAD * d->max_keys * sizeof(float));
    for (int l = 0; l < DS_LAYERS; l++) {
        d->K[l] = eg_alloc(g, (size_t)n_ctx * DS_KV * 2);
        d->V[l] = eg_alloc(g, (size_t)n_ctx * DS_KV * 2);
        if (!d->K[l] || !d->V[l]) die("the drafter's card has no room for the keys and values of %d positions", n_ctx);
    }
    if (!d->arena || !d->S || !d->scores) die("the drafter's card has no room for its %.1f GiB of weights", (double)d->card_bytes / 1073741824.0);
    d->host = eg_host_alloc((size_t)DSS_TOTAL * sizeof(float));
    d->kv_host = eg_host_alloc((size_t)2 * DS_LAYERS * DS_BLOCK * DS_KV * 2);
    d->load_buf = eg_host_alloc(DS_LOAD_BYTES + DS_BLOCK_BYTES);
    size_t used = 0;
    d->fc = ds_matrix(d, &used, HID, DS_FEAT, "fc.weight");
    d->hidden_norm = ds_vector(d, HID, "hidden_norm.weight");
    for (int l = 0; l < DS_LAYERS; l++) {
        d->in_norm[l] = ds_vector(d, HID, "layers.%d.input_layernorm.weight", l);
        d->post_norm[l] = ds_vector(d, HID, "layers.%d.post_attention_layernorm.weight", l);
        d->q_norm[l] = ds_vector(d, HEAD_DIM, "layers.%d.self_attn.q_norm.weight", l);
        d->k_norm[l] = ds_vector(d, HEAD_DIM, "layers.%d.self_attn.k_norm.weight", l);
        d->q[l] = ds_matrix(d, &used, HID, HID, "layers.%d.self_attn.q_proj.weight", l);
        d->k[l] = ds_matrix(d, &used, DS_KV, HID, "layers.%d.self_attn.k_proj.weight", l);
        d->v[l] = ds_matrix(d, &used, DS_KV, HID, "layers.%d.self_attn.v_proj.weight", l);
        d->o[l] = ds_matrix(d, &used, HID, HID, "layers.%d.self_attn.o_proj.weight", l);
        d->gate[l] = ds_matrix(d, &used, DS_FFN, HID, "layers.%d.mlp.gate_proj.weight", l);
        d->up[l] = ds_matrix(d, &used, DS_FFN, HID, "layers.%d.mlp.up_proj.weight", l);
        d->down[l] = ds_matrix(d, &used, HID, DS_FFN, "layers.%d.mlp.down_proj.weight", l);
    }
    d->norm = ds_vector(d, HID, "norm.weight");
    d->w2 = ds_matrix(d, &used, VOCAB, DS_RANK, "markov_head.markov_w2.weight");
    d->w1 = st_data(&d->file, "BF16", (uint64_t)VOCAB * DS_RANK, 1, "markov_head.markov_w1.weight");
    d->conf_w = ds_vector(d, HID + DS_RANK, "confidence_head.proj.weight");
    d->conf_b = ds_f(*(const uint16_t *)st_data(&d->file, "BF16", 1, 1, "confidence_head.proj.bias"));
    eg_host_free(d->load_buf);
    d->load_buf = NULL;
    fprintf(stderr, "ds4-ergo: the drafter (%d tensors, %.1f GiB of them on the card, room for the context of %d positions) loaded in %.1f s\n",
            d->file.n, (double)d->card_bytes / 1073741824.0, n_ctx, now_s() - t0);
}

/* ---- stage 1: the context ---- */

/* ctx [n][HID] from feat [n][5 x HID] (float32, already rounded to bfloat16), n at most 8 */
static void ds_ctx_vectors(dspark *d, const float *feat, int n, float *ctx) {
    memcpy(d->host + DSS_X, feat, (size_t)n * DS_FEAT * sizeof(float));
    eg_put(d->g, d->S + DSS_X, d->host + DSS_X, (size_t)n * DS_FEAT * sizeof(float));
    eg_bf16(d->g, d->fc, d->S + DSS_X, d->S + DSS_Y, HID, DS_FEAT, EG_ROUND, n, DS_FEAT, HID);
    eg_get(d->g, d->host + DSS_Y, d->S + DSS_Y, (size_t)n * HID * sizeof(float));
    eg_wait(d->g);
    for (int t = 0; t < n; t++) ds_rms(ctx + (size_t)t * HID, d->host + DSS_Y + (size_t)t * HID, d->hidden_norm, HID);
}

/* the keys and values of every layer from ctx [n][HID] at positions pos[0..n-1], n at most 8:
 * K, V [5 layers][n][8][128] as bfloat16 */
static void ds_ctx_kv(dspark *d, const float *ctx, const int *pos, int n, uint16_t *K, uint16_t *V) {
    memcpy(d->host + DSS_X, ctx, (size_t)n * HID * sizeof(float));
    eg_put(d->g, d->S + DSS_X, d->host + DSS_X, (size_t)n * HID * sizeof(float));
    for (int l = 0; l < DS_LAYERS; l++) {
        eg_bf16(d->g, d->k[l], d->S + DSS_X, d->S + DSS_KV + (size_t)(2 * l) * DS_BLOCK * DS_KV, DS_KV, HID, EG_ROUND, n, HID, DS_KV);
        eg_bf16(d->g, d->v[l], d->S + DSS_X, d->S + DSS_KV + (size_t)(2 * l + 1) * DS_BLOCK * DS_KV, DS_KV, HID, EG_ROUND, n, HID, DS_KV);
    }
    eg_get(d->g, d->host + DSS_KV, d->S + DSS_KV, (size_t)2 * DS_LAYERS * DS_BLOCK * DS_KV * sizeof(float));
    eg_wait(d->g);
    for (int l = 0; l < DS_LAYERS; l++)
        for (int t = 0; t < n; t++) {
            float *k = d->host + DSS_KV + ((size_t)(2 * l) * DS_BLOCK + (size_t)t) * DS_KV;
            const float *v = d->host + DSS_KV + ((size_t)(2 * l + 1) * DS_BLOCK + (size_t)t) * DS_KV;
            for (int g = 0; g < N_KV_HEAD; g++) {
                ds_rms(k + g * HEAD_DIM, k + g * HEAD_DIM, d->k_norm[l], HEAD_DIM);
                ds_rope(d, k + g * HEAD_DIM, pos[t]);
            }
            for (int i = 0; i < DS_KV; i++) {
                K[((size_t)l * n + t) * DS_KV + i] = ds_h(k[i]);
                V[((size_t)l * n + t) * DS_KV + i] = ds_h(v[i]);
            }
        }
}

/* The context of n positions pos0 .. pos0 + n - 1, which the big model has just computed, onto the card.
 * taps [n][5][HID]: its stream after layers 1, 16, 31, 46, 61 for each of them (float32, not rounded). */
static void dspark_context(dspark *d, const float *taps, int pos0, int n) {
    const double t0 = now_s();
    static float feat[DS_BLOCK * DS_FEAT], ctx[DS_BLOCK * HID];
    static uint16_t K[DS_LAYERS * DS_BLOCK * DS_KV], V[DS_LAYERS * DS_BLOCK * DS_KV];
    if (pos0 < 0 || pos0 + n > d->n_ctx) die("the drafter has room for the context of %d positions, position %d is asked for", d->n_ctx, pos0 + n - 1);
    if (pos0 > d->n_have) die("the drafter's context ends at position %d; position %d cannot follow it", d->n_have - 1, pos0);
    for (int t0n = 0; t0n < n; t0n += DS_BLOCK) {
        const int m = n - t0n < DS_BLOCK ? n - t0n : DS_BLOCK;
        int pos[DS_BLOCK];
        for (int t = 0; t < m; t++) {
            pos[t] = pos0 + t0n + t;
            const float *src = taps + (size_t)(t0n + t) * DS_FEAT;
            for (int i = 0; i < DS_FEAT; i++) feat[(size_t)t * DS_FEAT + i] = bf16r(src[i]);
        }
        ds_ctx_vectors(d, feat, m, ctx);
        ds_ctx_kv(d, ctx, pos, m, K, V);
        for (int l = 0; l < DS_LAYERS; l++) {
            uint16_t *hk = d->kv_host + (size_t)(2 * l) * DS_BLOCK * DS_KV, *hv = d->kv_host + (size_t)(2 * l + 1) * DS_BLOCK * DS_KV;
            memcpy(hk, K + (size_t)l * m * DS_KV, (size_t)m * DS_KV * 2);
            memcpy(hv, V + (size_t)l * m * DS_KV, (size_t)m * DS_KV * 2);
            eg_put(d->g, d->K[l] + (size_t)pos[0] * DS_KV, hk, (size_t)m * DS_KV * 2);
            eg_put(d->g, d->V[l] + (size_t)pos[0] * DS_KV, hv, (size_t)m * DS_KV * 2);
        }
        eg_wait(d->g);
    }
    d->n_have = pos0 + n;                       /* what was there after these positions is no longer the context */
    d->t_context += now_s() - t0;
    d->n_context += (uint64_t)n;
}

/* ---- stage 2: the block ---- */

/* q [8][64][128], k and v [8][8][128] of layer l from x [8][HID] (the rows' normed input), normed and rotated */
static void ds_qkv(dspark *d, int l, const float *x, int p, float *q, float *k, float *v) {
    memcpy(d->host + DSS_X, x, (size_t)DS_BLOCK * HID * sizeof(float));
    eg_put(d->g, d->S + DSS_X, d->host + DSS_X, (size_t)DS_BLOCK * HID * sizeof(float));
    eg_bf16(d->g, d->q[l], d->S + DSS_X, d->S + DSS_Q, HID, HID, EG_ROUND, DS_BLOCK, HID, HID);
    eg_bf16(d->g, d->k[l], d->S + DSS_X, d->S + DSS_K, DS_KV, HID, EG_ROUND, DS_BLOCK, HID, DS_KV);
    eg_bf16(d->g, d->v[l], d->S + DSS_X, d->S + DSS_V, DS_KV, HID, EG_ROUND, DS_BLOCK, HID, DS_KV);
    eg_get(d->g, d->host + DSS_Q, d->S + DSS_Q, (size_t)DS_BLOCK * (HID + 2 * DS_KV) * sizeof(float));
    eg_wait(d->g);
    memcpy(q, d->host + DSS_Q, (size_t)DS_BLOCK * HID * sizeof(float));
    memcpy(k, d->host + DSS_K, (size_t)DS_BLOCK * DS_KV * sizeof(float));
    memcpy(v, d->host + DSS_V, (size_t)DS_BLOCK * DS_KV * sizeof(float));
    for (int r = 0; r < DS_BLOCK; r++) {
        for (int h = 0; h < N_HEAD; h++) {
            float *qh = q + ((size_t)r * N_HEAD + h) * HEAD_DIM;
            ds_rms(qh, qh, d->q_norm[l], HEAD_DIM);
            ds_rope(d, qh, p + r);
        }
        for (int g = 0; g < N_KV_HEAD; g++) {
            float *kh = k + ((size_t)r * N_KV_HEAD + g) * HEAD_DIM;
            ds_rms(kh, kh, d->k_norm[l], HEAD_DIM);
            ds_rope(d, kh, p + r);
        }
    }
}

/* layer l's attention for the block at positions p .. p + 7, then o_proj: attn_out [8][HID]. q, k, v as ds_qkv
 * gives them. mix [8][HID] (the attention's result before o_proj, rounded) is given back if not NULL; if mix_in is
 * not NULL the attention is left out and o_proj applied to it (for checking a stage with a given input). */
static void ds_attention(dspark *d, int l, const float *q, const float *k, const float *v, int p, float *mix, const float *mix_in, float *attn_out) {
    if (p > d->n_have) die("a draft from position %d needs the context of positions 0..%d; the drafter has %d", p, p - 1, d->n_have);
    if (mix_in) {
        memcpy(d->host + DSS_MIX, mix_in, (size_t)DS_BLOCK * HID * sizeof(float));
        eg_put(d->g, d->S + DSS_MIX, d->host + DSS_MIX, (size_t)DS_BLOCK * HID * sizeof(float));
    } else {
        memcpy(d->host + DSS_Q, q, (size_t)DS_BLOCK * HID * sizeof(float));
        memcpy(d->host + DSS_K, k, (size_t)DS_BLOCK * DS_KV * sizeof(float));
        memcpy(d->host + DSS_V, v, (size_t)DS_BLOCK * DS_KV * sizeof(float));
        eg_put(d->g, d->S + DSS_Q, d->host + DSS_Q, (size_t)DS_BLOCK * (HID + 2 * DS_KV) * sizeof(float));
        eg_dspark_attention(d->g, d->K[l], d->V[l], d->S + DSS_Q, d->S + DSS_K, d->S + DSS_V, d->scores, d->S + DSS_MIX, p, DS_BLOCK, DS_WINDOW, d->max_keys);
        if (mix) eg_get(d->g, d->host + DSS_MIX, d->S + DSS_MIX, (size_t)DS_BLOCK * HID * sizeof(float));
    }
    eg_bf16(d->g, d->o[l], d->S + DSS_MIX, d->S + DSS_Y, HID, HID, EG_ROUND, DS_BLOCK, HID, HID);
    eg_get(d->g, d->host + DSS_Y, d->S + DSS_Y, (size_t)DS_BLOCK * HID * sizeof(float));
    eg_wait(d->g);
    if (mix && !mix_in) memcpy(mix, d->host + DSS_MIX, (size_t)DS_BLOCK * HID * sizeof(float));
    memcpy(attn_out, d->host + DSS_Y, (size_t)DS_BLOCK * HID * sizeof(float));
}

/* layer l's MLP: h [8][HID] = down(bf16(bf16(silu(gate . x)) * (up . x))) from x [8][HID] */
static void ds_mlp(dspark *d, int l, const float *x, float *h) {
    memcpy(d->host + DSS_X, x, (size_t)DS_BLOCK * HID * sizeof(float));
    eg_put(d->g, d->S + DSS_X, d->host + DSS_X, (size_t)DS_BLOCK * HID * sizeof(float));
    eg_bf16(d->g, d->gate[l], d->S + DSS_X, d->S + DSS_G, DS_FFN, HID, EG_ROUND, DS_BLOCK, HID, DS_FFN);
    eg_bf16(d->g, d->up[l], d->S + DSS_X, d->S + DSS_U, DS_FFN, HID, EG_ROUND, DS_BLOCK, HID, DS_FFN);
    eg_dspark_silu_mul(d->g, d->S + DSS_G, d->S + DSS_U, d->S + DSS_A, DS_BLOCK * DS_FFN);
    eg_bf16(d->g, d->down[l], d->S + DSS_A, d->S + DSS_Y, HID, DS_FFN, EG_ROUND, DS_BLOCK, DS_FFN, HID);
    eg_get(d->g, d->host + DSS_Y, d->S + DSS_Y, (size_t)DS_BLOCK * HID * sizeof(float));
    eg_wait(d->g);
    memcpy(h, d->host + DSS_Y, (size_t)DS_BLOCK * HID * sizeof(float));
}

/* the rows' embeddings: bf16(tok_embeddings[anchor]), then seven times the mask token's */
static void ds_embed(const dspark *d, int anchor, float *h) {
    for (int r = 0; r < DS_BLOCK; r++) {
        const float *e = d->embed + (size_t)(r ? DS_MASK_ID : anchor) * HID;
        for (int i = 0; i < HID; i++) h[(size_t)r * HID + i] = bf16r(e[i]);
    }
}

/* what a block passes through, by stage, when a caller wants to look (the names are the reference trace's) */
typedef struct {
    float embed[DS_BLOCK * HID];
    float attn_in[DS_LAYERS][DS_BLOCK * HID], q[DS_LAYERS][DS_BLOCK * HID], k[DS_LAYERS][DS_BLOCK * DS_KV], v[DS_LAYERS][DS_BLOCK * DS_KV];
    float attn_mix[DS_LAYERS][DS_BLOCK * HID], attn_out[DS_LAYERS][DS_BLOCK * HID], residual_mid[DS_LAYERS][DS_BLOCK * HID];
    float mlp_in[DS_LAYERS][DS_BLOCK * HID], mlp_out[DS_LAYERS][DS_BLOCK * HID];
    float final_hidden[DS_BLOCK * HID];
} dspark_trace;

/* The block from the anchor token at position p (the context of positions 0 .. p - 1 must be on the card):
 * hidden [8][HID], the rows after the last norm. */
static void ds_block(dspark *d, int anchor, int p, float *hidden, dspark_trace *tr) {
    static float h[DS_BLOCK * HID], residual[DS_BLOCK * HID], x[DS_BLOCK * HID], q[DS_BLOCK * HID], k[DS_BLOCK * DS_KV], v[DS_BLOCK * DS_KV];
    static float mix[DS_BLOCK * HID];
    const size_t row = HID * sizeof(float), all = DS_BLOCK * row;
    ds_embed(d, anchor, h);
    if (tr) memcpy(tr->embed, h, all);
    for (int l = 0; l < DS_LAYERS; l++) {
        if (l == 0) {
            memcpy(residual, h, all);
            for (int r = 0; r < DS_BLOCK; r++) ds_rms(x + (size_t)r * HID, h + (size_t)r * HID, d->in_norm[l], HID);
        } else
            for (int r = 0; r < DS_BLOCK; r++) ds_rms_residual(x + (size_t)r * HID, residual + (size_t)r * HID, h + (size_t)r * HID, d->in_norm[l], HID);
        ds_qkv(d, l, x, p, q, k, v);
        if (tr) { memcpy(tr->attn_in[l], x, all); memcpy(tr->q[l], q, all); memcpy(tr->k[l], k, sizeof(k)); memcpy(tr->v[l], v, sizeof(v)); }
        ds_attention(d, l, q, k, v, p, tr ? mix : NULL, NULL, h);
        if (tr) { memcpy(tr->attn_mix[l], mix, all); memcpy(tr->attn_out[l], h, all); }
        for (int r = 0; r < DS_BLOCK; r++) ds_rms_residual(x + (size_t)r * HID, residual + (size_t)r * HID, h + (size_t)r * HID, d->post_norm[l], HID);
        if (tr) { memcpy(tr->mlp_in[l], x, all); memcpy(tr->residual_mid[l], residual, all); }
        ds_mlp(d, l, x, h);
        if (tr) memcpy(tr->mlp_out[l], h, all);
    }
    for (int r = 0; r < DS_BLOCK; r++) ds_rms_residual(hidden + (size_t)r * HID, residual + (size_t)r * HID, h + (size_t)r * HID, d->norm, HID);
    if (tr) memcpy(tr->final_hidden, hidden, all);
}

/* ---- stage 3: the head, the walk and the confidence ---- */

/* The walk over base logits that are on the card at DSS_BASE: tokens[8]; raw[8] is the confidence head's value
 * before the sigmoid, for which hidden [8][HID] are the rows the base logits came from. */
static void ds_walk(dspark *d, int anchor, const float *hidden, int *tokens, float *raw) {
    int prev = anchor;
    for (int j = 0; j < DS_BLOCK; j++) {
        const uint16_t *e = d->w1 + (size_t)prev * DS_RANK;
        double c = 0;
        for (int i = 0; i < HID; i++) c += (double)d->conf_w[i] * (double)hidden[(size_t)j * HID + i];
        for (int i = 0; i < DS_RANK; i++) {
            d->host[DSS_E + i] = ds_f(e[i]);
            c += (double)d->conf_w[HID + i] * (double)ds_f(e[i]);
        }
        raw[j] = (float)(c + (double)d->conf_b);
        eg_put(d->g, d->S + DSS_E, d->host + DSS_E, DS_RANK * sizeof(float));
        eg_bf16(d->g, d->w2, d->S + DSS_E, d->S + DSS_BIAS, VOCAB, DS_RANK, EG_ROUND, 1, 0, 0);
        eg_dspark_step_best(d->g, d->S + DSS_BASE + (size_t)j * VOCAB, d->S + DSS_BIAS, d->S + DSS_BEST, VOCAB);
        eg_get(d->g, d->host + DSS_BEST, d->S + DSS_BEST, 2 * (VOCAB / 1024) * sizeof(float));
        eg_wait(d->g);
        const float *best = d->host + DSS_BEST;
        int at = 0;
        for (int b = 1; b < VOCAB / 1024; b++)                  /* the blocks are in rising order of id: the first of equals stays */
            if (best[2 * b] > best[2 * at]) at = b;
        prev = tokens[j] = (int)best[2 * at + 1];
    }
}

/* A draft: the 8 tokens for positions p + 1 .. p + 8 after the anchor token at position p, and for each the
 * confidence head's estimate that it is accepted if the ones before it were. */
static void dspark_draft(dspark *d, int anchor, int p, int *tokens, float *confidence) {
    static float hidden[DS_BLOCK * HID];
    float raw[DS_BLOCK];
    double t0 = now_s();
    ds_block(d, anchor, p, hidden, NULL);
    d->t_block += now_s() - t0;
    t0 = now_s();
    memcpy(d->host + DSS_Y, hidden, sizeof(hidden));
    if (!d->head(d, d->head_arg)) {
        eg_put(d->g, d->S + DSS_BASE, d->host + DSS_BASE, (size_t)DS_BLOCK * VOCAB * sizeof(float));
        eg_wait(d->g);
    }
    ds_walk(d, anchor, hidden, tokens, raw);
    for (int j = 0; j < DS_BLOCK; j++) confidence[j] = (float)(1.0 / (1.0 + exp(-(double)raw[j])));
    d->t_walk += now_s() - t0;
    d->n_blocks++;
}

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#endif
