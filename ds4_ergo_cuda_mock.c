/* ds4_ergo_cuda_mock.c: ds4_ergo_cuda.h without a card. Every kernel of ds4_ergo_cuda.cu on the CPU, each sum added
 * in the order that file documents, "card memory" from malloc, copies done at once.
 *
 * Linked with ds4_ergo_cuda_host.c in place of ds4_ergo_cuda.o (make ds4-ergo-cuda-mock) it is the whole engine on
 * the CPU: slow (seconds a token on a few layers), and of use for two things. The engine's own logic (the cache of
 * experts, the prompt pass, --tp, --draft's blocks) can be tested where there is no card to use. And since the
 * sums are the kernels' sums in the kernels' order, a run prints the stream hash the same run prints on a card: a
 * check of the kernels over whole runs, not only on single tensors. (Not to the bit everywhere: the drafter's
 * attention and silu use exp, which the C library and the card may round differently in the last place; they
 * change drafts, never the model's output.)
 *
 * DS4_ERGO_MOCK_GIB: the memory a mock card says it has (default 14; it is host memory).
 */
#include "ds4_ergo.h"
#include "ds4_ergo_cuda.h"
#include "ds4_ergo_q2.h"
#include "ds4_ergo_q8.h"

enum { MOCK_CARDS = 2 };
struct eg_dev { int id; size_t total, used; char name[64]; };
static eg_dev g_mock[MOCK_CARDS];

/* card memory: a header before each block remembers its size and its card */
typedef struct { size_t bytes; eg_dev *d; char pad[4096 - sizeof(size_t) - sizeof(eg_dev *)]; } mock_block;

int eg_count(void) { return MOCK_CARDS; }

eg_dev *eg_open(int gpu) {
    if (gpu < 0 || gpu >= MOCK_CARDS) die("there is no mock card %d", gpu);
    eg_dev *d = &g_mock[gpu];
    const char *gib = getenv("DS4_ERGO_MOCK_GIB");
    d->id = gpu;
    d->total = (size_t)((gib && atof(gib) > 0 ? atof(gib) : 14.0) * 1073741824.0);
    snprintf(d->name, sizeof(d->name), "no card: the kernels on the CPU");
    return d;
}

const char *eg_name(const eg_dev *d) { return d->name; }

void eg_memory(eg_dev *d, size_t *free_bytes, size_t *total_bytes) {
    *total_bytes = d->total;
    *free_bytes = d->total > d->used ? d->total - d->used : 0;
}

void *eg_alloc(eg_dev *d, size_t bytes) {
    mock_block *b = NULL;
    if (d->used + bytes > d->total) return NULL;
    if (posix_memalign((void **)&b, 4096, sizeof(mock_block) + bytes) != 0) return NULL;
    b->bytes = bytes;
    b->d = d;
    __atomic_fetch_add(&d->used, bytes, __ATOMIC_RELAXED);
    return b + 1;
}

void eg_free(eg_dev *d, void *p) {
    mock_block *b = (mock_block *)p - 1;
    __atomic_fetch_sub(&d->used, b->bytes, __ATOMIC_RELAXED);
    free(b);
}

void *eg_host_alloc(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 4096, bytes ? bytes : 1) != 0) die("out of memory asking for %zu bytes", bytes);
    return p;
}

void eg_host_free(void *p) { free(p); }

void eg_put(eg_dev *d, void *dst, const void *host_src, size_t bytes) { (void)d; memcpy(dst, host_src, bytes); }
void eg_get(eg_dev *d, void *host_dst, const void *src, size_t bytes) { (void)d; memcpy(host_dst, src, bytes); }
void eg_mark(eg_dev *d) { (void)d; }
void eg_wait_mark(eg_dev *d) { (void)d; }
void eg_wait(eg_dev *d) { (void)d; }
void eg_up_put(eg_dev *d, void *dst, const void *host_src, size_t bytes) { (void)d; memcpy(dst, host_src, bytes); }
void eg_up_wait(eg_dev *d) { (void)d; }
void eg_down_get(eg_dev *d, void *host_dst, const void *src, size_t bytes) { (void)d; memcpy(host_dst, src, bytes); }
void eg_down_wait(eg_dev *d) { (void)d; }

static float finish(float v, uint32_t flags) {
    if (flags & EG_ROUND) v = bf16r(v);
    if (flags & EG_RELU2) { const float r = v > 0.0f ? v : 0.0f; v = bf16r(r * r); }
    return v;
}

/* the warp's 32 lane sums as the kernels add them */
static float lane_tree(float *v) {
    for (int step = 16; step; step >>= 1)
        for (int i = 0; i < step; i++) v[i] = v[i] + v[i + step];
    return v[0];
}

typedef struct { const uint16_t *w; const float *x; float *y; uint32_t n_in, flags, x_stride, y_stride; int n_tok; } bf16_job;
static void bf16_rows(void *p, size_t b, size_t e) {
    const bf16_job *j = p;
    for (size_t row = b; row < e; row++) {
        const uint16_t *w = j->w + row * j->n_in;
        for (int t = 0; t < j->n_tok; t++) {
            const float *x = j->x + (size_t)t * j->x_stride;
            float v[32];
            for (size_t l = 0; l < 32; l++) {
                float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (size_t c = 0; c < j->n_in / 256; c++)
                    for (size_t k = 0; k < 8; k++) {
                        const size_t at = 256 * c + 8 * l + k;
                        a[k] = fmaf(bf16_to_f32(w[at]), x[at], a[k]);
                    }
                v[l] = ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]));
            }
            j->y[(size_t)t * j->y_stride + row] = finish(lane_tree(v), j->flags);
        }
    }
}

void eg_bf16(eg_dev *d, const void *w, const float *x, float *y, uint32_t n_out, uint32_t n_in, uint32_t flags,
             int n_tok, uint32_t x_stride, uint32_t y_stride) {
    (void)d;
    if ((n_in & 255u) || n_tok < 1 || n_tok > EG_MAX_TOK) die("eg_bf16: %u inputs, %d tokens", n_in, n_tok);
    bf16_job j = {w, x, y, n_in, flags, x_stride, y_stride, n_tok};
    parallel_for(n_out, n_out >= 2048 ? 32 : 8, bf16_rows, &j);
}

typedef struct { const uint8_t *nib, *scale; const float *x; float *y; uint32_t n_in, flags; } mxfp4_job;
static void mxfp4_rows(void *p, size_t b, size_t e) {
    const mxfp4_job *j = p;
    for (size_t row = b; row < e; row++) {
        const uint8_t *nib = j->nib + row * (j->n_in / 2), *scale = j->scale + row * (j->n_in / 32);
        float v[32];
        for (size_t l = 0; l < 32; l++) {
            float sum = 0;
            for (size_t c = 0; c < j->n_in / 1024; c++) {
                const size_t blk = 32 * c + l;
                float a[4] = {0, 0, 0, 0};
                for (size_t i = 0; i < 32; i++) {
                    const uint8_t byte = nib[blk * 16 + i / 2];
                    a[i & 3] = fmaf((float)MXFP4_TWICE[(i & 1) ? byte >> 4 : byte & 15], j->x[32 * blk + i], a[i & 3]);
                }
                sum = fmaf((a[0] + a[1]) + (a[2] + a[3]), e8m0(scale[blk]) * 0.5f, sum);
            }
            v[l] = sum;
        }
        j->y[row] = finish(lane_tree(v), j->flags);
    }
}

void eg_mxfp4(eg_dev *d, int n, const void *const *nib, const void *const *scale, const float *const *x,
              float *const *y, uint32_t n_out, uint32_t n_in, uint32_t flags) {
    (void)d;
    if ((n_in & 1023u) || (n_out & 3u) || n < 1 || n > EG_MAX_TOK) die("eg_mxfp4: %u inputs, %u outputs, %d products", n_in, n_out, n);
    for (int i = 0; i < n; i++) {
        mxfp4_job j = {nib[i], scale[i], x[i], y[i], n_in, flags};
        parallel_for(n_out, 32, mxfp4_rows, &j);
    }
}

void eg_mxfp4_tok(eg_dev *d, const void *nib, const void *scale, int n_tok, const float *const *x, float *const *y,
                  uint32_t n_out, uint32_t n_in, uint32_t flags) {
    (void)d;
    if ((n_in & 1023u) || (n_out & 3u) || n_tok < 1 || n_tok > EG_EXPERT_TOK) die("eg_mxfp4_tok: %u inputs, %u outputs, %d vectors", n_in, n_out, n_tok);
    for (int i = 0; i < n_tok; i++) {
        mxfp4_job j = {nib, scale, x[i], y[i], n_in, flags};
        parallel_for(n_out, 32, mxfp4_rows, &j);
    }
}

/* the 2-bit variant's products: ds4_ergo_q2.h's q2_row() is the kernels' order */
typedef struct { int type; const uint8_t *w; const float *x; float *y; uint32_t n_in, flags; size_t row_bytes; } q2_job;
static void q2_rows(void *p, size_t b, size_t e) {
    const q2_job *j = p;
    for (size_t row = b; row < e; row++) j->y[row] = finish(q2_row(j->type, j->w + row * j->row_bytes, j->x, j->n_in), j->flags);
}

void eg_q2(eg_dev *d, int type, int n, const void *const *w, const float *const *x, float *const *y, uint32_t n_out,
           uint32_t n_in, uint32_t flags) {
    (void)d;
    if ((n_in & 1023u) || (n_out & 3u) || n < 1 || n > EG_MAX_TOK || (type != EGT_IQ2_XXS && type != EGT_Q2_K))
        die("eg_q2: type %d, %u inputs, %u outputs, %d products", type, n_in, n_out, n);
    for (int i = 0; i < n; i++) {
        q2_job j = {type, w[i], x[i], y[i], n_in, flags, egt_row_bytes(type, n_in)};
        parallel_for(n_out, 32, q2_rows, &j);
    }
}

void eg_q2_tok(eg_dev *d, int type, const void *w, int n_tok, const float *const *x, float *const *y, uint32_t n_out,
               uint32_t n_in, uint32_t flags) {
    (void)d;
    if ((n_in & 1023u) || (n_out & 3u) || n_tok < 1 || n_tok > EG_EXPERT_TOK || (type != EGT_IQ2_XXS && type != EGT_Q2_K))
        die("eg_q2_tok: type %d, %u inputs, %u outputs, %d vectors", type, n_in, n_out, n_tok);
    for (int i = 0; i < n_tok; i++) {
        q2_job j = {type, w, x[i], y[i], n_in, flags, egt_row_bytes(type, n_in)};
        parallel_for(n_out, 32, q2_rows, &j);
    }
}

/* testing only: eg_bf16 with the chunks in descending order */
typedef struct { const uint16_t *w; const float *x; float *y; uint32_t n_in, flags, x_stride, y_stride; int n_tok; } bf16r_job;
static void bf16_rev_rows(void *p, size_t b, size_t e) {
    const bf16r_job *j = p;
    for (size_t row = b; row < e; row++) {
        const uint16_t *w = j->w + row * j->n_in;
        for (int t = 0; t < j->n_tok; t++) {
            const float *x = j->x + (size_t)t * j->x_stride;
            float v[32];
            for (size_t l = 0; l < 32; l++) {
                float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (size_t cc = 0; cc < j->n_in / 256; cc++)
                    for (size_t k = 0; k < 8; k++) {
                        const size_t at = 256 * (j->n_in / 256 - 1 - cc) + 8 * l + k;
                        a[k] = fmaf(bf16_to_f32(w[at]), x[at], a[k]);
                    }
                v[l] = ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]));
            }
            j->y[(size_t)t * j->y_stride + row] = finish(lane_tree(v), j->flags);
        }
    }
}

void eg_bf16_rev(eg_dev *d, const void *w, const float *x, float *y, uint32_t n_out, uint32_t n_in, uint32_t flags,
                 int n_tok, uint32_t x_stride, uint32_t y_stride) {
    (void)d;
    if ((n_in & 255u) || n_tok < 1 || n_tok > EG_MAX_TOK) die("eg_bf16_rev: %u inputs, %d tokens", n_in, n_tok);
    bf16r_job j = {w, x, y, n_in, flags, x_stride, y_stride, n_tok};
    parallel_for(n_out, n_out >= 2048 ? 32 : 8, bf16_rev_rows, &j);
}

/* the optional 8-bit spine's product: ds4_ergo_q8.h's q8_row() is the kernel's order */
typedef struct { const int8_t *q; const uint16_t *s; const float *x; float *y; uint32_t n_in, flags, x_stride, y_stride; int n_tok; } q8_job;
static void q8_rows(void *p, size_t b, size_t e) {
    const q8_job *j = p;
    for (size_t row = b; row < e; row++)
        for (int t = 0; t < j->n_tok; t++)
            j->y[(size_t)t * j->y_stride + row] = finish(q8_row(j->q + row * j->n_in, j->s + row * (j->n_in / 32), j->x + (size_t)t * j->x_stride, j->n_in), j->flags);
}

void eg_q8(eg_dev *d, const void *q, const void *scale, const float *x, float *y, uint32_t n_out, uint32_t n_in, uint32_t flags,
           int n_tok, uint32_t x_stride, uint32_t y_stride) {
    (void)d;
    if ((n_in & 1023u) || (n_out & 3u) || n_tok < 1 || n_tok > EG_MAX_TOK) die("eg_q8: %u inputs, %u outputs, %d tokens", n_in, n_out, n_tok);
    q8_job j = {q, scale, x, y, n_in, flags, x_stride, y_stride, n_tok};
    parallel_for(n_out, n_out >= 2048 ? 32 : 8, q8_rows, &j);
}

void eg_transpose_u16(eg_dev *d, void *dst, const void *src, uint32_t n_in, uint32_t n_out, uint32_t row0, uint32_t rows) {
    (void)d;
    const uint16_t *s = src;
    uint16_t *t = dst;
    if (row0 + rows > n_out || !rows) die("eg_transpose_u16: rows %u and on, %u of them, of %u", row0, rows, n_out);
    for (size_t ib = 0; ib < n_in; ib += 64)
        for (size_t o = 0; o < rows; o++)
            for (size_t i = ib; i < ib + 64 && i < n_in; i++) t[o * n_in + i] = s[i * n_out + row0 + o];
}

/* ---- the model's attention ---- */

typedef struct { const uint16_t *K, *V; const float *q; float *w, *out; int pos0, window, stride; float scaling; } attn_job_m;
static void attn_scores_run(void *p, size_t b, size_t e) {
    const attn_job_m *a = p;
    for (size_t u = b; u < e; u++) {
        const int t = (int)(u / 64), head = (int)(u % 64), g = head >> 3;
        const int pos = a->pos0 + t, first = a->window && pos >= a->window ? pos - a->window + 1 : 0, n = pos - first + 1;
        const float *q = a->q + u * 128;
        float *w = a->w + u * (size_t)a->stride;
        for (int j = 0; j < n; j++) {
            const uint16_t *k = a->K + ((size_t)(first + j) * 8 + (size_t)g) * 128;
            float s = 0.0f;
            for (int d = 0; d < 128; d++) s = s + q[d] * bf16_to_f32(k[d]);
            w[j] = s * a->scaling;
        }
    }
}
static void attn_blend_run(void *p, size_t b, size_t e) {
    const attn_job_m *a = p;
    for (size_t u = b; u < e; u++) {
        const int t = (int)(u / 64), head = (int)(u % 64), g = head >> 3;
        const int pos = a->pos0 + t, first = a->window && pos >= a->window ? pos - a->window + 1 : 0, n = pos - first + 1;
        const float *w = a->w + u * (size_t)a->stride;
        for (int d = 0; d < 128; d++) {
            float acc = 0.0f;
            for (int j = 0; j < n; j++) acc = acc + w[j] * bf16_to_f32(a->V[((size_t)(first + j) * 8 + (size_t)g) * 128 + (size_t)d]);
            a->out[u * 128 + (size_t)d] = bf16r(acc);
        }
    }
}

void eg_attn(eg_dev *d, int blend, const void *K, const void *V, const float *q, float *w, float *out, int pos0, int n_tok,
             int window, int stride, float scaling) {
    (void)d;
    attn_job_m a = {K, V, q, w, out, pos0, window, stride, scaling};
    parallel_for((size_t)n_tok * 64, 8, blend ? attn_blend_run : attn_scores_run, &a);
}

/* ---- the drafter's kernels ---- */

typedef struct { const uint16_t *K, *V; const float *q, *k, *v; float *scores, *out; int p, window, max_keys; } ds_attn_job;
static void ds_attn_run(void *arg, size_t b, size_t e) {
    const ds_attn_job *a = arg;
    for (size_t u = b; u < e; u++) {
        const int row = (int)(u / 64), head = (int)(u % 64), g = head >> 3;
        const int pos = a->p + row, lo = pos - (a->window - 1) > 0 ? pos - (a->window - 1) : 0;
        const int n_c = a->p > lo ? a->p - lo : 0, n_keys = n_c + row + 1;
        float *sc = a->scores + u * (size_t)a->max_keys;
        const float *qv = a->q + u * 128;
        float m = -INFINITY, part[256], total;
        for (int j = 0; j < n_keys; j++) {
            float s = 0.0f;
            if (j < n_c) {
                const uint16_t *kk = a->K + ((size_t)(lo + j) * 8 + (size_t)g) * 128;
                for (int d = 0; d < 128; d++) s = fmaf(qv[d], bf16_to_f32(kk[d]), s);
            } else {
                const float *kk = a->k + ((size_t)(j - n_c) * 8 + (size_t)g) * 128;
                for (int d = 0; d < 128; d++) s = fmaf(qv[d], kk[d], s);
            }
            s *= 0.088388347648318440550f;
            sc[j] = s;
            if (s > m) m = s;
        }
        for (int t = 0; t < 256; t++) part[t] = 0.0f;
        for (int j = 0; j < n_keys; j++) {              /* thread j mod 256 adds its keys in rising order */
            sc[j] = expf(sc[j] - m);
            part[j & 255] += sc[j];
        }
        for (int s = 128; s > 0; s >>= 1)
            for (int t = 0; t < s; t++) part[t] = part[t] + part[t + s];
        total = part[0];
        for (int j = 0; j < n_keys; j++) sc[j] = sc[j] / total;
        for (int d = 0; d < 128; d++) {
            float acc = 0.0f;
            for (int j = 0; j < n_keys; j++) {
                const float value = j < n_c ? bf16_to_f32(a->V[((size_t)(lo + j) * 8 + (size_t)g) * 128 + (size_t)d])
                                            : a->v[((size_t)(j - n_c) * 8 + (size_t)g) * 128 + (size_t)d];
                acc = fmaf(sc[j], value, acc);
            }
            a->out[u * 128 + (size_t)d] = bf16r(acc);
        }
    }
}

void eg_dspark_attention(eg_dev *d, const void *K, const void *V, const float *q, const float *k, const float *v,
                         float *scores, float *out, int p, int n_rows, int window, int max_keys) {
    (void)d;
    ds_attn_job a = {K, V, q, k, v, scores, out, p, window, max_keys};
    parallel_for((size_t)n_rows * 64, 8, ds_attn_run, &a);
}

void eg_dspark_silu_mul(eg_dev *d, const float *gate, const float *up, float *out, uint32_t n) {
    (void)d;
    for (uint32_t i = 0; i < n; i++) {
        const double x = (double)gate[i];
        const float act = bf16r((float)(x / (1.0 + exp(-x))));
        out[i] = bf16r(act * up[i]);
    }
}

void eg_dspark_step_best(eg_dev *d, const float *base, const float *bias, float *out, uint32_t n) {
    (void)d;
    for (uint32_t b = 0; b * 1024u < n; b++) {
        float best = -INFINITY;
        uint32_t at = b * 1024u;
        for (uint32_t i = b * 1024u; i < (b + 1) * 1024u && i < n; i++) {
            const float s = bf16r(base[i] + bias[i]);
            if (s > best) { best = s; at = i; }
        }
        out[2 * b] = best;
        out[2 * b + 1] = (float)at;
    }
}
