/* ds4_ergo.h: Amazon Ergo's weights and arithmetic, shared by the CPU reference (tools/ergo/ergo_ref.c) and the
 * Metal path (ds4_ergo_metal.m).
 *
 * The model, as its published implementation computes it (transformers, models/ergo/modeling_ergo.py), and the
 * released MXFP4 checkpoint as it is laid out:
 *
 *   residual stream and every RMSNorm in float32; the branches (attention, MLP, experts) in bfloat16, which here
 *   means: operands rounded to bfloat16, sums accumulated in float32, results rounded to bfloat16;
 *   attention: one projection to 64 query heads + 8 key heads + 8 value heads of 128, RMSNorm on queries and keys,
 *   rotary positions (interleaved pairs, angles in float64) and a 512-token window on three layers of four, the
 *   whole context and no positions on every fourth;
 *   layer 0: a dense MLP 8192 -> 32768 -> 8192; layers 1-63: a sigmoid router picks 8 of 256 experts
 *   (8192 -> 4096 -> 8192, MXFP4), each expert's output gets its own RMSNorm scale before the weighted sum, and a
 *   shared expert (8192 -> 8192 -> 8192) with its own RMSNorm is added; the activation is relu(x)^2 everywhere;
 *   after each branch: RMSNorm, then  h = sigmoid(w) * branch + sqrt(1 + sigmoid(w)) * exp(-softplus(w) / 2) * h.
 *
 * Nothing is converted or copied: the safetensors shards are mapped read-only where they are (they may sit on two
 * drives, with links in the model directory). Every function here is static: include the file once per program.
 */
#ifndef DS4_ERGO_H
#define DS4_ERGO_H
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#define _DARWIN_C_SOURCE
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#else
#include <pthread.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

enum {
    HID = 8192, N_LAYER = 64, N_HEAD = 64, N_KV_HEAD = 8, HEAD_DIM = 128, QKV_OUT = (N_HEAD + 2 * N_KV_HEAD) * HEAD_DIM,
    DENSE_FF = 32768, N_EXPERT = 256, TOP_K = 8, EXPERT_FF = 4096, SHARED_FF = 8192, VOCAB = 262144,
    WINDOW = 512, GLOBAL_EVERY = 4, TOKEN_EOS = 1, TOKEN_END_TURN = 248
};
static const double ROPE_THETA = 1000000.0;
static const float RMS_EPS = 1e-12f;
static const float ROUTED_SCALE = 2.8284271247461903f;      /* sqrt(8) */

static void die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "ergo: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(1);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) die("out of memory asking for %zu bytes", n);
    return p;
}

/* ---- the shards and their tensor tables ---- */

typedef struct {
    char path[1200];
    const uint8_t *map;
    uint64_t size, data0;           /* data0: where the tensor data begins (8 + header length) */
} shard;

typedef struct {
    char name[160], dtype[8];
    int ndim, shard;
    int64_t shape[4];
    uint64_t begin, end;            /* within the shard's data */
} tensor;

static shard *g_shards;
static int g_n_shards;
/* Testing only (--layers N of ergo_ref and of the CUDA engine): with fewer than N_LAYER, the tensors of the layers
 * from this one on are not looked for and the directory may hold fewer shards than their names say. */
static int g_layers_needed = N_LAYER;
/* The CUDA engine with a model of the 2-bit variant (experts/index.json): the routed experts' four tensors are not
 * looked for in the shards (the engine reads every expert from where its index says). */
static int g_experts_elsewhere;
static tensor *g_tensors;
static int g_n_tensors, g_cap_tensors;

typedef struct { const char *p, *end; } js;

static void js_ws(js *s) {
    while (s->p < s->end && (*s->p == ' ' || *s->p == '\n' || *s->p == '\t' || *s->p == '\r')) s->p++;
}

static void js_expect(js *s, char c) {
    js_ws(s);
    if (s->p >= s->end || *s->p != c) die("safetensors header: expected '%c'", c);
    s->p++;
}

/* a JSON string; escapes other than \" and \\ do not occur in tensor names and are kept as written */
static void js_string(js *s, char *out, size_t cap) {
    js_expect(s, '"');
    size_t n = 0;
    while (s->p < s->end && *s->p != '"') {
        char c = *s->p++;
        if (c == '\\' && s->p < s->end) {
            char e = *s->p++;
            if (e == '"' || e == '\\' || e == '/') c = e;
            else { if (out && n + 1 < cap) out[n++] = '\\'; c = e; }
        }
        if (out && n + 1 < cap) out[n++] = c;
    }
    if (s->p >= s->end) die("safetensors header: a string does not end");
    s->p++;
    if (out) out[n] = 0;
}

static void js_skip(js *s) {
    js_ws(s);
    if (s->p >= s->end) die("safetensors header: ends early");
    if (*s->p == '"') { js_string(s, NULL, 0); return; }
    if (*s->p == '{' || *s->p == '[') {
        const char close = *s->p == '{' ? '}' : ']';
        s->p++;
        js_ws(s);
        if (s->p < s->end && *s->p == close) { s->p++; return; }
        for (;;) {
            if (close == '}') { js_string(s, NULL, 0); js_expect(s, ':'); }
            js_skip(s);
            js_ws(s);
            if (s->p < s->end && *s->p == ',') { s->p++; js_ws(s); continue; }
            js_expect(s, close);
            return;
        }
    }
    while (s->p < s->end && *s->p != ',' && *s->p != '}' && *s->p != ']') s->p++;
}

static int js_int_array(js *s, int64_t *out, int cap) {
    int n = 0;
    js_expect(s, '[');
    js_ws(s);
    if (s->p < s->end && *s->p == ']') { s->p++; return 0; }
    for (;;) {
        js_ws(s);
        char *endp;
        const long long v = strtoll(s->p, &endp, 10);
        if (endp == s->p) die("safetensors header: a number was expected");
        s->p = endp;
        if (n < cap) out[n] = v;
        n++;
        js_ws(s);
        if (s->p < s->end && *s->p == ',') { s->p++; continue; }
        js_expect(s, ']');
        return n;
    }
}

static void parse_header(int shard_index, const char *text, uint64_t len) {
    js s = {text, text + len};
    js_expect(&s, '{');
    for (;;) {
        char name[160];
        js_ws(&s);
        if (s.p < s.end && *s.p == '}') break;
        js_string(&s, name, sizeof(name));
        js_expect(&s, ':');
        if (!strcmp(name, "__metadata__")) {
            js_skip(&s);
        } else {
            if (g_n_tensors == g_cap_tensors) {
                g_cap_tensors = g_cap_tensors ? g_cap_tensors * 2 : 2048;
                g_tensors = realloc(g_tensors, (size_t)g_cap_tensors * sizeof(tensor));
                if (!g_tensors) die("out of memory for the tensor table");
            }
            tensor *t = &g_tensors[g_n_tensors];
            memset(t, 0, sizeof(*t));
            snprintf(t->name, sizeof(t->name), "%s", name);
            t->shard = shard_index;
            int have = 0;
            js_expect(&s, '{');
            for (;;) {
                char key[32];
                js_string(&s, key, sizeof(key));
                js_expect(&s, ':');
                if (!strcmp(key, "dtype")) { js_string(&s, t->dtype, sizeof(t->dtype)); have |= 1; }
                else if (!strcmp(key, "shape")) {
                    t->ndim = js_int_array(&s, t->shape, 4);
                    if (t->ndim > 4) die("%s has %d dimensions", name, t->ndim);
                    have |= 2;
                } else if (!strcmp(key, "data_offsets")) {
                    int64_t o[2];
                    if (js_int_array(&s, o, 2) != 2) die("%s: data_offsets is not a pair", name);
                    t->begin = (uint64_t)o[0];
                    t->end = (uint64_t)o[1];
                    have |= 4;
                } else js_skip(&s);
                js_ws(&s);
                if (s.p < s.end && *s.p == ',') { s.p++; continue; }
                js_expect(&s, '}');
                break;
            }
            if (have != 7) die("%s: dtype, shape or data_offsets is missing", name);
            g_n_tensors++;
        }
        js_ws(&s);
        if (s.p < s.end && *s.p == ',') { s.p++; continue; }
        break;
    }
}

static int cmp_names(const void *a, const void *b) { return strcmp((const char *)a, (const char *)b); }

static void open_shards(const char *dir) {
    DIR *d = opendir(dir);
    if (!d) die("cannot open %s: %s", dir, strerror(errno));
    char (*names)[256] = xmalloc(1024 * 256);
    int n = 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        const size_t len = strlen(e->d_name);
        if (!strncmp(e->d_name, "model-", 6) && len > 12 && !strcmp(e->d_name + len - 12, ".safetensors") &&
            strstr(e->d_name, "-of-") && n < 1024)
            snprintf(names[n++], 256, "%s", e->d_name);
    }
    closedir(d);
    if (!n) die("no model-*-of-*.safetensors in %s", dir);
    qsort(names, (size_t)n, 256, cmp_names);
    const char *of = strstr(names[0], "-of-");
    const int expect = atoi(of + 4);
    if (expect != n && g_layers_needed == N_LAYER) die("%s has %d shards, their names say %d", dir, n, expect);
    g_shards = xmalloc((size_t)n * sizeof(shard));
    g_n_shards = n;
    for (int i = 0; i < n; i++) {
        shard *s = &g_shards[i];
        snprintf(s->path, sizeof(s->path), "%s/%s", dir, names[i]);
        const int fd = open(s->path, O_RDONLY);
        if (fd < 0) die("cannot open %s: %s", s->path, strerror(errno));
        struct stat st;
        if (fstat(fd, &st) != 0) die("cannot stat %s: %s", s->path, strerror(errno));
        s->size = (uint64_t)st.st_size;
        void *map = mmap(NULL, (size_t)s->size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (map == MAP_FAILED) die("cannot map %s: %s", s->path, strerror(errno));
        close(fd);
        s->map = map;
        uint64_t hlen;
        memcpy(&hlen, s->map, 8);
        if (hlen > s->size - 8 || hlen > (1u << 28)) die("%s: header length %llu", s->path, (unsigned long long)hlen);
        s->data0 = 8 + hlen;
        parse_header(i, (const char *)s->map + 8, hlen);
    }
    free(names);
}

static const tensor *find_tensor(const char *name) {
    for (int i = 0; i < g_n_tensors; i++)
        if (!strcmp(g_tensors[i].name, name)) return &g_tensors[i];
    return NULL;
}

/* the data of a tensor, after checking its type and shape; float tensors must sit on a 4-byte boundary */
static const void *tensor_data(const char *dtype, int ndim, int64_t d0, int64_t d1, int64_t d2, const char *fmt, ...) {
    char name[160];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof(name), fmt, ap);
    va_end(ap);
    const tensor *t = find_tensor(name);
    if (!t) die("tensor %s is not in the shards", name);
    const int64_t want[3] = {d0, d1, d2};
    if (strcmp(t->dtype, dtype) || t->ndim != ndim) die("%s is %s with %d dimensions, expected %s with %d", name, t->dtype, t->ndim, dtype, ndim);
    uint64_t count = 1;
    for (int i = 0; i < ndim; i++) {
        if (t->shape[i] != want[i]) die("%s: dimension %d is %lld, expected %lld", name, i, (long long)t->shape[i], (long long)want[i]);
        count *= (uint64_t)want[i];
    }
    const uint64_t elem = !strcmp(dtype, "F32") ? 4 : !strcmp(dtype, "BF16") ? 2 : 1;
    if (t->end - t->begin != count * elem) die("%s: %llu bytes, expected %llu", name, (unsigned long long)(t->end - t->begin), (unsigned long long)(count * elem));
    const shard *s = &g_shards[t->shard];
    if (s->data0 + t->end > s->size) die("%s runs past the end of %s", name, s->path);
    const uint8_t *p = s->map + s->data0 + t->begin;
    if (((uintptr_t)p & (elem - 1)) != 0) die("%s is not aligned to %llu bytes in %s", name, (unsigned long long)elem, s->path);
    return p;
}

/* asks the system to read a range ahead of its use */
static void want_soon(const void *p, size_t len) {
    static uintptr_t page;
    if (!page) page = (uintptr_t)sysconf(_SC_PAGESIZE);
    const uintptr_t a = (uintptr_t)p & ~(page - 1);
    madvise((void *)a, (size_t)((uintptr_t)p + len - a), MADV_WILLNEED);
}

/* Linux: tells the system the whole pages of a range are not needed for now. They stay in the file cache while
 * there is room, but no longer count as this program's memory: the CPU reference then holds what every token needs
 * and one layer's experts, not every expert it has ever used. Elsewhere it does nothing. */
static void done_with(const void *p, size_t len) {
#ifdef __linux__
    static uintptr_t page;
    if (!page) page = (uintptr_t)sysconf(_SC_PAGESIZE);
    const uintptr_t a = ((uintptr_t)p + page - 1) & ~(page - 1), e = ((uintptr_t)p + len) & ~(page - 1);
    if (e > a) madvise((void *)a, (size_t)(e - a), MADV_DONTNEED);
#else
    (void)p;
    (void)len;
#endif
}

/* ---- a parallel loop ---- */

typedef void (*range_fn)(void *ctx, size_t begin, size_t end);
typedef struct { range_fn fn; void *ctx; size_t n, chunk; } range_job;

static void range_tramp(void *p, size_t i) {
    const range_job *j = p;
    const size_t b = i * j->chunk;
    size_t e = b + j->chunk;
    if (e > j->n) e = j->n;
    j->fn(j->ctx, b, e);
}

#ifndef __APPLE__
/* Without libdispatch: threads that stay for the run and share a loop's iterations with the caller. One loop at a
 * time (the stages below are called from one thread). A ticket holds the loop's number in its upper half and the
 * next iteration in its lower half, so a thread that wakes late can never take an iteration of a loop that is over.
 * DS4_ERGO_THREADS=N: threads in all (default: the processors online, 32 at most; 1: no pool). */
static struct {
    pthread_mutex_t mu;
    pthread_cond_t go, done;
    range_job job;
    size_t iters;
    uint64_t ticket, left;          /* both changed with atomic operations only */
    uint32_t loop;
    int started;
} g_pool = {.mu = PTHREAD_MUTEX_INITIALIZER, .go = PTHREAD_COND_INITIALIZER, .done = PTHREAD_COND_INITIALIZER};

static void pool_share(const range_job *j, size_t iters, uint32_t loop) {
    for (;;) {
        uint64_t t = __atomic_load_n(&g_pool.ticket, __ATOMIC_ACQUIRE);
        if ((uint32_t)(t >> 32) != loop || (uint32_t)t >= iters) return;
        if (!__atomic_compare_exchange_n(&g_pool.ticket, &t, t + 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) continue;
        range_tramp((void *)j, (size_t)(uint32_t)t);
        if (__atomic_sub_fetch(&g_pool.left, 1, __ATOMIC_ACQ_REL) == 0) {
            pthread_mutex_lock(&g_pool.mu);
            pthread_cond_signal(&g_pool.done);
            pthread_mutex_unlock(&g_pool.mu);
        }
    }
}

static void *pool_thread(void *arg) {
    (void)arg;
    uint32_t seen = 0;
    pthread_mutex_lock(&g_pool.mu);
    for (;;) {
        while (g_pool.loop == seen) pthread_cond_wait(&g_pool.go, &g_pool.mu);
        seen = g_pool.loop;
        const range_job j = g_pool.job;
        const size_t iters = g_pool.iters;
        pthread_mutex_unlock(&g_pool.mu);
        pool_share(&j, iters, seen);
        pthread_mutex_lock(&g_pool.mu);
    }
    return NULL;
}
#endif

static void parallel_for(size_t n, size_t chunk, range_fn fn, void *ctx) {
    range_job j = {fn, ctx, n, chunk};
    const size_t iters = (n + chunk - 1) / chunk;
#ifdef __APPLE__
    dispatch_apply_f(iters, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &j, range_tramp);
#else
    if (!g_pool.started) {
        const char *e = getenv("DS4_ERGO_THREADS");
        long want = e ? atol(e) : sysconf(_SC_NPROCESSORS_ONLN);
        if (want > 32) want = 32;
        g_pool.started = 1;
        for (long i = 1; i < want; i++) {
            pthread_t t;
            if (pthread_create(&t, NULL, pool_thread, NULL) != 0) break;
            pthread_detach(t);
            g_pool.started++;
        }
    }
    if (iters < 2 || g_pool.started < 2 || iters > 0xffffffffu) {
        for (size_t i = 0; i < iters; i++) range_tramp(&j, i);
        return;
    }
    pthread_mutex_lock(&g_pool.mu);
    const uint32_t loop = ++g_pool.loop;
    g_pool.job = j;
    g_pool.iters = iters;
    __atomic_store_n(&g_pool.left, (uint64_t)iters, __ATOMIC_RELEASE);
    __atomic_store_n(&g_pool.ticket, (uint64_t)loop << 32, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&g_pool.go);
    pthread_mutex_unlock(&g_pool.mu);
    pool_share(&j, iters, loop);
    pthread_mutex_lock(&g_pool.mu);
    while (__atomic_load_n(&g_pool.left, __ATOMIC_ACQUIRE) != 0) pthread_cond_wait(&g_pool.done, &g_pool.mu);
    pthread_mutex_unlock(&g_pool.mu);
#endif
}

/* ---- arithmetic ---- */

/* float32 rounded to the nearest bfloat16 (ties to even), as a float32 */
static inline float bf16r(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return f;
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    memcpy(&f, &u, 4);
    return f;
}

static void bf16_round(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] = bf16r(x[i]);
}

#if !defined(__ARM_NEON)
static inline float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
#endif

/* sum of w[i] * x[i], w in bfloat16; n is a multiple of 16 */
static inline float dot_bf16(const uint16_t *w, const float *x, size_t n) {
#if defined(__ARM_NEON)
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    for (size_t i = 0; i < n; i += 16) {
        const uint16x8_t u0 = vld1q_u16(w + i), u1 = vld1q_u16(w + i + 8);
        a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0), 16)), vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_high_n_u16(u0, 16)), vld1q_f32(x + i + 4));
        a2 = vfmaq_f32(a2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1), 16)), vld1q_f32(x + i + 8));
        a3 = vfmaq_f32(a3, vreinterpretq_f32_u32(vshll_high_n_u16(u1, 16)), vld1q_f32(x + i + 12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#else
    float s = 0;
    for (size_t i = 0; i < n; i++) s += bf16_to_f32(w[i]) * x[i];
    return s;
#endif
}

/* y[i] += a * w[i], w in bfloat16; n is a multiple of 8 */
static inline void axpy_bf16(float *y, const uint16_t *w, float a, size_t n) {
#if defined(__ARM_NEON)
    const float32x4_t va = vdupq_n_f32(a);
    for (size_t i = 0; i < n; i += 8) {
        const uint16x8_t u = vld1q_u16(w + i);
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u), 16)), va));
        vst1q_f32(y + i + 4, vfmaq_f32(vld1q_f32(y + i + 4), vreinterpretq_f32_u32(vshll_high_n_u16(u, 16)), va));
    }
#else
    for (size_t i = 0; i < n; i++) y[i] += a * bf16_to_f32(w[i]);
#endif
}

/* an E8M0 scale: 2^(e - 127) */
static inline float e8m0(uint8_t e) {
    const uint32_t bits = e == 0 ? 0x00400000u : (uint32_t)e << 23;
    float v;
    memcpy(&v, &bits, 4);
    return v;
}

/* twice the sixteen E2M1 values, so that they are whole numbers; the scale is halved to match */
static const int8_t MXFP4_TWICE[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

/* one MXFP4 row times x: nib holds two elements a byte (element 2i low, 2i+1 high), scale one byte per 32 elements */
static inline float dot_mxfp4(const uint8_t *nib, const uint8_t *scale, const float *x, size_t n) {
#if defined(__ARM_NEON)
    const int8x16_t table = vld1q_s8(MXFP4_TWICE);
    const uint8x16_t low4 = vdupq_n_u8(0x0f);
    float32x4_t total = vdupq_n_f32(0);
    for (size_t b = 0; b < n / 32; b++) {
        const uint8x16_t v = vld1q_u8(nib + b * 16);
        const int8x16_t lo = vqtbl1q_s8(table, vandq_u8(v, low4)), hi = vqtbl1q_s8(table, vshrq_n_u8(v, 4));
        const int8x16_t e0 = vzip1q_s8(lo, hi), e1 = vzip2q_s8(lo, hi);       /* elements 0-15 and 16-31 */
        const int16x8_t s0 = vmovl_s8(vget_low_s8(e0)), s1 = vmovl_high_s8(e0);
        const int16x8_t s2 = vmovl_s8(vget_low_s8(e1)), s3 = vmovl_high_s8(e1);
        const float *xb = x + b * 32;
        float32x4_t acc = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))), vld1q_f32(xb));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_high_s16(s0)), vld1q_f32(xb + 4));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))), vld1q_f32(xb + 8));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_high_s16(s1)), vld1q_f32(xb + 12));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))), vld1q_f32(xb + 16));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_high_s16(s2)), vld1q_f32(xb + 20));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))), vld1q_f32(xb + 24));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_high_s16(s3)), vld1q_f32(xb + 28));
        total = vfmaq_n_f32(total, acc, e8m0(scale[b]) * 0.5f);
    }
    return vaddvq_f32(total);
#else
    float total = 0;
    for (size_t b = 0; b < n / 32; b++) {
        float acc = 0;
        for (size_t j = 0; j < 16; j++) {
            const uint8_t v = nib[b * 16 + j];
            acc += (float)MXFP4_TWICE[v & 15] * x[b * 32 + 2 * j] + (float)MXFP4_TWICE[v >> 4] * x[b * 32 + 2 * j + 1];
        }
        total += acc * e8m0(scale[b]) * 0.5f;
    }
    return total;
#endif
}

typedef struct { float *y; const uint16_t *w; const float *x; size_t n_in; } rows_bf16;
static void rows_bf16_run(void *p, size_t b, size_t e) {
    const rows_bf16 *c = p;
    for (size_t o = b; o < e; o++) c->y[o] = dot_bf16(c->w + o * c->n_in, c->x, c->n_in);
}
/* y = W x, W bfloat16 [n_out][n_in] */
static void matvec_bf16(float *y, const uint16_t *w, const float *x, size_t n_out, size_t n_in) {
    rows_bf16 c = {y, w, x, n_in};
    parallel_for(n_out, n_out >= 4096 ? n_out / 64 : 64, rows_bf16_run, &c);
}

typedef struct { float *y; const uint16_t *w; const float *x; size_t n_in, n_out; } cols_bf16;
static void cols_bf16_run(void *p, size_t b, size_t e) {
    const cols_bf16 *c = p;
    memset(c->y + b, 0, (e - b) * sizeof(float));
    for (size_t i = 0; i < c->n_in; i++)
        if (c->x[i] != 0.0f) axpy_bf16(c->y + b, c->w + i * c->n_out + b, c->x[i], e - b);
}
/* y = x W, W bfloat16 stored [n_in][n_out] (the shared expert and the router are stored this way) */
static void vecmat_bf16(float *y, const uint16_t *w, const float *x, size_t n_in, size_t n_out) {
    cols_bf16 c = {y, w, x, n_in, n_out};
    parallel_for(n_out, n_out >= 2048 ? 512 : 64, cols_bf16_run, &c);
}

typedef struct { float *y; const uint8_t *nib, *scale; const float *x; size_t n_in; } rows_mxfp4;
static void rows_mxfp4_run(void *p, size_t b, size_t e) {
    const rows_mxfp4 *c = p;
    for (size_t o = b; o < e; o++) c->y[o] = dot_mxfp4(c->nib + o * (c->n_in / 2), c->scale + o * (c->n_in / 32), c->x, c->n_in);
}
/* y = W x, W MXFP4 [n_out][n_in] */
static void matvec_mxfp4(float *y, const uint8_t *nib, const uint8_t *scale, const float *x, size_t n_out, size_t n_in) {
    rows_mxfp4 c = {y, nib, scale, x, n_in};
    parallel_for(n_out, n_out / 64, rows_mxfp4_run, &c);
}

/* out = x / sqrt(mean(x^2) + eps) * w   (w may be NULL) */
static void rms_norm(float *out, const float *x, const float *w, size_t n) {
    double ss = 0;
    for (size_t i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    const float r = 1.0f / sqrtf((float)(ss / (double)n) + RMS_EPS);
    if (w) for (size_t i = 0; i < n; i++) out[i] = x[i] * r * w[i];
    else for (size_t i = 0; i < n; i++) out[i] = x[i] * r;
}

static void relu2_bf16(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) {
        const float r = x[i] > 0.0f ? x[i] : 0.0f;
        x[i] = bf16r(r * r);
    }
}

/* ---- the model ---- */

typedef struct {
    const float *attn_norm, *q_norm, *k_norm, *post_attn_norm, *ffn_norm, *post_ffn_norm;
    const uint16_t *wqkv, *wo;
    const uint16_t *up, *down;                              /* layer 0 only */
    const uint16_t *gate, *shared_up, *shared_down;         /* stored [in][out] */
    const float *router_bias, *expert_norm, *shared_norm;
    const uint8_t *up_nib, *up_scale, *down_nib, *down_scale;
    float *attn_branch, *attn_resid, *ffn_branch, *ffn_resid;   /* the residual gates' two factors */
    int sliding, dense;
} layer_w;

typedef struct {
    const float *embed, *norm;
    const uint16_t *head;
    layer_w layers[N_LAYER];
} model;

/* the residual gate's factors: sigmoid(w) and sqrt(1 + sigmoid(w)) * exp(-softplus(w) / 2) */
static void residual_gate(const float *w, float **branch, float **resid) {
    *branch = xmalloc(HID * sizeof(float));
    *resid = xmalloc(HID * sizeof(float));
    for (int i = 0; i < HID; i++) {
        const float s = 1.0f / (1.0f + expf(-w[i]));
        const float sp = w[i] > 20.0f ? w[i] : log1pf(expf(w[i]));
        (*branch)[i] = s;
        (*resid)[i] = sqrtf(1.0f + s) * expf(-0.5f * sp);
    }
}

static void load_model(model *m) {
    m->embed = tensor_data("F32", 2, VOCAB, HID, 0, "tok_embeddings.weight");
    m->norm = tensor_data("F32", 1, HID, 0, 0, "norm.weight");
    m->head = tensor_data("BF16", 2, VOCAB, HID, 0, "output.weight");
    for (int il = 0; il < g_layers_needed; il++) {
        layer_w *L = &m->layers[il];
        memset(L, 0, sizeof(*L));
        L->sliding = (il + 1) % GLOBAL_EVERY != 0;
        L->dense = il == 0;
        L->attn_norm = tensor_data("F32", 1, HID, 0, 0, "layers.%d.attention_norm.weight", il);
        L->wqkv = tensor_data("BF16", 2, QKV_OUT, HID, 0, "layers.%d.attention.wqkv.weight", il);
        L->q_norm = tensor_data("F32", 1, HEAD_DIM, 0, 0, "layers.%d.attention.q_norm.weight", il);
        L->k_norm = tensor_data("F32", 1, HEAD_DIM, 0, 0, "layers.%d.attention.k_norm.weight", il);
        L->wo = tensor_data("BF16", 2, HID, HID, 0, "layers.%d.attention.wo.weight", il);
        L->post_attn_norm = tensor_data("F32", 1, HID, 0, 0, "layers.%d.post_attention_norm.weight", il);
        L->ffn_norm = tensor_data("F32", 1, HID, 0, 0, "layers.%d.ffn_norm.weight", il);
        L->post_ffn_norm = tensor_data("F32", 1, HID, 0, 0, "layers.%d.post_ffn_norm.weight", il);
        residual_gate(tensor_data("F32", 1, HID, 0, 0, "layers.%d.post_attention_residual.scale", il), &L->attn_branch, &L->attn_resid);
        residual_gate(tensor_data("F32", 1, HID, 0, 0, "layers.%d.post_ffn_residual.scale", il), &L->ffn_branch, &L->ffn_resid);
        if (L->dense) {
            L->up = tensor_data("BF16", 2, DENSE_FF, HID, 0, "layers.%d.feed_forward.up.weight", il);
            L->down = tensor_data("BF16", 2, HID, DENSE_FF, 0, "layers.%d.feed_forward.down.weight", il);
            continue;
        }
        L->gate = tensor_data("BF16", 2, HID, N_EXPERT, 0, "layers.%d.feed_forward.gate_kernel", il);
        L->router_bias = tensor_data("F32", 1, N_EXPERT, 0, 0, "layers.%d.feed_forward.router_bias", il);
        if (!g_experts_elsewhere) {
            L->up_nib = tensor_data("U8", 3, N_EXPERT, EXPERT_FF, HID / 2, "layers.%d.feed_forward.up_proj", il);
            L->up_scale = tensor_data("U8", 3, N_EXPERT, EXPERT_FF, HID / 32, "layers.%d.feed_forward.up_proj_scale", il);
            L->down_nib = tensor_data("U8", 3, N_EXPERT, HID, EXPERT_FF / 2, "layers.%d.feed_forward.down_proj", il);
            L->down_scale = tensor_data("U8", 3, N_EXPERT, HID, EXPERT_FF / 32, "layers.%d.feed_forward.down_proj_scale", il);
        }
        L->expert_norm = tensor_data("F32", 2, N_EXPERT, HID, 0, "layers.%d.feed_forward.expert_output_norm.scale", il);
        L->shared_up = tensor_data("BF16", 2, HID, SHARED_FF, 0, "layers.%d.feed_forward.shared_up_proj", il);
        L->shared_down = tensor_data("BF16", 2, SHARED_FF, HID, 0, "layers.%d.feed_forward.shared_down_proj", il);
        L->shared_norm = tensor_data("F32", 1, HID, 0, 0, "layers.%d.feed_forward.shared_expert_output_norm.scale", il);
    }
}

typedef struct {
    int n_ctx;
    float *k, *v;                   /* [N_LAYER][n_ctx][N_KV_HEAD * HEAD_DIM], values as rounded to bfloat16 */
    double inv_freq[HEAD_DIM / 2];
    FILE *routes;
    uint64_t expert_uses;
    uint8_t *expert_seen;           /* [N_LAYER][N_EXPERT] */
} state;

typedef struct {
    const float *q, *k, *v;         /* q: this token's 64 heads; k, v: the layer's cache */
    float *out;
    int first, last;                /* context positions attended to */
} attn_job;

/* a head's weights from its n scores, in place: exp(score - the largest), each over their sum (added in order) */
static void attn_weights(float *score, int n) {
    float top = -INFINITY, sum = 0;
    for (int j = 0; j < n; j++) if (score[j] > top) top = score[j];
    for (int j = 0; j < n; j++) { score[j] = expf(score[j] - top); sum += score[j]; }
    for (int j = 0; j < n; j++) score[j] = score[j] / sum;
}

static void attn_heads(void *p, size_t b, size_t e) {
    const attn_job *a = p;
    const size_t row = (size_t)N_KV_HEAD * HEAD_DIM;
    const float scaling = 1.0f / sqrtf((float)HEAD_DIM);
    const int n = a->last - a->first + 1;
    float *score = xmalloc((size_t)n * sizeof(float));
    for (size_t h = b; h < e; h++) {
        const size_t g = h / (N_HEAD / N_KV_HEAD);          /* each key/value head serves eight query heads */
        const float *q = a->q + h * HEAD_DIM;
        for (int j = 0; j < n; j++) {
            const float *k = a->k + (size_t)(a->first + j) * row + g * HEAD_DIM;
            float s = 0;
            for (int d = 0; d < HEAD_DIM; d++) s += q[d] * k[d];
            score[j] = s * scaling;
        }
        attn_weights(score, n);
        float *o = a->out + h * HEAD_DIM;
        memset(o, 0, HEAD_DIM * sizeof(float));
        for (int j = 0; j < n; j++) {
            const float pj = score[j];
            const float *v = a->v + (size_t)(a->first + j) * row + g * HEAD_DIM;
            for (int d = 0; d < HEAD_DIM; d++) o[d] += pj * v[d];
        }
    }
    free(score);
}

/* rotary positions on one head: pairs (2i, 2i+1) turned by pos * theta^(-2i/128), the angle in float64 */
static void rope(float *x, const float *cs) {
    for (int i = 0; i < HEAD_DIM / 2; i++) {
        const float c = cs[2 * i], s = cs[2 * i + 1];
        const float a = x[2 * i], b = x[2 * i + 1];
        x[2 * i] = bf16r(a * c - b * s);
        x[2 * i + 1] = bf16r(b * c + a * s);
    }
}

/* ---- a layer in stages. The matrix products between the stages are the caller's: on the CPU in layer_forward
 * below, on Metal in ds4_ergo_metal.m. Each product's result is rounded to bfloat16 before the next stage. ---- */

/* attention, stage 1: the input of the query/key/value projection */
static void attn_input(const layer_w *L, const float *h, float *x) {
    rms_norm(x, h, L->attn_norm, HID);
    bf16_round(x, HID);
}

/* attention, stage 2, first half: from the projection's output, this token's queries (normed, rounded, rotated)
 * into q [64][128], and its keys and values into the layer's cache */
static void attn_keep(const layer_w *L, state *st, int il, int pos, const float *qkv, float *q) {
    float cs[HEAD_DIM];
    const size_t row = (size_t)N_KV_HEAD * HEAD_DIM;
    float *kc = st->k + ((size_t)il * (size_t)st->n_ctx) * row;
    float *vc = st->v + ((size_t)il * (size_t)st->n_ctx) * row;
    float *k = kc + (size_t)pos * row, *v = vc + (size_t)pos * row;
    for (int hd = 0; hd < N_HEAD; hd++) rms_norm(q + hd * HEAD_DIM, qkv + hd * HEAD_DIM, L->q_norm, HEAD_DIM);
    for (int g = 0; g < N_KV_HEAD; g++) rms_norm(k + g * HEAD_DIM, qkv + (N_HEAD + g) * HEAD_DIM, L->k_norm, HEAD_DIM);
    bf16_round(q, N_HEAD * HEAD_DIM);
    bf16_round(k, row);
    memcpy(v, qkv + (N_HEAD + N_KV_HEAD) * HEAD_DIM, row * sizeof(float));
    if (L->sliding) {
        for (int i = 0; i < HEAD_DIM / 2; i++) {
            const double angle = (double)pos * st->inv_freq[i];
            cs[2 * i] = (float)cos(angle);
            cs[2 * i + 1] = (float)sin(angle);
        }
        for (int hd = 0; hd < N_HEAD; hd++) rope(q + hd * HEAD_DIM, cs);
        for (int g = 0; g < N_KV_HEAD; g++) rope(k + g * HEAD_DIM, cs);
    }
}

/* the first of the context positions the token at pos attends to (the last is pos itself) */
static int attn_first(const layer_w *L, int pos) { return L->sliding && pos >= WINDOW ? pos - WINDOW + 1 : 0; }

/* attention, stage 2: from the projection's output to the 64 heads' mixed values; keeps this token's keys and values */
static void attn_mix(const layer_w *L, state *st, int il, int pos, const float *qkv, float *out) {
    static float q[N_HEAD * HEAD_DIM];
    const size_t row = (size_t)N_KV_HEAD * HEAD_DIM;
    attn_keep(L, st, il, pos, qkv, q);
    attn_job a = {q, st->k + ((size_t)il * (size_t)st->n_ctx) * row, st->v + ((size_t)il * (size_t)st->n_ctx) * row, out, attn_first(L, pos), pos};
    parallel_for(N_HEAD, 4, attn_heads, &a);
    bf16_round(out, N_HEAD * HEAD_DIM);
}

/* attention, stage 3: the output projection's result into the stream */
static void attn_finish(const layer_w *L, float *proj, float *h) {
    rms_norm(proj, proj, L->post_attn_norm, HID);
    for (int i = 0; i < HID; i++) h[i] = L->attn_branch[i] * proj[i] + L->attn_resid[i] * h[i];
}

/* the MLP or the experts, stage 1: their input */
static void ffn_input(const layer_w *L, const float *h, float *x) {
    rms_norm(x, h, L->ffn_norm, HID);
    bf16_round(x, HID);
}

/* the router: from its 256 logits to the 8 experts (the largest of sigmoid + bias; the lower index wins a tie)
 * and their weights (the sigmoids over their sum, times sqrt(8), rounded to bfloat16) */
static void route(const layer_w *L, const float *logit, int *pick, float *weight) {
    float score[N_EXPERT];
    uint8_t taken[N_EXPERT] = {0};
    float sum = 0;
    for (int e = 0; e < N_EXPERT; e++) score[e] = 1.0f / (1.0f + expf(-logit[e]));
    for (int k = 0; k < TOP_K; k++) {
        int best = -1;
        float best_v = -INFINITY;
        for (int e = 0; e < N_EXPERT; e++) {
            const float v = score[e] + L->router_bias[e];
            if (!taken[e] && v > best_v) { best_v = v; best = e; }
        }
        taken[best] = 1;
        pick[k] = best;
        sum += score[best];
    }
    for (int k = 0; k < TOP_K; k++) weight[k] = bf16r(score[pick[k]] / (sum + 1e-20f) * ROUTED_SCALE);
}

/* counts the experts a token used and writes them to the routes file */
static void note_route(state *st, int il, int pos, const int *pick, const float *weight) {
    for (int k = 0; k < TOP_K; k++) {
        st->expert_uses++;
        st->expert_seen[il * N_EXPERT + pick[k]] = 1;
    }
    if (st->routes) {
        fprintf(st->routes, "%d %d", pos, il);
        for (int k = 0; k < TOP_K; k++) fprintf(st->routes, " %d:%.6g", pick[k], (double)weight[k]);
        fputc('\n', st->routes);
    }
}

/* the experts, last stage: each expert's output y[k] gets its own RMSNorm scale before the weighted sum; the
 * shared expert's output gets its norm and is added. y and shared are overwritten. */
static void moe_combine(const layer_w *L, const int *pick, const float *weight, float *y, float *shared, float *out) {
    float acc[HID];
    memset(acc, 0, sizeof(acc));
    for (int k = 0; k < TOP_K; k++) {
        float *yk = y + (size_t)k * HID;
        rms_norm(yk, yk, L->expert_norm + (size_t)pick[k] * HID, HID);
        bf16_round(yk, HID);
        for (int i = 0; i < HID; i++) acc[i] += yk[i] * weight[k];
    }
    bf16_round(acc, HID);
    rms_norm(shared, shared, L->shared_norm, HID);
    bf16_round(shared, HID);
    for (int i = 0; i < HID; i++) out[i] = bf16r(acc[i] + shared[i]);
}

/* the MLP or the experts, last stage: the branch's output into the stream */
static void ffn_finish(const layer_w *L, float *branch, float *h) {
    rms_norm(branch, branch, L->post_ffn_norm, HID);
    for (int i = 0; i < HID; i++) h[i] = L->ffn_branch[i] * branch[i] + L->ffn_resid[i] * h[i];
}

/* where expert e's four planes are in the mapped shards */
typedef struct { const uint8_t *up_nib, *up_scale, *down_nib, *down_scale; } expert_planes;
enum {
    UP_NIB_BYTES = EXPERT_FF * (HID / 2), UP_SCALE_BYTES = EXPERT_FF * (HID / 32),
    DOWN_NIB_BYTES = HID * (EXPERT_FF / 2), DOWN_SCALE_BYTES = HID * (EXPERT_FF / 32)
};
static expert_planes expert_at(const layer_w *L, int e) {
    expert_planes p = {
        L->up_nib + (size_t)e * UP_NIB_BYTES, L->up_scale + (size_t)e * UP_SCALE_BYTES,
        L->down_nib + (size_t)e * DOWN_NIB_BYTES, L->down_scale + (size_t)e * DOWN_SCALE_BYTES
    };
    return p;
}

/* ---- the whole layer on the CPU ---- */

static void layer_forward(const model *m, state *st, int il, int pos, float *h) {
    static float x[HID], qkv[QKV_OUT], mixed[N_HEAD * HEAD_DIM], branch[HID];
    static float dense_mid[DENSE_FF], logit[N_EXPERT], mid[SHARED_FF], y[TOP_K * HID], shared[HID];
    const layer_w *L = &m->layers[il];

    attn_input(L, h, x);
    matvec_bf16(qkv, L->wqkv, x, QKV_OUT, HID);
    bf16_round(qkv, QKV_OUT);
    attn_mix(L, st, il, pos, qkv, mixed);
    matvec_bf16(branch, L->wo, mixed, HID, N_HEAD * HEAD_DIM);
    bf16_round(branch, HID);
    attn_finish(L, branch, h);

    ffn_input(L, h, x);
    if (L->dense) {
        matvec_bf16(dense_mid, L->up, x, DENSE_FF, HID);
        bf16_round(dense_mid, DENSE_FF);
        relu2_bf16(dense_mid, DENSE_FF);
        matvec_bf16(branch, L->down, dense_mid, HID, DENSE_FF);
        bf16_round(branch, HID);
    } else {
        int pick[TOP_K];
        float weight[TOP_K];
        vecmat_bf16(logit, L->gate, x, HID, N_EXPERT);
        route(L, logit, pick, weight);
        note_route(st, il, pos, pick, weight);
        for (int k = 0; k < TOP_K; k++) {
            const expert_planes p = expert_at(L, pick[k]);
            want_soon(p.up_nib, UP_NIB_BYTES);
            want_soon(p.up_scale, UP_SCALE_BYTES);
            want_soon(p.down_nib, DOWN_NIB_BYTES);
            want_soon(p.down_scale, DOWN_SCALE_BYTES);
        }
        for (int k = 0; k < TOP_K; k++) {
            const expert_planes p = expert_at(L, pick[k]);
            matvec_mxfp4(mid, p.up_nib, p.up_scale, x, EXPERT_FF, HID);
            bf16_round(mid, EXPERT_FF);
            relu2_bf16(mid, EXPERT_FF);
            matvec_mxfp4(y + (size_t)k * HID, p.down_nib, p.down_scale, mid, HID, EXPERT_FF);
            bf16_round(y + (size_t)k * HID, HID);
            done_with(p.up_nib, UP_NIB_BYTES);
            done_with(p.up_scale, UP_SCALE_BYTES);
            done_with(p.down_nib, DOWN_NIB_BYTES);
            done_with(p.down_scale, DOWN_SCALE_BYTES);
        }
        vecmat_bf16(mid, L->shared_up, x, HID, SHARED_FF);
        bf16_round(mid, SHARED_FF);
        relu2_bf16(mid, SHARED_FF);
        vecmat_bf16(shared, L->shared_down, mid, SHARED_FF, HID);
        bf16_round(shared, HID);
        moe_combine(L, pick, weight, y, shared, branch);
    }
    ffn_finish(L, branch, h);
}

/* token ids from text: numbers separated by commas, spaces or newlines */
static int parse_ids(const char *text, int **out) {
    int cap = 256, n = 0;
    int *ids = xmalloc((size_t)cap * sizeof(int));
    const char *p = text;
    while (*p) {
        char *endp;
        const long v = strtol(p, &endp, 10);
        if (endp == p) die("--ids: a number was expected at \"%.20s\"", p);
        if (v < 0 || v >= VOCAB) die("--ids: %ld is not a token id", v);
        if (n == cap) { cap *= 2; ids = realloc(ids, (size_t)cap * sizeof(int)); if (!ids) die("out of memory"); }
        ids[n++] = (int)v;
        p = endp;
        while (*p == ',' || *p == ' ' || *p == '\n') p++;
    }
    *out = ids;
    return n;
}

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#endif
