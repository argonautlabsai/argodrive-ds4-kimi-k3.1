/* Qwen 4 on two cards, full tensor parallelism (DS4_QWEN4_FULL_TP=1, ds4.c "Full TP"). Included by ds4_cuda.cu
 * after ds4_qwen4_cuda.cuh.
 *
 * Each card holds only the weights it computes: its heads' rows of the projections, its whole experts, its rows of
 * the output projections and of the output head, stored in the card's weight cache under the tensor's own file
 * offset (a "packed" shard: the card's rows back to back, so the existing kernels run on it as on a narrower model).
 * Each card is fed by its own host thread. The cards hand finished pieces to each other (gather, never a sum of
 * partial results): a kernel of the sending card writes the rows into the other card's memory through the peer
 * mapping and, once every block has written, stores a counter there; the receiving card's queue holds in a one-thread
 * kernel until the counter has arrived. Slots and counters are this file's own (both host threads count their own
 * posts and waits; the sequence numbers never cross threads), so the two queuing threads never share host state.
 *
 * Everything here computes element for element what the one-card kernels compute: copies, a per-element gather, and
 * copies of the one-card kernels' arithmetic (gdn_prep, moe_reduce) that differ only in where an input is read. */

namespace qwen4_ftp {
using namespace qwen4_cuda;

enum { SLOTS = 64, SEGS = 8 };
static uint32_t *g_inbox[2];           /* on card t: one counter a slot, stored by the other card */
static uint32_t *g_done[2];            /* on card t: blocks of its push kernels that have finished */
static uint32_t g_done_n[2];           /* host, card t's thread only: that counter once every push so far is done */
static uint32_t g_post[2][SLOTS];      /* host, card t's thread only: the last counter t posted for a slot */
static uint32_t g_wait[2][SLOTS];      /* host, card t's thread only: the last counter t waited for in a slot */
static uint32_t *g_dead;               /* page-locked, mapped: nonzero once a wait gave up */
static int g_on;
static double g_wait_limit_s = 60.0;   /* a hand-over takes microseconds; a wait this long means a stuck card */
/* DS4_QWEN4_FTP_STATS=1 (a measurement): on each card, the ns its queue held in waits, the waits, and the bytes its
 * pushes wrote to the other card: [0] wait ns, [1] waits, [2] bytes pushed, [3] pushes */
static unsigned long long *g_stats[2];
static int g_stats_on;

struct segs { uint32_t n, src[SEGS], dst[SEGS], len[SEGS]; };   /* in elements of the row, per row */

__device__ __forceinline__ uint64_t global_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

/* the waiting card's queue holds here until the other card's counter for the slot reaches seq */
__global__ void spin(const uint32_t *flag, uint32_t seq, uint32_t *dead, uint64_t limit_ns, unsigned long long *stats) {
    pdl_enter();
    const uint64_t t0 = global_ns();
    unsigned n = 0;
    while ((int32_t)(*(const volatile uint32_t *)flag - seq) < 0) {
        if ((++n & 1023u) == 0 && global_ns() - t0 > limit_ns) {
            *(volatile uint32_t *)dead = 1u;
            __threadfence_system();
            return;
        }
    }
    if (stats) {
        atomicAdd(stats, (unsigned long long)(global_ns() - t0));
        atomicAdd(stats + 1, 1ull);
    }
}

/* All blocks fence their stores and count themselves done; the block that completes the count posts the counter. */
__device__ __forceinline__ void post(uint32_t *done, uint32_t last, uint32_t *flag, uint32_t seq) {
    __threadfence_system();
    __syncthreads();
    if (!threadIdx.x && flag && atomicAdd(done, 1u) + 1u == last) {
        __threadfence_system();
        *(volatile uint32_t *)flag = seq;
        __threadfence_system();
    }
}

/* rows x segments of src into dl (this card, may be NULL) and dp (the other card, may be NULL), then post */
template<typename V>
__global__ void push_rows(const V *src, uint32_t src_stride, V *dl, V *dp, uint32_t dst_stride, uint32_t rows,
                          const __grid_constant__ segs s, uint32_t per_row,
                          uint32_t *done, uint32_t last, uint32_t *flag, uint32_t seq) {
    pdl_enter();
    const uint64_t n = (uint64_t)rows * per_row, step = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
        const uint32_t r = (uint32_t)(i / per_row);
        uint32_t c = (uint32_t)(i - (uint64_t)r * per_row), k = 0;
        while (k + 1 < s.n && c >= s.len[k]) { c -= s.len[k]; k++; }
        const V v = src[(uint64_t)r * src_stride + s.src[k] + c];
        const uint64_t d = (uint64_t)r * dst_stride + s.dst[k] + c;
        if (dl) dl[d] = v;
        if (dp) dp[d] = v;
    }
    post(done, last, flag, seq);
}

/* The rows of `part` this card computed (its experts' slots: sel >= 0) and, from the card that owns the shared expert,
 * its output, into the other card's part_in / shared; then post. One block a (row, slot) item, the shared rows after. */
__global__ void push_moe(const float4 *part, float4 *peer_part, const int *sel, uint32_t T, uint32_t NS,
                         uint32_t stride, uint32_t E4, const float4 *sh, float4 *peer_sh,
                         uint32_t *done, uint32_t last, uint32_t *flag, uint32_t seq, unsigned long long *stats) {
    pdl_enter();
    const uint32_t b = blockIdx.x;
    bool sent = false;
    if (b < T * NS) {
        const uint32_t t = b / NS, k = b - t * NS;
        if (sel[(uint64_t)t * NS + k] >= 0) {
            const uint64_t base = ((uint64_t)t * stride + k) * E4;
            for (uint32_t i = threadIdx.x; i < E4; i += blockDim.x) peer_part[base + i] = part[base + i];
            sent = true;
        }
    } else if (sh) {
        const uint64_t base = (uint64_t)(b - T * NS) * E4;
        for (uint32_t i = threadIdx.x; i < E4; i += blockDim.x) peer_sh[base + i] = sh[base + i];
        sent = true;
    }
    if (stats && sent && !threadIdx.x) atomicAdd(stats + 2, (unsigned long long)E4 * 16ull);
    post(done, last, flag, seq);
}

/* the router's choices as this card's expert numbers: e0 <= e < e1 becomes e - e0, any other -1 */
__global__ void localize(int *out, const int *sel, uint32_t n, uint32_t e0, uint32_t e1) {
    pdl_enter();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int e = sel[i];
    out[i] = e >= (int)e0 && e < (int)e1 ? e - (int)e0 : -1;
}

/* moe_reduce with each slot's rows from this card (its experts) or from the other card (part_in); the sum, its order
 * and the HC combine are moe_reduce's */
struct hold { const uint32_t *flag; uint32_t seq; uint32_t *dead; uint64_t limit_ns; unsigned long long *stats; };

/* the other card's post of a slot, waited for by one thread of a block (the wait a kernel takes into its own start) */
__device__ __forceinline__ void hold_wait(const hold &h, bool count) {
    if (!h.flag) return;
    const uint64_t t0 = global_ns();
    unsigned n = 0;
    while ((int32_t)(*(const volatile uint32_t *)h.flag - h.seq) < 0) {
        if ((++n & 1023u) == 0 && global_ns() - t0 > h.limit_ns) {
            *(volatile uint32_t *)h.dead = 1u;
            __threadfence_system();
            return;
        }
    }
    __threadfence();
    if (count && h.stats) {
        atomicAdd(h.stats, (unsigned long long)(global_ns() - t0));
        atomicAdd(h.stats + 1, 1ull);
    }
}

__global__ void moe_reduce2(float *out, float *R, const float *inj, const float *part, const float *part_in,
        const int *sel, const float *weights, const float *gate, const float *shared,
        unsigned NS, unsigned stride, unsigned D, unsigned hc, const hold hd) {
    pdl_enter();
    const unsigned d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    __shared__ float inject[4];
    if (threadIdx.x < hc) inject[threadIdx.x] = injection(inj + (uint64_t)t * hc * hc * 8, hc, threadIdx.x);
    if (!threadIdx.x) hold_wait(hd, !blockIdx.x && !blockIdx.y);   /* the other card's rows of part_in */
    __syncthreads();
    if (d >= D) return;
    float v = 0;
    for (unsigned s = 0; s < NS; s++) {
        const float *p = sel[(uint64_t)t * NS + s] >= 0 ? part : part_in;
        v += weights[(uint64_t)t * NS + s] * p[((uint64_t)t * stride + s) * D + d];
    }
    if (gate) v += sigmoid(gate[t]) * shared[(uint64_t)t * D + d];
    out[(uint64_t)t * D + d] = v;
    for (unsigned s = 0; s < hc; s++) R[((uint64_t)t * hc + s) * D + d] += inject[s] * v;
}

/* gdn_prep<true> on this card's heads: q/k norms of its Hk key heads, and the decay and beta of its Hv value heads,
 * taken from the whole layer's alpha/beta rows (af, bf: [T][HvF]); local value head j is global head
 * (j / Kl) * KF + k0 + j % Kl (the key head a value head reads is h % KF) */
__global__ void gdn_prep2(float *qkv, float *a, float *b, const float *af, const float *bf, const float *A,
                          const float *bias, unsigned Hk, unsigned Hv, unsigned D, unsigned HvF, unsigned KF,
                          unsigned k0) {
    pdl_enter_early();
    const unsigned h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    const unsigned C = (2 * Hk + Hv) * D, npt = D / 32;
    float *q = qkv + (uint64_t)t * C + h * D + lane * npt, *k = q + Hk * D;
    float qs = 0, ks = 0;
    for (unsigned i = 0; i < npt; i++) { qs += q[i] * q[i]; ks += k[i] * k[i]; }
    qs = rsqrtf(sum(qs) + 1e-6f) * rsqrtf((float)D);
    ks = rsqrtf(sum(ks) + 1e-6f);
    for (unsigned i = 0; i < npt; i++) { q[i] *= qs; k[i] *= ks; }
    if (!h) for (unsigned j = lane; j < Hv; j += 32) {
        const unsigned g = j / Hk * KF + k0 + j % Hk;
        const uint64_t p = (uint64_t)t * Hv + j, pf = (uint64_t)t * HvF + g;
        a[p] = gdn_decay(af[pf], A[g], bias[g]);
        b[p] = sigmoid(bf[pf]);
    }
}

/* gdn_out (the same arithmetic) on this card's value heads, written straight to both cards' whole-layer rows (local
 * head h is global head h / nk * KF + k0 + h % nk of VF), then posted: the GDN output's hand-over in its own launch */
__global__ void gdn_out_push(const float *o, const float *z, const float *w, unsigned H, unsigned D, float eps,
                             float *full_l, float *full_p, unsigned VF, unsigned KF, unsigned nk, unsigned k0,
                             uint32_t *done, uint32_t last, uint32_t *flag, uint32_t seq) {
    const unsigned h = blockIdx.x, t = blockIdx.y, npt = D / 32, k0d = threadIdx.x * npt;
    float wp[4] = {};
    #pragma unroll
    for (unsigned i = 0; i < 4; i++) if (i < npt) wp[i] = ldg_pre(w + k0d + i);
    pdl_enter_early();
    const uint64_t idx = ((uint64_t)t * H + h) * D + k0d;
    const unsigned gh = h / nk * KF + k0 + h % nk;
    const uint64_t gidx = ((uint64_t)t * VF + gh) * D + k0d;
    float ss = 0;
    for (unsigned i = 0; i < npt; i++) ss += o[idx + i] * o[idx + i];
    const float r = rsqrtf(sum(ss) / D + eps);
    float v[4] = {};
    #pragma unroll
    for (unsigned i = 0; i < 4; i++) if (i < npt) v[i] = o[idx + i] * r * wp[i] * sigmoid(z[idx + i]);
    if (npt == 4 && !(gidx & 3)) {   /* whole 16-byte pieces: a warp writes its head's row in full sectors across */
        const float4 q = make_float4(v[0], v[1], v[2], v[3]);
        *(float4 *)(full_l + gidx) = q;
        *(float4 *)(full_p + gidx) = q;
    } else {
        for (unsigned i = 0; i < npt; i++) { full_l[gidx + i] = v[i]; full_p[gidx + i] = v[i]; }
    }
    post(done, last, flag, seq);
}

/* the best (value, index) of each row's logits on this card, as argmax<true> finishes it, with the index made global;
 * written to this card's pairs [T][2] at [t][card] and to the other card's, then posted */
__global__ void argmax_pair(max_pair *mine, max_pair *peer, const max_pair *scratch, unsigned blocks, int base,
                            int card, uint32_t *done, uint32_t last, uint32_t *flag, uint32_t seq) {
    pdl_enter();
    if (scratch) scratch += (uint64_t)blockIdx.y * blocks;
    const unsigned tid = threadIdx.x;
    __shared__ max_pair best[256];
    max_pair v = {-1e30f, 0};
    for (unsigned i = tid; i < blocks; i += 256) {
        const max_pair p = scratch[i];
        if (p.value > v.value || (p.value == v.value && p.index < v.index)) v = p;
    }
    best[tid] = v;
    __syncthreads();
    for (unsigned s = 128; s; s /= 2) {
        if (tid < s) {
            const max_pair p = best[tid + s], q = best[tid];
            if (p.value > q.value || (p.value == q.value && p.index < q.index)) best[tid] = p;
        }
        __syncthreads();
    }
    if (!tid) {
        max_pair r = best[0];
        r.index += base;
        mine[(uint64_t)blockIdx.y * 2 + card] = r;
        if (peer) peer[(uint64_t)blockIdx.y * 2 + card] = r;
    }
    post(done, last, flag, seq);
}

/* both cards' bests of a row: the first card's rows have the lower indices, so it wins a tie as one card's argmax does */
__global__ void argmax_join(int *out, const max_pair *pairs, unsigned T, int *host_out) {
    pdl_enter();
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const max_pair a = pairs[(uint64_t)t * 2], b = pairs[(uint64_t)t * 2 + 1];
    const int id = b.value > a.value || (b.value == a.value && b.index < a.index) ? b.index : a.index;
    out[t] = id;
    if (host_out) host_out[t] = id;
}

static uint64_t g_host_bytes[2], g_host_pushes[2];   /* host-counted pushes and their bytes (DS4_QWEN4_FTP_STATS) */
static int ready(void) { return g_on && g_stream_tier >= 0 && g_stream_tier < 2; }

static uint32_t launch_blocks(uint64_t units, uint32_t per_block, uint32_t most) {
    uint64_t b = (units + per_block - 1) / per_block;
    if (b < 1) b = 1;
    return (uint32_t)std::min<uint64_t>(b, most);
}
} /* namespace qwen4_ftp */

extern "C" int ds4_gpu_ftp_init(void) {
    using namespace qwen4_ftp;
    if (g_on) return 1;
    if (g_n_gpus != 2) {
        fprintf(stderr, "ds4: Qwen full TP needs exactly two cards\n");
        return 0;
    }
    const int saved = g_stream_tier;
    void *dead = NULL;
    if (cudaHostAlloc(&dead, 4096, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void)cudaGetLastError();
        fprintf(stderr, "ds4: Qwen full TP: no page-locked word for the hand-over watchdog\n");
        return 0;
    }
    memset(dead, 0, 4096);
    g_dead = (uint32_t *)dead;
    for (int t = 0; t < 2; t++) {
        if (ds4_gpu_set_current_device(t) != 0) return 0;
        const cudaError_t e = cudaDeviceEnablePeerAccess(g_gpu[1 - t].device_id, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
            fprintf(stderr, "ds4: Qwen full TP: peer access %d -> %d failed: %s\n", t, 1 - t, cudaGetErrorString(e));
            (void)cudaGetLastError();
            return 0;
        }
        (void)cudaGetLastError();
        void *p = NULL, *d = NULL;
        if (cudaMalloc(&p, SLOTS * sizeof(uint32_t)) != cudaSuccess ||
            cudaMemset(p, 0, SLOTS * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d, 256) != cudaSuccess || cudaMemset(d, 0, 256) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            fprintf(stderr, "ds4: Qwen full TP: no memory for hand-over counters on card %d\n", t);
            return 0;
        }
        g_inbox[t] = (uint32_t *)p;
        g_done[t] = (uint32_t *)d;
    }
    const char *lim = getenv("DS4_QWEN4_FTP_WAIT_S");
    if (lim && atof(lim) > 0) g_wait_limit_s = atof(lim);
    const char *st = getenv("DS4_QWEN4_FTP_STATS");
    if (st && st[0] && strcmp(st, "0") != 0) {
        g_stats_on = 1;
        for (int t = 0; t < 2; t++) {
            if (ds4_gpu_set_current_device(t) != 0 || cudaMalloc((void **)&g_stats[t], 64) != cudaSuccess ||
                cudaMemset(g_stats[t], 0, 64) != cudaSuccess) { g_stats_on = 0; (void)cudaGetLastError(); break; }
        }
    }
    (void)ds4_gpu_set_current_device(saved < 0 ? 0 : saved);
    g_on = 1;
    return 1;
}

/* DS4_QWEN4_FTP_STATS: card t's totals since the last call (and reset): ns held in waits, waits, bytes written to the
 * other card, pushes. Drains nothing: call when both cards are idle. */
extern "C" int ds4_gpu_ftp_stats(int t, uint64_t out[4]) {
    using namespace qwen4_ftp;
    if (!g_stats_on || t < 0 || t > 1) return 0;
    unsigned long long v[4] = {};
    const int saved = g_stream_tier;
    if (ds4_gpu_set_current_device(t) != 0 || cudaMemcpy(v, g_stats[t], 32, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemset(g_stats[t], 0, 64) != cudaSuccess) { (void)cudaGetLastError(); (void)ds4_gpu_set_current_device(saved); return 0; }
    (void)ds4_gpu_set_current_device(saved);
    out[0] = v[0]; out[1] = v[1]; out[2] = v[2] + g_host_bytes[t]; out[3] = g_host_pushes[t];
    g_host_bytes[t] = g_host_pushes[t] = 0;
    return 1;
}

/* A hand-over gave up waiting (the other card never posted): every later step fails. */
extern "C" int ds4_gpu_ftp_failed(void) {
    return qwen4_ftp::g_dead && *(const volatile uint32_t *)qwen4_ftp::g_dead;
}

/* The current card: its queue holds here until the other card has posted slot `slot` once more. */
extern "C" int ds4_gpu_ftp_wait(uint32_t slot) {
    using namespace qwen4_ftp;
    if (!ready() || slot >= SLOTS || ds4_gpu_ftp_failed()) return 0;
    const int t = g_stream_tier;
    const uint32_t seq = ++g_wait[t][slot];
    launch(spin, 1, 1, 0, (const uint32_t *)(g_inbox[t] + slot), seq, g_dead, (uint64_t)(g_wait_limit_s * 1e9),
           g_stats_on ? g_stats[t] : (unsigned long long *)NULL);
    return cuda_ok(cudaGetLastError(), "full TP wait");
}

/* rows x segments of src (this card) into dst_local (this card; NULL: none) and dst_peer (the other card's tensor; NULL:
 * none), each segment k taking len[k] elements at src_col[k] of a source row to dst_col[k] of a destination row.
 * slot < SLOTS: post the slot to the other card once every element has arrived. Elements are floats. */
extern "C" int ds4_gpu_ftp_push_rows(uint32_t slot, const ds4_gpu_tensor *src, uint64_t src_off, uint32_t src_stride,
        ds4_gpu_tensor *dst_local, ds4_gpu_tensor *dst_peer, uint64_t dst_off, uint32_t dst_stride, uint32_t rows,
        uint32_t nseg, const uint32_t *src_col, const uint32_t *dst_col, const uint32_t *len) {
    using namespace qwen4_ftp;
    if (!ready() || !src || !src->ptr || (!dst_local && !dst_peer) || !rows || !nseg || nseg > SEGS ||
        (slot < SLOTS && !dst_peer) || ds4_gpu_ftp_failed()) return 0;
    segs s = {};
    s.n = nseg;
    uint32_t per_row = 0, src_hi = 0, dst_hi = 0;
    for (uint32_t k = 0; k < nseg; k++) {
        s.src[k] = src_col[k]; s.dst[k] = dst_col[k]; s.len[k] = len[k];
        per_row += len[k];
        src_hi = std::max(src_hi, src_col[k] + len[k]);
        dst_hi = std::max(dst_hi, dst_col[k] + len[k]);
    }
    if (!per_row || src_hi > src_stride || dst_hi > dst_stride) return 0;
    const uint64_t src_need = (src_off + (uint64_t)(rows - 1) * src_stride + src_hi) * 4;
    const uint64_t dst_need = (dst_off + (uint64_t)(rows - 1) * dst_stride + dst_hi) * 4;
    if (src_need > src->bytes || (dst_local && (!dst_local->ptr || dst_need > dst_local->bytes)) ||
        (dst_peer && (!dst_peer->ptr || dst_need > dst_peer->bytes))) return 0;
    bool wide = !(src_off % 4) && !(dst_off % 4) && !(src_stride % 4) && !(dst_stride % 4);
    for (uint32_t k = 0; k < nseg && wide; k++) wide = !(s.src[k] % 4) && !(s.dst[k] % 4) && !(s.len[k] % 4);
    const int t = g_stream_tier;
    const bool posts = slot < SLOTS;
    const uint32_t unit = wide ? 4u : 1u;
    const uint32_t blocks = launch_blocks((uint64_t)rows * per_row / unit, 256 * 4, 1024);
    const uint32_t last = posts ? g_done_n[t] + blocks : 0, seq = posts ? g_post[t][slot] + 1u : 0;
    uint32_t *flag = posts ? g_inbox[1 - t] + slot : NULL;
    float *dl = dst_local ? (float *)dst_local->ptr + dst_off : NULL;
    float *dp = dst_peer ? (float *)dst_peer->ptr + dst_off : NULL;
    const float *sp = (const float *)src->ptr + src_off;
    if (wide) {
        segs s4 = s;
        for (uint32_t k = 0; k < nseg; k++) { s4.src[k] /= 4; s4.dst[k] /= 4; s4.len[k] /= 4; }
        launch(push_rows<float4>, blocks, 256, 0, (const float4 *)sp, src_stride / 4, (float4 *)dl, (float4 *)dp,
               dst_stride / 4, rows, s4, per_row / 4, g_done[t], last, flag, seq);
    } else {
        launch(push_rows<float>, blocks, 256, 0, sp, src_stride, dl, dp, dst_stride, rows, s, per_row,
               g_done[t], last, flag, seq);
    }
    if (!cuda_ok(cudaGetLastError(), "full TP push")) return 0;
    if (posts) {
        g_done_n[t] = last;
        g_post[t][slot] = seq;
        if (g_stats_on && dp) { g_host_bytes[t] += (uint64_t)rows * per_row * 4u; g_host_pushes[t]++; }
    }
    return 1;
}

/* this card's slots of part [T][stride][E] (sel_loc >= 0) into the other card's part_in, and the shared expert's
 * output [T][E] (sh, from its owner; NULL on the other card) into the other card's shared tensor; then post */
extern "C" int ds4_gpu_ftp_push_moe(uint32_t slot, const ds4_gpu_tensor *part, ds4_gpu_tensor *peer_part_in,
        const ds4_gpu_tensor *sel_loc, uint32_t T, uint32_t NS, uint32_t stride, uint32_t E,
        const ds4_gpu_tensor *sh, ds4_gpu_tensor *peer_sh) {
    using namespace qwen4_ftp;
    if (!ready() || slot >= SLOTS || !T || !NS || stride < NS || E % 4 || ds4_gpu_ftp_failed() ||
        !tensor(part, (uint64_t)T * stride * E * 4) || !tensor(peer_part_in, (uint64_t)T * stride * E * 4) ||
        !tensor(sel_loc, (uint64_t)T * NS * 4) ||
        (sh && (!tensor(sh, (uint64_t)T * E * 4) || !tensor(peer_sh, (uint64_t)T * E * 4)))) return 0;
    const int t = g_stream_tier;
    const uint32_t blocks = T * NS + (sh ? T : 0u);
    const uint32_t last = g_done_n[t] + blocks, seq = g_post[t][slot] + 1u;
    launch(push_moe, blocks, 128, 0, (const float4 *)part->ptr, (float4 *)peer_part_in->ptr, (const int *)sel_loc->ptr,
           T, NS, stride, E / 4, sh ? (const float4 *)sh->ptr : (const float4 *)NULL,
           sh ? (float4 *)peer_sh->ptr : (float4 *)NULL, g_done[t], last, g_inbox[1 - t] + slot, seq,
           g_stats_on ? g_stats[t] : (unsigned long long *)NULL);
    if (!cuda_ok(cudaGetLastError(), "full TP expert push")) return 0;
    g_done_n[t] = last;
    g_post[t][slot] = seq;
    if (g_stats_on) g_host_pushes[t]++;
    return 1;
}

extern "C" int ds4_gpu_ftp_localize(ds4_gpu_tensor *out, const ds4_gpu_tensor *sel, uint32_t n, uint32_t e0, uint32_t e1) {
    using namespace qwen4_ftp;
    if (!n || !tensor(out, (uint64_t)n * 4) || !tensor(sel, (uint64_t)n * 4) || e1 <= e0) return 0;
    launch(localize, (n + 255) / 256, 256, 0, (int *)out->ptr, (const int *)sel->ptr, n, e0, e1);
    return launched();
}

/* slot < SLOTS: the wait for the other card's post of `slot` is taken by the sum's blocks at their start (no wait kernel) */
extern "C" int ds4_gpu_ftp_moe_reduce(uint32_t slot, ds4_gpu_tensor *out, ds4_gpu_tensor *R, const ds4_gpu_tensor *inj,
        const ds4_gpu_tensor *part, const ds4_gpu_tensor *part_in, const ds4_gpu_tensor *sel_loc,
        const ds4_gpu_tensor *weights, const ds4_gpu_tensor *sg, const ds4_gpu_tensor *sh,
        uint32_t T, uint32_t NS, uint32_t stride, uint32_t D, uint32_t hc) {
    using namespace qwen4_ftp;
    hold hd = {};
    if (slot < SLOTS) {
        if (!ready() || ds4_gpu_ftp_failed()) return 0;
        const int t = g_stream_tier;
        hd.flag = g_inbox[t] + slot;
        hd.seq = ++g_wait[t][slot];
        hd.dead = g_dead;
        hd.limit_ns = (uint64_t)(g_wait_limit_s * 1e9);
        hd.stats = g_stats_on ? g_stats[t] : (unsigned long long *)NULL;
    }
    if (!T || !NS || !D || stride < NS || hc > 4 || !hc || (sg && !sh) ||
        !tensor(out, (uint64_t)T * D * 4) || !tensor(part, (uint64_t)T * stride * D * 4) ||
        !tensor(part_in, (uint64_t)T * stride * D * 4) || !tensor(sel_loc, (uint64_t)T * NS * 4) ||
        !tensor(weights, (uint64_t)T * NS * 4) || (sg && !tensor(sg, (uint64_t)T * 4)) ||
        (sh && !tensor(sh, (uint64_t)T * D * 4)) ||
        !tensor(R, (uint64_t)T * hc * D * 4) || !tensor(inj, (uint64_t)T * hc * hc * 8 * 4)) return 0;
    launch(moe_reduce2, dim3((D + 255) / 256, T), 256, 0, (float *)out->ptr, (float *)R->ptr, (const float *)inj->ptr,
           (const float *)part->ptr, (const float *)part_in->ptr, (const int *)sel_loc->ptr,
           (const float *)weights->ptr, sg ? (const float *)sg->ptr : nullptr, sh ? (const float *)sh->ptr : nullptr,
           NS, stride, D, hc, hd);
    return launched();
}

/* gdn_out_tensor on this card's H value heads with the hand-over of their rows to both cards' whole-layer tensor
 * [T][VF][D] (gdn_out_push), posted on `slot` */
extern "C" int ds4_gpu_ftp_gdn_out_push(uint32_t slot, const ds4_gpu_tensor *out, const ds4_gpu_tensor *z,
        const void *map, uint64_t size, uint64_t off, uint32_t T, uint32_t H, uint32_t D, float eps,
        ds4_gpu_tensor *full_local, ds4_gpu_tensor *full_peer, uint32_t VF, uint32_t KF, uint32_t nk, uint32_t k0) {
    using namespace qwen4_ftp;
    const uint64_t n = (uint64_t)T * H * D;
    if (!ready() || slot >= SLOTS || ds4_gpu_ftp_failed() || !n || D < 32 || D > 128 || D % 32 || !nk || H % nk ||
        k0 + nk > KF || !tensor(out, n * 4) || !tensor(z, n * 4) || !tensor(full_local, (uint64_t)T * VF * D * 4) ||
        !tensor(full_peer, (uint64_t)T * VF * D * 4)) return 0;
    const char *w = weight(map, size, off, (uint64_t)D * 4);
    if (!w) return 0;
    const int t = g_stream_tier;
    const uint32_t blocks = H * T, last = g_done_n[t] + blocks, seq = g_post[t][slot] + 1u;
    launch(gdn_out_push, dim3(H, T), 32, 0, (const float *)out->ptr, (const float *)z->ptr, (const float *)w, H, D, eps,
           (float *)full_local->ptr, (float *)full_peer->ptr, VF, KF, nk, k0, g_done[t], last, g_inbox[1 - t] + slot,
           seq);
    if (!cuda_ok(cudaGetLastError(), "full TP GDN output")) return 0;
    g_done_n[t] = last;
    g_post[t][slot] = seq;
    if (g_stats_on) { g_host_bytes[t] += n * 4; g_host_pushes[t]++; }
    return 1;
}

/* The conv of the fused decode front (gdn_front_tensor's launch) on this card's channels. */
extern "C" int ds4_gpu_ftp_conv_tensor(ds4_gpu_tensor *qkv, ds4_gpu_tensor *hist, const void *map, uint64_t size,
        uint64_t co, uint32_t T, uint32_t C, uint32_t CK, ds4_gpu_tensor *snap, uint32_t st, ds4_gpu_tensor *snap2,
        uint32_t st2) {
    using namespace qwen4_cuda;
    const uint64_t hb = (uint64_t)(CK - 1) * C * 4;
    if (!T || !C || CK < 2 || CK > 4 || !tensor(qkv, (uint64_t)T * C * 4) || !tensor(hist, hb) ||
        (snap && (st >= T || !tensor(snap, hb))) || (snap2 && (st2 >= T || !tensor(snap2, hb)))) return 0;
    const char *w = weight(map, size, co, (uint64_t)C * CK * 4);
    if (!w) return 0;
    launch(conv, (C + 255) / 256, 256, 0, (float *)qkv->ptr, (float *)hist->ptr, (const float *)w, T, C, CK, true,
           snap ? (float *)snap->ptr : nullptr, st, snap2 ? (float *)snap2->ptr : nullptr, st2);
    return launched();
}

/* gdn_prep_tensor on this card's heads with the decay/beta of the whole layer's alpha/beta rows (see gdn_prep2).
 * ao/bo: the whole A and dt bias (HvF floats). */
extern "C" int ds4_gpu_ftp_gdn_prep_tensor(ds4_gpu_tensor *qkv, ds4_gpu_tensor *a, ds4_gpu_tensor *b,
        const ds4_gpu_tensor *af, const ds4_gpu_tensor *bf, const void *map, uint64_t size, uint64_t ao, uint64_t bo,
        uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t D, uint32_t HvF, uint32_t KF, uint32_t k0) {
    using namespace qwen4_ftp;
    if (!T || !Hk || !Hv || D < 32 || D > 128 || D % 32 || Hv % Hk || HvF < Hv || KF < Hk || k0 + Hk > KF ||
        !tensor(qkv, (uint64_t)T * (2 * Hk + Hv) * D * 4) ||
        !tensor(a, (uint64_t)T * Hv * 4) || !tensor(b, (uint64_t)T * Hv * 4) ||
        !tensor(af, (uint64_t)T * HvF * 4) || !tensor(bf, (uint64_t)T * HvF * 4)) return 0;
    const char *A = weight(map, size, ao, (uint64_t)HvF * 4), *bias = weight(map, size, bo, (uint64_t)HvF * 4);
    if (!A || !bias) return 0;
    launch(gdn_prep2, dim3(Hk, T), 32, 0, (float *)qkv->ptr, (float *)a->ptr, (float *)b->ptr,
           (const float *)af->ptr, (const float *)bf->ptr, (const float *)A, (const float *)bias, Hk, Hv, D, HvF, KF, k0);
    return launched();
}

/* The prompt pass's projection of a sharded matrix (T >= 32 rows: the cuBLAS FP32 path of qwen4_dense_mm). cuBLAS
 * picks its kernel by the shape, and a kernel's sums by the shape too (tested on the RTX PRO 6000: a half-height GEMM
 * rounds differently from the same rows of the whole), so this runs the whole matrix's GEMMs, tile for tile, with the
 * card's rows unpacked from its shard (off: the packed rows, nseg segments of global rows g0[k] .. g0[k]+len[k]-1 in
 * shard order) and the other rows of the tile left as they are; `wide` receives [T][M] (ldc M, as one card writes
 * it), and only this card's rows of it are meaningful. Tiles with no row of this card are skipped. */
extern "C" int ds4_gpu_ftp_dense_wide_tensor(ds4_gpu_tensor *wide, const ds4_gpu_tensor *x, const void *map,
        uint64_t size, uint64_t off, uint32_t type, uint32_t T, uint32_t K, uint32_t M, uint32_t nseg,
        const uint32_t *g0, const uint32_t *len) {
    using namespace qwen4_cuda;
    const unsigned S = select_rows(T);
    /* only the shapes qwen4_dense_mm sends to dense_blas with an unpacked FP32 tile (its F16/Q8 TF32 paths, its
     * tensor-core rows and F32 weights used in place are not taken here) */
    const bool tf32 = !g_quality_mode && !getenv("DS4_CUDA_NO_TF32");
    if (!T || !K || !M || !nseg || nseg > qwen4_ftp::SEGS || S < 32 || T < 32 || !g_cublas_ready || type == 0 ||
        (rows_tc_shape(type, S, K) && T <= 32) || ((type == 1 || type == 8) && tf32) ||
        !tensor(x, (uint64_t)T * K * 4) || !tensor(wide, (uint64_t)T * M * 4)) return 0;
    const uint64_t rb = row_bytes(type, K);
    uint64_t rows_loc = 0;
    for (uint32_t k = 0; k < nseg; k++) {
        if ((uint64_t)g0[k] + len[k] > M) return 0;
        rows_loc += len[k];
    }
    const char *w = rb ? weight(map, size, off, rb * rows_loc) : NULL;
    if (!w) return 0;
    const unsigned tile = std::min(M, (unsigned)std::max(UINT64_C(1), (UINT64_C(64)*1024*1024)/((uint64_t)K*4)));
    float *scratch = (float *)tmp_alloc((uint64_t)tile*K*4, "Qwen dense FP32 tile");
    if (!scratch) return 0;
    const float alpha = 1, beta = 0;
    float *out = (float *)wide->ptr;
    for (unsigned r = 0; r < M; r += tile) {
        const unsigned n = std::min(tile, M - r);
        bool any = false;
        uint64_t lo = 0;
        for (uint32_t k = 0; k < nseg; lo += len[k], k++) {
            const unsigned a = std::max(r, g0[k]), e = std::min(r + n, g0[k] + len[k]);
            if (a >= e) continue;
            const char *src = w + (lo + (a - g0[k])) * rb;
            float *dst = scratch + (uint64_t)(a - r) * K;
            const unsigned cnt = e - a;
#define QWEN_FTP_UNPACK(TYPE) case TYPE: launch(unpack<TYPE>, ((uint64_t)cnt*K+255)/256, 256, 0, dst,src,K,cnt,rb); break
            switch (type) {
            QWEN_FTP_UNPACK(1); QWEN_FTP_UNPACK(2); QWEN_FTP_UNPACK(8); QWEN_FTP_UNPACK(10);
            QWEN_FTP_UNPACK(12); QWEN_FTP_UNPACK(14); QWEN_FTP_UNPACK(16); QWEN_FTP_UNPACK(30); QWEN_FTP_UNPACK(39);
            default: return 0;
            }
#undef QWEN_FTP_UNPACK
            if (!launched()) return 0;
            any = true;
        }
        if (!any) continue;
        if (!cublas_ok(cublasGemmEx(cuda_cublas_for_tier(g_stream_tier),CUBLAS_OP_T,CUBLAS_OP_N,
                n,T,K,&alpha,scratch,CUDA_R_32F,K,x->ptr,CUDA_R_32F,K,&beta,out+r,CUDA_R_32F,M,
                CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT), "Qwen full TP FP32 projection")) return 0;
    }
    return 1;
}

/* Greedy ids of T rows of logits split by vocabulary rows: this card's logits [T][N] (row stride ld) hold global
 * columns base .. base+N-1. Each card finds its best of every row and hands it to the other; both then pick, so
 * `ids` (and host_out, given on one card) hold the ids one card's argmax gives. pairs: [T][2] max_pair on this card,
 * peer_pairs the other card's. */
extern "C" int ds4_gpu_ftp_argmax_rows(ds4_gpu_tensor *ids, ds4_gpu_tensor *scratch, const ds4_gpu_tensor *logits,
        uint64_t logit_off, uint32_t ld, uint32_t N, uint32_t T, uint32_t base, ds4_gpu_tensor *pairs,
        ds4_gpu_tensor *peer_pairs, uint32_t slot, int32_t *host_out) {
    using namespace qwen4_ftp;
    const uint64_t blocks = ((uint64_t)N + 4095) / 4096;
    /* N = 0: this card holds none of the rows asked for; its best is then no row (value -1e30) */
    if (!ready() || slot >= SLOTS || !T || T > 65535 || ld < N || ds4_gpu_ftp_failed() ||
        !tensor(ids, (uint64_t)T * 4) || (N && !tensor(logits, (logit_off + (uint64_t)(T - 1) * ld + N) * 4)) ||
        (N && !tensor(scratch, (uint64_t)T * blocks * sizeof(max_pair))) ||
        !tensor(pairs, (uint64_t)T * 2 * sizeof(max_pair)) || !tensor(peer_pairs, (uint64_t)T * 2 * sizeof(max_pair)))
        return 0;
    const int t = g_stream_tier;
    const float *lp = N ? (const float *)logits->ptr + logit_off : NULL;
    if (!N) {
        /* nothing to scan */
    } else if (ld == N) {
        launch(argmax<false>, dim3((unsigned)blocks, T), 256, 0, (int *)ids->ptr, (max_pair *)scratch->ptr, lp, N,
               (int *)nullptr);
    } else {
        for (uint32_t r = 0; r < T; r++)
            launch(argmax<false>, dim3((unsigned)blocks, 1), 256, 0, (int *)ids->ptr + r,
                   (max_pair *)scratch->ptr + (uint64_t)r * blocks, lp + (uint64_t)r * ld, N, (int *)nullptr);
    }
    const uint32_t last = g_done_n[t] + T, seq = g_post[t][slot] + 1u;
    launch(argmax_pair, dim3(1, T), 256, 0, (max_pair *)pairs->ptr, (max_pair *)peer_pairs->ptr,
           N ? (const max_pair *)scratch->ptr : (const max_pair *)NULL, (unsigned)blocks, (int)base, t, g_done[t], last,
           g_inbox[1 - t] + slot, seq);
    if (!cuda_ok(cudaGetLastError(), "full TP argmax")) return 0;
    g_done_n[t] = last;
    g_post[t][slot] = seq;
    if (!ds4_gpu_ftp_wait(slot)) return 0;
    launch(argmax_join, (T + 127) / 128, 128, 0, (int *)ids->ptr, (const max_pair *)pairs->ptr, T, (int *)host_out);
    return cuda_ok(cudaGetLastError(), "full TP argmax join");
}

/* A shard of a weight on one card, packed: the parts (file offsets and sizes, in shard order) back to back in one
 * allocation of `tier`, entered in that card's weight cache under `key` (the tensor's file offset), where the kernels
 * look the tensor up. */
extern "C" int ds4_gpu_ftp_install_packed(int tier, uint64_t key, uint32_t n_parts, const uint64_t *offs,
                                          const uint64_t *bytes, uint64_t *installed) {
    if (tier < 0 || tier >= g_n_gpus || !n_parts || !offs || !bytes) return 0;
    if (!g_model_host_base || !g_model_registered_size) return 0;
    uint64_t total = 0;
    for (uint32_t i = 0; i < n_parts; i++) {
        if (!bytes[i] || offs[i] > g_model_registered_size || bytes[i] > g_model_registered_size - offs[i]) return 0;
        total += bytes[i];
    }
    if (key > g_model_registered_size || total > g_model_registered_size - key) return 0;
    const int device_id = g_gpu[tier].device_id;
    int prev = -1;
    (void)cudaGetDevice(&prev);
    if (cudaSetDevice(device_id) != cudaSuccess) return 0;
    char *dev = NULL;
    if (!cuda_ok(cudaMalloc((void **)&dev, total), "full TP shard alloc")) {
        if (prev >= 0) (void)cudaSetDevice(prev);
        return 0;
    }
    const char *host = (const char *)g_model_host_base;
    uint64_t at = 0;
    for (uint32_t i = 0; i < n_parts; i++) {
        if (!cuda_ok(cudaMemcpy(dev + at, host + offs[i], bytes[i], cudaMemcpyHostToDevice), "full TP shard upload")) {
            (void)cudaFree(dev);
            if (prev >= 0) (void)cudaSetDevice(prev);
            return 0;
        }
        at += bytes[i];
    }
    cache_range_entry ent;
    ent.source_offset = key;
    ent.bytes = total;
    ent.device_id = device_id;
    ent.device_ptr = dev;
    g_cache_ranges.push_back(ent);
    std::sort(g_cache_ranges.begin(), g_cache_ranges.end(),
              [](const cache_range_entry &a, const cache_range_entry &b) {
                  if (a.source_offset != b.source_offset) return a.source_offset < b.source_offset;
                  return a.device_id < b.device_id;
              });
    if (installed) *installed += total;
    if (prev >= 0) (void)cudaSetDevice(prev);
    return 1;
}
