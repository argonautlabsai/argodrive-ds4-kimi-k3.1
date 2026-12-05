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

#include <cublasLt.h>

namespace qwen4_ftp {
using namespace qwen4_cuda;

enum { SLOTS = 64, SEGS = 8 };
static uint32_t *g_inbox[2];           /* on card t: one counter a slot, stored by the other card */
/* on card t: blocks of its push kernels that have finished, a counter for the main stream and one for the side stream
 * (their kernels run at the same time) */
static uint32_t *g_done_lane[2][2];
static uint32_t g_done_n_lane[2][2];   /* host, card t's thread only: that counter once every push so far is done */
#define g_done(t_) (g_done_lane[t_][g_ftp_side_now ? 1 : 0])
#define g_done_n(t_) (g_done_n_lane[t_][g_ftp_side_now ? 1 : 0])
static cudaStream_t g_side[2];         /* card t's side stream (non-blocking) and its fork / join events */
static cudaEvent_t g_side_fork[2], g_side_join[2];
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
__global__ void push_moe(const float4 *part, float4 *peer_part, const int *sel, int2 win, uint32_t T, uint32_t NS,
                         uint32_t stride, uint32_t E4, uint32_t c0, uint32_t cn, const float4 *sh, float4 *peer_sh,
                         uint32_t *done, uint32_t last, uint32_t *flag, uint32_t seq, unsigned long long *stats) {
    pdl_enter();   /* (columns [c0, c0 + cn) of each row, in float4s: the whole row, or the other card's elements) */
    const uint32_t b = blockIdx.x;
    bool sent = false;
    if (b < T * NS) {
        const uint32_t t = b / NS, k = b - t * NS;
        const int e = sel[(uint64_t)t * NS + k];
        if (e >= win.x && e < win.y) {
            const uint64_t base = ((uint64_t)t * stride + k) * E4 + c0;
            for (uint32_t i = threadIdx.x; i < cn; i += blockDim.x) peer_part[base + i] = part[base + i];
            sent = true;
        }
    } else if (sh) {
        const uint64_t base = (uint64_t)(b - T * NS) * E4 + c0;
        for (uint32_t i = threadIdx.x; i < cn; i += blockDim.x) peer_sh[base + i] = sh[base + i];
        sent = true;
    }
    if (stats && sent && !threadIdx.x) atomicAdd(stats + 2, (unsigned long long)cn * 16ull);
    post(done, last, flag, seq);
}

/* the router's choices renamed in place: e becomes virt[e] (expert placement) */
__global__ void remap(int *sel, const int *virt, uint32_t n) {
    pdl_enter();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) sel[i] = virt[sel[i]];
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
        const int *sel, int2 win, const float *weights, const float *gate, const float *shared,
        unsigned NS, unsigned stride, unsigned D, unsigned hc, const hold hd, const hold hd2) {
    pdl_enter();
    const unsigned d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    __shared__ float inject[4];
    if (threadIdx.x < hc) inject[threadIdx.x] = injection(inj + (uint64_t)t * hc * hc * 8, hc, threadIdx.x);
    if (!threadIdx.x) {   /* the other card's rows of part_in (and its shared expert's, when apart) */
        hold_wait(hd, !blockIdx.x && !blockIdx.y);
        hold_wait(hd2, false);
    }
    __syncthreads();
    if (d >= D) return;
    float v = 0;
    for (unsigned s = 0; s < NS; s++) {
        const int e = sel[(uint64_t)t * NS + s];
        const float *p = e >= win.x && e < win.y ? part : part_in;
        v += weights[(uint64_t)t * NS + s] * p[((uint64_t)t * stride + s) * D + d];
    }
    if (gate) v += sigmoid(gate[t]) * shared[(uint64_t)t * D + d];
    out[(uint64_t)t * D + d] = v;
    for (unsigned s = 0; s < hc; s++) R[((uint64_t)t * hc + s) * D + d] += inject[s] * v;
}

/* push_moe and moe_reduce2 in one kernel, for a few rows (every block of the grid resident at once, as each block
 * waits for the other card's post after its own part of this card's): a block sends its columns of this card's slots
 * (and of the shared expert's rows, from the card that ran it) to the other card, posts once all blocks have, waits for
 * the other card's post and sums its columns as moe_reduce2 does. */
__global__ void moe_push_reduce(float *out, float *R, const float *inj, const float *part, float *peer_part,
        const float *part_in, const int *sel, int2 win, const float *weights, const float *gate, const float *shared,
        float *peer_sh, unsigned NS, unsigned stride, unsigned D, unsigned hc,
        uint32_t *done, uint32_t last, uint32_t *flag, uint32_t seq, unsigned long long *stats,
        const hold hd, const hold hd2) {
    pdl_enter();
    const unsigned d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    unsigned sent = 0;
    if (d < D) {
        for (unsigned s = 0; s < NS; s++) {
            const int e = sel[(uint64_t)t * NS + s];
            if (e >= win.x && e < win.y) {
                const uint64_t i = ((uint64_t)t * stride + s) * D + d;
                peer_part[i] = part[i];
                sent++;
            }
        }
        if (peer_sh) { peer_sh[(uint64_t)t * D + d] = shared[(uint64_t)t * D + d]; sent++; }
    }
    if (stats && !threadIdx.x && sent) atomicAdd(stats + 2, (unsigned long long)sent * blockDim.x * 4ull);
    post(done, last, flag, seq);
    __shared__ float inject[4];
    if (threadIdx.x < hc) inject[threadIdx.x] = injection(inj + (uint64_t)t * hc * hc * 8, hc, threadIdx.x);
    if (!threadIdx.x) {
        hold_wait(hd, !blockIdx.x && !blockIdx.y);
        hold_wait(hd2, false);
    }
    __syncthreads();
    if (d >= D) return;
    float v = 0;
    for (unsigned s = 0; s < NS; s++) {
        const int e = sel[(uint64_t)t * NS + s];
        const float *p = e >= win.x && e < win.y ? part : part_in;
        v += weights[(uint64_t)t * NS + s] * p[((uint64_t)t * stride + s) * D + d];
    }
    if (gate) v += sigmoid(gate[t]) * shared[(uint64_t)t * D + d];
    out[(uint64_t)t * D + d] = v;
    for (unsigned s = 0; s < hc; s++) R[((uint64_t)t * hc + s) * D + d] += inject[s] * v;
}

/* The experts' sum split by elements (a prompt chunk): this card sums elements [d0, d0 + dn) of every row whole, in
 * moe_reduce's order (its own experts' rows from part, the other card's from part_in, which holds only these
 * elements), writes them to out on both cards, adds them into its R, and posts; moe_combine on the other card adds
 * the same values into its R. */
__global__ void moe_reduce_half(float *out, float *peer_out, float *R, const float *inj, const float *part,
        const float *part_in, const int *sel, int2 win, const float *weights, const float *gate, const float *shared,
        unsigned NS, unsigned stride, unsigned D, unsigned d0, unsigned dn, unsigned hc, const hold hd,
        uint32_t *done, uint32_t last, uint32_t *flag, uint32_t seq) {
    pdl_enter();
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y, d = d0 + i;
    __shared__ float inject[4];
    if (threadIdx.x < hc) inject[threadIdx.x] = injection(inj + (uint64_t)t * hc * hc * 8, hc, threadIdx.x);
    if (!threadIdx.x) hold_wait(hd, !blockIdx.x && !blockIdx.y);   /* the other card's rows of part_in */
    __syncthreads();
    if (i < dn) {
        float v = 0;
        for (unsigned s = 0; s < NS; s++) {
            const int e = sel[(uint64_t)t * NS + s];
            const float *p = e >= win.x && e < win.y ? part : part_in;
            v += weights[(uint64_t)t * NS + s] * p[((uint64_t)t * stride + s) * D + d];
        }
        if (gate) v += sigmoid(gate[t]) * shared[(uint64_t)t * D + d];
        out[(uint64_t)t * D + d] = v;
        peer_out[(uint64_t)t * D + d] = v;
        for (unsigned s = 0; s < hc; s++) R[((uint64_t)t * hc + s) * D + d] += inject[s] * v;
    }
    post(done, last, flag, seq);
}

/* the other card's elements [d0, d0 + dn) of the sum (in out, from moe_reduce_half there) into this card's R */
__global__ void moe_combine(float *R, const float *inj, const float *out, unsigned D, unsigned d0, unsigned dn,
                            unsigned hc, const hold hd) {
    pdl_enter();
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y, d = d0 + i;
    __shared__ float inject[4];
    if (threadIdx.x < hc) inject[threadIdx.x] = injection(inj + (uint64_t)t * hc * hc * 8, hc, threadIdx.x);
    if (!threadIdx.x) hold_wait(hd, !blockIdx.x && !blockIdx.y);
    __syncthreads();
    if (i >= dn) return;
    const float v = out[(uint64_t)t * D + d];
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
__global__ void argmax_join(int *out, const max_pair *pairs, unsigned T, int *host_out, const hold hd) {
    pdl_enter();
    if (!threadIdx.x) hold_wait(hd, !blockIdx.x);   /* the other card's best */
    __syncthreads();
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const max_pair a = pairs[(uint64_t)t * 2], b = pairs[(uint64_t)t * 2 + 1];
    const int id = b.value > a.value || (b.value == a.value && b.index < a.index) ? b.index : a.index;
    out[t] = id;
    if (host_out) host_out[t] = id;
}

static uint64_t g_host_bytes[2], g_host_pushes[2];   /* host-counted pushes and their bytes (DS4_QWEN4_FTP_STATS) */
static int ready(void) { return g_on && g_stream_tier >= 0 && g_stream_tier < 2; }

/* ---- The prompt pass's sharded projections on cuBLASLt (4 Dec 2026) ----
 * One card's K-quant projections are cublasGemmEx FP32 GEMMs, whose kernel cuBLAS picks by the shape. cuBLASLt's
 * heuristic for the same shape offers the same kernel (its result equal bit for bit), and that kernel run on a card's
 * rows alone gives those rows bit for bit (measured on these cards for every shape of this model, halves and quarter
 * segments, into a whole or a compact output). So a card runs only its own rows: per GEMM shape the kernel is chosen
 * once and checked here on random data against cublasGemmEx (the whole shape, and the two halves against the whole);
 * a shape that fails the check keeps the whole-shape path (ds4_gpu_ftp_dense_wide_tensor). */
struct lt_shape { unsigned n, T, K; int state; cublasLtMatmulAlgo_t algo; };
static std::vector<lt_shape> g_lt_shapes[2];
static cublasLtHandle_t g_lt[2];
static void *g_lt_ws[2];
static const size_t LT_WS = (size_t)64 << 20;

__global__ void fill_hash(float *p, uint64_t n, uint32_t seed) {
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint32_t h = (uint32_t)(i * 2654435761ull) ^ seed;
        h ^= h >> 15; h *= 2246822519u; h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
        p[i] = ((float)(h & 0xffffu) / 65535.0f - 0.5f) * (seed & 1 ? 3.0f : 1.0f);
    }
}

/* the elements of a and b whose bits differ, added to *n */
__global__ void count_diff(const uint32_t *a, const uint32_t *b, uint64_t len, unsigned *n) {
    unsigned c = 0;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < len; i += (uint64_t)gridDim.x * blockDim.x)
        c += a[i] != b[i];
    if (c) atomicAdd(n, c);
}

/* C [m][T] (ldc) = A [m][K] . B [T][K] in FP32, cuBLASLt with `algo` (NULL: query only), on the card's stream */
static int lt_gemm(int t, const cublasLtMatmulAlgo_t *algo, unsigned m, unsigned T, unsigned K, const float *A,
                   const float *B, float *C, unsigned ldc, cublasLtMatmulHeuristicResult_t *res, int *nres) {
    cublasLtMatmulDesc_t desc = NULL;
    cublasLtMatrixLayout_t a = NULL, b = NULL, c = NULL;
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    int ok = cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F_PEDANTIC, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatrixLayoutCreate(&a, CUDA_R_32F, K, m, K) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatrixLayoutCreate(&b, CUDA_R_32F, K, T, K) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, m, T, ldc) == CUBLAS_STATUS_SUCCESS;
    if (ok && !algo) {
        cublasLtMatmulPreference_t pref = NULL;
        size_t wsb = LT_WS;
        ok = cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb)) ==
                 CUBLAS_STATUS_SUCCESS &&
             cublasLtMatmulAlgoGetHeuristic(g_lt[t], desc, a, b, c, c, pref, *nres, res, nres) == CUBLAS_STATUS_SUCCESS;
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
    } else if (ok) {
        const float al = 1, be = 0;
        ok = cublasLtMatmul(g_lt[t], desc, &al, A, a, B, b, &be, C, c, C, c, algo, g_lt_ws[t], LT_WS,
                            cuda_decode_stream()) == CUBLAS_STATUS_SUCCESS;
    }
    if (c) cublasLtMatrixLayoutDestroy(c);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (desc) cublasLtMatmulDescDestroy(desc);
    return ok;
}

/* the checked kernel of shape (n rows, T, K) on card t, NULL when none */
static const cublasLtMatmulAlgo_t *lt_algo(int t, unsigned n, unsigned T, unsigned K) {
    for (const lt_shape &e : g_lt_shapes[t]) if (e.n == n && e.T == T && e.K == K) return e.state > 0 ? &e.algo : NULL;
    lt_shape ent = {n, T, K, -1, {}};
    static int off = -1;
    if (off < 0) { const char *e = getenv("DS4_QWEN4_FTP_LT"); off = e && e[0] == '0'; }
    if (!off && !g_lt[t] && cublasLtCreate(&g_lt[t]) != CUBLAS_STATUS_SUCCESS) g_lt[t] = NULL;
    if (!off && g_lt[t] && !g_lt_ws[t] && cudaMalloc(&g_lt_ws[t], LT_WS) != cudaSuccess) { g_lt_ws[t] = NULL; (void)cudaGetLastError(); }
    float *A = NULL, *B = NULL, *C0 = NULL, *C1 = NULL;
    unsigned *nd = NULL;
    const uint64_t an = (uint64_t)n * K, bn = (uint64_t)T * K, cn = (uint64_t)T * n;
    if (!off && g_lt[t] && g_lt_ws[t] && n >= 2 &&
        cudaMalloc((void **)&A, an * 4) == cudaSuccess && cudaMalloc((void **)&B, bn * 4) == cudaSuccess &&
        cudaMalloc((void **)&C0, cn * 4) == cudaSuccess && cudaMalloc((void **)&C1, cn * 4) == cudaSuccess &&
        cudaMalloc((void **)&nd, 4) == cudaSuccess) {
        const cudaStream_t st = cuda_decode_stream();
        fill_hash<<<1024, 256, 0, st>>>(A, an, 0x9e3779b9u);
        fill_hash<<<1024, 256, 0, st>>>(B, bn, 0x7f4a7c15u);
        const float al = 1, be = 0;
        /* bits of C1 that differ from C0 (the cublasGemmEx product), on the card */
        auto differs = [&](void) -> bool {
            unsigned h = 1;
            if (cudaMemsetAsync(nd, 0, 4, st) != cudaSuccess) return true;
            count_diff<<<512, 256, 0, st>>>((const uint32_t *)C0, (const uint32_t *)C1, cn, nd);
            if (cudaMemcpyAsync(&h, nd, 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess) { (void)cudaGetLastError(); return true; }
            return h != 0;
        };
        bool good = cublasGemmEx(cuda_cublas_for_tier(t), CUBLAS_OP_T, CUBLAS_OP_N, n, T, K, &al, A, CUDA_R_32F, K, B,
                                 CUDA_R_32F, K, &be, C0, CUDA_R_32F, n, CUBLAS_COMPUTE_32F_PEDANTIC,
                                 CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
        cublasLtMatmulHeuristicResult_t res[8];
        int nres = 8;
        good = good && lt_gemm(t, NULL, n, T, K, NULL, NULL, NULL, n, res, &nres);
        for (int i = 0; good && i < nres && ent.state < 0; i++) {
            if (!lt_gemm(t, &res[i].algo, n, T, K, A, B, C1, n, NULL, NULL)) { (void)cudaGetLastError(); continue; }
            if (differs()) continue;
            /* the same kernel on the two halves of the rows, each written to its place */
            const unsigned h = n / 2;
            if (cudaMemsetAsync(C1, 0xff, cn * 4, st) != cudaSuccess ||
                !lt_gemm(t, &res[i].algo, h, T, K, A, B, C1, n, NULL, NULL) ||
                !lt_gemm(t, &res[i].algo, n - h, T, K, A + (uint64_t)h * K, B, C1 + h, n, NULL, NULL)) {
                (void)cudaGetLastError();
                continue;
            }
            if (!differs()) { ent.state = 1; ent.algo = res[i].algo; }
        }
    }
    (void)cudaGetLastError();
    if (A) cudaFree(A);
    if (B) cudaFree(B);
    if (C0) cudaFree(C0);
    if (C1) cudaFree(C1);
    if (nd) cudaFree(nd);
    g_lt_shapes[t].push_back(ent);
    if (getenv("DS4_QWEN4_FTP_LT_TRACE"))
        fprintf(stderr, "ds4: Qwen full TP: GEMM %u x %u x %u on card %d: %s\n", n, T, K, t,
                ent.state > 0 ? "cuBLASLt kernel equal to cublasGemmEx, rows alone" : "whole shape");
    return ent.state > 0 ? &g_lt_shapes[t].back().algo : NULL;
}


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
    if (!g_pair_dead) g_pair_dead = g_dead;   /* the waits kernels take into their start (pair_hold) report here */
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
        void *d2 = NULL;
        if (cudaMalloc(&d2, 256) != cudaSuccess || cudaMemset(d2, 0, 256) != cudaSuccess ||
            cudaStreamCreateWithFlags(&g_side[t], cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&g_side_fork[t], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&g_side_join[t], cudaEventDisableTiming) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            fprintf(stderr, "ds4: Qwen full TP: no side stream on card %d\n", t);
            return 0;
        }
        g_inbox[t] = (uint32_t *)p;
        g_done_lane[t][0] = (uint32_t *)d;
        g_done_lane[t][1] = (uint32_t *)d2;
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

/* The current card's side stream: _begin orders it after the work queued so far and sends the launches that follow to
 * it (cuda_decode_stream); _end returns them to the main stream; _join orders the main stream after the side's work.
 * Only kernels launched through qwen4_cuda::launch or on cuda_decode_stream() may run in between (no cuBLAS). */
extern "C" int ds4_gpu_ftp_side_begin(void) {
    using namespace qwen4_ftp;
    if (!ready() || g_ftp_side_now) return 0;
    const int t = g_stream_tier;
    if (!cuda_ok(cudaEventRecord(g_side_fork[t], cuda_decode_stream()), "full TP side fork") ||
        !cuda_ok(cudaStreamWaitEvent(g_side[t], g_side_fork[t], 0), "full TP side wait")) return 0;
    g_ftp_side_now = g_side[t];
    return 1;
}

extern "C" int ds4_gpu_ftp_side_end(void) {
    using namespace qwen4_ftp;
    if (!g_ftp_side_now) return 0;
    const int t = g_stream_tier;
    const int ok = cuda_ok(cudaEventRecord(g_side_join[t], g_side[t]), "full TP side end");
    g_ftp_side_now = NULL;
    return ok;
}

extern "C" int ds4_gpu_ftp_side_join(void) {
    using namespace qwen4_ftp;
    if (!ready() || g_ftp_side_now) return 0;
    return cuda_ok(cudaStreamWaitEvent(cuda_decode_stream(), g_side_join[g_stream_tier], 0), "full TP side join");
}

/* The card's routed experts [e0, e1) as its experts 0 .. e1-e0-1, for the decode kernels (c_expert_window). */
extern "C" int ds4_gpu_ftp_set_expert_window(int tier, int32_t e0, int32_t e1) {
    const int saved = g_stream_tier;
    const int2 w = make_int2(e0, e1);
    const int ok = ds4_gpu_set_current_device(tier) == 0 &&
                   cuda_ok(cudaMemcpyToSymbol(qwen4_cuda::c_expert_window, &w, sizeof(w)), "full TP expert window");
    (void)ds4_gpu_set_current_device(saved < 0 ? 0 : saved);
    return ok;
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
    const uint32_t last = posts ? g_done_n(t) + blocks : 0, seq = posts ? g_post[t][slot] + 1u : 0;
    uint32_t *flag = posts ? g_inbox[1 - t] + slot : NULL;
    float *dl = dst_local ? (float *)dst_local->ptr + dst_off : NULL;
    float *dp = dst_peer ? (float *)dst_peer->ptr + dst_off : NULL;
    const float *sp = (const float *)src->ptr + src_off;
    if (wide) {
        segs s4 = s;
        for (uint32_t k = 0; k < nseg; k++) { s4.src[k] /= 4; s4.dst[k] /= 4; s4.len[k] /= 4; }
        launch(push_rows<float4>, blocks, 256, 0, (const float4 *)sp, src_stride / 4, (float4 *)dl, (float4 *)dp,
               dst_stride / 4, rows, s4, per_row / 4, g_done(t), last, flag, seq);
    } else {
        launch(push_rows<float>, blocks, 256, 0, sp, src_stride, dl, dp, dst_stride, rows, s, per_row,
               g_done(t), last, flag, seq);
    }
    if (!cuda_ok(cudaGetLastError(), "full TP push")) return 0;
    if (posts) {
        g_done_n(t) = last;
        g_post[t][slot] = seq;
        if (g_stats_on && dp) { g_host_bytes[t] += (uint64_t)rows * per_row * 4u; g_host_pushes[t]++; }
    }
    return 1;
}

/* this card's slots of part [T][stride][E] (sel_loc >= 0) into the other card's part_in, and the shared expert's
 * output [T][E] (sh, from its owner; NULL on the other card) into the other card's shared tensor; then post */
extern "C" int ds4_gpu_ftp_push_moe(uint32_t slot, const ds4_gpu_tensor *part, ds4_gpu_tensor *peer_part_in,
        const ds4_gpu_tensor *sel_loc, int32_t e0, int32_t e1, uint32_t T, uint32_t NS, uint32_t stride, uint32_t E,
        uint32_t c0, uint32_t cn, const ds4_gpu_tensor *sh, ds4_gpu_tensor *peer_sh) {
    using namespace qwen4_ftp;
    if (!ready() || slot >= SLOTS || !T || !NS || stride < NS || E % 4 || c0 % 4 || cn % 4 || !cn || c0 + cn > E ||
        ds4_gpu_ftp_failed() ||
        !tensor(part, (uint64_t)T * stride * E * 4) || !tensor(peer_part_in, (uint64_t)T * stride * E * 4) ||
        !tensor(sel_loc, (uint64_t)T * NS * 4) ||
        (sh && (!tensor(sh, (uint64_t)T * E * 4) || !tensor(peer_sh, (uint64_t)T * E * 4)))) return 0;
    const int t = g_stream_tier;
    const uint32_t blocks = T * NS + (sh ? T : 0u);
    const uint32_t last = g_done_n(t) + blocks, seq = g_post[t][slot] + 1u;
    launch(push_moe, blocks, 128, 0, (const float4 *)part->ptr, (float4 *)peer_part_in->ptr, (const int *)sel_loc->ptr,
           make_int2(e0, e1), T, NS, stride, E / 4, c0 / 4, cn / 4, sh ? (const float4 *)sh->ptr : (const float4 *)NULL,
           sh ? (float4 *)peer_sh->ptr : (float4 *)NULL, g_done(t), last, g_inbox[1 - t] + slot, seq,
           g_stats_on ? g_stats[t] : (unsigned long long *)NULL);
    if (!cuda_ok(cudaGetLastError(), "full TP expert push")) return 0;
    g_done_n(t) = last;
    g_post[t][slot] = seq;
    if (g_stats_on) g_host_pushes[t]++;
    return 1;
}

extern "C" int ds4_gpu_ftp_remap(ds4_gpu_tensor *sel, const ds4_gpu_tensor *virt, uint32_t virt_off, uint32_t n) {
    using namespace qwen4_ftp;
    if (!n || !tensor(sel, (uint64_t)n * 4) || !virt || !tensor(virt, ((uint64_t)virt_off + 1) * 4)) return 0;
    launch(remap, (n + 255) / 256, 256, 0, (int *)sel->ptr, (const int *)virt->ptr + virt_off, n);
    return launched();
}

extern "C" int ds4_gpu_ftp_localize(ds4_gpu_tensor *out, const ds4_gpu_tensor *sel, uint32_t n, uint32_t e0, uint32_t e1) {
    using namespace qwen4_ftp;
    if (!n || !tensor(out, (uint64_t)n * 4) || !tensor(sel, (uint64_t)n * 4) || e1 <= e0) return 0;
    launch(localize, (n + 255) / 256, 256, 0, (int *)out->ptr, (const int *)sel->ptr, n, e0, e1);
    return launched();
}

/* slot < SLOTS: the wait for the other card's post of `slot` is taken by the sum's blocks at their start (no wait kernel);
 * slot2 < SLOTS: a second one (the shared expert's rows, sent apart) */
extern "C" int ds4_gpu_ftp_moe_reduce(uint32_t slot, uint32_t slot2, ds4_gpu_tensor *out, ds4_gpu_tensor *R, const ds4_gpu_tensor *inj,
        const ds4_gpu_tensor *part, const ds4_gpu_tensor *part_in, const ds4_gpu_tensor *sel_loc, int32_t e0, int32_t e1,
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
    hold hd2 = {};
    if (slot2 < SLOTS) {
        if (!ready() || ds4_gpu_ftp_failed()) return 0;
        const int t = g_stream_tier;
        hd2.flag = g_inbox[t] + slot2;
        hd2.seq = ++g_wait[t][slot2];
        hd2.dead = g_dead;
        hd2.limit_ns = (uint64_t)(g_wait_limit_s * 1e9);
    }
    if (!T || !NS || !D || stride < NS || hc > 4 || !hc || (sg && !sh) ||
        !tensor(out, (uint64_t)T * D * 4) || !tensor(part, (uint64_t)T * stride * D * 4) ||
        !tensor(part_in, (uint64_t)T * stride * D * 4) || !tensor(sel_loc, (uint64_t)T * NS * 4) ||
        !tensor(weights, (uint64_t)T * NS * 4) || (sg && !tensor(sg, (uint64_t)T * 4)) ||
        (sh && !tensor(sh, (uint64_t)T * D * 4)) ||
        !tensor(R, (uint64_t)T * hc * D * 4) || !tensor(inj, (uint64_t)T * hc * hc * 8 * 4)) return 0;
    launch(moe_reduce2, dim3((D + 255) / 256, T), 256, 0, (float *)out->ptr, (float *)R->ptr, (const float *)inj->ptr,
           (const float *)part->ptr, (const float *)part_in->ptr, (const int *)sel_loc->ptr, make_int2(e0, e1),
           (const float *)weights->ptr, sg ? (const float *)sg->ptr : nullptr, sh ? (const float *)sh->ptr : nullptr,
           NS, stride, D, hc, hd, hd2);
    return launched();
}

/* 1: moe_push_reduce's grid for T rows of width D fits on the card at once */
extern "C" int ds4_gpu_ftp_fused_fits(uint32_t T, uint32_t D) {
    static int max_blocks = -1;
    if (max_blocks < 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess) { (void)cudaGetLastError(); sms = 0; }
        const char *e = getenv("DS4_QWEN4_FTP_FUSED_BLOCKS");
        /* one block an SM at most: the previous kernel always completes, so each SM then holds such a block (which
         * takes 256 threads and no shared memory beyond 16 bytes) */
        max_blocks = e ? atoi(e) : sms;
    }
    return T && (int64_t)((D + 255) / 256) * T <= max_blocks;
}

/* push_moe then moe_reduce (with its second wait, slot2) as one kernel (moe_push_reduce): posts `slot` on the other
 * card, waits for its post of `slot`. Returns -1 without a launch when the grid is too wide for every block to be
 * resident (the caller then takes the two kernels). */
extern "C" int ds4_gpu_ftp_moe_push_reduce(uint32_t slot, uint32_t slot2, ds4_gpu_tensor *out, ds4_gpu_tensor *R,
        const ds4_gpu_tensor *inj, const ds4_gpu_tensor *part, ds4_gpu_tensor *peer_part_in,
        const ds4_gpu_tensor *part_in, const ds4_gpu_tensor *sel, int32_t e0, int32_t e1,
        const ds4_gpu_tensor *weights, const ds4_gpu_tensor *sg, const ds4_gpu_tensor *sh, ds4_gpu_tensor *peer_sh,
        uint32_t T, uint32_t NS, uint32_t stride, uint32_t D, uint32_t hc) {
    using namespace qwen4_ftp;
    const dim3 grid((D + 255) / 256, T);
    if (!ds4_gpu_ftp_fused_fits(T, D)) return -1;
    if (!ready() || slot >= SLOTS || ds4_gpu_ftp_failed() || !NS || !D || stride < NS || hc > 4 || !hc ||
        (sg && !sh) || (peer_sh && !sh) ||
        !tensor(out, (uint64_t)T * D * 4) || !tensor(part, (uint64_t)T * stride * D * 4) ||
        !tensor(peer_part_in, (uint64_t)T * stride * D * 4) ||
        !tensor(part_in, (uint64_t)T * stride * D * 4) || !tensor(sel, (uint64_t)T * NS * 4) ||
        !tensor(weights, (uint64_t)T * NS * 4) || (sg && !tensor(sg, (uint64_t)T * 4)) ||
        (sh && !tensor(sh, (uint64_t)T * D * 4)) || (peer_sh && !tensor(peer_sh, (uint64_t)T * D * 4)) ||
        !tensor(R, (uint64_t)T * hc * D * 4) || !tensor(inj, (uint64_t)T * hc * hc * 8 * 4)) return 0;
    const int t = g_stream_tier;
    hold hd = {}, hd2 = {};
    hd.flag = g_inbox[t] + slot;
    hd.seq = ++g_wait[t][slot];
    hd.dead = g_dead;
    hd.limit_ns = (uint64_t)(g_wait_limit_s * 1e9);
    hd.stats = g_stats_on ? g_stats[t] : (unsigned long long *)NULL;
    if (slot2 < SLOTS) {
        hd2.flag = g_inbox[t] + slot2;
        hd2.seq = ++g_wait[t][slot2];
        hd2.dead = g_dead;
        hd2.limit_ns = hd.limit_ns;
    }
    const uint32_t last = g_done_n(t) + grid.x * grid.y, seq = g_post[t][slot] + 1u;
    launch(moe_push_reduce, grid, 256, 0, (float *)out->ptr, (float *)R->ptr, (const float *)inj->ptr,
           (const float *)part->ptr, (float *)peer_part_in->ptr, (const float *)part_in->ptr, (const int *)sel->ptr,
           make_int2(e0, e1), (const float *)weights->ptr, sg ? (const float *)sg->ptr : nullptr,
           sh ? (const float *)sh->ptr : nullptr, peer_sh ? (float *)peer_sh->ptr : nullptr, NS, stride, D, hc,
           g_done(t), last, g_inbox[1 - t] + slot, seq, g_stats_on ? g_stats[t] : (unsigned long long *)NULL, hd, hd2);
    if (!cuda_ok(cudaGetLastError(), "full TP experts' hand-over and sum")) return 0;
    g_done_n(t) = last;
    g_post[t][slot] = seq;
    if (g_stats_on) g_host_pushes[t]++;
    return 1;
}

namespace qwen4_ftp {
/* a post of `slot` on the other card once this card's work queued so far is done */
__global__ void post_only(uint32_t *done, uint32_t last, uint32_t *flag, uint32_t seq) {
    pdl_enter();
    post(done, last, flag, seq);
}
}

/* this card's own inbox: `slot` reaches seq once the work queued before on this stream is done (a side stream tells
 * the main stream of the same card, which holds for it as for the other card's posts) */
namespace qwen4_ftp {
__global__ void post_self(uint32_t *flag, uint32_t seq) {
    pdl_enter();
    __threadfence();
    *(volatile uint32_t *)flag = seq;
    __threadfence();
}
}

static uint32_t g_self_post[2][64];   /* host, card t's thread only: the last counter t posted to its own slot */

extern "C" int ds4_gpu_ftp_post_self(uint32_t slot) {
    using namespace qwen4_ftp;
    if (!ready() || slot >= SLOTS || ds4_gpu_ftp_failed()) return 0;
    const int t = g_stream_tier;
    const uint32_t seq = ++g_self_post[t][slot];
    launch(post_self, 1, 1, 0, g_inbox[t] + slot, seq);
    return cuda_ok(cudaGetLastError(), "full TP post to this card");
}

extern "C" int ds4_gpu_ftp_post(uint32_t slot) {
    using namespace qwen4_ftp;
    if (!ready() || slot >= SLOTS || ds4_gpu_ftp_failed()) return 0;
    const int t = g_stream_tier;
    const uint32_t last = g_done_n(t) + 1u, seq = g_post[t][slot] + 1u;
    launch(post_only, 1, 32, 0, g_done(t), last, g_inbox[1 - t] + slot, seq);
    if (!cuda_ok(cudaGetLastError(), "full TP post")) return 0;
    g_done_n(t) = last;
    g_post[t][slot] = seq;
    return 1;
}

/* the next expert down projection of a prompt chunk on this thread also writes its columns [c0, c1) to peer (the
 * other card's copy, same layout); _end: 1 when it did (else the caller sends them) */
extern "C" int ds4_gpu_ftp_mm_peer_begin(ds4_gpu_tensor *peer, uint32_t c0, uint32_t c1) {
    using namespace qwen4_ftp;
    if (!peer || c1 <= c0) return 0;
    t_mm_peer.p = (float *)peer->ptr;
    t_mm_peer.c0 = c0;
    t_mm_peer.c1 = c1;
    t_mm_peer_used = false;
    return 1;
}

extern "C" int ds4_gpu_ftp_mm_peer_end(void) {
    using namespace qwen4_ftp;
    const int used = t_mm_peer_used;
    t_mm_peer = mm_peer{};
    t_mm_peer_used = false;
    return used;
}

namespace qwen4_ftp {
/* swiglu_kernel's product (no clamp, weight 1) of this card's columns [f0, f0 + fn) of [T][F] gate and up, into mid on
 * both cards, then post */
__global__ void swiglu_push(const float *gate, const float *up, float *mid, float *peer_mid, unsigned T, unsigned F,
                            unsigned f0, unsigned fn, uint32_t *done, uint32_t last, uint32_t *flag, uint32_t seq) {
    pdl_enter();
    const uint64_t n = (uint64_t)T * fn, step = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
        const uint64_t t = i / fn, j = (t * F) + f0 + (i - t * fn);
        const float g = gate[j], u = up[j], weight = 1.0f;
        const float s = g / (1.0f + expf(-g));
        const float v = s * u * weight;
        mid[j] = v;
        peer_mid[j] = v;
    }
    post(done, last, flag, seq);
}
}

extern "C" int ds4_gpu_ftp_swiglu_push(uint32_t slot, const ds4_gpu_tensor *gate, const ds4_gpu_tensor *up,
        ds4_gpu_tensor *mid, ds4_gpu_tensor *peer_mid, uint32_t T, uint32_t F, uint32_t f0, uint32_t fn) {
    using namespace qwen4_ftp;
    if (!ready() || slot >= SLOTS || ds4_gpu_ftp_failed() || !T || !fn || f0 + fn > F ||
        !tensor(gate, (uint64_t)T * F * 4) || !tensor(up, (uint64_t)T * F * 4) || !tensor(mid, (uint64_t)T * F * 4) ||
        !tensor(peer_mid, (uint64_t)T * F * 4)) return 0;
    const int t = g_stream_tier;
    const uint64_t n = (uint64_t)T * fn;
    const uint32_t blocks = (uint32_t)std::min<uint64_t>((n + 255) / 256, 1024);
    const uint32_t last = g_done_n(t) + blocks, seq = g_post[t][slot] + 1u;
    launch(swiglu_push, blocks, 256, 0, (const float *)gate->ptr, (const float *)up->ptr, (float *)mid->ptr,
           (float *)peer_mid->ptr, T, F, f0, fn, g_done(t), last, g_inbox[1 - t] + slot, seq);
    if (!cuda_ok(cudaGetLastError(), "full TP shared expert hand-over")) return 0;
    g_done_n(t) = last;
    g_post[t][slot] = seq;
    if (g_stats_on) { g_host_bytes[t] += n * 4u; g_host_pushes[t]++; }
    return 1;
}

/* the experts' sum of elements [d0, d0 + dn) on this card (moe_reduce_half), waiting for `slot` (the other card's
 * rows), its values also into the other card's out, posted on `post_slot` */
extern "C" int ds4_gpu_ftp_moe_reduce_half(uint32_t slot, uint32_t post_slot, ds4_gpu_tensor *out,
        ds4_gpu_tensor *peer_out, ds4_gpu_tensor *R, const ds4_gpu_tensor *inj, const ds4_gpu_tensor *part,
        const ds4_gpu_tensor *part_in, const ds4_gpu_tensor *sel, int32_t e0, int32_t e1,
        const ds4_gpu_tensor *weights, const ds4_gpu_tensor *sg, const ds4_gpu_tensor *sh,
        uint32_t T, uint32_t NS, uint32_t stride, uint32_t D, uint32_t d0, uint32_t dn, uint32_t hc) {
    using namespace qwen4_ftp;
    if (!ready() || slot >= SLOTS || post_slot >= SLOTS || ds4_gpu_ftp_failed() || !T || !NS || !D || !dn ||
        d0 + dn > D || stride < NS || hc > 4 || !hc || (sg && !sh) ||
        !tensor(out, (uint64_t)T * D * 4) || !tensor(peer_out, (uint64_t)T * D * 4) ||
        !tensor(part, (uint64_t)T * stride * D * 4) ||
        !tensor(part_in, (uint64_t)T * stride * D * 4) || !tensor(sel, (uint64_t)T * NS * 4) ||
        !tensor(weights, (uint64_t)T * NS * 4) || (sg && !tensor(sg, (uint64_t)T * 4)) ||
        (sh && !tensor(sh, (uint64_t)T * D * 4)) ||
        !tensor(R, (uint64_t)T * hc * D * 4) || !tensor(inj, (uint64_t)T * hc * hc * 8 * 4)) return 0;
    const int t = g_stream_tier;
    hold hd = {};
    hd.flag = g_inbox[t] + slot;
    hd.seq = ++g_wait[t][slot];
    hd.dead = g_dead;
    hd.limit_ns = (uint64_t)(g_wait_limit_s * 1e9);
    hd.stats = g_stats_on ? g_stats[t] : (unsigned long long *)NULL;
    const dim3 grid((dn + 255) / 256, T);
    const uint32_t last = g_done_n(t) + grid.x * grid.y, seq = g_post[t][post_slot] + 1u;
    launch(moe_reduce_half, grid, 256, 0, (float *)out->ptr, (float *)peer_out->ptr, (float *)R->ptr,
           (const float *)inj->ptr, (const float *)part->ptr, (const float *)part_in->ptr, (const int *)sel->ptr,
           make_int2(e0, e1), (const float *)weights->ptr, sg ? (const float *)sg->ptr : nullptr,
           sh ? (const float *)sh->ptr : nullptr, NS, stride, D, d0, dn, hc, hd, g_done(t), last,
           g_inbox[1 - t] + post_slot, seq);
    if (!cuda_ok(cudaGetLastError(), "full TP experts' sum by elements")) return 0;
    g_done_n(t) = last;
    g_post[t][post_slot] = seq;
    if (g_stats_on) { g_host_bytes[t] += (uint64_t)T * dn * 4u; g_host_pushes[t]++; }
    return 1;
}

/* the other card's elements [d0, d0 + dn) of the experts' sum into this card's R, once its post of `slot` is in */
extern "C" int ds4_gpu_ftp_moe_combine(uint32_t slot, ds4_gpu_tensor *R, const ds4_gpu_tensor *inj,
        const ds4_gpu_tensor *out, uint32_t T, uint32_t D, uint32_t d0, uint32_t dn, uint32_t hc) {
    using namespace qwen4_ftp;
    if (!ready() || slot >= SLOTS || ds4_gpu_ftp_failed() || !T || !D || !dn || d0 + dn > D || hc > 4 || !hc ||
        !tensor(out, (uint64_t)T * D * 4) || !tensor(R, (uint64_t)T * hc * D * 4) ||
        !tensor(inj, (uint64_t)T * hc * hc * 8 * 4)) return 0;
    const int t = g_stream_tier;
    hold hd = {};
    hd.flag = g_inbox[t] + slot;
    hd.seq = ++g_wait[t][slot];
    hd.dead = g_dead;
    hd.limit_ns = (uint64_t)(g_wait_limit_s * 1e9);
    hd.stats = g_stats_on ? g_stats[t] : (unsigned long long *)NULL;
    launch(moe_combine, dim3((dn + 255) / 256, T), 256, 0, (float *)R->ptr, (const float *)inj->ptr,
           (const float *)out->ptr, D, d0, dn, hc, hd);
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
    const uint32_t blocks = H * T, last = g_done_n(t) + blocks, seq = g_post[t][slot] + 1u;
    launch(gdn_out_push, dim3(H, T), 32, 0, (const float *)out->ptr, (const float *)z->ptr, (const float *)w, H, D, eps,
           (float *)full_local->ptr, (float *)full_peer->ptr, VF, KF, nk, k0, g_done(t), last, g_inbox[1 - t] + slot,
           seq);
    if (!cuda_ok(cudaGetLastError(), "full TP GDN output")) return 0;
    g_done_n(t) = last;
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

/* The prompt pass's product of a card's rows of a sharded matrix (the shapes of qwen4_dense_mm's dense_blas path):
 * out [T][ld] at column col receives the card's rows in shard order (segments g0[k] .. g0[k]+len[k]-1 of the whole
 * matrix's M rows, packed at `off`). The whole matrix's tiles are walked as one card walks them, and each tile's rows of
 * this card run alone with the cuBLASLt kernel equal to the tile's cublasGemmEx (lt_algo). Returns -1 without a launch
 * when a tile's shape has no such kernel (the caller then takes the whole-shape path), 0 on error, 1 done. */
namespace qwen4_ftp {
/* dense_part's choice: -1 the whole-shape path, 0 bad arguments, 1 every tile holding rows [g0, g0 + len) has its
 * kernel (lt_algo) */
static int part_ready(uint32_t type, uint32_t T, uint32_t K, uint32_t M, uint32_t nseg, const uint32_t *g0,
                      const uint32_t *len, unsigned *tile_out) {
    const unsigned S = select_rows(T);
    const bool tf32 = !g_quality_mode && !getenv("DS4_CUDA_NO_TF32");
    if (!ready() || !T || !K || !M || !nseg || nseg > SEGS || S < 32 || T < 32 || !g_cublas_ready || type == 0 ||
        (rows_tc_shape(type, S, K) && T <= 32) || ((type == 1 || type == 8) && tf32)) return -1;
    for (uint32_t k = 0; k < nseg; k++) if ((uint64_t)g0[k] + len[k] > M) return 0;
    const unsigned tile = std::min(M, (unsigned)std::max(UINT64_C(1), (UINT64_C(64)*1024*1024)/((uint64_t)K*4)));
    for (unsigned r = 0; r < M; r += tile) {   /* every tile holding these rows needs its kernel first */
        const unsigned n = std::min(tile, M - r);
        bool mine = false;
        for (uint32_t k = 0; k < nseg && !mine; k++) mine = std::max(r, g0[k]) < std::min(r + n, g0[k] + len[k]);
        if (mine && !lt_algo(g_stream_tier, n, T, K)) return -1;
    }
    if (tile_out) *tile_out = tile;
    return 1;
}
}

/* 1: ds4_gpu_ftp_dense_part_tensor runs any rows of a type x (T, K, M) product (both cards choose alike: the same
 * check on the same kind of card) */
extern "C" int ds4_gpu_ftp_part_ok(uint32_t type, uint32_t T, uint32_t K, uint32_t M) {
    const uint32_t g0 = 0, len = M;
    return qwen4_ftp::part_ready(type, T, K, M, 1, &g0, &len, NULL) > 0;
}

extern "C" int ds4_gpu_ftp_dense_part_tensor(ds4_gpu_tensor *out, uint32_t ld, uint32_t col, const ds4_gpu_tensor *x,
        const void *map, uint64_t size, uint64_t off, uint32_t type, uint32_t T, uint32_t K, uint32_t M, uint32_t nseg,
        const uint32_t *g0, const uint32_t *len) {
    using namespace qwen4_ftp;
    unsigned tile = 0;
    const int pr = part_ready(type, T, K, M, nseg, g0, len, &tile);
    if (pr <= 0) return pr;
    if (!tensor(x, (uint64_t)T * K * 4)) return 0;
    const int t = g_stream_tier;
    const uint64_t rb = row_bytes(type, K);
    uint64_t rows_loc = 0;
    for (uint32_t k = 0; k < nseg; k++) rows_loc += len[k];
    if (!rb || col + rows_loc > ld || !tensor(out, ((uint64_t)(T - 1) * ld + col + rows_loc) * 4)) return 0;
    const char *w = weight(map, size, off, rb * rows_loc);
    float *scratch = (float *)tmp_alloc((uint64_t)tile * K * 4, "Qwen dense FP32 tile");
    if (!w || !scratch) return 0;
    float *o = (float *)out->ptr;
    /* DS4_QWEN4_FTP_MERGE=0: a product for each segment's part of a tile */
    static int merge = -1;
    if (merge < 0) { const char *e = getenv("DS4_QWEN4_FTP_MERGE"); merge = !(e && e[0] == '0'); }
    for (unsigned r = 0; r < M; r += tile) {
        const unsigned n = std::min(tile, M - r);
        /* this card's parts of the tile: packed row pp, row of the tile pa, rows pc */
        uint64_t pp[SEGS];
        unsigned pa[SEGS], pc[SEGS], np = 0;
        uint64_t lo = 0;
        for (uint32_t k = 0; k < nseg; lo += len[k], k++) {
            const unsigned a = std::max(r, g0[k]), e = std::min(r + n, g0[k] + len[k]);
            if (a >= e) continue;
            pp[np] = lo + (a - g0[k]);
            pa[np] = a - r;
            pc[np] = e - a;
            np++;
        }
        /* parts that follow each other in the packed shard (and so in the output) are one product when every row keeps
         * its place within a 128-row block of the whole tile's product (the segments start at multiples of the head
         * size): a row's value is the same in either */
        for (unsigned i = 0; i < np;) {
            unsigned j = i, cnt = pc[i];
            while (merge && j + 1 < np && pp[j + 1] == pp[i] + cnt && pa[j + 1] % 128u == (pa[i] + cnt) % 128u) {
                cnt += pc[j + 1];
                j++;
            }
            const char *src = w + pp[i] * rb;
#define QWEN_FTP_UNPACK2(TYPE) case TYPE: launch(unpack<TYPE>, ((uint64_t)cnt*K+255)/256, 256, 0, scratch,src,K,cnt,rb); break
            switch (type) {
            QWEN_FTP_UNPACK2(1); QWEN_FTP_UNPACK2(2); QWEN_FTP_UNPACK2(8); QWEN_FTP_UNPACK2(10);
            QWEN_FTP_UNPACK2(12); QWEN_FTP_UNPACK2(14); QWEN_FTP_UNPACK2(16); QWEN_FTP_UNPACK2(30); QWEN_FTP_UNPACK2(39);
            default: return 0;
            }
#undef QWEN_FTP_UNPACK2
            if (!launched() ||
                !lt_gemm(t, lt_algo(t, n, T, K), cnt, T, K, scratch, (const float *)x->ptr, o + col + pp[i], ld, NULL,
                         NULL)) return 0;
            i = j + 1;
        }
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
    const uint32_t last = g_done_n(t) + T, seq = g_post[t][slot] + 1u;
    launch(argmax_pair, dim3(1, T), 256, 0, (max_pair *)pairs->ptr, (max_pair *)peer_pairs->ptr,
           N ? (const max_pair *)scratch->ptr : (const max_pair *)NULL, (unsigned)blocks, (int)base, t, g_done(t), last,
           g_inbox[1 - t] + slot, seq);
    if (!cuda_ok(cudaGetLastError(), "full TP argmax")) return 0;
    g_done_n(t) = last;
    g_post[t][slot] = seq;
    hold hd = { g_inbox[t] + slot, ++g_wait[t][slot], g_dead, (uint64_t)(g_wait_limit_s * 1e9),
                g_stats_on ? g_stats[t] : (unsigned long long *)NULL };
    launch(argmax_join, (T + 127) / 128, 128, 0, (int *)ids->ptr, (const max_pair *)pairs->ptr, T, (int *)host_out, hd);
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
