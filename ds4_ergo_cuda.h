/* ds4_ergo_cuda.h: what the CUDA engine for Amazon Ergo asks of a card. ds4_ergo_cuda.cu implements it (the
 * kernels and the calls into the CUDA runtime); ds4_ergo_cuda_host.c, plain C like ds4_ergo.h, is the engine.
 *
 * A card has three queues. Work given with eg_put, eg_get, eg_bf16, eg_mxfp4 and eg_transpose_u16 runs in the
 * order it was given, without the caller waiting; eg_wait returns when all of it is done, eg_wait_mark when
 * everything given before the last eg_mark is. The second queue (eg_up_*) carries expert slabs to the card beside
 * that work, the third (eg_down_*) from the card to host memory. Host memory given to eg_put, eg_get, eg_up_* and
 * eg_down_* must come from eg_host_alloc. Every call may be made from any thread; a failure of the CUDA runtime
 * ends the program with its message.
 */
#ifndef DS4_ERGO_CUDA_H
#define DS4_ERGO_CUDA_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct eg_dev eg_dev;

/* kernel flags: round the result to bfloat16; then relu(x)^2, rounded again */
enum { EG_ROUND = 1, EG_RELU2 = 2 };
enum { EG_MAX_TOK = 9 };                    /* vectors or products to a launch: a block of --draft is a token and 8 drafts */
enum { EG_EXPERT_TOK = 16 };                /* vectors one MXFP4 matrix takes in a launch (eg_mxfp4_tok) */

int eg_count(void);
eg_dev *eg_open(int gpu);
const char *eg_name(const eg_dev *d);
void eg_memory(eg_dev *d, size_t *free_bytes, size_t *total_bytes);
void *eg_alloc(eg_dev *d, size_t bytes);                    /* memory on the card; NULL if the card refuses */
void eg_free(eg_dev *d, void *p);
void *eg_host_alloc(size_t bytes);                          /* page-locked host memory, usable with every card */
void eg_host_free(void *p);

void eg_put(eg_dev *d, void *dst, const void *host_src, size_t bytes);
void eg_get(eg_dev *d, void *host_dst, const void *src, size_t bytes);
void eg_mark(eg_dev *d);
void eg_wait_mark(eg_dev *d);
void eg_wait(eg_dev *d);

void eg_up_put(eg_dev *d, void *dst, const void *host_src, size_t bytes);
void eg_up_wait(eg_dev *d);
void eg_down_get(eg_dev *d, void *host_dst, const void *src, size_t bytes);
void eg_down_wait(eg_dev *d);

/* y[t] = W x[t] for n_tok vectors (1 to EG_MAX_TOK): W bfloat16 [n_out][n_in], n_in a multiple of 256; x[t] is
 * x + t * x_stride and y[t] is y + t * y_stride (float32; both strides multiples of 4) */
void eg_bf16(eg_dev *d, const void *w, const float *x, float *y, uint32_t n_out, uint32_t n_in, uint32_t flags,
             int n_tok, uint32_t x_stride, uint32_t y_stride);
/* y[i] = W[i] x[i] for n products of one shape (1 to EG_MAX_TOK) in one launch: W[i] MXFP4, nib[i] [n_out][n_in / 2]
 * (element 2k in the low half of byte k), scale[i] [n_out][n_in / 32]; n_in a multiple of 1024, n_out of 4 */
void eg_mxfp4(eg_dev *d, int n, const void *const *nib, const void *const *scale, const float *const *x,
              float *const *y, uint32_t n_out, uint32_t n_in, uint32_t flags);
/* y[t] = W x[t] for n_tok vectors (1 to EG_EXPERT_TOK) and ONE MXFP4 matrix W (nib, scale as above): the matrix is
 * read once for all of them (a prompt's tokens that share an expert); every row of every vector is summed as
 * eg_mxfp4 sums it */
void eg_mxfp4_tok(eg_dev *d, const void *nib, const void *scale, int n_tok, const float *const *x, float *const *y,
                  uint32_t n_out, uint32_t n_in, uint32_t flags);
/* The 2-bit variant's matrix types (ds4_ergo_q2.h): EGT_IQ2_XXS (GGML's block_iq2_xxs, 66 bytes for 256 elements)
 * and EGT_Q2_K (block_q2_K, 84 bytes). eg_q2: y[i] = W[i] x[i] for n products (1 to EG_MAX_TOK) of one shape and
 * one type, w[i] [n_out] rows of n_in / 256 blocks; eg_q2_tok: y[t] = W x[t] for n_tok vectors (1 to EG_EXPERT_TOK)
 * and one matrix, read once for all of them, each row of each vector summed as eg_q2 sums it. n_in a multiple of
 * 1024, n_out of 4; matrices and vectors on 16 bytes. */
void eg_q2(eg_dev *d, int type, int n, const void *const *w, const float *const *x, float *const *y, uint32_t n_out,
           uint32_t n_in, uint32_t flags);
void eg_q2_tok(eg_dev *d, int type, const void *w, int n_tok, const float *const *x, float *const *y, uint32_t n_out,
               uint32_t n_in, uint32_t flags);
/* Testing only: eg_bf16 with the chunks of 256 inputs added in descending order (DS4_ERGO_BF16_REVERSE=1) */
void eg_bf16_rev(eg_dev *d, const void *w, const float *x, float *y, uint32_t n_out, uint32_t n_in, uint32_t flags,
                 int n_tok, uint32_t x_stride, uint32_t y_stride);
/* The optional 8-bit spine (--spine q8, ds4_ergo_q8.h): y[t] = W x[t] for n_tok vectors (1 to EG_MAX_TOK), W in Q8_0
 * with its planes apart: q [n_out][n_in] int8 codes, scale [n_out][n_in / 32] float16. n_in a multiple of 1024, n_out
 * of 4; q and x on 16 bytes; x[t] = x + t * x_stride, y[t] = y + t * y_stride as for eg_bf16. */
void eg_q8(eg_dev *d, const void *q, const void *scale, const float *x, float *y, uint32_t n_out, uint32_t n_in, uint32_t flags,
           int n_tok, uint32_t x_stride, uint32_t y_stride);
/* dst [rows][n_in], the rows from row0 on of the transpose of src [n_in][n_out], 16-bit elements */
void eg_transpose_u16(eg_dev *d, void *dst, const void *src, uint32_t n_in, uint32_t n_out, uint32_t row0, uint32_t rows);

/* The model's attention over a layer's cached keys and values K, V ([position][8][128] bfloat16), for n_tok tokens at
 * positions pos0 and on, each attending to the positions up to its own (the last `window` of them, or all with
 * window 0). blend 0: every head's scores, q [token][64][128] against the keys, to w [token * 64 + head][stride].
 * blend 1: the values blended with the weights in w, to out [token][64][128], rounded to bfloat16. Both in the order
 * of ds4_ergo.h's attn_heads, to the bit. */
void eg_attn(eg_dev *d, int blend, const void *K, const void *V, const float *q, float *w, float *out, int pos0, int n_tok,
             int window, int stride, float scaling);

/* The drafter's kernels (ds4_ergo_dspark.h; ds4_ergo_cuda.cu says what each computes and in which order).
 * eg_dspark_attention: rows 0..n_rows-1 of a block at positions p.., q [row][64][128], k and v [row][8][128]
 * float32; K and V the layer's context [position][8][128] bfloat16; scores [n_rows * 64][max_keys] is working
 * room; out [row][64][128], rounded to bfloat16.
 * eg_dspark_silu_mul: out = bf16(bf16(silu(gate)) * up) over n values.
 * eg_dspark_step_best: for every 1024 ids of n, the largest bf16(base + bias) and its lowest id, to out[2b], out[2b+1]. */
void eg_dspark_attention(eg_dev *d, const void *K, const void *V, const float *q, const float *k, const float *v,
                         float *scores, float *out, int p, int n_rows, int window, int max_keys);
void eg_dspark_silu_mul(eg_dev *d, const float *gate, const float *up, float *out, uint32_t n);
void eg_dspark_step_best(eg_dev *d, const float *base, const float *bias, float *out, uint32_t n);

#ifdef __cplusplus
}
#endif
#endif
