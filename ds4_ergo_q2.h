/* ds4_ergo_q2.h: the matrix types of Ergo's experts in the 2-bit variant, on the CPU. Shared by the quantizer
 * (tools/ergo/ergo_quantize.c), the engine without a card (ds4_ergo_cuda_mock.c) and the kernel test
 * (tools/ergo/ergo_q2_test.c); ds4_ergo_cuda.cu has the same arithmetic on a card.
 *
 * An expert is two matrices, up [4096][8192] and down [8192][4096] (rows are outputs), each of one type:
 *
 *   EGT_MXFP4    as released: the codes [n_out][n_in / 2] (two 4-bit E2M1 codes a byte, element 2k in the low half
 *                of byte k), then the scales [n_out][n_in / 32] (one E8M0 byte for 32 elements). ds4_ergo.h.
 *   EGT_IQ2_XXS  GGML's IQ2_XXS: a row is n_in / 256 blocks of 66 bytes: d (float16), then 8 groups of 32
 *                elements, 8 bytes each: four grid indices (bytes 0-3, one for 8 elements each, into the 256 entries
 *                of Q2_IQ2XXS_GRID, whose bytes are the magnitudes 8, 25 or 43 of the 8 elements), and a 32-bit word
 *                (bytes 4-7, little-endian) whose bits 7k..7k+6 index the 8 elements' signs in Q2_KSIGNS (bit j set:
 *                element j negative) and whose bits 28-31 are the group's scale s. Element value:
 *                d * (2 s + 1) / 8 * magnitude * sign.  2.0625 bits a weight.
 *   EGT_Q2_K     GGML's Q2_K: a row is n_in / 256 blocks of 84 bytes: 16 scale bytes (low 4 bits a scale, high 4
 *                bits a minimum, one byte for 16 elements), 64 bytes of 2-bit codes, d and dmin (float16). Element
 *                e of a block: half h = e / 128, j = (e % 128) / 32, l = e % 32; code
 *                q = (qs[32 h + l] >> 2 j) & 3, scale byte sc = scales[e / 16]; value
 *                d * (sc & 15) * q - dmin * (sc >> 4).  2.625 bits a weight.
 *
 * An expert's blob is its up matrix's bytes followed by its down matrix's: for an expert in EGT_MXFP4 that is up
 * codes, up scales, down codes, down scales, exactly the released bytes of that expert, in that order.
 */
#ifndef DS4_ERGO_Q2_H
#define DS4_ERGO_Q2_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif

enum { EGT_MXFP4 = 0, EGT_IQ2_XXS = 1, EGT_Q2_K = 2, EGT_TYPES = 3 };
enum { Q2_IQ2XXS_BLOCK = 66, Q2_Q2K_BLOCK = 84 };

static const char *const EGT_NAME[EGT_TYPES] = {"mxfp4", "iq2_xxs", "q2_k"};

static inline int egt_of_name(const char *s) {
    for (int t = 0; t < EGT_TYPES; t++) if (!strcmp(s, EGT_NAME[t])) return t;
    return -1;
}

/* bytes of a matrix [n_out][n_in] of a type; n_in a multiple of 256 */
static inline size_t egt_bytes(int type, size_t n_out, size_t n_in) {
    if (type == EGT_MXFP4) return n_out * (n_in / 2) + n_out * (n_in / 32);
    return n_out * (n_in / 256) * (type == EGT_IQ2_XXS ? Q2_IQ2XXS_BLOCK : Q2_Q2K_BLOCK);
}
static inline size_t egt_row_bytes(int type, size_t n_in) { return egt_bytes(type, 1, n_in); }

/* The importance file: what the CUDA engine collects with DS4_ERGO_IMATRIX=FILE and the quantizer reads.
 * Little-endian. A header of IMX_HEADER bytes: the 8 bytes "ERGOIMX1", then int32 version (1), first layer with
 * experts (1), layers (64), experts a layer (256), hidden size (8192), an expert's middle (4096); uint64 positions
 * computed; uint64 requests; zeros. Then for every layer 1..63 and expert 0..255, in that order, a record of
 * IMX_RECORD bytes:
 *   uint64  tokens routed to the expert
 *   double  the sum of their route weights
 *   double  0, double 0
 *   float   up[8192]         sum over those tokens of x_i^2, x the experts' input (the FFN-normed stream, as
 *                            rounded to bfloat16): the importance of the up matrix's input columns
 *   float   down[4096]       sum of (w * m_i / rms(y))^2, m the down matrix's input (relu(up x)^2, as rounded),
 *                            w the token's route weight for the expert, y the expert's output before its own
 *                            RMSNorm (rms(y) = sqrt(mean(y_j^2))): the down matrix's input columns weighted by
 *                            what they weigh in the layer's output, since the norm divides by rms(y)
 *   float   down_plain[4096] sum of m_i^2, the same without the weighting
 */
enum { IMX_HEADER = 4096, IMX_UP = 8192, IMX_DOWN = 4096, IMX_FIRST = 1, IMX_LAYERS = 64, IMX_EXPERTS = 256 };
#define IMX_RECORD ((size_t)32 + 4 * ((size_t)IMX_UP + 2 * (size_t)IMX_DOWN))
static inline uint64_t imx_offset(int il, int e) {
    return (uint64_t)IMX_HEADER + ((uint64_t)(il - IMX_FIRST) * IMX_EXPERTS + (uint64_t)e) * IMX_RECORD;
}

/* float16 bits to float32, exactly */
static inline float q2_half(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16, exp = (h >> 10) & 31u, man = h & 1023u;
    uint32_t bits;
    if (exp == 0) {
        if (!man) bits = sign;
        else {                                          /* subnormal: man * 2^-24, exact in float32 */
            float f = (float)man * 5.9604644775390625e-8f;
            memcpy(&bits, &f, 4);
            bits |= sign;
        }
    } else if (exp == 31) bits = sign | 0x7f800000u | (man << 13);
    else bits = sign | ((exp + 112u) << 23) | (man << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static const uint8_t Q2_KSIGNS[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

static const uint64_t Q2_IQ2XXS_GRID[256] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
};

/* ---- one row's values, for the quantizer's error figures (not the order a product adds in) ---- */

static void q2_dequant_row(int type, const uint8_t *row, float *out, size_t n_in) {
    if (type == EGT_IQ2_XXS) {
        for (size_t s = 0; s < n_in / 256; s++) {
            const uint8_t *blk = row + s * Q2_IQ2XXS_BLOCK;
            uint16_t dh;
            memcpy(&dh, blk, 2);
            const float d = q2_half(dh);
            for (int ib = 0; ib < 8; ib++) {
                const uint8_t *g = blk + 2 + 8 * ib;
                uint32_t aux;
                memcpy(&aux, g + 4, 4);
                const float scale = d * (float)(2u * (aux >> 28) + 1u) * 0.125f;
                for (int k = 0; k < 4; k++) {
                    const uint64_t gv = Q2_IQ2XXS_GRID[g[k]];
                    const uint8_t sg = Q2_KSIGNS[(aux >> (7 * k)) & 127u];
                    for (int j = 0; j < 8; j++) {
                        const float mag = (float)((gv >> (8 * j)) & 255u);
                        out[s * 256 + (size_t)ib * 32 + (size_t)k * 8 + (size_t)j] = scale * ((sg >> j) & 1 ? -mag : mag);
                    }
                }
            }
        }
    } else if (type == EGT_Q2_K) {
        for (size_t s = 0; s < n_in / 256; s++) {
            const uint8_t *blk = row + s * Q2_Q2K_BLOCK;
            uint16_t dh, mh;
            memcpy(&dh, blk + 80, 2);
            memcpy(&mh, blk + 82, 2);
            const float d = q2_half(dh), dmin = q2_half(mh);
            for (int e = 0; e < 256; e++) {
                const int h = e / 128, j = (e % 128) / 32, l = e % 32;
                const int q = (blk[16 + 32 * h + l] >> (2 * j)) & 3;
                const uint8_t sc = blk[e / 16];
                out[s * 256 + (size_t)e] = d * (float)(sc & 15) * (float)q - dmin * (float)(sc >> 4);
            }
        }
    } else {                                            /* EGT_MXFP4: codes then scales of this one row are not adjacent */
        (void)row; (void)out; (void)n_in;
    }
}

/* ---- the products in the order of ds4_ergo_cuda.cu's kernels (see the comment at its top) ----
 * A row of n_in elements (a multiple of 1024) is n_in / 32 groups of 32; lane l = 0..31 owns the groups
 * b = 32 c + l, c ascending; q2_lane() is the sum of one lane, q2_row() adds the 32 lanes as the warp's tree. */

static float q2_lane(int type, const uint8_t *row, const float *x, size_t n_in, int lane) {
    float sum = 0.0f;
    for (size_t c = 0; c < n_in / 1024; c++) {
        const size_t b = 32 * c + (size_t)lane;
        const float *xb = x + 32 * b;
        if (type == EGT_IQ2_XXS) {
            const uint8_t *blk = row + (b >> 3) * Q2_IQ2XXS_BLOCK, *g = blk + 2 + 8 * (b & 7);
            uint16_t dh;
            uint32_t aux;
            memcpy(&dh, blk, 2);
            memcpy(&aux, g + 4, 4);
            const float scale = q2_half(dh) * (float)(2u * (aux >> 28) + 1u) * 0.125f;
            float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int k = 0; k < 4; k++) {
                const uint64_t gv = Q2_IQ2XXS_GRID[g[k]];
                const uint8_t sg = Q2_KSIGNS[(aux >> (7 * k)) & 127u];
                for (int j = 0; j < 8; j++) {
                    const float mag = (float)((gv >> (8 * j)) & 255u);
                    a[j & 3] = fmaf((sg >> j) & 1 ? -mag : mag, xb[8 * k + j], a[j & 3]);
                }
            }
            sum = fmaf((a[0] + a[1]) + (a[2] + a[3]), scale, sum);
        } else {
            const uint8_t *blk = row + (b >> 3) * Q2_Q2K_BLOCK;
            const int ci = (int)(b & 7), hf = ci >> 2, j = ci & 3;
            uint16_t dh, mh;
            memcpy(&dh, blk + 80, 2);
            memcpy(&mh, blk + 82, 2);
            const float d = q2_half(dh), dmin = q2_half(mh);
            for (int h = 0; h < 2; h++) {
                const uint8_t sc = blk[8 * hf + 2 * j + h];
                const uint8_t *qs = blk + 16 + 32 * hf + 16 * h;
                float aq[4] = {0.0f, 0.0f, 0.0f, 0.0f}, ax[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int i = 0; i < 16; i++) {
                    const float xv = xb[16 * h + i];
                    aq[i & 3] = fmaf((float)((qs[i] >> (2 * j)) & 3), xv, aq[i & 3]);
                    ax[i & 3] = ax[i & 3] + xv;
                }
                const float sq = (aq[0] + aq[1]) + (aq[2] + aq[3]), sx = (ax[0] + ax[1]) + (ax[2] + ax[3]);
                sum = fmaf(d * (float)(sc & 15), sq, sum);
                sum = fmaf(-(dmin * (float)(sc >> 4)), sx, sum);
            }
        }
    }
    return sum;
}

static float q2_row(int type, const uint8_t *row, const float *x, size_t n_in) {
    float v[32];
    for (int l = 0; l < 32; l++) v[l] = q2_lane(type, row, x, n_in, l);
    for (int step = 16; step; step >>= 1)
        for (int i = 0; i < step; i++) v[i] = v[i] + v[i + step];
    return v[0];
}

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#endif
