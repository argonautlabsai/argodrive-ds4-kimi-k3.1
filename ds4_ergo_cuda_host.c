/* ds4_ergo_cuda_host.c: Amazon Ergo on NVIDIA cards (Linux), straight from the released safetensors shards. The
 * port of ds4_ergo_metal.m: the same stages of ds4_ergo.h on the CPU between the matrix products (norms, rotary
 * positions, the attention over the cached keys and values, the router's choice, the experts' combine), the same
 * rounding points, the same cache of experts, the same order of work. The products are ds4_ergo_cuda.cu's two
 * kernels; that file says in which order they add, which is fixed, so that a run can be repeated to the bit.
 *
 * What is different from the Metal engine, because a card's memory is not the host's:
 *
 *   The weights every token needs (39 GiB) are copied to the cards once, at the start, by uncached reads through a
 *   small page-locked buffer; nothing of them stays in host memory. The three matrices of a layer that are stored
 *   input-major (the shared expert's two and the router) are turned on the card as they are loaded: no side file.
 *   The router's 256 sums are a kernel's too (on Metal the CPU adds them).
 *
 *   An expert's slab (34 MiB: up codes 16 MiB, up scales 1 MiB, down codes 16 MiB, down scales 1 MiB) is in a
 *   card's memory. The readers (uncached reads, O_DIRECT) fill a page-locked staging slot of the host and send
 *   every piece on to the slab as soon as it is read; a thread of the card waits for an expert's last piece to be
 *   there and gives the slot back. As on Metal, the shared expert and the experts in memory are computed while the
 *   others are read, and each of those is given to the card as soon as it is in its slab.
 *
 *   Several cards split the LAYERS (--gpu 0,1): each card holds the weights of its own layers and a pool of slabs
 *   for their experts, and the last one the output head. The token's stream is in host memory between the
 *   products, so it passes from one card to the next where the layers do.
 *
 *   Or they split every product's ROWS (--gpu 0,1 --tp, tensor parallel): every card holds the weights every token
 *   needs and computes its share of the rows of each of those products, all cards at the same time; the vector goes
 *   to every card and the rows come back from each. An expert is on ONE card, any of them (a new one goes where
 *   most slabs are free, then to the slab that is given up), and a token's experts run on the cards that hold
 *   them. A row is computed by the same kernel wherever it falls, so --tp prints the same hash as one card.
 *   --tp-dense own: a card holds only the rows it computes (half the weights with two cards: more room for experts).
 *   --tp-experts both, for comparison: every expert on every card, the rows of its two products split as well
 *   (half the experts in memory, and a wait between an expert's two products for its middle to cross the host).
 *
 *   --host-gib G adds a second tier: page-locked host memory for experts that fall out of a card's memory. An
 *   expert that gives up its slab on a card is copied back to a host slab if it is worth more (by the same rule)
 *   than the least of what is there, and comes back from there, without a read, when the router picks it again.
 *
 *   --draft: the model's drafter (Amazon-FMR/Ergo-dspark, ds4_ergo_dspark.h) proposes the next 8 tokens after each
 *   token the model chooses, from the model's own streams after layers 1, 16, 31, 46 and 61, and the model runs
 *   the token and the drafts as one block, a layer at a time as it runs a prompt. Its own choice after each
 *   position decides: the output is exactly the plain run's, tokens and stream hash, and a pass gives one token
 *   more than the drafts it confirms. The drafter (6 GiB) is on the card with more room.
 *
 *   make ds4-ergo-cuda
 *   ./ds4-ergo-cuda MODEL_DIR --ids 4536,7,... [--gen N] [--gpu N | --gpu A,B [--split L | --tp]] [--experts-gib G[,G]]
 *                   [--host-gib G] [--repeat N] [--mirror DIR] [--routes FILE] [--stream] [--dump P] [--check P]
 *                   | --serve [--ctx N]
 *
 * --ids          the prompt's token ids (tools/ergo/ergo_tok.py writes them)
 * --gen N        greedy tokens to generate (default 16; stops at <eos> or <ctrl100>)
 * --gpu N        the card (default 0); --gpu A,B,...: several cards, the layers split between them in this order
 * --split L      with two cards: the first layer of the second card (default 32); with more: L1,L2,...
 * --tp           two cards or more (default --gpu 0,1): the rows of every product split between them instead of the
 *                layers; --tp-dense own: each card holds only its rows of the weights every token needs;
 *                --tp-experts both: every expert on every card
 * --experts-gib  card memory for expert slabs, one figure for every card or one for each (G0,G1); by default what
 *                is free on the card after its weights, less 1.25 GiB
 * --host-gib G   page-locked host memory for experts that fell out of the cards' memory (default 0: none; 26 at most, or
 *                what DS4_ERGO_HOST_MAX_GIB allows)
 * --draft        draft and check in blocks; --drafter FILE: the drafter's model.safetensors (default
 *                MODEL_DIR/../Ergo-dspark/model.safetensors); --draft-max N: at most N drafts a block (default 8);
 *                --draft-n conf: as many as the confidence head and this run's measured pass times make worth while
 *                (default all); --draft-from IDS|FILE with --draft-as oracle|wrong|mixed: for testing, drafts taken
 *                from a plain run's generated tokens instead of the drafter's: as they are (all must be kept), each
 *                made wrong (none may be), or in pass i the first i mod 9 right and the rest wrong
 * --follow IDS|FILE  the tokens another engine generated after the same prompt (the Metal engine's): this engine
 *                chooses every next token itself and prints its choices as always, but goes on with the other
 *                engine's token, and where the two differ a line says how far the other's token was behind this
 *                engine's choice in this engine's sums. Two engines that add in a different order cannot be equal
 *                to the bit; this shows whether a different token was a near tie. Not with --draft or --serve.
 * --pool-save FILE  at the end of the run, and when a signal (INT or TERM) ends it: which experts are in the cards'
 *                memory and in the host tier, with their use counts. --pool-load FILE: before the first request
 *                those experts are read into the cards' memory, the most used first until it is full, and the
 *                use counts go on from the file's (see pool_load).
 * --read-cache G  the first drive's experts are read through the file cache instead of past it, so that the kernel
 *                keeps the pages of what was read last (its own memory, not page-locked): G GiB of them, the
 *                engine tells it to let go of older ones. The run's last lines say how much the cache had.
 * --share-cards  start although another program holds memory on a card (by default the engine refuses: it takes
 *                all the memory that is free)
 * --attn host    the attention over the cached keys and values on the host, as the Metal engine has it, instead
 *                of on a card (the default: the same bits, and the host's time for it grows with the context and
 *                with the tokens of a block)
 * --repeat N     run the same prompt and generation N times; from the second pass on, its experts are in memory
 * --mirror DIR   another copy of the shards on another drive (up to 3): the drives read each layer's experts together
 * --routes FILE  write every token's experts and weights per layer
 * --stream       print each generated id on its own line as soon as it is known
 * --dump P       write P.hidden.f32: for every position its embedding and its stream after each layer
 * --check P      compare the stream after every layer with P.hidden.f32 of a reference run on the same ids
 * --serve        stay up: every line "gen N ids 1,2,3" on standard input is a request (the whole conversation so
 *                far); what an earlier request already computed is kept. --ctx N: positions held (default 4096)
 * --layers N     testing only: the first N layers and then the output head (the shards of the other layers need
 *                not be there); compare with ergo-ref --layers N
 * --spine q8     NOT EXACT, a labelled option, off by default (--spine bf16): the big matrices of the spine (attention,
 *                shared experts, layer 0's MLP, output head) in 8 bits (Q8_0, ds4_ergo_q8.h) from the file
 *                tools/ergo/ergo_spine8.c writes (MODEL_DIR/ergo-spine-q8.bin, or --spine-file F); the card memory
 *                this frees goes to the pool of experts. --spine-keep LIST: these at released precision as well;
 *                --spine-use LIST: only these in 8 bits (groups qkv wo attn sup sdown shared up0 down0 mlp0 head all,
 *                each with an optional :L or :A-B). Without it every result is the released model's, to the bit.
 *
 * Environment: DS4_ERGO_ARGS further arguments (for a program that starts the engine with its own, as
 * tools/ergo/ergo_chat.py --engine does); DS4_ERGO_READERS=N[:N...] reader threads of the first drive and of each
 * further copy (8 alone; 12:8 with a second drive),
 * DS4_ERGO_READ_KB=N[:N...] KiB a read of the first drive and of each further copy asks for (4096:1024),
 * DS4_ERGO_STAGE_SLOTS staging slots (24, 34 MiB each, page-locked), DS4_ERGO_READ_STATS=1 a line on the reads,
 * DS4_ERGO_UPLOAD_WHOLE=1 an expert copied to its card when it is all read instead of piece by piece,
 * DS4_ERGO_CACHE=lru, DS4_ERGO_WAVES=0, DS4_ERGO_PROMPT_BY_TOKEN=1, DS4_ERGO_PROMPT_TOKENS=1..9 (tokens to a launch
 * of a bfloat16 product), DS4_ERGO_PROMPT_EXPERT_TOKENS=1..16 (tokens that share an expert, to a launch), DS4_ERGO_QUIET=1,
 * DS4_ERGO_CHECK_LAYERS=1 as in the Metal engine; DS4_ERGO_MARGINS=1 adds to each position's line the second
 * choice and how far its sum is behind the first's; DS4_ERGO_CPU_STATS=1 ends a run with the host's own time by stage,
 * DS4_ERGO_PROMPT_STATS=1 with where the layer-at-a-time passes spent theirs; DS4_ERGO_ASKS=FILE writes every list
 * of experts asked for (layer, then expert:uses), for replays with other pool sizes (tools/ergo/ergo_pool_sim.py).
 * DS4_ERGO_PROMPT_WINDOW=N: the most
 * tokens such a pass takes through a layer together (4096; each is 0.57 MiB on every card and on the host);
 * DS4_ERGO_PROMPT_AHEAD=N: from N tokens on a pass asks for all of a layer's experts as soon as the layer before
 * is through the cards, before the router has chosen (768; 0 never).
 */
#include "ds4_ergo.h"
#include <pthread.h>
#include <signal.h>
#include <sys/uio.h>
#include "ds4_ergo_cuda.h"
#include "ds4_ergo_dspark.h"
#include "ds4_ergo_q2.h"
#include "ds4_ergo_q8.h"

#define GIB 1073741824.0

enum { F_ROUND = EG_ROUND, F_RELU2 = EG_RELU2 };

/* the scratch slots (float32): page-locked on the host, and the same on every card */
enum {
    S_X = 0,                                /* a product's input */
    S_QKV = S_X + DENSE_FF,
    S_MIX = S_QKV + QKV_OUT,                /* the heads' mixed values */
    S_PROJ = S_MIX + HID,                   /* the attention's or the dense MLP's output */
    S_DMID = S_PROJ + HID,                  /* the dense MLP's middle */
    S_MID = S_DMID + DENSE_FF,              /* the 8 experts' middles */
    S_SMID = S_MID + TOP_K * EXPERT_FF,     /* the shared expert's middle */
    S_Y = S_SMID + SHARED_FF,               /* the 8 experts' outputs */
    S_SH = S_Y + TOP_K * HID,               /* the shared expert's output */
    S_GATE = S_SH + HID,                    /* the router's 256 sums */
    S_LOGITS = S_GATE + N_EXPERT,
    S_TOTAL = S_LOGITS + VOCAB
};

enum {
    EXPERT_BYTES = UP_NIB_BYTES + UP_SCALE_BYTES + DOWN_NIB_BYTES + DOWN_SCALE_BYTES,
    SLABS_PER_CHUNK = 32, MAX_CARDS = 4, MAX_DRIVES = 4,
    MAX_JOBS = 3 * N_EXPERT,                /* a layer's experts on their way in, and up to two for each on their way back to host memory */
    BLOCK = 4096,                           /* uncached reads begin and end on this */
    STAGE_SLACK = 2 * BLOCK,                /* a plane does not begin on a block of its shard: room for both ends */
    STAGE_BYTES = EXPERT_BYTES + 4 * STAGE_SLACK
};
static const size_t PLANE_AT[4] = {0, UP_NIB_BYTES, UP_NIB_BYTES + UP_SCALE_BYTES, UP_NIB_BYTES + UP_SCALE_BYTES + DOWN_NIB_BYTES};
static const size_t PLANE_BYTES[4] = {UP_NIB_BYTES, UP_SCALE_BYTES, DOWN_NIB_BYTES, DOWN_SCALE_BYTES};

/* Where each expert's bytes are and of which types its two matrices are. Released model: four parts (up codes, up
 * scales, down codes, down scales) in the shards, MXFP4, one slab. The 2-bit variant (MODEL_DIR/experts/index.json,
 * tools/ergo/README.md): one to four parts in the files its index names, each matrix of its own type (ds4_ergo_q2.h);
 * the slab holds the parts one after the other, which is the up matrix and then the down matrix. A slab is g_unit
 * bytes: an expert takes one, or two side by side (2 u, 2 u + 1) if it is larger. */
typedef struct { int shard; uint64_t off; uint32_t len; } xpart;
typedef struct { uint8_t up, down, n_parts, units; uint32_t bytes; xpart part[4]; } xdesc;
static xdesc g_x[N_LAYER][N_EXPERT];
static int g_q2;                            /* the model directory is the 2-bit variant's */
static int g_n_model_shards;                /* the shards; the expert files of the index come after them in g_shards */
static size_t g_unit = EXPERT_BYTES;        /* bytes of a slab */
static int g_layer_units[N_LAYER];          /* slabs all of a layer's experts take */
static size_t up_bytes_of(const xdesc *x) { return egt_bytes(x->up, EXPERT_FF, HID); }
static int g_n_layers = N_LAYER;            /* --layers */

/* the matrices every token needs, by kind: a layer's (the first five), layer 0's MLP and the output head */
enum { D_WQKV, D_WO, D_SUP, D_SDOWN, D_GATE, D_UP0, D_DOWN0, D_HEAD, D_KINDS };
_Static_assert((int)D_WQKV == (int)SP_WQKV && (int)D_SUP == (int)SP_SUP && (int)D_GATE == (int)SP_GATE && (int)D_HEAD == (int)SP_HEAD && (int)D_KINDS == (int)SP_KINDS,
               "the spine file's kinds are the engine's");

/* --spine q8 (a labelled NON-EXACT option, off by default; ds4_ergo_q8.h): the matrices of the spine file that are
 * used in 8 bits, by kind and layer (NULL: released bfloat16). Without the switch every entry is NULL and nothing
 * below takes another path than the released model's. */
static const sp_entry *g_sp[D_KINDS][N_LAYER];
static int g_spine;                         /* --spine q8 */
static int g_sp_fd = -1, g_sp_fd_cached = -1;
static uint64_t g_sp_size;

/* a card: the weights of its layers, its scratch, its expert slabs and the threads that fill and empty them */
typedef struct {
    eg_dev *g;
    int id, layer0, layer1;                 /* its layers: layer0 <= il < layer1 */
    uint8_t *dense;                         /* one piece of card memory for the weights every token needs */
    size_t dense_bytes, dense_used;
    uint8_t *w[D_KINDS][N_LAYER];           /* a layer's matrix of a kind, [n_out][n_in] (D_UP0, D_DOWN0, D_HEAD: under layer 0) */
    uint8_t *ws[D_KINDS][N_LAYER];          /* --spine q8: the matrix's float16 scales (w then holds its 8-bit codes); NULL: bfloat16 */
    uint32_t w_row0[D_KINDS][N_LAYER];      /* the first row of it that the card holds (0 unless --tp-dense own) */
    float *S;                               /* the scratch slots */
    float *P;                               /* the prompt's vectors */
    float *B;                               /* --draft, a card with the output head: a block's normed streams and logits */
    uint16_t *AK[N_LAYER], *AV[N_LAYER];    /* --attn card: the keys and values of the layers whose attention is on this card */
    float *AQ, *AW, *AO;                    /* and its working room: a batch's queries, scores or weights, results */
    double load_s;                          /* seconds its weights took to copy */
    uint8_t **chunk;                        /* slabs, SLABS_PER_CHUNK to a piece of card memory */
    int n_slabs, slabs_used;
    int32_t *slab_owner;                    /* layer * N_EXPERT + expert; -1 free */
    uint8_t *slab_units;                    /* of an expert's first slab: its slabs (1 or 2); of the second of two: 0 */
    int n_holes;                            /* free slabs below slabs_used (the 2-bit variant: left by a pair) */
    int *slab_wait;                         /* the job of the list of tick slab_wait_tick that copies the slab's old expert out */
    uint64_t *slab_wait_tick;
    uint64_t *slab_tick;
    int queue[MAX_JOBS], q_head, q_n;       /* jobs all read (or in host memory), waiting for the copy into their slabs */
    int down[MAX_JOBS], d_head, d_n;        /* slabs to copy back to host memory */
    pthread_cond_t q_go, d_go;
} card;
static card g_card[MAX_CARDS];
static int g_n_cards;
static card *g_card_of[N_LAYER], *g_head_card;
static int g_tp;                            /* --tp: every card has every layer and computes its share of each product's rows */
static int g_tp_own;                        /* --tp-dense own: a card holds only the rows it computes */
static int g_tp_both;                       /* --tp-experts both: every expert on every card, its products' rows split as well */

/* Drafting (--draft): after the model has chosen a token, the drafter proposes the next ones and the model runs the
 * token and the drafts as one block; its own choice after each position decides what is kept. */
enum { DRAFT_ROWS = 1 + DS_BLOCK };         /* positions of a block: the token and up to 8 drafts */
static int g_draft;                         /* 0 none; 1 the drafter's drafts; with --draft-from: 2 the given tokens, 3 each made wrong,
                                             * 4 mixed (in pass i the first i mod 9 right, the rest wrong) */
static int g_draft_max = DS_BLOCK;          /* --draft-max */
static int g_draft_by_conf;                 /* --draft-n conf: as many drafts as the confidence head and the measured times say */
static int *g_given, g_n_given;             /* --draft-from: a plain run's generated tokens */
static int *g_follow, g_n_follow;           /* --follow: the tokens another engine generated after the same prompt */
static dspark g_ds;
static float *g_bh;                         /* host, page-locked: a block's normed streams [9][HID], then its logits [9][VOCAB] */
#define BX(t) ((size_t)(t) * HID)
#define BL(t) ((size_t)DRAFT_ROWS * HID + (size_t)(t) * VOCAB)
/* the routers' choices of a block, kept until it is known which positions stay */
typedef struct { int pick[N_LAYER][DRAFT_ROWS][TOP_K]; float weight[N_LAYER][DRAFT_ROWS][TOP_K]; } block_routes;
static float *g_s;                          /* the host's scratch slots */
static float *g_ph;                         /* the host's vectors of the prompt (page-locked, as the scratch slots are) */
static size_t g_locked;                     /* page-locked host memory asked for, bytes */
static double g_t_gpu, g_t_read;

/* The owner's rule for this machine: never more than 32 GiB of page-locked host memory. The host tier is at most
 * g_host_max_gib (26), the engine's page-locked memory in all at most that and 4 GiB. DS4_ERGO_HOST_MAX_GIB=G changes
 * the cap, for a machine (or a test) where more may be locked; the default keeps the rule. */
static double g_host_max_gib = 26.0;
static void *locked_alloc(size_t bytes) {
    if ((double)(g_locked + bytes) > (g_host_max_gib + 4.0) * GIB)
        die("%.1f GiB of page-locked host memory asked for; %.0f is this engine's limit (the host tier's cap %.0f, DS4_ERGO_HOST_MAX_GIB, and 4)",
            (double)(g_locked + bytes) / GIB, g_host_max_gib + 4.0, g_host_max_gib);
    g_locked += bytes;
    return eg_host_alloc(bytes);
}

/* ---- the expert cache ---- */

static int32_t g_slab_of[N_LAYER][N_EXPERT];                    /* slab + 1 on its card; 0: the expert is not in a card's memory */
static uint8_t g_slab_card[N_LAYER][N_EXPERT];                  /* which card: the layer's own, or with --tp any */
static uint64_t g_tick;
static FILE *g_asks;                                            /* DS4_ERGO_ASKS=FILE: every list of experts asked for, for replays */
static const model *g_model;                                    /* for what must find an expert's place in the shards by itself */
static int *g_fd_on[MAX_DRIVES];                                /* [shard], opened for uncached reads; -1: that copy lacks the shard */
static int *g_fd_cached;                                        /* [shard] of the first drive, through the file cache: only if an uncached read fails */
/* --read-cache G: the first drive's experts are read through the file cache, so that the kernel keeps their pages
 * (not page-locked, given up by it under pressure); the engine asks it to let go of all but the G GiB read last. */
static double g_cache_gib;
static uint64_t g_cache_hit_bytes, g_cache_miss_bytes;          /* bytes the cache had; bytes that came from the drive */
typedef struct { int il, e; uint32_t seq; } cache_entry;
static cache_entry *g_cache_ring;                               /* the experts read through the cache, oldest first */
static size_t g_cache_head, g_cache_n, g_cache_cap;
static uint32_t g_cache_seq[N_LAYER][N_EXPERT];                 /* the number of an expert's last read through the cache */
static int g_n_drives = 1;
static int g_drive_lost[MAX_DRIVES];                            /* a copy failed a read: the first drive serves its part from then on */
static uint64_t g_bytes_from[MAX_DRIVES];
static uint64_t g_hits, g_misses, g_evictions, g_bytes_read;
static uint32_t g_uses[N_LAYER][N_EXPERT];                      /* how often each expert was picked, in memory or not */
static int g_cache_lru = -1;                                    /* DS4_ERGO_CACHE=lru: least recently used out, as a comparison */
static uint8_t *g_stage;                                        /* the staging slots */
static int g_n_stage;
static int g_upload_whole;                                      /* DS4_ERGO_UPLOAD_WHOLE=1: an expert goes to its card when it is all read, not piece by piece */

/* The second tier (--host-gib): slabs in page-locked host memory for experts that gave up their slab on a card. A
 * host slab is a card's slab (g_unit bytes): with the 2-bit variant an expert takes one, or an aligned pair (2 u,
 * 2 u + 1) if it is larger, as on the cards; with the released model every expert takes one. */
static uint8_t **g_host_chunk;                                  /* SLABS_PER_CHUNK host slabs to a piece */
static int g_n_host;
static int32_t g_host_of[N_LAYER][N_EXPERT];                    /* its first host slab + 1; 0: not there */
static int32_t *g_host_owner;                                   /* layer * N_EXPERT + expert (on each slab of a pair); -1: free */
static uint8_t *g_host_units;                                   /* of an entry's first slab: its slabs (1 or 2); of the second of two: 0; free: 1 */
static uint64_t *g_host_tick, *g_host_claimed;                  /* the owner's last use; the tick at which the slab last changed hands */
static uint64_t *g_host_wanted;                                 /* the tick of the list that asks for the slab's expert */
static uint64_t g_host_hits, g_host_kept;

/* a read: len bytes at off of a shard to `at` of the job's staging slot; of them, n_copy bytes after the first skip
 * are the expert's, and belong at slab_at of its slab */
typedef struct { int shard, job; off_t off; size_t len, at, skip, n_copy, slab_at; } read_piece;
/* An expert on its way into a slab (J_READ from its shard through a staging slot, J_FROM_HOST from the host slab
 * `stage`), or a slab's bytes on their way back to the host slab `stage` (J_TO_HOST). state: 0 being read, 1 waiting
 * for its copy, 2 done. after, after2: the jobs that must be done first (the slab's old owners on their way out), or -1.
 * cards_left: the cards that have not copied it into their slab yet (one card's, or with --tp-experts both all). */
enum { J_READ, J_FROM_HOST, J_TO_HOST };
typedef struct { card *c; int kind, slab, stage, left, state, after, after2, cards_left, il, e; size_t delta[4], bytes; double t_read, t_ready; } job;

/* Where an expert's way to its products goes (DS4_ERGO_READ_STATS=1 prints it): planning (slabs and victims),
 * waits of the dispatcher on the drive (before the expert's last piece is read) and on the copy to the card (after),
 * and per expert the time from its last piece read to its copy's completion event, and from there to its first
 * launch. With DS4_ERGO_DISPATCH=order the experts are launched in the router's order (as up to 3869108), and the
 * line counts how often a later one was ready while the dispatcher waited for an earlier one. */
static struct {
    uint64_t experts, waits, later_ready, host_victims;
    double plan_s, drive_s, copy_wait_s, copy_s, copy_max, launch_s, launch_max, later_ready_s;
} g_dx;
static int g_dispatch_order = -1;           /* DS4_ERGO_DISPATCH=order: in the router's order; by default as they land */
static int g_host_protect = -1;             /* DS4_ERGO_HOST_PROTECT=0: a list's own host-tier entries may be chosen as victims */

static struct {
    pthread_mutex_t mu;
    pthread_cond_t go, done, one;
    const read_piece *list;
    size_t next, n;                                         /* pieces [next, n) are not taken yet */
    job jobs[MAX_JOBS];
    int n_jobs, n_unready;                                  /* jobs not yet done */
    int job_of[N_EXPERT];                                   /* for each expert given to experts_begin(): its job, -1 if it was in memory */
    int *free_stage, n_free_stage;
    int per_drive[MAX_DRIVES];
    int run[MAX_DRIVES];                                    /* pieces a reader of each drive takes in one read (DS4_ERGO_READ_KB) */
    size_t piece;                                           /* bytes of a piece: the smallest read of any drive */
    int busy;                                               /* readers inside a read */
    double t_last_read;                                     /* when the list's last piece was read */
    double tail_s, in_reads_s, in_copies_s;                 /* from a list's last read to its last expert on a card; the readers' own time in reads and in handing pieces to the cards */
    uint64_t lists;
    double t_give;                                          /* when the list was given */
    /* for the last lines of a run: bytes read and the time from a list given to its last piece read; bytes copied
     * to the cards and back to host memory and the time their threads spent on it */
    double read_bytes, read_s, up_bytes, up_s, down_bytes, down_s;      /* up: the experts that came from host memory */
} g_rd = {.mu = PTHREAD_MUTEX_INITIALIZER, .go = PTHREAD_COND_INITIALIZER, .done = PTHREAD_COND_INITIALIZER, .one = PTHREAD_COND_INITIALIZER};

/* a whole piece from one descriptor; 0 if it could not be read. An uncached read returns short only at the end of
 * the shard, where the piece's last block may reach past it. */
static int read_whole(int fd, const read_piece *r, uint8_t *dst) {
    const uint64_t size = g_shards[r->shard].size;
    const size_t want = (uint64_t)r->off + r->len > size ? (size_t)(size - (uint64_t)r->off) : r->len;
    size_t done = 0;
    while (done < want) {
        const ssize_t n = pread(fd, dst + done, r->len - done, r->off + (off_t)done);
        if (n <= 0) return 0;
        done += (size_t)n;
    }
    return 1;
}

static void read_piece_from(const read_piece *r, uint8_t *dst, int drive) {
    if (g_fd_on[drive][r->shard] < 0 || __atomic_load_n(&g_drive_lost[drive], __ATOMIC_RELAXED)) drive = 0;
    if (g_cache_gib > 0 && drive == 0) {
        /* what the file cache holds comes without waiting (RWF_NOWAIT returns only that); the rest is read into it */
        const uint64_t size = g_shards[r->shard].size;
        const size_t want = (uint64_t)r->off + r->len > size ? (size_t)(size - (uint64_t)r->off) : r->len;
        size_t done = 0, had = 0;
        while (done < want) {
            struct iovec v = {dst + done, want - done};
            const ssize_t n = preadv2(g_fd_cached[r->shard], &v, 1, r->off + (off_t)done, RWF_NOWAIT);
            if (n <= 0) break;
            done += (size_t)n;
        }
        had = done;
        while (done < want) {
            const ssize_t n = pread(g_fd_cached[r->shard], dst + done, want - done, r->off + (off_t)done);
            if (n <= 0) die("reading an expert from %s: %s", g_shards[r->shard].path, strerror(errno));
            done += (size_t)n;
        }
        __atomic_fetch_add(&g_cache_hit_bytes, had, __ATOMIC_RELAXED);
        __atomic_fetch_add(&g_cache_miss_bytes, want - had, __ATOMIC_RELAXED);
        __atomic_fetch_add(&g_bytes_from[0], r->len, __ATOMIC_RELAXED);
        return;
    }
    if (!read_whole(g_fd_on[drive][r->shard], r, dst)) {
        if (drive != 0) {                                   /* that copy went away: the piece again from the first drive */
            if (!__atomic_exchange_n(&g_drive_lost[drive], 1, __ATOMIC_RELAXED))
                fprintf(stderr, "ds4-ergo: copy %d of the shards cannot be read (%s); going on without it\n", drive + 1, strerror(errno));
            drive = 0;
            if (read_whole(g_fd_on[0][r->shard], r, dst)) goto read;
        }
        if (!read_whole(g_fd_cached[r->shard], r, dst)) die("reading an expert from %s: %s", g_shards[r->shard].path, strerror(errno));
    }
read:
    __atomic_fetch_add(&g_bytes_from[drive], r->len, __ATOMIC_RELAXED);
}

static uint8_t *slab_at(const card *c, int slab) {
    return c->chunk[slab / SLABS_PER_CHUNK] + (size_t)(slab % SLABS_PER_CHUNK) * g_unit;
}

static uint8_t *host_at(int slab) {
    return g_host_chunk[slab / SLABS_PER_CHUNK] + (size_t)(slab % SLABS_PER_CHUNK) * g_unit;
}

/* a job that is ready for its copy to the card that takes it, or with --tp-experts both to every card (g_rd.mu held) */
static void job_to_cards(job *j, int index) {
    for (int i = 0; i < g_n_cards; i++) {
        card *c = &g_card[i];
        if (!g_tp_both && c != j->c) continue;
        c->queue[(c->q_head + c->q_n++) % MAX_JOBS] = index;
        pthread_cond_signal(&c->q_go);
    }
}

/* The readers: threads that stay for the run, each belonging to one drive; each takes the next piece off the list
 * when it is free. A job gets its staging slot when its first piece is taken; with no slot free the readers wait
 * for the cards' threads to give one back. */
static void *reader(void *arg) {
    const int drive = (int)(intptr_t)arg;
    pthread_mutex_lock(&g_rd.mu);
    for (;;) {
        while (g_rd.next >= g_rd.n || (g_rd.jobs[g_rd.list[g_rd.next].job].stage < 0 && !g_rd.n_free_stage))
            pthread_cond_wait(&g_rd.go, &g_rd.mu);
        read_piece run = g_rd.list[g_rd.next++];
        const read_piece *r = &run;
        job *j = &g_rd.jobs[r->job];
        int taken = 1;
        /* a drive that reads faster in larger reads takes the pieces that follow, as far as they continue this one
         * (the same plane of the same expert), in one read */
        while (taken < g_rd.run[drive] && g_rd.next < g_rd.n) {
            const read_piece *q = &g_rd.list[g_rd.next];
            if (q->job != run.job || q->shard != run.shard || q->off != run.off + (off_t)run.len || q->at != run.at + run.len) break;
            run.len += q->len;
            run.n_copy += q->n_copy;
            taken++;
            g_rd.next++;
        }
        if (j->stage < 0) j->stage = g_rd.free_stage[--g_rd.n_free_stage];
        uint8_t *dst = g_stage + (size_t)j->stage * STAGE_BYTES + r->at;
        g_rd.busy++;
        pthread_mutex_unlock(&g_rd.mu);
        const double t_read = now_s();
        read_piece_from(r, dst, drive);
        const double t_copy = now_s();
        if (!g_upload_whole) {
            /* The piece goes to the card at once, behind the pieces before it in the card's queue of copies: an
             * expert is in its slab a copy of one piece after its last read, not a copy of the whole expert after
             * it. First the slab's old owner must be out of it (on its way to host memory). */
            if (j->after >= 0) {
                pthread_mutex_lock(&g_rd.mu);
                while (g_rd.jobs[j->after].state != 2 || (j->after2 >= 0 && g_rd.jobs[j->after2].state != 2)) pthread_cond_wait(&g_rd.one, &g_rd.mu);
                pthread_mutex_unlock(&g_rd.mu);
            }
            for (int i = 0; i < g_n_cards; i++)
                if (g_tp_both || &g_card[i] == j->c) eg_up_put(g_card[i].g, slab_at(&g_card[i], j->slab) + r->slab_at, dst + r->skip, r->n_copy);
        }
        const double t_done = now_s();
        pthread_mutex_lock(&g_rd.mu);
        g_rd.read_bytes += (double)r->len;
        g_rd.in_reads_s += t_copy - t_read;
        g_rd.in_copies_s += t_done - t_copy;
        if (--g_rd.busy == 0 && g_rd.next >= g_rd.n) { g_rd.t_last_read = now_s(); g_rd.read_s += g_rd.t_last_read - g_rd.t_give; }
        if ((j->left -= taken) == 0) {
            j->state = 1;
            j->t_read = now_s();
            job_to_cards(j, r->job);
        }
    }
    return NULL;
}

/* a card's thread: copies every job that is all read (or is in host memory) into its slab, once the slab's old
 * owner is out of it, and gives the staging slot back */
static void *uploader(void *arg) {
    card *c = arg;
    pthread_mutex_lock(&g_rd.mu);
    for (;;) {
        while (!c->q_n) pthread_cond_wait(&c->q_go, &g_rd.mu);
        job *j = &g_rd.jobs[c->queue[c->q_head]];
        c->q_head = (c->q_head + 1) % MAX_JOBS;
        c->q_n--;
        while ((j->after >= 0 && g_rd.jobs[j->after].state != 2) || (j->after2 >= 0 && g_rd.jobs[j->after2].state != 2)) pthread_cond_wait(&g_rd.one, &g_rd.mu);
        pthread_mutex_unlock(&g_rd.mu);
        const double t0 = now_s();
        uint8_t *dst = slab_at(c, j->slab);
        if (j->kind == J_FROM_HOST) eg_up_put(c->g, dst, host_at(j->stage), j->bytes);
        else if (g_upload_whole) {
            const uint8_t *src = g_stage + (size_t)j->stage * STAGE_BYTES;
            const xdesc *xd = &g_x[j->il][j->e];
            size_t at = 0;
            for (int p = 0; p < xd->n_parts; p++) {
                eg_up_put(c->g, dst + at, src + at + (size_t)p * STAGE_SLACK + j->delta[p], xd->part[p].len);
                at += xd->part[p].len;
            }
        }
        eg_up_wait(c->g);                                   /* a job that was read: its pieces are in the queue already */
        pthread_mutex_lock(&g_rd.mu);
        if (j->kind == J_FROM_HOST) {
            g_rd.up_bytes += (double)j->bytes;
            g_rd.up_s += now_s() - t0;
        }
        if (--j->cards_left > 0) continue;
        j->state = 2;
        j->t_ready = now_s();
        if (j->kind == J_READ) {
            g_rd.free_stage[g_rd.n_free_stage++] = j->stage;
            pthread_cond_broadcast(&g_rd.go);
        }
        pthread_cond_broadcast(&g_rd.one);
        if (--g_rd.n_unready == 0) {
            if (g_rd.n) { g_rd.tail_s += now_s() - g_rd.t_last_read; g_rd.lists++; }
            pthread_cond_broadcast(&g_rd.done);
        }
    }
    return NULL;
}

/* a card's second thread: copies the slabs that are given up back to host memory (--host-gib) */
static void *downloader(void *arg) {
    card *c = arg;
    pthread_mutex_lock(&g_rd.mu);
    for (;;) {
        while (!c->d_n) pthread_cond_wait(&c->d_go, &g_rd.mu);
        job *j = &g_rd.jobs[c->down[c->d_head]];
        c->d_head = (c->d_head + 1) % MAX_JOBS;
        c->d_n--;
        pthread_mutex_unlock(&g_rd.mu);
        const double t0 = now_s();
        eg_down_get(c->g, host_at(j->stage), slab_at(c, j->slab), j->bytes);
        eg_down_wait(c->g);
        pthread_mutex_lock(&g_rd.mu);
        g_rd.down_bytes += (double)j->bytes;
        g_rd.down_s += now_s() - t0;
        j->state = 2;
        pthread_cond_broadcast(&g_rd.one);
        if (--g_rd.n_unready == 0) pthread_cond_broadcast(&g_rd.done);
    }
    return NULL;
}

static void threads_start(void) {
    pthread_t t;
    for (int d = 0; d < g_n_drives; d++)
        for (int i = 0; i < g_rd.per_drive[d]; i++) {
            if (pthread_create(&t, NULL, reader, (void *)(intptr_t)d) != 0) die("cannot start a reader thread");
            pthread_detach(t);
        }
    for (int i = 0; i < g_n_cards; i++) {
        pthread_cond_init(&g_card[i].q_go, NULL);
        pthread_cond_init(&g_card[i].d_go, NULL);
        if (pthread_create(&t, NULL, uploader, &g_card[i]) != 0) die("cannot start a card's thread");
        pthread_detach(t);
        if (g_n_host && pthread_create(&t, NULL, downloader, &g_card[i]) != 0) die("cannot start a card's thread");
        if (g_n_host) pthread_detach(t);
    }
}

/* which shard a mapped address is in, and where */
static int locate(const uint8_t *p, off_t *off) {
    for (int i = 0; i < g_n_shards; i++)
        if (p >= g_shards[i].map && p < g_shards[i].map + g_shards[i].size) {
            *off = (off_t)(p - g_shards[i].map);
            return i;
        }
    die("a tensor's address is in no shard");
    return -1;
}

/* ---- where the experts are: the released shards, or the 2-bit variant's index ----
 *
 * MODEL_DIR/experts/index.json (tools/ergo/README.md, "The 2-bit variant", says it in full): an object with
 * "format": "ergo-argodrive-experts", "version": 1, "files": [names, relative to the index's directory], and
 * "experts": [one object for every expert of layers 1-63: "layer", "expert", "up" and "down" (the matrices' types:
 * "mxfp4", "iq2_xxs" or "q2_k"), "parts": [[file, offset, bytes], ...] (one to four ranges whose bytes, one after
 * the other, are the expert's up matrix and then its down matrix)]; other keys are not read. */
static int64_t ix_int(js *s) {
    js_ws(s);
    char *endp;
    const long long v = strtoll(s->p, &endp, 10);
    if (endp == s->p) die("experts/index.json: a number was expected at \"%.30s\"", s->p);
    s->p = endp;
    return v;
}
static int ix_more(js *s, char close) {                 /* after an element: 1 if another follows, 0 at the end */
    js_ws(s);
    if (s->p < s->end && *s->p == ',') { s->p++; return 1; }
    js_expect(s, close);
    return 0;
}
static int ix_empty(js *s, char close) {                /* an empty list or object: consumes it */
    js_ws(s);
    if (s->p < s->end && *s->p == close) { s->p++; return 1; }
    return 0;
}

static void experts_setup(const model *m, const char *dir) {
    g_n_model_shards = g_n_shards;
    for (int il = 0; il < N_LAYER; il++) g_layer_units[il] = 0;
    if (!g_q2) {                                        /* the released shards: four planes, MXFP4, one slab each */
        for (int il = 1; il < g_n_layers; il++) {
            for (int e = 0; e < N_EXPERT; e++) {
                xdesc *x = &g_x[il][e];
                const expert_planes pl = expert_at(&m->layers[il], e);
                const uint8_t *src[4] = {pl.up_nib, pl.up_scale, pl.down_nib, pl.down_scale};
                x->up = x->down = EGT_MXFP4;
                x->n_parts = 4;
                x->units = 1;
                x->bytes = EXPERT_BYTES;
                for (int p = 0; p < 4; p++) {
                    off_t off;
                    x->part[p].shard = locate(src[p], &off);
                    x->part[p].off = (uint64_t)off;
                    x->part[p].len = (uint32_t)PLANE_BYTES[p];
                }
            }
            g_layer_units[il] = N_EXPERT;
        }
        g_unit = EXPERT_BYTES;
        return;
    }
    char path[1400];
    snprintf(path, sizeof(path), "%s/experts/index.json", dir);
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot read %s: %s", path, strerror(errno));
    fseek(f, 0, SEEK_END);
    const long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *text = xmalloc((size_t)len + 1);
    if (fread(text, 1, (size_t)len, f) != (size_t)len) die("cannot read %s", path);
    fclose(f);
    text[len] = 0;
    char (*files)[600] = NULL;
    int n_files = 0, cap_files = 0, ok_format = 0;
    static uint8_t seen[N_LAYER][N_EXPERT];
    static int16_t file_of[N_LAYER][N_EXPERT][4];
    js s = {text, text + len};
    js_expect(&s, '{');
    if (!ix_empty(&s, '}')) for (;;) {
        char key[64];
        js_string(&s, key, sizeof(key));
        js_expect(&s, ':');
        if (!strcmp(key, "format")) {
            char v[64];
            js_string(&s, v, sizeof(v));
            ok_format |= !strcmp(v, "ergo-argodrive-experts");
        } else if (!strcmp(key, "version")) {
            if (ix_int(&s) != 1) die("%s: version is not 1", path);
            ok_format |= 2;
        } else if (!strcmp(key, "files")) {
            js_expect(&s, '[');
            if (!ix_empty(&s, ']')) do {
                if (n_files == cap_files) { cap_files = cap_files ? 2 * cap_files : 64; files = realloc(files, (size_t)cap_files * sizeof(*files)); if (!files) die("out of memory"); }
                js_string(&s, files[n_files++], sizeof(files[0]));
            } while (ix_more(&s, ']'));
        } else if (!strcmp(key, "experts")) {
            js_expect(&s, '[');
            if (!ix_empty(&s, ']')) do {
                int il = -1, e = -1, up = -1, down = -1, n_parts = 0;
                int64_t part[4][3];
                js_expect(&s, '{');
                if (!ix_empty(&s, '}')) for (;;) {
                    char k2[32];
                    js_string(&s, k2, sizeof(k2));
                    js_expect(&s, ':');
                    if (!strcmp(k2, "layer")) il = (int)ix_int(&s);
                    else if (!strcmp(k2, "expert")) e = (int)ix_int(&s);
                    else if (!strcmp(k2, "up") || !strcmp(k2, "down")) {
                        char v[32];
                        js_string(&s, v, sizeof(v));
                        if (k2[0] == 'u') up = egt_of_name(v); else down = egt_of_name(v);
                    } else if (!strcmp(k2, "parts")) {
                        js_expect(&s, '[');
                        if (!ix_empty(&s, ']')) do {
                            if (n_parts == 4) die("%s: an expert has more than 4 parts", path);
                            js_expect(&s, '[');
                            part[n_parts][0] = ix_int(&s);
                            js_expect(&s, ',');
                            part[n_parts][1] = ix_int(&s);
                            js_expect(&s, ',');
                            part[n_parts][2] = ix_int(&s);
                            js_expect(&s, ']');
                            n_parts++;
                        } while (ix_more(&s, ']'));
                    } else js_skip(&s);
                    if (!ix_more(&s, '}')) break;
                }
                if (il < 1 || il >= N_LAYER || e < 0 || e >= N_EXPERT || up < 0 || down < 0 || !n_parts)
                    die("%s: an expert entry lacks a layer (1-63), an expert (0-255), a type (mxfp4, iq2_xxs, q2_k) or its parts", path);
                if (seen[il][e]++) die("%s: layer %d expert %d is there twice", path, il, e);
                xdesc *x = &g_x[il][e];
                x->up = (uint8_t)up;
                x->down = (uint8_t)down;
                x->n_parts = (uint8_t)n_parts;
                uint64_t total = 0;
                for (int p = 0; p < n_parts; p++) {
                    if (part[p][0] < 0 || part[p][1] < 0 || part[p][2] <= 0 || part[p][2] > ((int64_t)1 << 31)) die("%s: layer %d expert %d: a part is out of range", path, il, e);
                    file_of[il][e][p] = (int16_t)part[p][0];
                    x->part[p].off = (uint64_t)part[p][1];
                    x->part[p].len = (uint32_t)part[p][2];
                    total += (uint64_t)part[p][2];
                }
                const uint64_t want = egt_bytes(up, EXPERT_FF, HID) + egt_bytes(down, HID, EXPERT_FF);
                if (total != want) die("%s: layer %d expert %d: its parts are %llu bytes, its types %s/%s need %llu", path, il, e,
                                       (unsigned long long)total, EGT_NAME[up], EGT_NAME[down], (unsigned long long)want);
                x->bytes = (uint32_t)total;
            } while (ix_more(&s, ']'));
        } else js_skip(&s);
        if (!ix_more(&s, '}')) break;
    }
    free(text);
    if (ok_format != 3) die("%s is not an index of the format ergo-argodrive-experts, version 1", path);
    /* the files, after the shards in g_shards: the readers and the mirrors treat them as shards */
    g_shards = realloc(g_shards, (size_t)(g_n_shards + n_files) * sizeof(shard));
    if (!g_shards) die("out of memory");
    for (int i = 0; i < n_files; i++) {
        shard *sh = &g_shards[g_n_shards + i];
        if (files[i][0] == '/') snprintf(sh->path, sizeof(sh->path), "%s", files[i]);
        else snprintf(sh->path, sizeof(sh->path), "%s/experts/%s", dir, files[i]);
        const int fd = open(sh->path, O_RDONLY);
        struct stat st;
        if (fd < 0 || fstat(fd, &st) != 0) die("cannot open %s: %s", sh->path, strerror(errno));
        sh->size = (uint64_t)st.st_size;
        void *map = mmap(NULL, (size_t)sh->size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (map == MAP_FAILED) die("cannot map %s: %s", sh->path, strerror(errno));
        close(fd);
        sh->map = map;
        sh->data0 = 0;
    }
    size_t least = 0, most = 0;
    for (int il = 1; il < g_n_layers; il++)
        for (int e = 0; e < N_EXPERT; e++) {
            xdesc *x = &g_x[il][e];
            if (!seen[il][e]) die("%s: layer %d expert %d is missing", path, il, e);
            for (int p = 0; p < x->n_parts; p++) {
                const int fi = file_of[il][e][p];
                if (fi < 0 || fi >= n_files) die("%s: layer %d expert %d names file %d of %d", path, il, e, fi, n_files);
                x->part[p].shard = g_n_shards + fi;
                if (x->part[p].off + x->part[p].len > g_shards[x->part[p].shard].size) die("%s: layer %d expert %d runs past the end of %s", path, il, e, files[fi]);
            }
            if (!least || x->bytes < least) least = x->bytes;
            if (x->bytes > most) most = x->bytes;
        }
    g_n_shards += n_files;
    free(files);
    /* a slab: the smallest expert, or half the largest if that is more; the larger experts take two */
    g_unit = least > (most + 1) / 2 ? least : (most + 1) / 2;
    g_unit = (g_unit + BLOCK - 1) & ~(size_t)(BLOCK - 1);
    int n_type[EGT_TYPES][EGT_TYPES] = {{0}};
    double bytes = 0;
    for (int il = 1; il < g_n_layers; il++)
        for (int e = 0; e < N_EXPERT; e++) {
            xdesc *x = &g_x[il][e];
            x->units = x->bytes <= g_unit ? 1 : 2;
            g_layer_units[il] += x->units;
            n_type[x->up][x->down]++;
            bytes += x->bytes;
        }
    fprintf(stderr, "ds4-ergo: the 2-bit variant: %d expert files, %.1f GiB of experts:", n_files, bytes / GIB);
    for (int u = 0; u < EGT_TYPES; u++)
        for (int d = 0; d < EGT_TYPES; d++)
            if (n_type[u][d]) fprintf(stderr, " %d up %s / down %s;", n_type[u][d], EGT_NAME[u], EGT_NAME[d]);
    fprintf(stderr, " a slab %.2f MiB\n", (double)g_unit / 1048576.0);
}

/* --read-cache: expert e of layer il is about to be read through the file cache. It joins the list of what the
 * cache is meant to hold; the experts read longest ago beyond the budget have their pages given back (an expert
 * read again since has a newer entry and keeps them). */
static void cache_note(int il, int e) {
    const size_t budget = (size_t)(g_cache_gib * GIB / (double)g_unit);
    if (!g_cache_ring) {
        g_cache_cap = budget + 2 * N_EXPERT;
        g_cache_ring = xmalloc(g_cache_cap * sizeof(cache_entry));
    }
    while (g_cache_n && (g_cache_n >= budget || g_cache_n == g_cache_cap)) {
        const cache_entry old = g_cache_ring[g_cache_head];
        g_cache_head = (g_cache_head + 1) % g_cache_cap;
        g_cache_n--;
        if (g_cache_seq[old.il][old.e] != old.seq) continue;
        const xdesc *xd = &g_x[old.il][old.e];
        for (int p = 0; p < xd->n_parts; p++) {
            const off_t off = (off_t)xd->part[p].off;
            const off_t a0 = (off + BLOCK - 1) & ~(off_t)(BLOCK - 1), e1 = (off + (off_t)xd->part[p].len) & ~(off_t)(BLOCK - 1);
            if (e1 > a0) posix_fadvise(g_fd_cached[xd->part[p].shard], a0, e1 - a0, POSIX_FADV_DONTNEED);
        }
    }
    g_cache_ring[(g_cache_head + g_cache_n++) % g_cache_cap] = (cache_entry){il, e, ++g_cache_seq[il][e]};
}

/* the rule for which expert gives up its slab: the least sqrt(uses) / (1 + age in tokens / 4) (a tick is one layer
 * of one token); slab s is an expert's first */
static float slab_score(const card *ci, int s) {
    const float age = (float)(g_tick - ci->slab_tick[s]);
    return g_cache_lru ? -age
        : sqrtf((float)g_uses[ci->slab_owner[s] / N_EXPERT][ci->slab_owner[s] % N_EXPERT]) / (1.0f + age / (4.0f * (N_LAYER - 1)));
}

/* the worth of the host tier's entry whose first slab is s, by the rule of the cards' slabs */
static float host_score(int s) {
    const float age = (float)(g_tick - g_host_tick[s]);
    return sqrtf((float)g_uses[g_host_owner[s] / N_EXPERT][g_host_owner[s] % N_EXPERT]) / (1.0f + age / (4.0f * (N_LAYER - 1)));
}

/* A place in the host tier for an expert of `units` slabs (an aligned pair for 2) worth `least`: the first place
 * that is free, else the one whose entries are worth least (for a pair: the larger worth of the two), if that is
 * less than `least`; never a slab that changed hands this tick, nor (unless DS4_ERGO_HOST_PROTECT=0) one whose entry
 * the list being planned asks for. -1 if there is none. With every expert one slab this is the rule as it was. */
static int host_place(int units, float least) {
    int hs = -1, hs_any = -1, any_wanted = 0;
    float hs_least = least, any_least = least;
    for (int s = 0; s + units <= g_n_host && !g_cache_lru; s += units) {
        float cost = -INFINITY;
        int ok = 1, wanted = 0, free_all = 1;
        for (int u = 0; u < units && ok; u++) {
            const int su = s + u;
            if (g_host_claimed[su] == g_tick) { ok = 0; break; }
            if (g_host_owner[su] < 0) continue;
            const int first = g_host_units[su] ? su : su - 1;
            if (g_host_claimed[first] == g_tick) { ok = 0; break; }
            free_all = 0;
            wanted |= g_host_wanted[first] == g_tick;
            const float score = host_score(first);
            if (score > cost) cost = score;
        }
        if (!ok) continue;
        if (free_all) { hs = hs_any = s; any_wanted = 0; break; }
        if (cost < any_least) { any_least = cost; hs_any = s; any_wanted = wanted; }
        /* an entry this list asks for and has not taken yet would be read again from the drive if it went */
        if (wanted && g_host_protect) continue;
        if (cost < hs_least) { hs_least = cost; hs = s; }
    }
    if (hs_any >= 0 && any_wanted) g_dx.host_victims++;
    if (!g_host_protect) hs = hs_any;
    return hs;
}

/* the entries in host slabs [hs, hs + units) give them up, and expert `owner` takes them */
static void host_take(int hs, int units, int32_t owner) {
    for (int u = 0; u < units; u++) {
        const int su = hs + u;
        if (g_host_owner[su] < 0) continue;
        const int first = g_host_units[su] ? su : su - 1, n = g_host_units[first];
        const int32_t o = g_host_owner[first];
        g_host_of[o / N_EXPERT][o % N_EXPERT] = 0;
        for (int k = 0; k < n; k++) { g_host_owner[first + k] = -1; g_host_units[first + k] = 1; }
    }
    for (int u = 0; u < units; u++) {
        g_host_owner[hs + u] = owner;
        g_host_units[hs + u] = u ? 0 : (uint8_t)units;
        g_host_claimed[hs + u] = g_tick;
    }
    g_host_of[owner / N_EXPERT][owner % N_EXPERT] = hs + 1;
}

/* host slabs [hs, hs + units of its entry) are free from the next tick on (their bytes went to a card) */
static void host_release(int hs) {
    const int n = g_host_units[hs];
    const int32_t o = g_host_owner[hs];
    g_host_of[o / N_EXPERT][o % N_EXPERT] = 0;
    for (int k = 0; k < n; k++) { g_host_owner[hs + k] = -1; g_host_units[hs + k] = 1; g_host_claimed[hs + k] = g_tick; }
}

/* The expert whose first slab is `slab` of card c gives it up (and its second, if it has two). The second tier:
 * it takes a free host slab, or that of the host slab's expert worth least by the same rule, if that one is worth
 * less than `least` (its own worth). A host slab changes hands once a tick. Returns the job that copies it to host
 * memory, or -1. */
static int slab_free(card *c, int slab, float least, int *n_jobs) {
    const int32_t old = c->slab_owner[slab];
    const int units = c->slab_units[slab];
    int out = -1;
    g_slab_of[old / N_EXPERT][old % N_EXPERT] = 0;
    g_evictions++;
    const int hu = g_x[old / N_EXPERT][old % N_EXPERT].units;
    const int hs = host_place(hu, least);
    if (hs >= 0) {
        host_take(hs, hu, old);
        for (int u = 0; u < hu; u++) g_host_tick[hs + u] = c->slab_tick[slab];
        g_host_kept++;
        job *d = &g_rd.jobs[out = (*n_jobs)++];
        d->c = c;
        d->kind = J_TO_HOST;
        d->slab = slab;
        d->stage = hs;
        d->state = 1;
        d->after = d->after2 = -1;
        d->il = old / N_EXPERT;
        d->e = old % N_EXPERT;
        d->bytes = g_x[d->il][d->e].bytes;
    }
    for (int u = 0; u < units; u++) {
        c->slab_owner[slab + u] = -1;
        c->slab_units[slab + u] = 1;
        c->slab_wait[slab + u] = out;           /* whoever takes it in this list waits for its old expert's copy */
        c->slab_wait_tick[slab + u] = g_tick;
    }
    c->n_holes += units;
    return out;
}

/* A place for an expert of `units` slabs (1, or 2: an aligned pair 2 u, 2 u + 1) on the cards card0 .. card1 - 1:
 * a free slab left by a pair (the 2-bit variant), else a slab never used yet on the card that has most of them,
 * else the slab(s) whose experts are worth least by the rule (for a pair: the larger worth of its two), never one
 * of the list being planned. out[] receives the jobs that copy the experts that go to host memory. With every
 * expert one slab (the released model) this is the engine's rule as it was. */
/* out[] (two places, -1 when empty) gets the jobs that must be done before slabs [slab, slab + units) are written */
static void slab_waits(const card *c, int slab, int units, int *out) {
    for (int u = 0; u < units; u++) {
        const int j = c->slab_wait_tick[slab + u] == g_tick ? c->slab_wait[slab + u] : -1;
        if (j < 0 || out[0] == j || out[1] == j) continue;
        if (out[0] < 0) out[0] = j;
        else if (out[1] < 0) out[1] = j;
        else die("an expert's slabs wait for more than two copies");
    }
}

static card *slab_place(int card0, int card1, int units, int *slab, int *out, int *n_jobs) {
    card *c = NULL;
    for (int i = card0; i < card1 && !c; i++) {
        card *ci = &g_card[i];
        if (ci->n_holes < units) continue;
        for (int s = 0; s + units <= ci->slabs_used; s += units)
            if (ci->slab_owner[s] < 0 && (units == 1 || ci->slab_owner[s + 1] < 0)) { c = ci; *slab = s; break; }
    }
    if (c) { c->n_holes -= units; slab_waits(c, *slab, units, out); return c; }
    for (int i = card0, most = 0; i < card1; i++) {       /* a slab never used yet: on the card that has most of them */
        const int first = units == 2 ? (g_card[i].slabs_used + 1) & ~1 : g_card[i].slabs_used, left = g_card[i].n_slabs - first;
        if (left >= units && left > most) { most = left; c = &g_card[i]; }
    }
    if (c) {
        if (units == 2 && (c->slabs_used & 1)) {             /* the odd one before the pair stays free */
            c->slab_owner[c->slabs_used] = -1;
            c->slab_units[c->slabs_used] = 1;
            c->n_holes++;
            c->slabs_used++;
        }
        *slab = c->slabs_used;
        c->slabs_used += units;
        return c;
    }
    float least = INFINITY;
    for (int i = card0; i < card1; i++) {
        const card *ci = &g_card[i];
        if (units == 1) {
            for (int s = 0; s < ci->n_slabs; s++) {
                if (ci->slab_tick[s] == g_tick) continue;   /* this layer's own */
                if (!ci->slab_units[s] || ci->slab_owner[s] < 0) continue;   /* a pair's second slab counts with its first */
                const float score = slab_score(ci, s);
                if (score < least) { least = score; *slab = s; c = &g_card[i]; }
            }
            continue;
        }
        for (int s = 0; s + 1 < ci->n_slabs; s += 2) {
            float cost = -INFINITY;
            int ok = 1;
            for (int u = 0; u < 2 && ok; u++) {
                const int su = s + u;
                if (su >= ci->slabs_used || ci->slab_owner[su] < 0 || !ci->slab_units[su]) continue;
                if (ci->slab_tick[su] == g_tick) { ok = 0; break; }
                const float score = slab_score(ci, su);
                if (score > cost) cost = score;
            }
            if (ok && cost < least) { least = cost; *slab = s; c = &g_card[i]; }
        }
    }
    if (!c) die("no place for an expert of %d slabs beside the other experts of the list: raise --experts-gib", units);
    for (int u = 0; u < units; u++) {
        const int su = *slab + u;
        if (su < c->slabs_used && c->slab_owner[su] >= 0 && c->slab_units[su]) slab_free(c, su, slab_score(c, su), n_jobs);
    }
    for (int u = 0; u < units; u++) {
        if (*slab + u >= c->slabs_used) c->slabs_used = *slab + u + 1;
        else c->n_holes--;
    }
    slab_waits(c, *slab, units, out);
    return c;
}

/* Gives n_pick different experts of a layer slabs and starts reading those that were not in memory (all planes at
 * once, in the background). was_in[k] says which were: their slabs can be used at once, the others after
 * experts_wait_one(k). A token's 8, or all the experts a layer needs for a whole prompt. */
static int experts_begin(const layer_w *L, int il, const int *pick, int n_pick, int *was_in) {
    static read_piece *pieces;
    static size_t pieces_cap;
    const size_t PIECE = g_rd.piece;                        /* bytes of a piece (DS4_ERGO_READ_KB) */
    /* the cards that may hold the layer's experts; with --tp-experts both the first stands for all (the same slab on each) */
    const int card0 = g_tp ? 0 : (int)(g_card_of[il] - g_card), card1 = g_tp && !g_tp_both ? g_n_cards : card0 + 1;
    int room = 0, units_needed = 0;
    (void)L;                                                /* where the experts are is in g_x */
    for (int i = card0; i < card1; i++) room += g_card[i].n_slabs;
    for (int k = 0; k < n_pick; k++) units_needed += g_x[il][pick[k]].units;
    if (units_needed > room) die("%d experts of one layer (%d slabs) are needed at once and the cards from %d on have %d slabs: raise --experts-gib", n_pick, units_needed, g_card[card0].id, room);
    const size_t need = (size_t)n_pick * (EXPERT_BYTES / PIECE + 12);
    if (need > pieces_cap) {
        pieces = realloc(pieces, need * sizeof(read_piece));
        if (!pieces) die("out of memory for the read list");
        pieces_cap = need;
    }
    size_t n = 0;
    int n_miss = 0, n_jobs = 0;
    const double t0 = now_s();
    g_tick++;
    if (g_cache_lru < 0) { const char *e = getenv("DS4_ERGO_CACHE"); g_cache_lru = e && !strcmp(e, "lru"); }
    if (g_asks) {                                           /* layer, then each expert asked for with its use count so far */
        fprintf(g_asks, "%d", il);
        for (int k = 0; k < n_pick; k++) fprintf(g_asks, " %d:%u", pick[k], g_uses[il][pick[k]]);
        fputc('\n', g_asks);
    }
    if (g_host_protect < 0) { const char *e = getenv("DS4_ERGO_HOST_PROTECT"); g_host_protect = !e || atoi(e) != 0; }
    for (int k = 0; k < n_pick; k++) {                      /* first, so that none of them is the one to go */
        was_in[k] = g_slab_of[il][pick[k]] != 0;
        g_rd.job_of[k] = -1;
        if (was_in[k]) { g_card[g_slab_card[il][pick[k]]].slab_tick[g_slab_of[il][pick[k]] - 1] = g_tick; g_hits++; }
        else if (g_n_host && g_host_of[il][pick[k]]) g_host_wanted[g_host_of[il][pick[k]] - 1] = g_tick;
    }
    /* in two passes with the 2-bit variant: the experts that take two slabs first, while pairs are easiest to find */
    for (int pass = g_q2 ? 0 : 1; pass < 2; pass++)
    for (int k = 0; k < n_pick; k++) {
        const int e = pick[k];
        if (was_in[k]) continue;
        const xdesc *xd = &g_x[il][e];
        if ((pass == 0) != (xd->units == 2)) continue;
        int slab = -1, out[2] = {-1, -1};                   /* out: the jobs that copy the slabs' old owners to host memory */
        card *c = slab_place(card0, card1, xd->units, &slab, out, &n_jobs);
        for (int u = 0; u < xd->units; u++) {
            c->slab_owner[slab + u] = il * N_EXPERT + e;
            c->slab_units[slab + u] = u ? 0 : xd->units;
            c->slab_tick[slab + u] = g_tick;
        }
        g_slab_of[il][e] = slab + 1;
        g_slab_card[il][e] = (uint8_t)(c - g_card);
        job *j = &g_rd.jobs[n_jobs];
        j->c = c;
        j->slab = slab;
        j->left = 0;
        j->after = out[0] >= 0 ? out[0] : out[1];
        j->after2 = out[0] >= 0 ? out[1] : -1;
        j->il = il;
        j->e = e;
        j->bytes = xd->bytes;
        j->cards_left = g_tp_both ? g_n_cards : 1;
        g_rd.job_of[k] = n_jobs++;
        n_miss++;
        if (g_host_of[il][e]) {                             /* it is in host memory: no read */
            const int hs = g_host_of[il][e] - 1;
            j->t_read = now_s();
            j->kind = J_FROM_HOST;
            j->stage = hs;
            j->state = 1;
            host_release(hs);                               /* free from the next tick on, when its bytes are on the card */
            g_host_hits++;
            g_hits++;
            continue;
        }
        g_misses++;
        j->kind = J_READ;
        j->stage = -1;
        j->state = 0;
        if (g_cache_gib > 0) cache_note(il, e);
        size_t at = 0;                                      /* where the part begins in the slab */
        for (int p = 0; p < xd->n_parts; p++) {
            const int shard = xd->part[p].shard;
            const off_t off = (off_t)xd->part[p].off, plen = (off_t)xd->part[p].len;
            const off_t a0 = off & ~(off_t)(BLOCK - 1), e1 = (off + plen + BLOCK - 1) & ~(off_t)(BLOCK - 1);
            j->delta[p] = (size_t)(off - a0);
            for (off_t o = a0; o < e1; o += (off_t)PIECE) {
                pieces[n].shard = shard;
                pieces[n].job = n_jobs - 1;
                pieces[n].off = o;
                pieces[n].len = (size_t)(e1 - o) < PIECE ? (size_t)(e1 - o) : PIECE;
                pieces[n].at = at + (size_t)p * STAGE_SLACK + (size_t)(o - a0);
                const off_t from = o > off ? o : off, end = off + plen;
                const off_t to = o + (off_t)pieces[n].len < end ? o + (off_t)pieces[n].len : end;
                pieces[n].skip = (size_t)(from - o);
                pieces[n].n_copy = (size_t)(to - from);
                pieces[n].slab_at = at + (size_t)(from - off);
                j->left++;
                n++;
            }
            g_bytes_read += (uint64_t)plen;
            at += (size_t)plen;
        }
    }
    if (n_jobs) {
        pthread_mutex_lock(&g_rd.mu);
        g_rd.n_jobs = g_rd.n_unready = n_jobs;
        for (int i = 0; i < n_jobs; i++) {                  /* what needs no read goes to the cards' threads at once */
            const job *j = &g_rd.jobs[i];
            card *c = j->c;
            if (j->kind == J_TO_HOST) { c->down[(c->d_head + c->d_n++) % MAX_JOBS] = i; pthread_cond_signal(&c->d_go); }
            else if (j->kind == J_FROM_HOST) job_to_cards(&g_rd.jobs[i], i);
        }
        g_rd.list = pieces;
        g_rd.next = 0;
        g_rd.n = n;
        g_rd.t_give = now_s();
        pthread_cond_broadcast(&g_rd.go);
        pthread_mutex_unlock(&g_rd.mu);
    }
    g_t_read += now_s() - t0;
    g_dx.plan_s += now_s() - t0;
    return n_miss;
}

/* waits until the k-th expert given to experts_begin() is in its slab (at once if it was in memory) */
static void wait_split(const job *j, double t0, double t1) {
    double drive = (j->t_read < t1 ? j->t_read : t1) - t0;
    if (drive < 0) drive = 0;
    g_dx.waits++;
    g_dx.drive_s += drive;
    g_dx.copy_wait_s += t1 - t0 - drive;
    g_t_read += t1 - t0;
}

static void experts_wait_one(int k) {
    if (g_rd.job_of[k] < 0) return;
    const double t0 = now_s();
    pthread_mutex_lock(&g_rd.mu);
    const job *j = &g_rd.jobs[g_rd.job_of[k]];
    while (j->state != 2) pthread_cond_wait(&g_rd.one, &g_rd.mu);
    pthread_mutex_unlock(&g_rd.mu);
    wait_split(j, t0, now_s());
}

/* waits until one of the n experts ks[] given to experts_begin() is in its slab */
static void experts_wait_any(const int *ks, int n) {
    const double t0 = now_s();
    const job *first = NULL;
    pthread_mutex_lock(&g_rd.mu);
    for (;;) {
        for (int i = 0; i < n && !first; i++)
            if (g_rd.job_of[ks[i]] < 0 || g_rd.jobs[g_rd.job_of[ks[i]]].state == 2) first = g_rd.job_of[ks[i]] < 0 ? NULL : &g_rd.jobs[g_rd.job_of[ks[i]]];
        if (first) break;
        int any_in_memory = 0;
        for (int i = 0; i < n; i++) any_in_memory |= g_rd.job_of[ks[i]] < 0;
        if (any_in_memory) break;
        pthread_cond_wait(&g_rd.one, &g_rd.mu);
    }
    pthread_mutex_unlock(&g_rd.mu);
    if (first) wait_split(first, t0, now_s());
}

/* the k-th expert given to experts_begin() is launched now: how long its copy's completion took after its last
 * read, and how long it then waited for its launch */
static void note_launch(int k) {
    if (g_rd.job_of[k] < 0) return;
    const job *j = &g_rd.jobs[g_rd.job_of[k]];
    const double now = now_s(), copy = j->t_ready - j->t_read, wait = now - j->t_ready;
    g_dx.experts++;
    g_dx.copy_s += copy;
    if (copy > g_dx.copy_max) g_dx.copy_max = copy;
    g_dx.launch_s += wait;
    if (wait > g_dx.launch_max) g_dx.launch_max = wait;
}

/* --- DS4_ERGO_DISPATCH=order: after the wait for the k-th, how many of the later ones (ks[], not yet launched)
 * were in their slabs already, and since when */
static void note_later(const int *ks, int n) {
    const double now = now_s();
    pthread_mutex_lock(&g_rd.mu);
    for (int i = 0; i < n; i++) {
        if (g_rd.job_of[ks[i]] < 0) continue;
        const job *j = &g_rd.jobs[g_rd.job_of[ks[i]]];
        if (j->state == 2) { g_dx.later_ready++; g_dx.later_ready_s += now - j->t_ready; }
    }
    pthread_mutex_unlock(&g_rd.mu);
}

/* whether the k-th expert given to experts_begin() is in its slab already */
static int experts_ready(int k) {
    if (g_rd.job_of[k] < 0) return 1;
    pthread_mutex_lock(&g_rd.mu);
    const int ready = g_rd.jobs[g_rd.job_of[k]].state == 2;
    pthread_mutex_unlock(&g_rd.mu);
    return ready;
}

/* waits for everything experts_begin() started */
static void experts_end(void) {
    const double t0 = now_s();
    pthread_mutex_lock(&g_rd.mu);
    while (g_rd.n_unready) pthread_cond_wait(&g_rd.done, &g_rd.mu);
    g_rd.n = g_rd.next = 0;
    pthread_mutex_unlock(&g_rd.mu);
    g_t_read += now_s() - t0;
}

/* ---- work for the cards ---- */

/* where the cards' time goes: the four kinds of work a token gives them */
enum { W_QKV, W_OUT, W_FFN, W_HEAD, W_KINDS };
static double g_t_kind[W_KINDS];

/* The cards that share a layer's products: one card (the layer is its own), or with --tp all of them, each
 * computing its share of a product's rows: card i of n the rows from n_out * i / n up to n_out * (i + 1) / n. A row
 * is computed by the one-card kernel on whichever card it falls to, so its bits are the same however the rows are
 * shared out. */
typedef struct { int first, n; } cards;

static cards cards_of(int il) {
    cards cs = {0, g_n_cards};
    if (!g_tp) { cs.first = (int)(g_card_of[il] - g_card); cs.n = 1; }
    return cs;
}

static uint32_t row_from(cards cs, int i, uint32_t n_out) { return (uint32_t)((uint64_t)n_out * (uint64_t)i / (uint64_t)cs.n); }

static void cards_wait(cards cs, int kind) {
    const double t0 = now_s();
    for (int i = 0; i < cs.n; i++) eg_wait(g_card[cs.first + i].g);
    g_t_gpu += now_s() - t0;
    g_t_kind[kind] += now_s() - t0;
}

static void cards_mark(cards cs) {
    for (int i = 0; i < cs.n; i++) eg_mark(g_card[cs.first + i].g);
}

static void cards_wait_mark(cards cs, int kind) {
    const double t0 = now_s();
    for (int i = 0; i < cs.n; i++) eg_wait_mark(g_card[cs.first + i].g);
    g_t_gpu += now_s() - t0;
    g_t_kind[kind] += now_s() - t0;
}

/* rows r0 .. r1 - 1 of card c's matrix of a kind times n_tok vectors: the bfloat16 kernel, or with --spine q8 for a
 * matrix of the spine file the 8-bit one (its codes in w, its scales in ws) */
/* DS4_ERGO_BF16_REVERSE (testing only): "1" or a list as for --spine-use: those bfloat16 matrices of the spine are
 * multiplied with their chunks added in descending order (eg_bf16_rev), exact products in another order of
 * additions: the yardstick for what any change of the spine's arithmetic does to the results. Never the routers. */
static uint8_t g_rev[SP_KINDS][SP_LAYERS];

static void wprod(card *c, int kind, int il, uint32_t r0, uint32_t r1, uint32_t n_in, const float *x, float *y, uint32_t flags,
                  int n_tok, uint32_t x_stride, uint32_t y_stride) {
    const size_t rr = (size_t)(r0 - c->w_row0[kind][il]);
    if (c->ws[kind][il])
        eg_q8(c->g, c->w[kind][il] + rr * n_in, c->ws[kind][il] + rr * (n_in / SP_BLOCK) * 2, x, y, r1 - r0, n_in, flags, n_tok, x_stride, y_stride);
    else if (g_rev[kind][il]) eg_bf16_rev(c->g, c->w[kind][il] + rr * n_in * 2, x, y, r1 - r0, n_in, flags, n_tok, x_stride, y_stride);
    else eg_bf16(c->g, c->w[kind][il] + rr * n_in * 2, x, y, r1 - r0, n_in, flags, n_tok, x_stride, y_stride);
}

/* W v[x] into v[y] for n_tok tokens, W the layer's matrix of a kind, bfloat16 [n_out][n_in]; v is each card's
 * scratch slots or (prompt) its vectors of the prompt. Every card computes its rows. */
static void product(cards cs, int kind, int il, int prompt, size_t x, size_t y, uint32_t n_out, uint32_t n_in, uint32_t flags,
                    int n_tok, uint32_t x_stride, uint32_t y_stride) {
    for (int i = 0; i < cs.n; i++) {
        card *c = &g_card[cs.first + i];
        const uint32_t r0 = row_from(cs, i, n_out), r1 = row_from(cs, i + 1, n_out);
        float *v = prompt ? c->P : c->S;
        wprod(c, kind, il, r0, r1, n_in, v + x, v + y + r0, flags, n_tok, x_stride, y_stride);
    }
}

/* one token's product in the scratch slots, from slot x to slot y */
static void bf16(cards cs, int kind, int il, size_t x, size_t y, uint32_t n_out, uint32_t n_in, uint32_t flags) {
    product(cs, kind, il, 0, x, y, n_out, n_in, flags, 1, 0, 0);
}

/* a slot of the host's scratch to every card of the set; a product's result back, from each card its rows */
static void put(cards cs, size_t slot, size_t n) {
    for (int i = 0; i < cs.n; i++) eg_put(g_card[cs.first + i].g, g_card[cs.first + i].S + slot, g_s + slot, n * sizeof(float));
}

static void get(cards cs, size_t slot, uint32_t n_out) {
    for (int i = 0; i < cs.n; i++) {
        const uint32_t r0 = row_from(cs, i, n_out), r1 = row_from(cs, i + 1, n_out);
        eg_get(g_card[cs.first + i].g, g_s + slot + r0, g_card[cs.first + i].S + slot + r0, (size_t)(r1 - r0) * sizeof(float));
    }
}

/* --tp: a product's result, of which every card has only its rows, made whole on every card for the product that
 * takes it as input (a dense MLP's or a shared expert's middle): the rows come to the host and go out again */
static void share(cards cs, size_t slot, uint32_t n_out) {
    if (cs.n < 2) return;
    get(cs, slot, n_out);
    cards_wait(cs, W_FFN);
    put(cs, slot, n_out);
}

/* n experts of layer il (1 to EG_MAX_TOK, in memory on card c) from their slabs, two launches for all of them: up
 * (rounded, relu^2) from slot x[i] to mid[i], then down (rounded) to y[i]. The same expert may be there more than
 * once, with other slots (the prompt's tokens that share it). */
static void experts(card *c, int il, int n, const int *e, float *v, const size_t *x, const size_t *mid, const size_t *y) {
    const void *nib[EG_MAX_TOK], *scale[EG_MAX_TOK];
    const float *in[EG_MAX_TOK];
    float *out[EG_MAX_TOK];
    if (g_q2) {
        /* the 2-bit variant: the products of each type in a launch of their own, all the up products first */
        for (int down = 0; down < 2; down++)
            for (int t = 0; t < EGT_TYPES; t++) {
                int m = 0;
                for (int i = 0; i < n; i++) {
                    const xdesc *xd = &g_x[il][e[i]];
                    if ((down ? xd->down : xd->up) != t) continue;
                    const uint8_t *b = slab_at(c, g_slab_of[il][e[i]] - 1) + (down ? up_bytes_of(xd) : 0);
                    nib[m] = b;
                    scale[m] = b + (down ? DOWN_NIB_BYTES : UP_NIB_BYTES);
                    in[m] = v + (down ? mid[i] : x[i]);
                    out[m++] = v + (down ? y[i] : mid[i]);
                }
                if (!m) continue;
                if (t == EGT_MXFP4) eg_mxfp4(c->g, m, nib, scale, in, (float *const *)out, down ? HID : EXPERT_FF, down ? EXPERT_FF : HID, down ? F_ROUND : F_ROUND | F_RELU2);
                else eg_q2(c->g, t, m, nib, in, (float *const *)out, down ? HID : EXPERT_FF, down ? EXPERT_FF : HID, down ? F_ROUND : F_ROUND | F_RELU2);
            }
        return;
    }
    for (int i = 0; i < n; i++) {
        const uint8_t *b = slab_at(c, g_slab_of[il][e[i]] - 1);
        nib[i] = b + PLANE_AT[0];
        scale[i] = b + PLANE_AT[1];
        in[i] = v + x[i];
        out[i] = v + mid[i];
    }
    eg_mxfp4(c->g, n, nib, scale, in, (float *const *)out, EXPERT_FF, HID, F_ROUND | F_RELU2);
    for (int i = 0; i < n; i++) {
        const uint8_t *b = slab_at(c, g_slab_of[il][e[i]] - 1);
        nib[i] = b + PLANE_AT[2];
        scale[i] = b + PLANE_AT[3];
        in[i] = v + mid[i];
        out[i] = v + y[i];
    }
    eg_mxfp4(c->g, n, nib, scale, in, (float *const *)out, HID, EXPERT_FF, F_ROUND);
}

/* --tp-experts both: every card has every expert and computes its share of the rows of both products. The middles,
 * of which every card has only its rows, come to the host and go whole to every card between the two (the caller
 * waits here for that); the outputs' rows are asked back from each card. */
static void experts_split(cards cs, int il, int n, const int *e, int prompt, const size_t *x, const size_t *mid, const size_t *y) {
    float *host = prompt ? g_ph : g_s;
    for (int down = 0; down < 2; down++) {
        const uint32_t n_out = down ? HID : EXPERT_FF, n_in = down ? EXPERT_FF : HID;
        for (int i = 0; i < cs.n; i++) {
            card *c = &g_card[cs.first + i];
            float *v = prompt ? c->P : c->S;
            const uint32_t r0 = row_from(cs, i, n_out) & ~3u, r1 = i + 1 == cs.n ? n_out : row_from(cs, i + 1, n_out) & ~3u;
            const void *nib[EG_MAX_TOK], *scale[EG_MAX_TOK];
            const float *in[EG_MAX_TOK];
            float *out[EG_MAX_TOK];
            for (int k = 0; k < n; k++) {
                const uint8_t *b = slab_at(c, g_slab_of[il][e[k]] - 1);
                nib[k] = b + PLANE_AT[down ? 2 : 0] + (size_t)r0 * (n_in / 2);
                scale[k] = b + PLANE_AT[down ? 3 : 1] + (size_t)r0 * (n_in / 32);
                in[k] = v + (down ? mid[k] : x[k]);
                out[k] = v + (down ? y[k] : mid[k]) + r0;
            }
            eg_mxfp4(c->g, n, nib, scale, in, (float *const *)out, r1 - r0, n_in, down ? F_ROUND : F_ROUND | F_RELU2);
            for (int k = 0; k < n; k++) {
                const size_t at = (down ? y[k] : mid[k]) + r0;
                eg_get(c->g, host + at, v + at, (size_t)(r1 - r0) * sizeof(float));
            }
        }
        if (down) break;
        cards_wait(cs, W_FFN);
        for (int i = 0; i < cs.n; i++)
            for (int k = 0; k < n; k++)
                eg_put(g_card[cs.first + i].g, (prompt ? g_card[cs.first + i].P : g_card[cs.first + i].S) + mid[k], host + mid[k], EXPERT_FF * sizeof(float));
    }
}

/* the same on whichever cards hold the experts (with --tp an expert is on one card, any of them): each card gets
 * its own in one launch, and the cards work at the same time */
static void experts_on(cards cs, int il, int n, const int *e, int prompt, const size_t *x, const size_t *mid, const size_t *y) {
    if (g_tp_both) {                        /* (not with the 2-bit variant: main() refuses it) */ experts_split(cs, il, n, e, prompt, x, mid, y); return; }
    for (int i = 0; i < cs.n; i++) {
        card *c = &g_card[cs.first + i];
        size_t cx[EG_MAX_TOK], cmid[EG_MAX_TOK], cy[EG_MAX_TOK];
        int ce[EG_MAX_TOK], m = 0;
        for (int k = 0; k < n; k++)
            if (g_slab_card[il][e[k]] == cs.first + i) { ce[m] = e[k]; cx[m] = x[k]; cmid[m] = mid[k]; cy[m++] = y[k]; }
        if (m) experts(c, il, m, ce, prompt ? c->P : c->S, cx, cmid, cy);
    }
}

/* One expert of layer il (in memory) for n of the prompt's tokens (1 to EG_EXPERT_TOK), on the card that holds it:
 * its weights are read once for all of them, up from x[i] to mid[i] and then down to y[i] (slots of the prompt's
 * vectors). Every token's sums are added as experts() adds them. */
static void expert_tokens(int il, int e, int n, const size_t *x, const size_t *mid, const size_t *y) {
    card *c = &g_card[g_slab_card[il][e]];
    const uint8_t *b = slab_at(c, g_slab_of[il][e] - 1);
    const float *in[EG_EXPERT_TOK];
    float *out[EG_EXPERT_TOK];
    const xdesc *xd = &g_x[il][e];
    const size_t ub = up_bytes_of(xd);
    for (int i = 0; i < n; i++) { in[i] = c->P + x[i]; out[i] = c->P + mid[i]; }
    if (xd->up == EGT_MXFP4) eg_mxfp4_tok(c->g, b, b + UP_NIB_BYTES, n, in, (float *const *)out, EXPERT_FF, HID, F_ROUND | F_RELU2);
    else eg_q2_tok(c->g, xd->up, b, n, in, (float *const *)out, EXPERT_FF, HID, F_ROUND | F_RELU2);
    for (int i = 0; i < n; i++) { in[i] = c->P + mid[i]; out[i] = c->P + y[i]; }
    if (xd->down == EGT_MXFP4) eg_mxfp4_tok(c->g, b + ub, b + ub + DOWN_NIB_BYTES, n, in, (float *const *)out, HID, EXPERT_FF, F_ROUND);
    else eg_q2_tok(c->g, xd->down, b + ub, n, in, (float *const *)out, HID, EXPERT_FF, F_ROUND);
}

/* an expert's output (HID values at slot y) from the card that computed it to the same slot of the host */
static void get_expert(int il, int e, int prompt, size_t y) {
    if (g_tp_both) return;                  /* its rows were asked back from every card when it was computed */
    card *c = &g_card[g_slab_card[il][e]];
    eg_get(c->g, (prompt ? g_ph : g_s) + y, (prompt ? c->P : c->S) + y, HID * sizeof(float));
}

static int g_waves = -1;                    /* DS4_ERGO_WAVES=0: the experts that were read go to the card after the layer's last read */
static void attention(const layer_w *L, state *st, int il, int pos0, int n, const float *qkv, size_t qkv_step, float *mix, size_t mix_step);

/* where the host's own time goes, by stage of ds4_ergo.h (a run's last lines with DS4_ERGO_CPU_STATS=1) */
enum { C_ATTN_IN, C_ATTN_MIX, C_ATTN_OUT, C_FFN_IN, C_ROUTE, C_COMBINE, C_FFN_OUT, C_STAGES };
static double g_t_cpu[C_STAGES];
#define CPU(stage, call) do { const double t_ = now_s(); call; g_t_cpu[stage] += now_s() - t_; } while (0)

static void layer_cuda(const model *m, state *st, int il, int pos, float *h) {
    static float branch[HID];
    const layer_w *L = &m->layers[il];
    const cards cs = cards_of(il);
    float *S = g_s;

    CPU(C_ATTN_IN, attn_input(L, h, S + S_X));
    put(cs, S_X, HID);
    bf16(cs, D_WQKV, il, S_X, S_QKV, QKV_OUT, HID, F_ROUND);
    get(cs, S_QKV, QKV_OUT);
    cards_wait(cs, W_QKV);
    CPU(C_ATTN_MIX, attention(L, st, il, pos, 1, S + S_QKV, 0, S + S_MIX, 0));
    put(cs, S_MIX, HID);
    bf16(cs, D_WO, il, S_MIX, S_PROJ, HID, HID, F_ROUND);
    get(cs, S_PROJ, HID);
    cards_wait(cs, W_OUT);
    CPU(C_ATTN_OUT, attn_finish(L, S + S_PROJ, h));

    CPU(C_FFN_IN, ffn_input(L, h, S + S_X));
    put(cs, S_X, HID);
    if (L->dense) {
        bf16(cs, D_UP0, 0, S_X, S_DMID, DENSE_FF, HID, F_ROUND | F_RELU2);
        share(cs, S_DMID, DENSE_FF);
        bf16(cs, D_DOWN0, 0, S_DMID, S_PROJ, HID, DENSE_FF, F_ROUND);
        get(cs, S_PROJ, HID);
        cards_wait(cs, W_FFN);
        memcpy(branch, S + S_PROJ, sizeof(branch));
    } else {
        float weight[TOP_K];
        int pick[TOP_K], was_in[TOP_K];
        /* The router's sums come back first. The shared expert needs no choice: on one card it runs behind them
         * while the CPU chooses; with --tp its middle comes back with them, to go whole to every card. */
        bf16(cs, D_GATE, il, S_X, S_GATE, N_EXPERT, HID, 0);
        get(cs, S_GATE, N_EXPERT);
        if (cs.n == 1) cards_mark(cs);
        bf16(cs, D_SUP, il, S_X, S_SMID, SHARED_FF, HID, F_ROUND | F_RELU2);
        if (cs.n == 1) {
            bf16(cs, D_SDOWN, il, S_SMID, S_SH, HID, SHARED_FF, F_ROUND);
            cards_wait_mark(cs, W_FFN);
        } else {
            get(cs, S_SMID, SHARED_FF);
            cards_wait(cs, W_FFN);
        }
        CPU(C_ROUTE, route(L, S + S_GATE, pick, weight));
        note_route(st, il, pos, pick, weight);
        for (int k = 0; k < TOP_K; k++) g_uses[il][pick[k]]++;
        const int n_miss = experts_begin(L, il, pick, TOP_K, was_in);
        if (cs.n > 1) {
            put(cs, S_SMID, SHARED_FF);
            bf16(cs, D_SDOWN, il, S_SMID, S_SH, HID, SHARED_FF, F_ROUND);
        }
        /* the experts already in memory run while the others are read, and each of those is given to its card as
         * soon as it is in its slab (DS4_ERGO_WAVES=0: all of them after the last read) */
        size_t x[TOP_K], mid[TOP_K], y[TOP_K];
        int now[TOP_K], n_now = 0;
        _Static_assert((int)TOP_K <= (int)EG_MAX_TOK, "a token's experts go to a card in one launch");
        #define TAKE(k) (now[n_now] = pick[k], x[n_now] = S_X, mid[n_now] = (size_t)S_MID + (size_t)(k) * EXPERT_FF, y[n_now++] = (size_t)S_Y + (size_t)(k) * HID)
        if (g_dispatch_order < 0) { const char *e = getenv("DS4_ERGO_DISPATCH"); g_dispatch_order = e && !strcmp(e, "order"); }
        if (n_miss && !g_waves) experts_end();
        for (int k = 0; k < TOP_K; k++)
            if (was_in[k] || !g_waves) TAKE(k);
        if (n_now) experts_on(cs, il, n_now, now, 0, x, mid, y);
        if (n_miss && g_waves && g_dispatch_order) {
            n_now = 0;
            for (int k = 0; k < TOP_K; k++) {
                if (was_in[k]) continue;
                if (!experts_ready(k)) {                    /* what has arrived goes to its card before the wait for the next */
                    if (n_now) experts_on(cs, il, n_now, now, 0, x, mid, y);
                    n_now = 0;
                    experts_wait_one(k);
                    int later[TOP_K], n_later = 0;
                    for (int j = k + 1; j < TOP_K; j++) if (!was_in[j]) later[n_later++] = j;
                    note_later(later, n_later);
                }
                note_launch(k);
                TAKE(k);
            }
            if (n_now) experts_on(cs, il, n_now, now, 0, x, mid, y);
            experts_end();
        } else if (n_miss && g_waves) {
            /* each expert goes to its card as soon as it is in its slab, whatever its place in the router's list;
             * its output goes to its own place, and the combine adds them in the router's order as always */
            int left[TOP_K], n_left = 0;
            for (int k = 0; k < TOP_K; k++) if (!was_in[k]) left[n_left++] = k;
            while (n_left) {
                int keep = 0;
                n_now = 0;
                for (int i = 0; i < n_left; i++) {
                    if (experts_ready(left[i])) { note_launch(left[i]); TAKE(left[i]); }
                    else left[keep++] = left[i];
                }
                n_left = keep;
                if (n_now) experts_on(cs, il, n_now, now, 0, x, mid, y);
                else experts_wait_any(left, n_left);
            }
            experts_end();
        } else if (n_miss) experts_end();
        #undef TAKE
        for (int k = 0; k < TOP_K; k++) get_expert(il, pick[k], 0, (size_t)S_Y + (size_t)k * HID);
        get(cs, S_SH, HID);
        cards_wait(cs, W_FFN);
        CPU(C_COMBINE, moe_combine(L, pick, weight, S + S_Y, S + S_SH, branch));
    }
    CPU(C_FFN_OUT, ffn_finish(L, branch, h));
}

/* The prompt, a layer at a time for all its tokens, as in the Metal engine: an expert is read once for all the
 * tokens that use it, and no more than the layer's 256 are wanted at a time. The cards get a layer's work in
 * batches: all the tokens' query/key/value projections, then all their attention outputs, then the router's sums
 * and the shared expert, then the experts, those in memory first and each of the others for all the tokens that
 * use it as soon as it is in its slab. The bfloat16 products take up to 8 tokens to a kernel (a row of the weights
 * is read once for all of them), the experts' up to 8 tokens that share an expert to a launch; each token's sums
 * are added as the one-token kernel adds them, so both orders print the same hash. The n tokens are at positions
 * pos0 and on; h_last receives the last token's stream after the last layer.
 *
 * A token's vectors: every kind in a block of its own, token after token, so that one copy carries all the tokens'
 * vectors of a kind to or from a card. */
enum { P_X, P_QKV, P_MIX, P_PROJ, P_SMID, P_SH, P_MID, P_Y, P_GATE, P_KINDS, PROMPT_WINDOW_MAX = 4096 };
/* The most tokens a layer-at-a-time pass takes through a layer together (DS4_ERGO_PROMPT_WINDOW, 9 to 4096): a
 * longer prompt goes through each layer in windows of this many. A token's vectors are 0.57 MiB on every card and
 * in the host's page-locked memory. */
static int g_prompt_window = 4096;
#define PROMPT_WINDOW g_prompt_window
static int g_prompt_ahead = 768;            /* tokens from which a pass asks for a layer's experts before its router has chosen (DS4_ERGO_PROMPT_AHEAD; 0: never) */
static uint64_t g_ahead_asked, g_ahead_unused;
static const uint32_t P_SIZE[P_KINDS] = {HID, QKV_OUT, HID, HID, SHARED_FF, HID, TOP_K * EXPERT_FF, TOP_K * HID, N_EXPERT};
_Static_assert(TOP_K * EXPERT_FF == DENSE_FF, "the dense MLP's middle uses the experts' middles");
static size_t g_p_at[P_KINDS + 1];
static int g_p_window;                      /* tokens the prompt's vectors have room for */
static float *g_py[MAX_CARDS];              /* --tp: each card's copy of the experts' outputs of the window (page-locked) */
/* DS4_ERGO_IMATRIX (below) */
typedef struct { uint64_t count; double wsum; double up[IMX_UP], down[IMX_DOWN], plain[IMX_DOWN]; } imx_acc;
static imx_acc *g_imx;                      /* [layer - 1][expert] */
static const char *g_imx_path;
static uint64_t g_imx_positions, g_imx_requests;
static float *g_pmid[MAX_CARDS];            /* --tp: each card's copy of the experts' middles of the window (page-locked) */
static FILE *g_dump;                        /* --dump: every position's stream, as tools/ergo/ergo_ref.c writes it */
static int g_window_tokens;                 /* the longest window this run's prompts need: the cards' pools leave room for its vectors */
static int g_prompt_tok;                    /* tokens a bfloat16 kernel takes at once, 1 to EG_MAX_TOK: DS4_ERGO_PROMPT_TOKENS */
static int g_expert_tok;                    /* tokens that share an expert, to a launch, 1 to EG_EXPERT_TOK: DS4_ERGO_PROMPT_EXPERT_TOKENS */
/* where a layer-at-a-time pass spends its time, by what the engine is doing or waiting for (DS4_ERGO_PROMPT_STATS=1) */
enum { PP_HOST, PP_DENSE, PP_ATTN, PP_ROUTER, PP_LIST, PP_EXPERTS, PP_AFTER, PP_KINDS };
static double g_pp[PP_KINDS];

/* The host's stages for all the tokens of a window at once: they are ds4_ergo.h's, one token each, and no token's
 * stage reads another's result, so the pool's threads share them out. */
typedef struct { const layer_w *L; float *H, *P; int *pick; float *weight; int stage, il; } tokens_job;

#define AT(t, kind) (g_p_at[kind] + (size_t)(t) * P_SIZE[kind])

static void tokens_run(void *p, size_t b, size_t e) {
    const tokens_job *j = p;
    for (size_t t = b; t < e; t++) {
        float *h = j->H + t * HID;
        if (j->stage == 0) attn_input(j->L, h, j->P + AT(t, P_X));
        else if (j->stage == 1) { attn_finish(j->L, j->P + AT(t, P_PROJ), h); ffn_input(j->L, h, j->P + AT(t, P_X)); }
        else if (j->stage == 2) ffn_finish(j->L, j->P + AT(t, P_PROJ), h);
        else if (j->stage == 3) route(j->L, j->P + AT(t, P_GATE), j->pick + t * TOP_K, j->weight + t * TOP_K);
        else {
            float branch[HID];
            /* with several cards an expert's output is in the copy of the card that computed it */
            for (int k = 0; j->il >= 0 && k < TOP_K; k++) {
                const size_t at = AT(t, P_Y) + (size_t)k * HID;
                memcpy(j->P + at, g_py[g_slab_card[j->il][j->pick[t * TOP_K + (size_t)k]]] + (at - g_p_at[P_Y]), HID * sizeof(float));
            }
            moe_combine(j->L, j->pick + t * TOP_K, j->weight + t * TOP_K, j->P + AT(t, P_Y), j->P + AT(t, P_SH), branch);
            ffn_finish(j->L, branch, h);
        }
    }
}

/* stage 0: attention input; 1: attention into the stream and the experts' input; 2: the dense MLP into the stream;
 * 3: the router's choice; 4: the experts' combine and into the stream */
static void tokens_stage(const layer_w *L, float *H, float *P, int *pick, float *weight, int wn, int stage, int gather_il) {
    tokens_job j = {L, H, P, pick, weight, stage, gather_il};
    parallel_for((size_t)wn, wn >= 256 ? 8 : wn >= 32 ? 2 : 1, tokens_run, &j);
}

/* float32 values of one token's vectors in a layer-at-a-time pass */
static size_t p_floats(void) {
    size_t n = 0;
    for (int k = 0; k < P_KINDS; k++) n += P_SIZE[k];
    return n;
}

static void prompt_room(int window) {
    if (window <= g_p_window) return;
    if (g_ph) die("a prompt longer than the first one's %d tokens: start the engine with --ctx at least as long", g_p_window);
    g_p_window = window;
    size_t at = 0;
    for (int k = 0; k < P_KINDS; k++) { g_p_at[k] = at; at += (size_t)window * P_SIZE[k]; }
    g_p_at[P_KINDS] = at;
    g_ph = locked_alloc(at * sizeof(float));
    for (int i = 0; g_tp && !g_tp_both && i < g_n_cards; i++) g_py[i] = locked_alloc((size_t)window * P_SIZE[P_Y] * sizeof(float));
    for (int i = 0; g_imx && g_tp && !g_tp_both && i < g_n_cards; i++) g_pmid[i] = locked_alloc((size_t)window * P_SIZE[P_MID] * sizeof(float));
    for (int i = 0; i < g_n_cards; i++) {
        g_card[i].P = eg_alloc(g_card[i].g, at * sizeof(float));
        if (!g_card[i].P) die("card %d has no room for the vectors of a prompt of %d tokens (%.2f GiB)", g_card[i].id, window, (double)(at * sizeof(float)) / GIB);
    }
}

/* all the tokens' vectors of a kind to every card of the set */
static void put_all(cards cs, int kind, int wn) {
    for (int i = 0; i < cs.n; i++)
        eg_put(g_card[cs.first + i].g, g_card[cs.first + i].P + AT(0, kind), g_ph + AT(0, kind), (size_t)wn * P_SIZE[kind] * sizeof(float));
}

/* all the tokens' results of a product (n_out rows each) back: one copy from one card; with --tp from each card
 * the rows it computed, token by token */
static void get_all(cards cs, int kind, int wn, uint32_t n_out) {
    if (cs.n == 1) {
        eg_get(g_card[cs.first].g, g_ph + AT(0, kind), g_card[cs.first].P + AT(0, kind), (size_t)wn * P_SIZE[kind] * sizeof(float));
        return;
    }
    for (int i = 0; i < cs.n; i++) {
        const uint32_t r0 = row_from(cs, i, n_out), r1 = row_from(cs, i + 1, n_out);
        for (int t = 0; t < wn; t++)
            eg_get(g_card[cs.first + i].g, g_ph + AT(t, kind) + r0, g_card[cs.first + i].P + AT(t, kind) + r0, (size_t)(r1 - r0) * sizeof(float));
    }
}

/* --tp: all the tokens' results of a product made whole on every card (see share()) */
static void share_all(cards cs, int kind, int wn, uint32_t n_out) {
    if (cs.n < 2) return;
    get_all(cs, kind, wn, n_out);
    cards_wait(cs, W_FFN);
    put_all(cs, kind, wn);
}

/* a bfloat16 product for every token of the window, g_prompt_tok tokens to a kernel */
static void product_all(cards cs, int kind, int il, int x, int y, int wn, uint32_t n_out, uint32_t n_in, uint32_t flags) {
    for (int t = 0; t < wn; t += g_prompt_tok) {
        const int n_tok = wn - t < g_prompt_tok ? wn - t : g_prompt_tok;
        product(cs, kind, il, 1, AT(t, x), AT(t, y), n_out, n_in, flags, n_tok, P_SIZE[x], P_SIZE[y]);
    }
}

/* The experts' products of a layer-at-a-time pass. A launch takes up to EG_MAX_TOK products, of one expert for
 * several tokens or of several experts: what is ready goes together, and before a wait for an expert that is still
 * being read everything gathered so far is sent. An expert that several tokens use has its weights read once for
 * up to 16 of them (expert_tokens). Every product writes its own place (token, place in the token's list). */
typedef struct {
    cards cs;
    int il, en;
    int ee[EG_MAX_TOK];
    size_t ex[EG_MAX_TOK], emid[EG_MAX_TOK], ey[EG_MAX_TOK];
} gather;

static void gather_flush(gather *g) {
    if (g->en) experts_on(g->cs, g->il, g->en, g->ee, 1, g->ex, g->emid, g->ey);
    g->en = 0;
}

/* expert e for the n (token, place) pairs that use it (pair = token * TOP_K + place) */
static void expert_users(gather *g, int e, const int *pairs, int n) {
    if (n > 1 && !g_tp_both && g_expert_tok > 1) {
        for (int q = 0; q < n; q += g_expert_tok) {
            const int n_tok = n - q < g_expert_tok ? n - q : g_expert_tok;
            size_t tx[EG_EXPERT_TOK], tmid[EG_EXPERT_TOK], ty[EG_EXPERT_TOK];
            for (int i = 0; i < n_tok; i++) {
                const int t = pairs[q + i] / TOP_K, k = pairs[q + i] % TOP_K;
                tx[i] = AT(t, P_X);
                tmid[i] = AT(t, P_MID) + (size_t)k * EXPERT_FF;
                ty[i] = AT(t, P_Y) + (size_t)k * HID;
            }
            expert_tokens(g->il, e, n_tok, tx, tmid, ty);
        }
        return;
    }
    for (int q = 0; q < n; q++) {
        const int t = pairs[q] / TOP_K, k = pairs[q] % TOP_K;
        g->ee[g->en] = e;
        g->ex[g->en] = AT(t, P_X);
        g->emid[g->en] = AT(t, P_MID) + (size_t)k * EXPERT_FF;
        g->ey[g->en++] = AT(t, P_Y) + (size_t)k * HID;
        if (g->en == EG_MAX_TOK) gather_flush(g);
    }
}

/* slabs on the cards that may hold layer il's experts (an expert of the 2-bit variant may take two) */
static int experts_room(int il) {
    const int card0 = g_tp ? 0 : (int)(g_card_of[il] - g_card), card1 = g_tp && !g_tp_both ? g_n_cards : card0 + 1;
    int room = 0;
    for (int i = card0; i < card1; i++) room += g_card[i].n_slabs;
    return room;
}

/* Asks for every expert of layer il before its router has chosen: a long prompt uses nearly all of a layer's
 * experts, and so their reads can run while the cards compute the layer's attention instead of after it. 0 if the
 * layer has none or the cards have no room for all of them at once (then they are asked for when the router has
 * chosen, as always). The list is the layer's experts in order: expert e is its e-th. */
static int experts_ahead(const model *m, int il, int *was_in) {
    if (il >= g_n_layers || m->layers[il].dense || g_tp_both || experts_room(il) < g_layer_units[il]) return 0;
    int all[N_EXPERT];
    for (int e = 0; e < N_EXPERT; e++) all[e] = e;
    g_ahead_asked += (uint64_t)experts_begin(&m->layers[il], il, all, N_EXPERT, was_in);
    return 1;
}

/* ---- the pool kept across restarts (--pool-save FILE, --pool-load FILE) ---- */

static volatile sig_atomic_t g_stop;        /* a signal asked the run to end (handled only with --pool-save) */
static void on_signal(int sig) { (void)sig; g_stop = 1; }

/* Which experts are in the cards' memory and in the host tier, and how often each was picked: a line
 * "layer expert uses card|host" each, after a first line that names the format. Written beside FILE, then renamed. */
static void pool_save(const char *path) {
    char tmp[4200];
    snprintf(tmp, sizeof(tmp), "%.4000s.tmp", path);
    FILE *f = fopen(tmp, "w");
    if (!f) { fprintf(stderr, "ds4-ergo: --pool-save: cannot write %s: %s\n", tmp, strerror(errno)); return; }
    int n_card = 0, n_host = 0;
    fprintf(f, "ds4-ergo pool 1\n");
    for (int il = 0; il < N_LAYER; il++)
        for (int e = 0; e < N_EXPERT; e++) {
            const int on_card = g_slab_of[il][e] != 0, on_host = !on_card && g_n_host && g_host_of[il][e] != 0;
            if (!on_card && !on_host) continue;
            fprintf(f, "%d %d %u %s\n", il, e, g_uses[il][e], on_card ? "card" : "host");
            n_card += on_card;
            n_host += on_host;
        }
    if (fclose(f) != 0 || rename(tmp, path) != 0) { fprintf(stderr, "ds4-ergo: --pool-save: cannot write %s: %s\n", path, strerror(errno)); return; }
    fprintf(stderr, "ds4-ergo: --pool-save: %d experts of the cards' memory and %d of the host's written to %s\n", n_card, n_host, path);
}

typedef struct { int il, e; uint32_t uses; int to; } pool_entry;       /* to: 1 the cards, 2 the host tier, 0 not loaded */
static int pool_most_used(const void *a, const void *b) {
    const pool_entry *x = a, *y = b;
    if (x->uses != y->uses) return x->uses < y->uses ? 1 : -1;
    return x->il != y->il ? x->il - y->il : x->e - y->e;
}

/* Reads the experts a --pool-save file names into the cards' memory before the first request: the most used first
 * until the cards are full (each layer's on the cards that may hold it), with every drive's readers at once, and
 * gives every named expert its use count back, so that the rule for who gives up a slab goes on from there. With
 * a host tier, as many again as it holds are read first: the more used ones that follow then take their slabs, and
 * they go to host memory as any expert that gives up a slab does. */
static void pool_load(const model *m, const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "ds4-ergo: --pool-load: cannot read %s (%s): starting with nothing in memory\n", path, strerror(errno)); return; }
    char line[256];
    if (!fgets(line, sizeof(line), f) || strncmp(line, "ds4-ergo pool 1", 15) != 0) die("--pool-load: %s is not a file --pool-save wrote", path);
    pool_entry *all = xmalloc((size_t)N_LAYER * N_EXPERT * sizeof(pool_entry));
    int n = 0;
    while (fgets(line, sizeof(line), f)) {
        int il, e;
        unsigned uses;
        char where[16];
        if (sscanf(line, "%d %d %u %15s", &il, &e, &uses, where) != 4 || il < 1 || il >= N_LAYER || e < 0 || e >= N_EXPERT || n == N_LAYER * N_EXPERT)
            die("--pool-load: a line of %s is not: layer expert uses card|host", path);
        if (il >= g_n_layers || g_slab_of[il][e]) continue;
        g_uses[il][e] = uses;
        all[n++] = (pool_entry){il, e, uses, 0};
    }
    fclose(f);
    qsort(all, (size_t)n, sizeof(pool_entry), pool_most_used);
    int taken[MAX_CARDS] = {0}, n_to[3] = {0, 0, 0}, host_units = 0;
    for (int i = 0; i < n; i++) {
        const int set = g_tp ? 0 : (int)(g_card_of[all[i].il] - g_card);
        const int units = g_x[all[i].il][all[i].e].units;
        if (taken[set] + units <= experts_room(all[i].il)) { taken[set] += units; all[i].to = 1; }
        else if (host_units + units <= g_n_host) { host_units += units; all[i].to = 2; }
        n_to[all[i].to]++;
    }
    const double t0 = now_s();
    const uint64_t bytes0 = g_bytes_read, kept0 = g_host_kept;
    for (int to = 2; to >= 1; to--)                         /* what is meant for the host tier first */
        for (int il = 1; il < g_n_layers; il++) {
            int list[N_EXPERT], was_in[N_EXPERT], k = 0;
            for (int i = 0; i < n; i++)
                if (all[i].to == to && all[i].il == il) list[k++] = all[i].e;
            if (!k) continue;
            experts_begin(&m->layers[il], il, list, k, was_in);
            experts_end();
        }
    const double dt = now_s() - t0;
    fprintf(stderr, "ds4-ergo: --pool-load: %d experts of %s read into the cards' memory", n_to[1], path);
    if (n_to[2]) fprintf(stderr, " and %d more by way of it, of which %llu went on to host memory,", n_to[2], (unsigned long long)(g_host_kept - kept0));
    fprintf(stderr, " in %.2f s (%.1f GiB at %.1f GiB/s); %d more that it names had no room\n", dt, (double)(g_bytes_read - bytes0) / GIB,
            dt > 0 ? (double)(g_bytes_read - bytes0) / GIB / dt : 0.0, n_to[0]);
    free(all);
}

/* ---- DS4_ERGO_IMATRIX=FILE: the importance of the experts' input columns, for the 2-bit quantizer ----
 * In the layer-at-a-time passes (prompts; not --draft's blocks), for every expert and every token routed to it:
 * the squares of the up matrix's input (the FFN-normed stream), and of the down matrix's input (relu(up x)^2) both
 * weighted by (route weight / rms(expert output))^2 and plain; the token count and the route weights' sum. Written
 * as ds4_ergo_q2.h describes (IMX_*) at the end of the run and, with --serve, after every 4 requests
 * (DS4_ERGO_IMATRIX_CONTINUE=1: the run adds to the file's sums instead of starting from nothing). It reads what
 * the pass computed and changes none of it: the stream hash is the same with and without. */

typedef struct { int il, multi; const int *all, *first, *pairs; const float *weight; } imx_job;
static void imx_run(void *p, size_t b, size_t e) {
    const imx_job *J = p;
    for (size_t j = b; j < e; j++) {
        const int ex = J->all[j];
        imx_acc *r = &g_imx[(size_t)(J->il - 1) * N_EXPERT + (size_t)ex];
        const int cd = g_slab_card[J->il][ex];
        for (int q = J->first[j]; q < J->first[j + 1]; q++) {
            const int t = J->pairs[q] / TOP_K, k = J->pairs[q] % TOP_K;
            const float *x = g_ph + g_p_at[P_X] + (size_t)t * P_SIZE[P_X];
            const size_t mid_at = (size_t)t * P_SIZE[P_MID] + (size_t)k * EXPERT_FF, y_at = (size_t)t * P_SIZE[P_Y] + (size_t)k * HID;
            const float *mid = J->multi ? g_pmid[cd] + mid_at : g_ph + g_p_at[P_MID] + mid_at;
            const float *y = J->multi ? g_py[cd] + y_at : g_ph + g_p_at[P_Y] + y_at;
            double ss = 0;
            for (int i = 0; i < HID; i++) ss += (double)y[i] * (double)y[i];
            const double w = J->weight[(size_t)t * TOP_K + (size_t)k], sc = w * w / (ss / HID + (double)RMS_EPS);
            for (int i = 0; i < HID; i++) r->up[i] += (double)x[i] * (double)x[i];
            for (int i = 0; i < EXPERT_FF; i++) {
                const double m2 = (double)mid[i] * (double)mid[i];
                r->down[i] += sc * m2;
                r->plain[i] += m2;
            }
            r->count++;
            r->wsum += w;
        }
    }
}

/* DS4_ERGO_IMATRIX_CONTINUE=1: the sums of an existing file are the start (a calibration in several runs) */
static void imx_load(void) {
    FILE *f = fopen(g_imx_path, "rb");
    if (!f) { fprintf(stderr, "ds4-ergo: DS4_ERGO_IMATRIX_CONTINUE: no %s yet, starting from nothing\n", g_imx_path); return; }
    uint8_t head[IMX_HEADER];
    int32_t hv[6];
    if (fread(head, 1, sizeof(head), f) != sizeof(head)) die("%s: too short", g_imx_path);
    memcpy(hv, head + 8, sizeof(hv));
    if (memcmp(head, "ERGOIMX1", 8) || hv[0] != 1 || hv[2] != N_LAYER || hv[3] != N_EXPERT || hv[4] != HID || hv[5] != EXPERT_FF)
        die("%s is not an importance file of this model", g_imx_path);
    memcpy(&g_imx_positions, head + 32, 8);
    memcpy(&g_imx_requests, head + 40, 8);
    uint8_t *b = xmalloc(IMX_RECORD);
    for (size_t i = 0; i < (size_t)(N_LAYER - 1) * N_EXPERT; i++) {
        imx_acc *r = &g_imx[i];
        if (fread(b, 1, IMX_RECORD, f) != IMX_RECORD) die("%s: too short", g_imx_path);
        memcpy(&r->count, b, 8);
        memcpy(&r->wsum, b + 8, 8);
        const float *v = (const float *)(b + 32);
        for (int k = 0; k < IMX_UP; k++) r->up[k] = v[k];
        for (int k = 0; k < IMX_DOWN; k++) r->down[k] = v[IMX_UP + k];
        for (int k = 0; k < IMX_DOWN; k++) r->plain[k] = v[IMX_UP + IMX_DOWN + k];
    }
    free(b);
    fclose(f);
    fprintf(stderr, "ds4-ergo: DS4_ERGO_IMATRIX_CONTINUE: going on from %llu positions of %llu requests in %s\n",
            (unsigned long long)g_imx_positions, (unsigned long long)g_imx_requests, g_imx_path);
}

static void imx_save(void) {
    char tmp[4200];
    snprintf(tmp, sizeof(tmp), "%.4000s.tmp", g_imx_path);
    FILE *f = fopen(tmp, "wb");
    if (!f) { fprintf(stderr, "ds4-ergo: DS4_ERGO_IMATRIX: cannot write %s: %s\n", tmp, strerror(errno)); return; }
    uint8_t head[IMX_HEADER];
    memset(head, 0, sizeof(head));
    memcpy(head, "ERGOIMX1", 8);
    const int32_t hv[6] = {1, IMX_FIRST, N_LAYER, N_EXPERT, HID, EXPERT_FF};
    memcpy(head + 8, hv, sizeof(hv));
    memcpy(head + 32, &g_imx_positions, 8);
    memcpy(head + 40, &g_imx_requests, 8);
    int ok = fwrite(head, 1, sizeof(head), f) == sizeof(head);
    float *buf = xmalloc(IMX_RECORD);
    for (size_t i = 0; ok && i < (size_t)(N_LAYER - 1) * N_EXPERT; i++) {
        const imx_acc *r = &g_imx[i];
        uint8_t *b = (uint8_t *)buf;
        memset(b, 0, 32);
        memcpy(b, &r->count, 8);
        memcpy(b + 8, &r->wsum, 8);
        float *v = (float *)(b + 32);
        for (int k = 0; k < IMX_UP; k++) v[k] = (float)r->up[k];
        for (int k = 0; k < IMX_DOWN; k++) v[IMX_UP + k] = (float)r->down[k];
        for (int k = 0; k < IMX_DOWN; k++) v[IMX_UP + IMX_DOWN + k] = (float)r->plain[k];
        ok = fwrite(b, 1, IMX_RECORD, f) == IMX_RECORD;
    }
    free(buf);
    if (fclose(f) != 0 || !ok || rename(tmp, g_imx_path) != 0) { fprintf(stderr, "ds4-ergo: DS4_ERGO_IMATRIX: cannot write %s\n", g_imx_path); return; }
    uint64_t reached = 0;
    for (size_t i = 0; i < (size_t)(N_LAYER - 1) * N_EXPERT; i++) reached += g_imx[i].count > 0;
    fprintf(stderr, "ds4-ergo: DS4_ERGO_IMATRIX: %llu positions of %llu requests written to %s; %llu of %d experts reached\n",
            (unsigned long long)g_imx_positions, (unsigned long long)g_imx_requests, g_imx_path, (unsigned long long)reached, (N_LAYER - 1) * N_EXPERT);
}

/* ---- DS4_ERGO_LOGITS=PREFIX: every prompt position's next-token distribution, for comparing two models ----
 * In the layer-at-a-time passes (not --draft's blocks): the output head for every position of the prompt (the same
 * sums as the head of a generated token), and to PREFIX.lg a record each: the request (from 0), the position, its
 * token, the prompt's next token (-1 for the last), the log of the sum of exp(logits), the next token's logit, and
 * the LG_K largest logits with their ids, largest first (lowest id first among equals). With
 * DS4_ERGO_LOGITS_REF=FILE (an earlier run's .lg on the same requests), PREFIX.kl gets a line for each position:
 * request, position, token, KL(reference || this run) over the reference's LG_K most likely tokens and the rest as
 * one, whether this run's most likely token is the reference's, and the negative log likelihood of the next token
 * in this run and in the reference; the run's last lines sum them up. PREFIX.nll has a line for every position with
 * a next token: request, position, token, next token, its negative log likelihood (log of the sum of exp(logits) in
 * double, less its logit) and the most likely token. DS4_ERGO_LOGITS_LAST=N: only the last N positions of each
 * request (the head is computed for no others). */
enum { LG_K = 64 };
typedef struct { int32_t request, pos, token, next; float lse, logit_next; int32_t top_id[LG_K]; float top_logit[LG_K]; } lg_rec;
static FILE *g_lg, *g_lg_ref, *g_lg_kl, *g_lg_nllf;
static int g_lg_on, g_lg_request;
static int g_lg_last;                       /* DS4_ERGO_LOGITS_LAST=N: only a request's last N positions */
static double g_lg_kl_sum, g_lg_nll, g_lg_nll_ref;
static uint64_t g_lg_n, g_lg_top1, g_lg_n_next;
static void block_heads(const model *m, const float *H, int n, int *best);

typedef struct { const float *logits; lg_rec *rec; int n; double *lse; } lg_job;
static void lg_run(void *p, size_t b, size_t e) {
    const lg_job *J = p;
    for (size_t t = b; t < e; t++) {
        const float *l = J->logits + t * (size_t)VOCAB;
        lg_rec *r = &J->rec[t];
        float top = -INFINITY;
        for (int i = 0; i < VOCAB; i++) if (l[i] > top) top = l[i];
        double sum = 0;
        for (int i = 0; i < VOCAB; i++) sum += exp((double)l[i] - (double)top);
        J->lse[t] = (double)top + log(sum);
        r->lse = (float)J->lse[t];
        r->logit_next = r->next >= 0 ? l[r->next] : 0.0f;
        int n = 0;                                      /* the LG_K largest, kept sorted: largest first, lower id first */
        for (int i = 0; i < VOCAB; i++) {
            if (n == LG_K && !(l[i] > r->top_logit[LG_K - 1])) continue;
            int at = n < LG_K ? n++ : LG_K - 1;
            while (at > 0 && l[i] > r->top_logit[at - 1]) { r->top_logit[at] = r->top_logit[at - 1]; r->top_id[at] = r->top_id[at - 1]; at--; }
            r->top_logit[at] = l[i];
            r->top_id[at] = i;
        }
    }
}

/* the n positions' streams after the last layer, H [n][HID], at positions pos0..; tokens their tokens */
static void logits_dump(const model *m, const float *H, const int *tokens, int pos0, int n) {
    static lg_rec rec[EG_MAX_TOK];
    static double lse[EG_MAX_TOK];
    for (int t0 = 0; t0 < n; t0 += EG_MAX_TOK) {
        const int nt = n - t0 < EG_MAX_TOK ? n - t0 : EG_MAX_TOK;
        int best[EG_MAX_TOK];
        block_heads(m, H + (size_t)t0 * HID, nt, best);
        for (int t = 0; t < nt; t++) {
            memset(&rec[t], 0, sizeof(rec[t]));
            rec[t].request = g_lg_request;
            rec[t].pos = pos0 + t0 + t;
            rec[t].token = tokens[t0 + t];
            rec[t].next = t0 + t + 1 < n ? tokens[t0 + t + 1] : -1;
        }
        lg_job J = {g_bh + BL(0), rec, nt, lse};
        parallel_for((size_t)nt, 1, lg_run, &J);
        for (int t = 0; t < nt; t++) {
            lg_rec *r = &rec[t];
            if (fwrite(r, sizeof(*r), 1, g_lg) != 1) die("DS4_ERGO_LOGITS: cannot write");
            /* the next token's negative log likelihood in double (the log of the sum of exp in double), and the most
             * likely token (the lowest id among equal logits) */
            if (r->next >= 0)
                fprintf(g_lg_nllf, "%d %d %d %d %.9f %d\n", r->request, r->pos, r->token, r->next, lse[t] - (double)g_bh[BL(t) + (size_t)r->next], r->top_id[0]);
            if (!g_lg_ref) continue;
            lg_rec ref;
            if (fread(&ref, sizeof(ref), 1, g_lg_ref) != 1) die("DS4_ERGO_LOGITS_REF: the reference ends before request %d position %d", r->request, r->pos);
            if (ref.request != r->request || ref.pos != r->pos || ref.token != r->token)
                die("DS4_ERGO_LOGITS_REF: the reference has request %d position %d token %d where this run has %d, %d, %d", ref.request, ref.pos, ref.token, r->request, r->pos, r->token);
            const float *l = g_bh + BL(t);
            double kl = 0, P = 0, Q = 0;
            for (int i = 0; i < LG_K; i++) {
                const double lp = (double)ref.top_logit[i] - (double)ref.lse, lq = (double)l[ref.top_id[i]] - (double)r->lse;
                kl += exp(lp) * (lp - lq);
                P += exp(lp);
                Q += exp(lq);
            }
            const double rp = 1.0 - P > 1e-12 ? 1.0 - P : 0.0, rq = 1.0 - Q > 1e-12 ? 1.0 - Q : 1e-12;
            if (rp > 0) kl += rp * log(rp / rq);
            const int top1 = r->top_id[0] == ref.top_id[0];
            g_lg_n++;
            g_lg_kl_sum += kl;
            g_lg_top1 += (uint64_t)top1;
            double nll = 0, nll_ref = 0;
            if (r->next >= 0) {
                nll = (double)r->lse - (double)r->logit_next;
                nll_ref = (double)ref.lse - (double)ref.logit_next;
                g_lg_nll += nll;
                g_lg_nll_ref += nll_ref;
                g_lg_n_next++;
            }
            fprintf(g_lg_kl, "%d %d %d %.6g %d %.6g %.6g\n", r->request, r->pos, r->token, kl, top1, r->next >= 0 ? nll : NAN, r->next >= 0 ? nll_ref : NAN);
        }
    }
}

/* The same pass serves a block of --draft (a token and its drafts): H_out [n][HID] then receives every token's
 * stream after the last layer, taps [n][5][HID] every token's stream after the drafter's five layers (those the
 * model has; the caller clears the rest), and with `later` the routers' choices are only written down there: the
 * caller counts and logs them for the positions that are kept (a position that is thrown away must not count as a
 * use of its experts). */
static void prompt_by_layer(const model *m, state *st, const int *prompt, int pos0, int n, float *h_last, float *H_out, float *taps, block_routes *later) {
    const int window = n < PROMPT_WINDOW ? n : PROMPT_WINDOW;
    if (!g_prompt_tok) {
        const char *e = getenv("DS4_ERGO_PROMPT_TOKENS");
        g_prompt_tok = e && atoi(e) >= 1 && atoi(e) <= EG_MAX_TOK ? atoi(e) : EG_MAX_TOK;
        e = getenv("DS4_ERGO_PROMPT_EXPERT_TOKENS");
        g_expert_tok = e && atoi(e) >= 1 && atoi(e) <= EG_EXPERT_TOK ? atoi(e) : EG_EXPERT_TOK;
        e = getenv("DS4_ERGO_PROMPT_AHEAD");
        if (e) g_prompt_ahead = atoi(e);
    }
    /* a long prompt: each layer's experts are asked for as soon as the layer before has no more use for the cards' slabs */
    const int ahead = g_prompt_ahead > 0 && n >= g_prompt_ahead && !later;
    int ahead_layer = -1, ahead_in[N_EXPERT];
    prompt_room(window);
    float *P = g_ph;
    float *H = xmalloc((size_t)n * HID * sizeof(float));
    float *weight = xmalloc((size_t)window * TOP_K * sizeof(float));
    int *pick = xmalloc((size_t)window * TOP_K * sizeof(int)), *pairs = xmalloc((size_t)window * TOP_K * sizeof(int));
    for (int t = 0; t < n; t++) memcpy(H + (size_t)t * HID, m->embed + (size_t)prompt[t] * HID, HID * sizeof(float));
    float *D = NULL;                                        /* --dump: [n][1 + layers][HID] */
    const size_t rec = (size_t)(g_n_layers + 1);
    if (g_dump) {
        if ((size_t)n * rec * HID * sizeof(float) > ((size_t)8 << 30)) die("--dump: a prompt of %d tokens is too long to dump", n);
        D = xmalloc((size_t)n * rec * HID * sizeof(float));
        for (int t = 0; t < n; t++) memcpy(D + (size_t)t * rec * HID, H + (size_t)t * HID, HID * sizeof(float));
    }
    if (ahead && g_n_layers > 1 && experts_ahead(m, 1, ahead_in)) ahead_layer = 1;      /* layer 0 has none */
    for (int il = 0; il < g_n_layers; il++) {
        const layer_w *L = &m->layers[il];
        const cards cs = cards_of(il);
        if (D && il > 0)                                    /* the streams after the layer before this one */
            for (int t = 0; t < n; t++) memcpy(D + ((size_t)t * rec + (size_t)il) * HID, H + (size_t)t * HID, HID * sizeof(float));
        for (int w0 = 0; w0 < n; w0 += window) {
            const int wn = n - w0 < window ? n - w0 : window;
            float *Hw = H + (size_t)w0 * HID;
            double seg = now_s();
            #define SEG(kind) do { const double t_ = now_s(); g_pp[kind] += t_ - seg; seg = t_; } while (0)
            CPU(C_ATTN_IN, tokens_stage(L, Hw, P, NULL, NULL, wn, 0, -1));
            SEG(PP_HOST);
            put_all(cs, P_X, wn);
            product_all(cs, D_WQKV, il, P_X, P_QKV, wn, QKV_OUT, HID, F_ROUND);
            get_all(cs, P_QKV, wn, QKV_OUT);
            cards_wait(cs, W_QKV);
            SEG(PP_DENSE);
            CPU(C_ATTN_MIX, attention(L, st, il, pos0 + w0, wn, P + AT(0, P_QKV), P_SIZE[P_QKV], P + AT(0, P_MIX), P_SIZE[P_MIX]));
            SEG(PP_ATTN);
            put_all(cs, P_MIX, wn);
            product_all(cs, D_WO, il, P_MIX, P_PROJ, wn, HID, HID, F_ROUND);
            get_all(cs, P_PROJ, wn, HID);
            cards_wait(cs, W_OUT);
            SEG(PP_DENSE);
            CPU(C_ATTN_OUT, tokens_stage(L, Hw, P, NULL, NULL, wn, 1, -1));
            SEG(PP_HOST);
            put_all(cs, P_X, wn);
            if (L->dense) {
                product_all(cs, D_UP0, 0, P_X, P_MID, wn, DENSE_FF, HID, F_ROUND | F_RELU2);
                share_all(cs, P_MID, wn, DENSE_FF);
                product_all(cs, D_DOWN0, 0, P_MID, P_PROJ, wn, HID, DENSE_FF, F_ROUND);
                get_all(cs, P_PROJ, wn, HID);
                cards_wait(cs, W_FFN);
                SEG(PP_DENSE);
                CPU(C_FFN_OUT, tokens_stage(L, Hw, P, NULL, NULL, wn, 2, -1));
                SEG(PP_HOST);
                continue;
            }
            product_all(cs, D_GATE, il, P_X, P_GATE, wn, N_EXPERT, HID, 0);
            get_all(cs, P_GATE, wn, N_EXPERT);
            if (cs.n == 1) cards_mark(cs);
            product_all(cs, D_SUP, il, P_X, P_SMID, wn, SHARED_FF, HID, F_ROUND | F_RELU2);
            if (cs.n == 1) {
                product_all(cs, D_SDOWN, il, P_SMID, P_SH, wn, HID, SHARED_FF, F_ROUND);
                cards_wait_mark(cs, W_FFN);
            } else {
                get_all(cs, P_SMID, wn, SHARED_FF);
                cards_wait(cs, W_FFN);
            }
            SEG(PP_DENSE);
            CPU(C_ROUTE, tokens_stage(L, Hw, P, pick, weight, wn, 3, -1));  /* where each token's experts are */
            for (int t = 0; t < wn; t++) {
                if (later) {
                    memcpy(later->pick[il][w0 + t], pick + t * TOP_K, TOP_K * sizeof(int));
                    memcpy(later->weight[il][w0 + t], weight + t * TOP_K, TOP_K * sizeof(float));
                    continue;
                }
                note_route(st, il, pos0 + w0 + t, pick + t * TOP_K, weight + t * TOP_K);
                for (int k = 0; k < TOP_K; k++) g_uses[il][pick[t * TOP_K + k]]++;
            }
            /* every expert the window needs, once, and which (token, place) pairs use each */
            int all[N_EXPERT], was_in[N_EXPERT], index_of[N_EXPERT], first[N_EXPERT + 1], fill[N_EXPERT], n_all = 0;
            const int asked = ahead_layer == il;            /* the whole layer's experts were asked for ahead: the list is all of them */
            memset(index_of, -1, sizeof(index_of));
            for (int e = 0; asked && e < N_EXPERT; e++) { index_of[e] = e; all[n_all++] = e; was_in[e] = ahead_in[e]; }
            for (int i = 0; i < wn * TOP_K; i++)
                if (index_of[pick[i]] < 0) { index_of[pick[i]] = n_all; all[n_all++] = pick[i]; }
            memset(first, 0, sizeof(first));
            for (int i = 0; i < wn * TOP_K; i++) first[index_of[pick[i]] + 1]++;
            for (int j = 0; j < n_all; j++) first[j + 1] += first[j];
            memcpy(fill, first, sizeof(fill));
            for (int i = 0; i < wn * TOP_K; i++) pairs[fill[index_of[pick[i]]]++] = i;
            SEG(PP_ROUTER);
            if (!asked) experts_begin(L, il, all, n_all, was_in);       /* the reads start */
            else
                for (int j = 0; j < n_all; j++) g_ahead_unused += first[j + 1] == first[j] && !was_in[j];
            ahead_layer = -1;
            SEG(PP_LIST);
            if (cs.n > 1) {
                put_all(cs, P_SMID, wn);
                product_all(cs, D_SDOWN, il, P_SMID, P_SH, wn, HID, SHARED_FF, F_ROUND);
            }
            /* The experts in memory first, then each as it arrives. A launch takes up to EG_MAX_TOK products, of
             * one expert for several tokens or of several experts: what is ready goes together, and before a wait
             * for an expert that is still being read everything gathered so far is sent. */
            gather gt = {cs, il, 0, {0}, {0}, {0}, {0}};
            if (g_dispatch_order < 0) { const char *e = getenv("DS4_ERGO_DISPATCH"); g_dispatch_order = e && !strcmp(e, "order"); }
            for (int j = 0; j < n_all; j++)                 /* those in memory, in the list's order */
                if (was_in[j] && first[j + 1] > first[j]) expert_users(&gt, all[j], pairs + first[j], first[j + 1] - first[j]);
            int left[N_EXPERT], n_left = 0;
            for (int j = 0; j < n_all; j++)
                if (!was_in[j] && first[j + 1] > first[j]) left[n_left++] = j;
            if (g_dispatch_order)                           /* --- DS4_ERGO_DISPATCH=order: in the list's order */
                for (int i = 0; i < n_left; i++) {
                    const int j = left[i];
                    if (!experts_ready(j)) {
                        gather_flush(&gt);
                        experts_wait_one(j);
                        note_later(left + i + 1, n_left - i - 1);
                    }
                    note_launch(j);
                    expert_users(&gt, all[j], pairs + first[j], first[j + 1] - first[j]);
                }
            else
                while (n_left) {                            /* each as soon as it is in its slab */
                    int keep = 0, launched = 0;
                    for (int i = 0; i < n_left; i++) {
                        const int j = left[i];
                        if (!experts_ready(j)) { left[keep++] = j; continue; }
                        note_launch(j);
                        expert_users(&gt, all[j], pairs + first[j], first[j + 1] - first[j]);
                        launched++;
                    }
                    n_left = keep;
                    if (!launched) {                        /* what is gathered goes before the wait */
                        gather_flush(&gt);
                        experts_wait_any(left, n_left);
                    }
                }
            gather_flush(&gt);
            experts_end();
            SEG(PP_EXPERTS);
            get_all(cs, P_SH, wn, HID);
            if (cs.n == 1) get_all(cs, P_Y, wn, TOP_K * HID);
            else if (!g_tp_both)                            /* every card's outputs whole; each token takes its experts' from the right one */
                for (int i = 0; i < cs.n; i++)
                    eg_get(g_card[cs.first + i].g, g_py[cs.first + i], g_card[cs.first + i].P + AT(0, P_Y), (size_t)wn * P_SIZE[P_Y] * sizeof(float));
            if (g_imx && !later) {                          /* DS4_ERGO_IMATRIX: the experts' middles too */
                if (cs.n == 1) get_all(cs, P_MID, wn, TOP_K * EXPERT_FF);
                else
                    for (int i = 0; i < cs.n; i++)
                        eg_get(g_card[cs.first + i].g, g_pmid[cs.first + i], g_card[cs.first + i].P + AT(0, P_MID), (size_t)wn * P_SIZE[P_MID] * sizeof(float));
            }
            cards_wait(cs, W_FFN);
            SEG(PP_AFTER);
            /* the layer's last window is through the cards: the next layer's experts may take any slab but their own */
            if (ahead && w0 + wn >= n && experts_ahead(m, il + 1, ahead_in)) ahead_layer = il + 1;
            SEG(PP_LIST);
            if (g_imx && !later) {
                imx_job J = {il, cs.n > 1, all, first, pairs, weight};
                parallel_for((size_t)n_all, 1, imx_run, &J);
                if (il == 1) g_imx_positions += (uint64_t)wn;
            }
            CPU(C_COMBINE, tokens_stage(L, Hw, P, pick, weight, wn, 4, cs.n > 1 && !g_tp_both ? il : -1));
            SEG(PP_HOST);
            #undef SEG
        }
        for (int s = 0; taps && s < DS_TAPS; s++)           /* the stream after this layer is one the drafter reads */
            if (DS_TAP_LAYER[s] == il)
                for (int t = 0; t < n; t++) memcpy(taps + ((size_t)t * DS_TAPS + s) * HID, H + (size_t)t * HID, HID * sizeof(float));
    }
    if (h_last) memcpy(h_last, H + (size_t)(n - 1) * HID, HID * sizeof(float));
    if (H_out) memcpy(H_out, H, (size_t)n * HID * sizeof(float));
    if (!later && g_imx) g_imx_requests++;
    if (!later && g_lg_on) {
        const int skip = g_lg_last > 0 && n > g_lg_last ? n - g_lg_last : 0;
        logits_dump(m, H + (size_t)skip * HID, prompt + skip, pos0 + skip, n - skip);
        g_lg_request++;
    }
    if (D) {
        for (int t = 0; t < n; t++) {
            memcpy(D + ((size_t)t * rec + (size_t)g_n_layers) * HID, H + (size_t)t * HID, HID * sizeof(float));
            if (fwrite(D + (size_t)t * rec * HID, sizeof(float), rec * HID, g_dump) != rec * HID) die("--dump: cannot write");
        }
        free(D);
    }
    free(H);
    free(weight);
    free(pick);
    free(pairs);
}

/* ---- the attention over the cached keys and values, on the host or (--attn card) on a card ----
 *
 * On the host it is ds4_ergo.h's attn_mix, a token at a time; its time grows with the context and with the tokens
 * of a block. With --attn card the two loops that take that time run on a card (ds4_ergo_cuda.cu, attn_scores and
 * attn_blend), on a copy of the layer's keys and values there, in the host's order of operations: the same bits,
 * and so the same stream hash. What stays on the host is the header's own code: the norms and rotation of this
 * token's queries and keys (attn_keep) and each head's weights from its scores (attn_weights). */
enum { ATTN_BATCH = 32 };                   /* tokens to a launch */
static int g_attn_card = 1;                 /* --attn host turns it off */
static float *g_aq, *g_aw, *g_ao;           /* host, page-locked: a batch's queries, scores or weights, results */
static uint16_t *g_akv;                     /* and its keys and values as bfloat16: [2][ATTN_BATCH][1024] */
static double g_t_attn_card;

static card *attn_card(int il) { return g_tp ? &g_card[il % g_n_cards] : g_card_of[il]; }

typedef struct { const layer_w *L; state *st; int il, pos0; const float *qkv; size_t qkv_step; } keep_job;
static void keep_run(void *p, size_t b, size_t e) {
    const keep_job *j = p;
    const size_t row = (size_t)N_KV_HEAD * HEAD_DIM, heads = (size_t)N_HEAD * HEAD_DIM;
    for (size_t t = b; t < e; t++) {
        const int pos = j->pos0 + (int)t;
        attn_keep(j->L, j->st, j->il, pos, j->qkv + t * j->qkv_step, g_aq + t * heads);
        const float *k = j->st->k + ((size_t)j->il * (size_t)j->st->n_ctx + (size_t)pos) * row, *v = j->st->v + ((size_t)j->il * (size_t)j->st->n_ctx + (size_t)pos) * row;
        for (size_t i = 0; i < row; i++) {
            g_akv[t * row + i] = ds_h(k[i]);
            g_akv[((size_t)ATTN_BATCH + t) * row + i] = ds_h(v[i]);
        }
    }
}

typedef struct { const layer_w *L; int pos0, stride; } weights_job;
static void weights_run(void *p, size_t b, size_t e) {
    const weights_job *j = p;
    for (size_t u = b; u < e; u++) {
        const int pos = j->pos0 + (int)(u / N_HEAD);
        attn_weights(g_aw + u * (size_t)j->stride, pos - attn_first(j->L, pos) + 1);
    }
}

/* layer il's attention for n tokens at positions pos0 and on: token t's projection output is qkv + t * qkv_step,
 * its 64 heads' mixed values go to mix + t * mix_step (host memory; steps in float32) */
static void attention(const layer_w *L, state *st, int il, int pos0, int n, const float *qkv, size_t qkv_step, float *mix, size_t mix_step) {
    if (!g_attn_card) {
        for (int t = 0; t < n; t++) attn_mix(L, st, il, pos0 + t, qkv + (size_t)t * qkv_step, mix + (size_t)t * mix_step);
        return;
    }
    card *c = attn_card(il);
    const size_t row = (size_t)N_KV_HEAD * HEAD_DIM, heads = (size_t)N_HEAD * HEAD_DIM;
    const float scaling = 1.0f / sqrtf((float)HEAD_DIM);
    for (int t0 = 0; t0 < n; t0 += ATTN_BATCH) {
        const int m = n - t0 < ATTN_BATCH ? n - t0 : ATTN_BATCH, first_pos = pos0 + t0, last = first_pos + m - 1;
        const int stride = last - attn_first(L, last) + 1;      /* the most keys a token of the batch has */
        keep_job kj = {L, st, il, first_pos, qkv + (size_t)t0 * qkv_step, qkv_step};
        parallel_for((size_t)m, 1, keep_run, &kj);
        const double t1 = now_s();
        eg_put(c->g, c->AK[il] + (size_t)first_pos * row, g_akv, (size_t)m * row * 2);
        eg_put(c->g, c->AV[il] + (size_t)first_pos * row, g_akv + (size_t)ATTN_BATCH * row, (size_t)m * row * 2);
        eg_put(c->g, c->AQ, g_aq, (size_t)m * heads * sizeof(float));
        eg_attn(c->g, 0, c->AK[il], c->AV[il], c->AQ, c->AW, c->AO, first_pos, m, L->sliding ? WINDOW : 0, stride, scaling);
        eg_get(c->g, g_aw, c->AW, (size_t)m * N_HEAD * stride * sizeof(float));
        eg_wait(c->g);
        double waited = now_s() - t1;
        weights_job j = {L, first_pos, stride};
        parallel_for((size_t)m * N_HEAD, 16, weights_run, &j);
        const double t2 = now_s();
        eg_put(c->g, c->AW, g_aw, (size_t)m * N_HEAD * stride * sizeof(float));
        eg_attn(c->g, 1, c->AK[il], c->AV[il], c->AQ, c->AW, c->AO, first_pos, m, L->sliding ? WINDOW : 0, stride, scaling);
        eg_get(c->g, g_ao, c->AO, (size_t)m * heads * sizeof(float));
        eg_wait(c->g);
        waited += now_s() - t2;
        g_t_gpu += waited;
        g_t_kind[W_OUT] += waited;
        g_t_attn_card += waited;
        for (int t = 0; t < m; t++) memcpy(mix + (size_t)(t0 + t) * mix_step, g_ao + (size_t)t * heads, heads * sizeof(float));
    }
}

/* ---- drafting ---- */

/* The model's choice after each of n positions of a block (n at most 9), whose streams after the last layer are
 * H [n][HID]: the final norm on the host, the output head for all of them in one or two launches (each row summed as
 * the one-token head sums it), the largest sum's lowest id. */
static void block_heads(const model *m, const float *H, int n, int *best) {
    const cards cs = cards_of(g_n_layers - 1);
    for (int t = 0; t < n; t++) {
        rms_norm(g_bh + BX(t), H + (size_t)t * HID, m->norm, HID);
        bf16_round(g_bh + BX(t), HID);
    }
    for (int i = 0; i < cs.n; i++) {
        card *c = &g_card[cs.first + i];
        const uint32_t r0 = row_from(cs, i, VOCAB), r1 = row_from(cs, i + 1, VOCAB);
        eg_put(c->g, c->B + BX(0), g_bh + BX(0), (size_t)n * HID * sizeof(float));
        for (int t = 0; t < n; t += EG_MAX_TOK)
            wprod(c, D_HEAD, 0, r0, r1, HID, c->B + BX(t), c->B + BL(t) + r0, 0, n - t < EG_MAX_TOK ? n - t : EG_MAX_TOK, HID, VOCAB);
        for (int t = 0; t < n; t++) eg_get(c->g, g_bh + BL(t) + r0, c->B + BL(t) + r0, (size_t)(r1 - r0) * sizeof(float));
    }
    cards_wait(cs, W_HEAD);
    for (int t = 0; t < n; t++) {
        const float *logits = g_bh + BL(t);
        best[t] = 0;
        for (int i = 1; i < VOCAB; i++) if (logits[i] > logits[best[t]]) best[t] = i;
    }
}

/* the output head for the drafter's 8 rows (ds4_ergo_dspark.h, dspark_head_fn): on the drafter's own card if that
 * holds the whole head, else on the cards that have it, each its rows, and the logits by way of the host */
static int draft_head(dspark *d, void *arg) {
    (void)arg;
    const cards cs = cards_of(g_n_layers - 1);
    for (int i = 0; i < g_n_cards; i++) {
        card *c = &g_card[i];
        if (c->g != d->g || !c->w[D_HEAD][0] || (g_tp && g_tp_own)) continue;
        eg_put(d->g, d->S + DSS_X, d->host + DSS_Y, (size_t)DS_BLOCK * HID * sizeof(float));
        wprod(c, D_HEAD, 0, 0, VOCAB, HID, d->S + DSS_X, d->S + DSS_BASE, EG_ROUND, DS_BLOCK, HID, VOCAB);
        eg_wait(d->g);
        return 1;
    }
    for (int i = 0; i < cs.n; i++) {
        card *c = &g_card[cs.first + i];
        const uint32_t r0 = row_from(cs, i, VOCAB), r1 = row_from(cs, i + 1, VOCAB);
        eg_put(c->g, c->B + BX(0), d->host + DSS_Y, (size_t)DS_BLOCK * HID * sizeof(float));
        wprod(c, D_HEAD, 0, r0, r1, HID, c->B + BX(0), c->B + BL(0) + r0, EG_ROUND, DS_BLOCK, HID, VOCAB);
        for (int t = 0; t < DS_BLOCK; t++) eg_get(c->g, d->host + DSS_BASE + (size_t)t * VOCAB + r0, c->B + BL(t) + r0, (size_t)(r1 - r0) * sizeof(float));
    }
    for (int i = 0; i < cs.n; i++) eg_wait(g_card[cs.first + i].g);
    return 0;
}

/* How long a pass over m positions takes, from the passes of this run: each pass's seconds are added to its size's
 * figures, older passes fading (the cards' memory fills as a run goes on). */
static double g_pass_w[DRAFT_ROWS + 1], g_pass_s[DRAFT_ROWS + 1];

static void pass_timed(int m, double seconds) {
    for (int i = 1; i <= DRAFT_ROWS; i++) { g_pass_w[i] *= 0.95; g_pass_s[i] *= 0.95; }
    g_pass_w[m] += 1.0;
    g_pass_s[m] += seconds;
}

/* seconds = a + b * positions, the weighted straight line through the sizes measured; 0 if fewer than two are */
static int pass_time(double *a, double *b) {
    double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    int kinds = 0;
    for (int m = 1; m <= DRAFT_ROWS; m++) {
        if (g_pass_w[m] < 1e-6) continue;
        const double w = g_pass_w[m], y = g_pass_s[m] / w;
        kinds++;
        sw += w; sx += w * m; sy += w * y; sxx += w * m * m; sxy += w * m * y;
    }
    const double den = sw * sxx - sx * sx;
    if (kinds < 2 || den <= 0) return 0;
    *b = (sw * sxy - sx * sy) / den;
    if (*b < 0) *b = 0;
    *a = (sy - *b * sx) / sw;
    if (*a < 1e-6) *a = 1e-6;
    return 1;
}

/* How many of the drafts to give the model, k_max at most. By default all of them (what the public
 * implementations do for this model). With --draft-n conf the confidence head decides: conf[j] is its estimate that
 * draft j is accepted if the ones before it were, so the chance that draft j is reached and kept is
 * conf[0] * ... * conf[j], and n is chosen to give the most tokens a second,
 *     (1 + the sum of those chances for the first n drafts) / seconds of a pass over 1 + n positions,
 * with the seconds measured by this run's own passes. Until two sizes of pass have been timed, the first pass
 * takes all the drafts and the second half of them. */
static int draft_count(const float *conf, int k_max, int passes) {
    double a, b;
    if (!g_draft_by_conf || g_draft != 1) return k_max;
    if (!pass_time(&a, &b)) return passes == 0 ? k_max : (k_max + 1) / 2;
    int best_n = 0;
    double best = 1.0 / (a + b), chance = 1.0, tokens = 1.0;
    for (int n = 1; n <= k_max; n++) {
        chance *= (double)conf[n - 1];
        tokens += chance;
        if (tokens / (a + b * (1 + n)) > best) { best = tokens / (a + b * (1 + n)); best_n = n; }
    }
    return best_n;
}

/* ---- the weights every token needs, onto the cards ---- */

enum { LOAD_BYTES = 64 << 20 };
static uint8_t *g_load_buf;                 /* page-locked, LOAD_BYTES + BLOCK */

/* bytes of a mapped tensor to card memory, by uncached reads of its shard */
static void load_bytes(card *c, void *dst, const void *mapped, size_t bytes) {
    off_t off;
    const int shard = locate(mapped, &off);
    const off_t end = off + (off_t)bytes;
    for (off_t o = off & ~(off_t)(BLOCK - 1); o < end; o += LOAD_BYTES) {
        read_piece r = {shard, 0, o, LOAD_BYTES, 0, 0, 0, 0};
        const off_t e1 = (end + BLOCK - 1) & ~(off_t)(BLOCK - 1);
        if (o + (off_t)r.len > e1) r.len = (size_t)(e1 - o);
        if (!read_whole(g_fd_on[0][shard], &r, g_load_buf) && !read_whole(g_fd_cached[shard], &r, g_load_buf))
            die("reading %s: %s", g_shards[shard].path, strerror(errno));
        const off_t from = o > off ? o : off, to = o + (off_t)r.len < end ? o + (off_t)r.len : end;
        eg_up_put(c->g, (uint8_t *)dst + (from - off), g_load_buf + (from - o), (size_t)(to - from));
        eg_up_wait(c->g);
    }
}

/* a mapped tensor copied to host memory by one uncached read (not through the file cache) */
static void *host_copy(const void *mapped, size_t bytes) {
    off_t off;
    const int shard = locate(mapped, &off);
    const off_t a0 = off & ~(off_t)(BLOCK - 1), e1 = (off + (off_t)bytes + BLOCK - 1) & ~(off_t)(BLOCK - 1);
    read_piece r = {shard, 0, a0, (size_t)(e1 - a0), 0, 0, 0, 0};
    void *buf = NULL;
    if (posix_memalign(&buf, BLOCK, r.len) != 0) die("out of memory");
    if (!read_whole(g_fd_on[0][shard], &r, buf) && !read_whole(g_fd_cached[shard], &r, buf))
        die("reading %s: %s", g_shards[shard].path, strerror(errno));
    return (uint8_t *)buf + (off - a0);
}

static void *dense_take(card *c, size_t bytes) {
    void *p = c->dense + c->dense_used;
    c->dense_used += (bytes + BLOCK - 1) & ~(size_t)(BLOCK - 1);
    if (c->dense_used > c->dense_bytes) die("the weights of card %d were counted wrong", c->id);
    return p;
}

/* the rows of a matrix with n_out rows that a card holds: all of them, or with --tp-dense own the rows it computes */
static void rows_held(const card *c, uint32_t n_out, uint32_t *r0, uint32_t *r1) {
    *r0 = 0;
    *r1 = n_out;
    if (g_tp && g_tp_own) {
        const cards cs = {0, g_n_cards};
        *r0 = row_from(cs, (int)(c - g_card), n_out);
        *r1 = row_from(cs, (int)(c - g_card) + 1, n_out);
    }
}

static size_t held_bytes(const card *c, uint32_t n_out, uint32_t n_in) {
    uint32_t r0, r1;
    rows_held(c, n_out, &r0, &r1);
    return ((size_t)(r1 - r0) * n_in * 2 + BLOCK - 1) & ~(size_t)(BLOCK - 1);
}

/* the same for the matrix of a kind and layer: with --spine q8 a matrix of the spine file takes its codes and scales */
static size_t held(const card *c, int kind, int il, uint32_t n_out, uint32_t n_in) {
    if (!g_sp[kind][il]) return held_bytes(c, n_out, n_in);
    uint32_t r0, r1;
    rows_held(c, n_out, &r0, &r1);
    return (size_t)sp_align((uint64_t)(r1 - r0) * n_in) + (size_t)sp_align((uint64_t)(r1 - r0) * (n_in / SP_BLOCK) * 2);
}

/* bytes [off, off + bytes) of the spine file to card memory, by uncached reads */
static void load_spine_bytes(card *c, void *dst, uint64_t off, size_t bytes) {
    const uint64_t end = off + bytes, e1 = (end + BLOCK - 1) & ~(uint64_t)(BLOCK - 1);
    for (uint64_t o = off & ~(uint64_t)(BLOCK - 1); o < end; o += LOAD_BYTES) {
        const size_t len = o + LOAD_BYTES > e1 ? (size_t)(e1 - o) : (size_t)LOAD_BYTES;
        size_t done = 0;
        int fd = g_sp_fd;
        while (done < len && o + done < g_sp_size) {
            const ssize_t n = pread(fd, g_load_buf + done, len - done, (off_t)(o + done));
            if (n > 0) { done += (size_t)n; continue; }
            if (fd == g_sp_fd_cached) die("reading the spine file: %s", strerror(errno));
            fd = g_sp_fd_cached;            /* an uncached read failed: the rest through the file cache */
        }
        const uint64_t from = o > off ? o : off, to = o + len < end ? o + len : end;
        if (o + done < to) die("the spine file ends early");
        eg_up_put(c->g, (uint8_t *)dst + (from - off), g_load_buf + (from - o), (size_t)(to - from));
        eg_up_wait(c->g);
    }
}

/* --spine q8: the card's rows of a matrix of the spine file, codes then scales */
static void load_q8(card *c, int kind, int il, uint32_t n_out, uint32_t n_in) {
    const sp_entry *e = g_sp[kind][il];
    uint32_t r0, r1;
    rows_held(c, n_out, &r0, &r1);
    const size_t rows = r1 - r0, sb = n_in / SP_BLOCK * 2;
    c->w[kind][il] = dense_take(c, rows * n_in);
    c->ws[kind][il] = dense_take(c, rows * sb);
    c->w_row0[kind][il] = r0;
    load_spine_bytes(c, c->w[kind][il], e->offset + (uint64_t)r0 * n_in, rows * n_in);
    load_spine_bytes(c, c->ws[kind][il], e->offset + sp_codes_bytes(n_out, n_in) + (uint64_t)r0 * sb, rows * sb);
}

/* a matrix stored [n_out][n_in] to the card */
static void load_dense(card *c, int kind, int il, const void *mapped, uint32_t n_out, uint32_t n_in) {
    if (g_sp[kind][il]) { load_q8(c, kind, il, n_out, n_in); return; }
    uint32_t r0, r1;
    rows_held(c, n_out, &r0, &r1);
    const size_t bytes = (size_t)(r1 - r0) * n_in * 2;
    c->w[kind][il] = dense_take(c, bytes);
    c->w_row0[kind][il] = r0;
    load_bytes(c, c->w[kind][il], (const uint8_t *)mapped + (size_t)r0 * n_in * 2, bytes);
}

/* a matrix stored [n_in][n_out], turned on the card into [n_out][n_in]; tmp is card memory for it as stored (with
 * --spine q8 the spine file holds it turned already) */
static void load_turned(card *c, void *tmp, int kind, int il, const void *mapped, uint32_t n_in, uint32_t n_out) {
    if (g_sp[kind][il]) { load_q8(c, kind, il, n_out, n_in); return; }
    uint32_t r0, r1;
    rows_held(c, n_out, &r0, &r1);
    c->w[kind][il] = dense_take(c, (size_t)(r1 - r0) * n_in * 2);
    c->w_row0[kind][il] = r0;
    load_bytes(c, tmp, mapped, (size_t)n_in * n_out * 2);
    eg_transpose_u16(c->g, c->w[kind][il], tmp, n_in, n_out, r0, r1 - r0);
    eg_wait(c->g);
}

static void card_load(card *c, const model *m) {
    const double t0 = now_s();
    const size_t square = (size_t)HID * HID * 2;
    const int has_head = g_tp || c == g_head_card;
    size_t need = 0;
    for (int il = c->layer0; il < c->layer1; il++) {
        need += held(c, D_WQKV, il, QKV_OUT, HID) + held(c, D_WO, il, HID, HID);
        if (m->layers[il].dense) need += held(c, D_UP0, 0, DENSE_FF, HID) + held(c, D_DOWN0, 0, HID, DENSE_FF);
        else need += held(c, D_SUP, il, SHARED_FF, HID) + held(c, D_SDOWN, il, HID, SHARED_FF) + held_bytes(c, N_EXPERT, HID);
    }
    if (has_head) need += held(c, D_HEAD, 0, VOCAB, HID);
    c->dense_bytes = need;
    c->dense = eg_alloc(c->g, need);
    void *tmp = eg_alloc(c->g, square);
    c->S = eg_alloc(c->g, (size_t)S_TOTAL * sizeof(float));
    if (!c->dense || !tmp || !c->S) die("card %d (%s) has no room for %.1f GiB of weights", c->id, eg_name(c->g), (double)need / GIB);
    for (int il = c->layer0; il < c->layer1; il++) {
        const layer_w *L = &m->layers[il];
        if (!g_tp) g_card_of[il] = c;
        load_dense(c, D_WQKV, il, L->wqkv, QKV_OUT, HID);
        load_dense(c, D_WO, il, L->wo, HID, HID);
        if (L->dense) {
            load_dense(c, D_UP0, 0, L->up, DENSE_FF, HID);
            load_dense(c, D_DOWN0, 0, L->down, HID, DENSE_FF);
        } else {
            load_turned(c, tmp, D_SUP, il, L->shared_up, HID, SHARED_FF);
            load_turned(c, tmp, D_SDOWN, il, L->shared_down, SHARED_FF, HID);
            load_turned(c, tmp, D_GATE, il, L->gate, HID, N_EXPERT);
        }
    }
    if (has_head) load_dense(c, D_HEAD, 0, m->head, VOCAB, HID);
    eg_free(c->g, tmp);
    if (has_head && (g_draft || g_lg_on)) {
        c->B = eg_alloc(c->g, ((size_t)DRAFT_ROWS * (HID + VOCAB)) * sizeof(float));
        if (!c->B) die("card %d has no room for a block's logits", c->id);
    }
    c->load_s = now_s() - t0;
}

/* a card's pool of expert slabs: in what is free after its weights (and the drafter, if it is on this card) */
static void card_pool(card *c, double experts_gib) {
    const int has_head = g_tp || c == g_head_card;
    size_t free_bytes, total_bytes;
    eg_memory(c->g, &free_bytes, &total_bytes);
    /* kept back: the prompt's vectors (0.6 GiB for 1024 tokens, more for a longer window) and the runtime's own */
    const double room = (double)free_bytes / GIB - 1.25 - (g_window_tokens > 1024 ? (double)(g_window_tokens - 1024) * (double)p_floats() * sizeof(float) / GIB : 0.0);
    if (experts_gib <= 0 || experts_gib > room) {
        if (experts_gib > room) fprintf(stderr, "ds4-ergo: card %d has %.1f GiB free beside its weights: --experts-gib %.1f lowered to %.1f\n", c->id, (double)free_bytes / GIB, experts_gib, room);
        experts_gib = room;
    }
    c->n_slabs = (int)(experts_gib * GIB / (double)g_unit);
    if (c->n_slabs < 2 * TOP_K) die("card %d has room for %d experts beside its weights; a token needs %d of a layer at once", c->id, c->n_slabs, TOP_K);
    const int n_chunks = (c->n_slabs + SLABS_PER_CHUNK - 1) / SLABS_PER_CHUNK;
    c->chunk = xmalloc((size_t)n_chunks * sizeof(uint8_t *));
    for (int i = 0; i < n_chunks; i++) {
        const int slabs = i + 1 < n_chunks ? SLABS_PER_CHUNK : c->n_slabs - i * SLABS_PER_CHUNK;
        c->chunk[i] = eg_alloc(c->g, (size_t)slabs * g_unit);
        if (!c->chunk[i]) die("card %d refused memory for expert slabs after %.1f GiB of them", c->id, (double)i * SLABS_PER_CHUNK * g_unit / GIB);
    }
    c->slab_owner = xmalloc((size_t)c->n_slabs * sizeof(int32_t));
    c->slab_tick = calloc((size_t)c->n_slabs, sizeof(uint64_t));
    c->slab_units = calloc((size_t)c->n_slabs, 1);
    c->slab_wait = calloc((size_t)c->n_slabs, sizeof(int));
    c->slab_wait_tick = calloc((size_t)c->n_slabs, sizeof(uint64_t));
    if (!c->slab_tick || !c->slab_units || !c->slab_wait || !c->slab_wait_tick) die("out of memory");
    fprintf(stderr, "ds4-ergo: card %d (%s): layers %d-%d%s%s, %.1f GiB of weights copied to it in %.1f s%s; room for %d experts (%.1f GiB)\n",
            c->id, eg_name(c->g), c->layer0, c->layer1 - 1, has_head ? " and the output head" : "",
            !g_tp ? "" : g_tp_own ? ", its share of every product's rows" : ", all rows of every product", (double)c->dense_bytes / GIB, c->load_s,
            g_spine ? " (the spine in 8 bits)" : "", c->n_slabs, (double)c->n_slabs * g_unit / GIB);
    if (g_q2) fprintf(stderr, "ds4-ergo: card %d: the 2-bit variant: a slab is %.2f MiB; an expert of up to that takes one, a larger one two\n", c->id, (double)g_unit / 1048576.0);
}

/* --spine q8: opens the spine file (ds4_ergo_q8.h) and checks that it was made from this model's weights (every
 * matrix's name, shape and the hash of its source bytes); then the matrices to use in 8 bits are those of the file,
 * only those of `use_text` if it is given, less those of `keep_text` (the lists' syntax: sp_parse_list). */
static void spine_open(const model *m, const char *path, const char *use_text, const char *keep_text) {
    static uint8_t use[SP_KINDS][SP_LAYERS], keep[SP_KINDS][SP_LAYERS];
    char err[200];
    if (use_text && sp_parse_list(use_text, use, err, sizeof(err))) die("--spine-use: %s", err);
    if (keep_text && sp_parse_list(keep_text, keep, err, sizeof(err))) die("--spine-keep: %s", err);
    g_sp_fd_cached = open(path, O_RDONLY);
    if (g_sp_fd_cached < 0) die("--spine q8: cannot open %s (%s); make it with ergo-spine8 MODEL_DIR [--out FILE]", path, strerror(errno));
    struct stat st;
    uint8_t head[SP_TABLE];
    uint32_t hv[4];
    if (fstat(g_sp_fd_cached, &st) != 0 || pread(g_sp_fd_cached, head, SP_TABLE, 0) != SP_TABLE) die("--spine q8: cannot read %s", path);
    memcpy(hv, head + 8, sizeof(hv));
    memcpy(&g_sp_size, head + 24, 8);
    if (memcmp(head, "ERGOSPN1", 8) || hv[0] != 1 || hv[2] != SP_BLOCK || hv[3] != SP_ENTRY || g_sp_size != (uint64_t)st.st_size || !hv[1] || hv[1] > 4096)
        die("--spine q8: %s is not a whole spine file of version 1 (ergo-spine8 writes it)", path);
    const int n = (int)hv[1];
    sp_entry *ent = xmalloc((size_t)n * sizeof(sp_entry));
    if (pread(g_sp_fd_cached, ent, (size_t)n * sizeof(sp_entry), SP_TABLE) != (ssize_t)((size_t)n * sizeof(sp_entry))) die("--spine q8: cannot read %s", path);
    int used = 0, by_kind[SP_KINDS] = {0};
    double q_bytes = 0, bf_bytes = 0;
    for (int i = 0; i < n; i++) {
        const sp_entry *e = &ent[i];
        const int k = e->kind, il = e->layer;
        if (k >= SP_KINDS || k == SP_GATE || il >= N_LAYER || e->type != 1) die("--spine q8: %s: entry %d is of no kind this engine knows", path, i);
        char want[160];
        const void *src = NULL;
        uint32_t n_out = 0, n_in = 0, turned = 0;
        const layer_w *L = &m->layers[il];
        if ((k == SP_UP0 || k == SP_DOWN0 || k == SP_HEAD) && il != 0) die("--spine q8: %s: entry %d has a layer", path, i);
        if (il >= g_n_layers && k != SP_HEAD) continue;     /* --layers: not loaded */
        switch (k) {
        case SP_WQKV: snprintf(want, sizeof(want), "layers.%d.attention.wqkv.weight", il); src = L->wqkv; n_out = QKV_OUT; n_in = HID; break;
        case SP_WO: snprintf(want, sizeof(want), "layers.%d.attention.wo.weight", il); src = L->wo; n_out = HID; n_in = HID; break;
        case SP_SUP: snprintf(want, sizeof(want), "layers.%d.feed_forward.shared_up_proj", il); src = L->shared_up; n_out = SHARED_FF; n_in = HID; turned = 1; break;
        case SP_SDOWN: snprintf(want, sizeof(want), "layers.%d.feed_forward.shared_down_proj", il); src = L->shared_down; n_out = HID; n_in = SHARED_FF; turned = 1; break;
        case SP_UP0: snprintf(want, sizeof(want), "layers.0.feed_forward.up.weight"); src = m->layers[0].up; n_out = DENSE_FF; n_in = HID; break;
        case SP_DOWN0: snprintf(want, sizeof(want), "layers.0.feed_forward.down.weight"); src = m->layers[0].down; n_out = HID; n_in = DENSE_FF; break;
        default: snprintf(want, sizeof(want), "output.weight"); src = m->head; n_out = VOCAB; n_in = HID; break;
        }
        if (!src || strncmp(e->name, want, sizeof(e->name)) || e->n_out != n_out || e->n_in != n_in || e->transposed != turned)
            die("--spine q8: %s: entry %d (%.80s) is not %s of %u x %u", path, i, e->name, want, n_out, n_in);
        if ((e->offset & (SP_ALIGN - 1)) || e->offset + sp_codes_bytes(n_out, n_in) + sp_scale_bytes(n_out, n_in) > g_sp_size)
            die("--spine q8: %s: %s lies outside the file", path, want);
        if (sp_hash(src, (uint64_t)n_out * n_in * 2) != e->src_hash)
            die("--spine q8: %s was not made from this model's %s (its bytes differ): make it again with ergo-spine8", path, want);
        if (g_sp[k][il]) die("--spine q8: %s holds %s twice", path, want);
        if ((use_text && !use[k][il]) || keep[k][il]) continue;
        g_sp[k][il] = e;
        used++;
        by_kind[k]++;
        q_bytes += (double)(sp_codes_bytes(n_out, n_in) + sp_scale_bytes(n_out, n_in));
        bf_bytes += (double)n_out * n_in * 2;
    }
    g_sp_fd = open(path, O_RDONLY | O_DIRECT);
    if (g_sp_fd < 0) g_sp_fd = g_sp_fd_cached;
    fprintf(stderr, "ds4-ergo: --spine q8, NOT the released weights' results: %d of the %d matrices of %s in 8 bits (", used, n, path);
    for (int k = 0, first = 1; k < SP_KINDS; k++)
        if (by_kind[k]) { fprintf(stderr, "%s%s %d", first ? "" : ", ", SP_KIND_NAME[k], by_kind[k]); first = 0; }
    fprintf(stderr, "), %.2f GiB in place of %.2f GiB\n", q_bytes / GIB, bf_bytes / GIB);
}

/* a running hash of streams: two runs that print the same value computed the same numbers to the bit */
static uint64_t g_stream_hash = 1469598103934665603ull;
static void hash_stream(const float *h) {
    const uint8_t *p = (const uint8_t *)h;
    for (size_t i = 0; i < HID * sizeof(float); i++) g_stream_hash = (g_stream_hash ^ p[i]) * 1099511628211ull;
}

/* numbers separated by commas into out (cap at most); how many there were */
/* a list of ids given as text or as the name of a file that holds it */
static int ids_of(const char *arg, int **out) {
    FILE *f = fopen(arg, "r");
    char *text = NULL;
    if (f) {
        text = calloc(1, 1 << 22);
        if (!text || !fread(text, 1, (1 << 22) - 1, f)) die("%s is empty", arg);
        fclose(f);
    }
    const int n = parse_ids(text ? text : arg, out);
    free(text);
    return n;
}

static int parse_list(const char *text, double *out, int cap) {
    int n = 0;
    while (*text) {
        char *endp;
        const double v = strtod(text, &endp);
        if (endp == text) die("a number was expected at \"%.20s\"", text);
        if (n < cap) out[n] = v;
        n++;
        text = endp;
        while (*text == ',' || *text == ' ') text++;
    }
    return n;
}

int main(int argc, char **argv) {
    const char *dir = NULL, *ids_text = NULL, *check = NULL, *routes = NULL, *dump = NULL, *mirror[MAX_DRIVES - 1] = {NULL};
    const char *gpu_text = NULL, *split_text = NULL, *experts_text = NULL, *drafter = NULL, *draft_from = NULL, *draft_as = "oracle", *follow_from = NULL, *pool_save_to = NULL, *pool_load_from = NULL;
    const char *spine_file = NULL, *spine_use = NULL, *spine_keep = NULL;
    double host_gib = 0;
    int share_cards = 0;
    int n_mirror = 0;
    int n_gen = 16, n_repeat = 1, stream = 0, serve = 0, ctx = 4096;
    /* DS4_ERGO_ARGS="--tp --host-gib 24": further arguments, for a program that starts the engine with its own
     * (tools/ergo/ergo_chat.py --engine ds4-ergo-cuda) */
    if (getenv("DS4_ERGO_ARGS")) {
        char *more = strdup(getenv("DS4_ERGO_ARGS"));
        char **all = xmalloc(((size_t)argc + strlen(more) / 2 + 2) * sizeof(char *));
        memcpy(all, argv, (size_t)argc * sizeof(char *));
        for (char *word = strtok(more, " "); word; word = strtok(NULL, " ")) all[argc++] = word;
        argv = all;
    }
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--ids") && i + 1 < argc) ids_text = argv[++i];
        else if (!strcmp(argv[i], "--gen") && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--experts-gib") && i + 1 < argc) experts_text = argv[++i];
        else if (!strcmp(argv[i], "--host-gib") && i + 1 < argc) host_gib = atof(argv[++i]);
        else if ((!strcmp(argv[i], "--gpu") || !strcmp(argv[i], "--gpus")) && i + 1 < argc) gpu_text = argv[++i];
        else if (!strcmp(argv[i], "--split") && i + 1 < argc) split_text = argv[++i];
        else if (!strcmp(argv[i], "--draft")) g_draft = 1;
        else if (!strcmp(argv[i], "--drafter") && i + 1 < argc) drafter = argv[++i];
        else if (!strcmp(argv[i], "--draft-max") && i + 1 < argc) g_draft_max = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--draft-from") && i + 1 < argc) draft_from = argv[++i];
        else if (!strcmp(argv[i], "--follow") && i + 1 < argc) follow_from = argv[++i];
        else if (!strcmp(argv[i], "--pool-save") && i + 1 < argc) pool_save_to = argv[++i];
        else if (!strcmp(argv[i], "--pool-load") && i + 1 < argc) pool_load_from = argv[++i];
        else if (!strcmp(argv[i], "--read-cache") && i + 1 < argc) g_cache_gib = atof(argv[++i]);
        else if (!strcmp(argv[i], "--draft-as") && i + 1 < argc) draft_as = argv[++i];
        else if (!strcmp(argv[i], "--draft-n") && i + 1 < argc) {
            const char *v = argv[++i];
            if (!strcmp(v, "conf")) g_draft_by_conf = 1;
            else if (strcmp(v, "all")) die("--draft-n is all or conf");
        }
        else if (!strcmp(argv[i], "--share-cards")) share_cards = 1;
        else if (!strcmp(argv[i], "--attn") && i + 1 < argc) {
            const char *v = argv[++i];
            if (!strcmp(v, "host")) g_attn_card = 0;
            else if (strcmp(v, "card")) die("--attn is host or card");
        }
        else if (!strcmp(argv[i], "--spine") && i + 1 < argc) {
            const char *v = argv[++i];
            if (!strcmp(v, "q8")) g_spine = 1;
            else if (!strcmp(v, "bf16")) g_spine = 0;
            else die("--spine is bf16 (as released, the default) or q8");
        }
        else if (!strcmp(argv[i], "--spine-file") && i + 1 < argc) spine_file = argv[++i];
        else if (!strcmp(argv[i], "--spine-use") && i + 1 < argc) spine_use = argv[++i];
        else if (!strcmp(argv[i], "--spine-keep") && i + 1 < argc) spine_keep = argv[++i];
        else if (!strcmp(argv[i], "--tp")) g_tp = 1;
        else if (!strcmp(argv[i], "--tp-experts") && i + 1 < argc) {
            const char *v = argv[++i];
            if (!strcmp(v, "both")) g_tp_both = 1;
            else if (strcmp(v, "one")) die("--tp-experts is one or both");
        }
        else if (!strcmp(argv[i], "--tp-dense") && i + 1 < argc) {
            const char *v = argv[++i];
            if (!strcmp(v, "own")) g_tp_own = 1;
            else if (strcmp(v, "both")) die("--tp-dense is both or own");
        }
        else if (!strcmp(argv[i], "--repeat") && i + 1 < argc) n_repeat = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mirror") && i + 1 < argc) {
            if (n_mirror == MAX_DRIVES - 1) die("--mirror: %d further copies at most", MAX_DRIVES - 1);
            mirror[n_mirror++] = argv[++i];
        }
        else if (!strcmp(argv[i], "--stream")) stream = 1;
        else if (!strcmp(argv[i], "--serve")) serve = 1;
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--check") && i + 1 < argc) check = argv[++i];
        else if (!strcmp(argv[i], "--routes") && i + 1 < argc) routes = argv[++i];
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
        else if (!strcmp(argv[i], "--layers") && i + 1 < argc) g_n_layers = atoi(argv[++i]);
        else if (argv[i][0] != '-' && !dir) dir = argv[i];
        else die("unknown argument %s", argv[i]);
    }
    if (!dir || (!ids_text && !serve)) die("usage: ds4-ergo-cuda MODEL_DIR --ids 1,2,3 [--gen N] [--gpu N | --gpu A,B [--split L | --tp [--tp-dense own]]] [--experts-gib G[,G]] [--host-gib G] [--draft [--draft-max N] [--draft-n conf]] [--repeat N] [--mirror DIR] [--check PREFIX] [--routes FILE] [--stream] | --serve [--ctx N]");
    if (n_gen < 1 || n_repeat < 1) die("--gen and --repeat are at least 1");
    if ((spine_file || spine_use || spine_keep) && !g_spine) die("--spine-file, --spine-use and --spine-keep go with --spine q8");
    if (getenv("DS4_ERGO_BF16_REVERSE")) {
        char err[200];
        const char *v = getenv("DS4_ERGO_BF16_REVERSE");
        if (sp_parse_list(!strcmp(v, "1") ? "all" : v, g_rev, err, sizeof(err))) die("DS4_ERGO_BF16_REVERSE: %s", err);
        fprintf(stderr, "ds4-ergo: DS4_ERGO_BF16_REVERSE=%s, testing only: those bfloat16 products of the spine add in another order; not the released results\n", v);
    }
    if (getenv("DS4_ERGO_HOST_MAX_GIB")) {
        g_host_max_gib = atof(getenv("DS4_ERGO_HOST_MAX_GIB"));
        if (!(g_host_max_gib >= 0 && g_host_max_gib <= 1024)) die("DS4_ERGO_HOST_MAX_GIB is 0 to 1024 (GiB)");
    }
    if (host_gib < 0 || host_gib > g_host_max_gib)
        die("--host-gib is 0 to %.0f: the engine page-locks at most that and 4 GiB more (by default 26: this machine must not have more than 32 GiB of "
            "its memory page-locked; DS4_ERGO_HOST_MAX_GIB changes the cap)", g_host_max_gib);
    if (g_cache_gib != 0 && (g_cache_gib < 1 || g_cache_gib > 48)) die("--read-cache is 1 to 48 (GiB of the file cache for the experts read last)");
    if (follow_from) {
        if (g_draft || draft_from || serve) die("--follow is for a plain run: not with --draft, --draft-from or --serve");
        g_n_follow = ids_of(follow_from, &g_follow);
    }
    if (draft_from) {
        /* drafts for testing the block's mechanics without the drafter: a plain run's own generated tokens, as they
         * are (every draft must be accepted) or each made wrong (none may be, and the output must not change) */
        g_n_given = ids_of(draft_from, &g_given);
        if (!strcmp(draft_as, "oracle")) g_draft = 2;
        else if (!strcmp(draft_as, "wrong")) g_draft = 3;
        else if (!strcmp(draft_as, "mixed")) g_draft = 4;
        else die("--draft-as is oracle, wrong or mixed");
    }
    if (g_draft_max < 0 || g_draft_max > DS_BLOCK) die("--draft-max is 0 to %d", DS_BLOCK);
    if (g_draft && (check || dump)) die("--draft does not go with --check or --dump");
    if (g_n_layers < 1 || g_n_layers > N_LAYER) die("--layers is 1..%d", N_LAYER);
    if (dump && (serve || n_repeat != 1)) die("--dump is for one run: no --serve or --repeat");
    if (serve && (ids_text || check || n_repeat != 1 || ctx < 2)) die("--serve takes its prompts from standard input: no --ids, --check or --repeat; --ctx is at least 2");
    if (getenv("DS4_ERGO_IMATRIX")) {
        if (g_draft) die("DS4_ERGO_IMATRIX is not for --draft");
        g_imx_path = getenv("DS4_ERGO_IMATRIX");
        g_imx = calloc((size_t)(N_LAYER - 1) * N_EXPERT, sizeof(imx_acc));
        if (!g_imx) die("out of memory for the importance sums");
        if (getenv("DS4_ERGO_IMATRIX_CONTINUE")) imx_load();
    }
    if (getenv("DS4_ERGO_LOGITS")) {
        char path[1300];
        if (g_draft) die("DS4_ERGO_LOGITS is not for --draft");
        snprintf(path, sizeof(path), "%s.lg", getenv("DS4_ERGO_LOGITS"));
        if (!(g_lg = fopen(path, "wb"))) die("cannot write %s: %s", path, strerror(errno));
        snprintf(path, sizeof(path), "%s.nll", getenv("DS4_ERGO_LOGITS"));
        if (!(g_lg_nllf = fopen(path, "w"))) die("cannot write %s: %s", path, strerror(errno));
        fprintf(g_lg_nllf, "request position token next nll most_likely\n");
        if (getenv("DS4_ERGO_LOGITS_LAST")) g_lg_last = atoi(getenv("DS4_ERGO_LOGITS_LAST"));
        if (getenv("DS4_ERGO_LOGITS_REF")) {
            if (!(g_lg_ref = fopen(getenv("DS4_ERGO_LOGITS_REF"), "rb"))) die("cannot read %s: %s", getenv("DS4_ERGO_LOGITS_REF"), strerror(errno));
            snprintf(path, sizeof(path), "%s.kl", getenv("DS4_ERGO_LOGITS"));
            if (!(g_lg_kl = fopen(path, "w"))) die("cannot write %s: %s", path, strerror(errno));
            fprintf(g_lg_kl, "request position token kl top1_same nll nll_reference\n");
        }
        g_lg_on = 1;
    }
    int *prompt = NULL;
    int n_prompt = ids_text ? parse_ids(ids_text, &prompt) : 0;
    if (!n_prompt && !serve) die("--ids is empty");

    /* the cards and their layers */
    double gpus[MAX_CARDS], splits[MAX_CARDS], experts_gib[MAX_CARDS] = {0};
    if (!gpu_text) gpu_text = g_tp ? "0,1" : "0";
    g_n_cards = parse_list(gpu_text, gpus, MAX_CARDS);
    if (g_n_cards < 1 || g_n_cards > MAX_CARDS) die("--gpu: 1 to %d cards", MAX_CARDS);
    if (g_tp && (g_n_cards < 2 || split_text)) die("--tp is for two cards or more (--gpu 0,1) and takes no --split");
    if ((g_tp_own || g_tp_both) && !g_tp) die("--tp-dense and --tp-experts are for --tp");
    const int n_split = split_text ? parse_list(split_text, splits, MAX_CARDS) : 0;
    if (split_text && n_split != g_n_cards - 1) die("--split: %d cards have %d boundaries", g_n_cards, g_n_cards - 1);
    const int n_experts = experts_text ? parse_list(experts_text, experts_gib, MAX_CARDS) : 0;
    if (n_experts > 1 && n_experts != g_n_cards) die("--experts-gib: one figure, or one for each of the %d cards", g_n_cards);
    for (int i = 0; i < g_n_cards; i++) {
        card *c = &g_card[i];
        c->id = (int)gpus[i];
        for (int k = 0; k < i; k++) if (g_card[k].id == c->id) die("--gpu: card %d is named twice", c->id);
        c->layer0 = i && !g_tp ? g_card[i - 1].layer1 : 0;
        c->layer1 = g_tp || i + 1 == g_n_cards ? g_n_layers : split_text ? (int)splits[i] : (int)((long)N_LAYER * (i + 1) / g_n_cards);
        if (c->layer1 > g_n_layers) c->layer1 = g_n_layers;
        if (c->layer1 <= c->layer0) die("--split: card %d would have no layer (the boundaries rise, between 1 and %d)", c->id, g_n_layers - 1);
        if (n_experts == 1) experts_gib[i] = experts_gib[0];
        if (experts_gib[i] < 0) die("--experts-gib is not negative");
    }
    g_head_card = &g_card[g_n_cards - 1];

    double t0 = now_s();
    g_layers_needed = g_n_layers;
    {                                       /* the 2-bit variant: MODEL_DIR/experts/index.json */
        char path[1400];
        snprintf(path, sizeof(path), "%s/experts/index.json", dir);
        g_q2 = g_experts_elsewhere = access(path, R_OK) == 0;
        if (g_q2 && g_tp_both) die("--tp-experts both is not for the 2-bit variant");
    }
    open_shards(dir);
    static model m;
    load_model(&m);
    g_model = &m;
    experts_setup(&m, dir);
    if (g_spine) {
        char path[1400];
        snprintf(path, sizeof(path), "%s/ergo-spine-q8.bin", dir);
        spine_open(&m, spine_file ? spine_file : path, spine_use, spine_keep);
    }
    g_fd_on[0] = xmalloc((size_t)g_n_shards * sizeof(int));
    g_fd_cached = xmalloc((size_t)g_n_shards * sizeof(int));
    for (int i = 0; i < g_n_shards; i++) {
        /* uncached: an expert is kept in its slab, not a second time in the file cache */
        g_fd_on[0][i] = open(g_shards[i].path, O_RDONLY | O_DIRECT);
        g_fd_cached[i] = open(g_shards[i].path, O_RDONLY);
        if (g_fd_cached[i] < 0) die("cannot open %s: %s", g_shards[i].path, strerror(errno));
        if (g_fd_on[0][i] < 0) {
            static int told;
            if (!told) { told = 1; fprintf(stderr, "ds4-ergo: %s cannot be opened for uncached reads (%s); reading through the file cache\n", g_shards[i].path, strerror(errno)); }
            g_fd_on[0][i] = g_fd_cached[i];
        }
    }
    g_rd.per_drive[0] = 8;
    for (int k = 0; k < n_mirror; k++) {
        int *fds = xmalloc((size_t)g_n_shards * sizeof(int));
        int found = 0;
        for (int i = 0; i < g_n_shards; i++) {
            char path[2300];
            const char *name = strrchr(g_shards[i].path, '/');
            struct stat st2;
            snprintf(path, sizeof(path), "%s%s%s", mirror[k], i >= g_n_model_shards ? "/experts" : "", name ? name : g_shards[i].path);
            fds[i] = open(path, O_RDONLY | O_DIRECT);
            if (fds[i] >= 0 && (fstat(fds[i], &st2) != 0 || (uint64_t)st2.st_size != g_shards[i].size)) { close(fds[i]); fds[i] = -1; }
            if (fds[i] >= 0) found++;
        }
        fprintf(stderr, "ds4-ergo: another copy in %s: %d of %d shards%s\n", mirror[k], found, g_n_shards, found ? "" : "; not used");
        if (!found) { free(fds); continue; }
        g_fd_on[g_n_drives] = fds;
        g_rd.per_drive[g_n_drives++] = 8;
    }
    /* Reader threads, as measured on this machine with its array first: alone it reads a token's experts fastest
     * with 8 readers of 4 MiB (more readers gain 2 % on a prompt and lose 4 % in generation); with a second drive
     * 12 and 8 gave the most of both. */
    if (g_n_drives > 1) g_rd.per_drive[0] = 12;
    /* DS4_ERGO_READ_KB=N[:N...]: KiB a read of the first drive and of each further copy asks for. By default 4096 for
     * the first and 1024 for the others: what this machine's drives read fastest in (its array 29 GiB/s in reads of
     * 2 MiB and more against 21 in reads of 1 MiB; its single NVMe drive 10 GiB/s at 1 MiB and 6 at 2 MiB). The
     * list of reads is cut in pieces of the smallest of them, and a drive's reader takes as many as make its size. */
    {
        size_t kb[MAX_DRIVES], least = 0;
        const char *text = getenv("DS4_ERGO_READ_KB");
        for (int d = 0; d < g_n_drives; d++) {
            kb[d] = d ? 1024 : 4096;
            if (text && atoi(text) >= 64) kb[d] = (size_t)atoi(text) & ~(size_t)3;
            if (text) { text = strchr(text, ':'); if (text) text++; }
            if (!least || kb[d] < least) least = kb[d];
        }
        g_rd.piece = least << 10;
        for (int d = 0; d < g_n_drives; d++) g_rd.run[d] = (int)(kb[d] / least) > 0 ? (int)(kb[d] / least) : 1;
    }
    /* DS4_ERGO_READERS=N[:N...]: reader threads of the first drive and of each further copy, in the order given */
    const char *readers = getenv("DS4_ERGO_READERS");
    for (int d = 0; readers && d < g_n_drives; d++) {
        if (atoi(readers) > 0) g_rd.per_drive[d] = atoi(readers) > 256 ? 256 : atoi(readers);
        readers = strchr(readers, ':');
        if (readers) readers++;
    }

    /* The experts' output scales (8 MiB a layer, a row of 32 KiB for each expert a token uses) are read from the
     * mapped shards by the stages: copied to host memory here, so that a token does not wait for a page of them. */
    for (int il = 1; il < g_n_layers; il++)
        m.layers[il].expert_norm = host_copy(m.layers[il].expert_norm, (size_t)N_EXPERT * HID * sizeof(float));

    if (eg_count() < 1) die("no CUDA card");
    g_s = locked_alloc((size_t)S_TOTAL * sizeof(float));
    g_load_buf = locked_alloc(LOAD_BYTES + BLOCK);
    g_n_stage = getenv("DS4_ERGO_STAGE_SLOTS") && atoi(getenv("DS4_ERGO_STAGE_SLOTS")) >= 2 ? atoi(getenv("DS4_ERGO_STAGE_SLOTS")) : 24;
    g_stage = locked_alloc((size_t)g_n_stage * STAGE_BYTES);
    g_rd.free_stage = xmalloc((size_t)g_n_stage * sizeof(int));
    for (int i = 0; i < g_n_stage; i++) g_rd.free_stage[g_rd.n_free_stage++] = i;
    g_n_host = (int)(host_gib * GIB / (double)g_unit);
    if (g_q2) g_n_host &= ~1;                                       /* an even number: the last pair is whole */
    if (g_n_host) {
        const int n_chunks = (g_n_host + SLABS_PER_CHUNK - 1) / SLABS_PER_CHUNK;
        g_host_chunk = xmalloc((size_t)n_chunks * sizeof(uint8_t *));
        for (int i = 0; i < n_chunks; i++)
            g_host_chunk[i] = locked_alloc((size_t)(i + 1 < n_chunks ? SLABS_PER_CHUNK : g_n_host - i * SLABS_PER_CHUNK) * g_unit);
        g_host_owner = xmalloc((size_t)g_n_host * sizeof(int32_t));
        g_host_tick = calloc((size_t)g_n_host, sizeof(uint64_t));
        g_host_claimed = calloc((size_t)g_n_host, sizeof(uint64_t));
        g_host_wanted = calloc((size_t)g_n_host, sizeof(uint64_t));
        g_host_units = xmalloc((size_t)g_n_host);
        if (!g_host_tick || !g_host_claimed || !g_host_wanted) die("out of memory");
        for (int i = 0; i < g_n_host; i++) { g_host_owner[i] = -1; g_host_units[i] = 1; }
    }
    for (int i = 0; i < g_n_cards; i++) {
        /* The engine takes all the memory that is free on its cards: it does not start beside another program. */
        size_t free0, total0;
        g_card[i].g = eg_open(g_card[i].id);
        eg_memory(g_card[i].g, &free0, &total0);
        if (total0 - free0 > ((size_t)3 << 29) && !share_cards)
            die("card %d: %.1f GiB of its memory is held by another program; not started (--share-cards, with --experts-gib to leave it room, runs beside it)",
                g_card[i].id, (double)(total0 - free0) / GIB);
    }
    const int n_ctx = serve ? ctx : n_prompt + n_gen - 1;
    for (int i = 0; i < g_n_cards; i++) card_load(&g_card[i], &m);
    if (g_draft == 1) {
        /* the drafter goes to the card with more room; that card's pool of experts is what is left after it */
        char path[1400];
        int at = 0;
        size_t most = 0;
        for (int i = 0; i < g_n_cards; i++) {
            size_t free_bytes, total_bytes;
            eg_memory(g_card[i].g, &free_bytes, &total_bytes);
            if (free_bytes > most) { most = free_bytes; at = i; }
        }
        if (drafter) snprintf(path, sizeof(path), "%s", drafter);
        else snprintf(path, sizeof(path), "%s/../Ergo-dspark/model.safetensors", dir);
        dspark_open(&g_ds, g_card[at].g, path, n_ctx, m.embed, draft_head, NULL);
        g_locked += (size_t)DSS_TOTAL * sizeof(float);
        fprintf(stderr, "ds4-ergo: the drafter is on card %d\n", g_card[at].id);
    }
    if (g_draft || g_lg_on) g_bh = locked_alloc((size_t)DRAFT_ROWS * (HID + VOCAB) * sizeof(float));
    if (g_attn_card) {
        const size_t kv = (size_t)n_ctx * N_KV_HEAD * HEAD_DIM * 2, heads = (size_t)ATTN_BATCH * N_HEAD * HEAD_DIM * sizeof(float);
        const size_t scores = (size_t)ATTN_BATCH * N_HEAD * (size_t)n_ctx * sizeof(float);
        for (int il = 0; il < g_n_layers; il++) {
            card *c = attn_card(il);
            c->AK[il] = eg_alloc(c->g, kv);
            c->AV[il] = eg_alloc(c->g, kv);
            if (!c->AQ) { c->AQ = eg_alloc(c->g, heads); c->AW = eg_alloc(c->g, scores); c->AO = eg_alloc(c->g, heads); }
            if (!c->AK[il] || !c->AV[il] || !c->AQ || !c->AW || !c->AO) die("card %d has no room for the keys and values of %d positions", c->id, n_ctx);
        }
        g_aq = locked_alloc(heads);
        g_ao = locked_alloc(heads);
        g_aw = locked_alloc(scores);
        g_akv = locked_alloc((size_t)2 * ATTN_BATCH * N_KV_HEAD * HEAD_DIM * 2);
    }
    {
        const char *e = getenv("DS4_ERGO_PROMPT_WINDOW");
        if (e && atoi(e) >= DRAFT_ROWS && atoi(e) <= PROMPT_WINDOW_MAX) g_prompt_window = atoi(e);
        const int longest = serve ? ctx : n_prompt;
        g_window_tokens = longest < g_prompt_window ? longest : g_prompt_window;
    }
    for (int i = 0; i < g_n_cards; i++) card_pool(&g_card[i], experts_gib[i]);
    if (g_spine) {
        double w = 0, pool = 0;
        int slabs = 0;
        for (int i = 0; i < g_n_cards; i++) { w += (double)g_card[i].dense_bytes; pool += (double)g_card[i].n_slabs * (double)g_unit; slabs += g_card[i].n_slabs; }
        fprintf(stderr, "ds4-ergo: --spine q8: %.1f GiB of weights on the cards, the pool of experts %d slabs = %.1f GiB in all\n", w / GIB, slabs, pool / GIB);
    }
    if (g_tp_both) {                        /* the same slabs on every card: as many as the card with fewest */
        int least = g_card[0].n_slabs;
        for (int i = 1; i < g_n_cards; i++) if (g_card[i].n_slabs < least) least = g_card[i].n_slabs;
        for (int i = 0; i < g_n_cards; i++) g_card[i].n_slabs = least;
        fprintf(stderr, "ds4-ergo: --tp-experts both: every expert on every card, room for %d (%.1f GiB)\n", least, (double)least * EXPERT_BYTES / GIB);
    }
    threads_start();
    {
        const char *e = getenv("DS4_ERGO_WAVES");
        g_waves = e ? atoi(e) : 1;
        g_upload_whole = getenv("DS4_ERGO_UPLOAD_WHOLE") != NULL;
    }
    fprintf(stderr, "ds4-ergo: %d shards mapped and %d card%s ready in %.1f s; %.2f GiB of host memory page-locked", g_n_shards, g_n_cards,
            g_n_cards > 1 ? "s" : "", now_s() - t0, (double)g_locked / GIB);
    if (g_n_host && !g_q2) fprintf(stderr, ", room in it for %d experts that fall out of the cards' memory (%.1f GiB)", g_n_host, (double)g_n_host * g_unit / GIB);
    if (g_n_host && g_q2) fprintf(stderr, ", room in it for %d slabs of experts that fall out of the cards' memory (%.1f GiB; a slab as on the cards)", g_n_host, (double)g_n_host * g_unit / GIB);
    fputc('\n', stderr);

    state st = {0};
    st.n_ctx = n_ctx;
    if (g_draft) {                          /* room for a block of 9 positions even after a shorter prompt */
        const int longest = serve ? ctx : n_prompt;
        prompt_room(longest > PROMPT_WINDOW ? PROMPT_WINDOW : longest < DRAFT_ROWS ? DRAFT_ROWS : longest);
    }
    const size_t cache = (size_t)N_LAYER * (size_t)st.n_ctx * N_KV_HEAD * HEAD_DIM * sizeof(float);
    st.k = xmalloc(cache);
    st.v = xmalloc(cache);
    st.expert_seen = calloc((size_t)N_LAYER * N_EXPERT, 1);
    for (int i = 0; i < HEAD_DIM / 2; i++) st.inv_freq[i] = 1.0 / pow(ROPE_THETA, (double)(2 * i) / (double)HEAD_DIM);
    if (routes && !(st.routes = fopen(routes, "w"))) die("cannot write %s: %s", routes, strerror(errno));
    if (dump) {
        char path[1300];
        snprintf(path, sizeof(path), "%s.hidden.f32", dump);
        if (!(g_dump = fopen(path, "wb"))) die("cannot write %s: %s", path, strerror(errno));
    }
    FILE *ref = NULL;
    float *ref_h = NULL;
    if (check) {
        char path[1300];
        snprintf(path, sizeof(path), "%s.hidden.f32", check);
        if (!(ref = fopen(path, "rb"))) die("cannot read %s: %s", path, strerror(errno));
        ref_h = xmalloc(HID * sizeof(float));
    }

    static float h[HID];
    float *S = g_s;
    const int check_layers = getenv("DS4_ERGO_CHECK_LAYERS") != NULL;   /* with --check: position 0, layer by layer */
    const int quiet = getenv("DS4_ERGO_QUIET") != NULL;                 /* no line per position */
    const int margins = getenv("DS4_ERGO_MARGINS") != NULL;             /* with each next token: the second choice and how far behind it is */
    int *generated = xmalloc((size_t)n_gen * sizeof(int)), *first_pass = xmalloc((size_t)n_gen * sizeof(int));
    int n_generated = 0, n_first = 0;
    double worst_check = 0;
    /* --serve: a request is a line "gen N ids 1,2,3" on standard input, the whole conversation's ids each time.
     * The positions whose tokens are the same as what the state already holds (have) are not computed again:
     * their keys and values are there, and the experts they used may still be in memory. The reply's ids are
     * written one to a line as they are generated, then "end". */
    int *have = xmalloc((size_t)st.n_ctx * sizeof(int)), n_have = 0;
    char *line = NULL;
    size_t line_cap = 0;
    if (pool_save_to) {                     /* a signal ends the run after the token at work, and the pool is written; a second one ends it at once */
        struct sigaction sa;
        memset(&sa, 0, sizeof(sa));
        sa.sa_handler = on_signal;
        sa.sa_flags = SA_RESETHAND;
        sigaction(SIGINT, &sa, NULL);
        sigaction(SIGTERM, &sa, NULL);
    }
    if (pool_load_from) pool_load(&m, pool_load_from);
    if (getenv("DS4_ERGO_ASKS") && !(g_asks = fopen(getenv("DS4_ERGO_ASKS"), "w"))) die("cannot write %s: %s", getenv("DS4_ERGO_ASKS"), strerror(errno));
    for (int request = 0; (serve || request == 0) && !g_stop; request++) {
        int kept = 0;                                       /* positions taken over from the request before */
        if (serve) {
            const ssize_t got = getline(&line, &line_cap, stdin);
            if (got <= 0) break;
            int want = 0;
            const char *ids = strstr(line, "ids ");
            if (sscanf(line, "gen %d", &want) != 1 || want < 1 || !ids) { printf("error a request is: gen N ids 1,2,3\n"); fflush(stdout); continue; }
            free(prompt);
            n_prompt = parse_ids(ids + 4, &prompt);
            if (!n_prompt || n_prompt + want - 1 > st.n_ctx) {
                printf("error %d prompt tokens and %d to generate need more positions than --ctx %d\n", n_prompt, want, st.n_ctx);
                fflush(stdout);
                n_prompt = 0;
                continue;
            }
            n_gen = want;
            free(generated);
            free(first_pass);
            generated = xmalloc((size_t)n_gen * sizeof(int));
            first_pass = xmalloc((size_t)n_gen * sizeof(int));
            while (kept < n_have && kept < n_prompt - 1 && have[kept] == prompt[kept]) kept++;
        }
        /* the prompt a layer at a time, unless it is checked token by token against a reference or
         * DS4_ERGO_PROMPT_BY_TOKEN asks for the token-by-token order (the same numbers, more reads) */
        const int by_layer = !check && n_prompt - kept > 1 && getenv("DS4_ERGO_PROMPT_BY_TOKEN") == NULL;
        if (g_asks) fprintf(g_asks, "# request %d: %d prompt tokens, %d kept, %d to generate\n", request + 1, n_prompt, kept, n_gen);
        if (by_layer && serve) prompt_room(ctx < PROMPT_WINDOW ? ctx : PROMPT_WINDOW);
        for (int pass = 0; pass < n_repeat && !g_stop; pass++) {
            int next = -1;
            double gen_time = 0, gen_gpu = 0, gen_read = 0, prompt_time = 0;
            uint64_t gen_bytes = 0, gen_hits = 0, gen_misses = 0, prompt_misses = g_misses, prompt_bytes = g_bytes_read;
            n_generated = 0;
            g_stream_hash = 1469598103934665603ull;
            int follow_next = -1, f_differ = 0;
            float f_worst = 0;
            if (by_layer) {
                const double t1 = now_s(), read1 = g_t_read, gpu1 = g_t_gpu;
                float *taps = g_draft == 1 ? calloc((size_t)(n_prompt - kept) * DS_FEAT, sizeof(float)) : NULL;
                if (g_draft == 1 && !taps) die("out of memory for the prompt's streams for the drafter");
                prompt_by_layer(&m, &st, prompt + kept, kept, n_prompt - kept, h, NULL, taps, NULL);
                if (taps) dspark_context(&g_ds, taps, kept, n_prompt - kept);
                free(taps);
                prompt_time = now_s() - t1;
                if (!quiet)
                    fprintf(stderr, "ds4-ergo: the prompt's %d tokens, a layer at a time: %.2f s (GPU %.2f, reading %.2f: %llu experts, %.1f GiB)\n", n_prompt - kept, prompt_time,
                            g_t_gpu - gpu1, g_t_read - read1, (unsigned long long)(g_misses - prompt_misses), (double)(g_bytes_read - prompt_bytes) / GIB);
            }
            for (int pos = by_layer ? n_prompt - 1 : kept; pos < n_prompt + n_gen - 1 && !g_stop; pos++) {
                const int token = pos < n_prompt ? prompt[pos] : next;
                const double t1 = now_s(), gpu1 = g_t_gpu, read1 = g_t_read;
                const uint64_t bytes1 = g_bytes_read, hits1 = g_hits, misses1 = g_misses;
                double token_check = 0;
                int check_layer = -1;
                const int layers_done = by_layer && pos == n_prompt - 1;   /* h is the prompt's last stream already */
                if (!layers_done) memcpy(h, m.embed + (size_t)token * HID, HID * sizeof(float));
                if (g_dump && !layers_done) fwrite(h, sizeof(float), HID, g_dump);
                if (ref && fread(ref_h, sizeof(float), HID, ref) != HID) { fclose(ref); ref = NULL; }
                static float tap1[DS_FEAT];                 /* this position's streams for the drafter (those the model has) */
                for (int il = 0; il < g_n_layers && !layers_done; il++) {
                    layer_cuda(&m, &st, il, pos, h);
                    for (int s = 0; g_draft == 1 && s < DS_TAPS; s++)
                        if (DS_TAP_LAYER[s] == il) memcpy(tap1 + (size_t)s * HID, h, HID * sizeof(float));
                    if (g_dump) fwrite(h, sizeof(float), HID, g_dump);
                    if (ref && fread(ref_h, sizeof(float), HID, ref) == HID) {
                        double worst = 0, scale = 0;
                        for (int i = 0; i < HID; i++) {
                            const double d = fabs((double)h[i] - (double)ref_h[i]);
                            if (d > worst) worst = d;
                            if (fabs((double)ref_h[i]) > scale) scale = fabs((double)ref_h[i]);
                        }
                        if (scale > 0 && worst / scale > token_check) { token_check = worst / scale; check_layer = il; }
                        if (check_layers && pos == 0) fprintf(stderr, "ds4-ergo: position 0 after layer %d: %.3g of the largest value\n", il, scale > 0 ? worst / scale : 0.0);
                    } else if (ref) { fclose(ref); ref = NULL; }
                }
                if (g_draft == 1 && !layers_done) dspark_context(&g_ds, tap1, pos, 1);
                int best = -1, second = -1;
                float lead = 0;                             /* how far the first choice's sum is ahead of the second's */
                if (pos >= n_prompt - 1) {
                    const cards cs = cards_of(g_n_layers - 1);      /* the head is with the last layer */
                    hash_stream(h);
                    rms_norm(S + S_X, h, m.norm, HID);
                    bf16_round(S + S_X, HID);
                    put(cs, S_X, HID);
                    bf16(cs, D_HEAD, 0, S_X, S_LOGITS, VOCAB, HID, 0);
                    get(cs, S_LOGITS, VOCAB);
                    cards_wait(cs, W_HEAD);
                    const float *logits = S + S_LOGITS;
                    best = 0;
                    for (int i = 1; i < VOCAB; i++) if (logits[i] > logits[best]) best = i;
                    if (margins) {
                        second = best ? 0 : 1;
                        for (int i = 0; i < VOCAB; i++) if (i != best && logits[i] > logits[second]) second = i;
                        lead = logits[best] - logits[second];
                    }
                    if (n_generated < g_n_follow) {         /* --follow: go on with the other engine's token */
                        const int other = g_follow[n_generated];
                        if (other < 0 || other >= VOCAB) die("--follow: token %d is not in the vocabulary", other);
                        if (other != best) {
                            int ahead = 0;                  /* tokens this engine rates above the other's */
                            for (int i = 0; i < VOCAB; i++) ahead += logits[i] > logits[other];
                            fprintf(stderr, "ds4-ergo: pass %d: generated token %d (counted from 0): this engine chooses %d (sum %.5f), the followed tokens have %d "
                                    "(sum %.5f: behind by %.5f, this engine's choice number %d); going on with %d\n",
                                    pass + 1, n_generated, best, (double)logits[best], other, (double)logits[other], (double)(logits[best] - logits[other]), ahead + 1, other);
                            f_differ++;
                            if (logits[best] - logits[other] > f_worst) f_worst = logits[best] - logits[other];
                        }
                        follow_next = other;
                    } else follow_next = -1;
                }
                const double dt = now_s() - t1;
                if (!quiet) {
                    fprintf(stderr, "ds4-ergo: position %d (token %d): %.3f s (GPU %.3f, reading %.3f: %llu of %d experts, %.2f GiB)", pos, token, dt,
                            g_t_gpu - gpu1, g_t_read - read1, (unsigned long long)(g_misses - misses1), TOP_K * (N_LAYER - 1),
                            (double)(g_bytes_read - bytes1) / GIB);
                    if (check_layer >= 0) fprintf(stderr, "; furthest from the reference %.2g of the largest value, after layer %d", token_check, check_layer);
                    if (best >= 0) fprintf(stderr, "; next token %d", best);
                    if (second >= 0) fprintf(stderr, " (second choice %d, behind by %.4g)", second, (double)lead);
                    fputc('\n', stderr);
                }
                if (token_check > worst_check) worst_check = token_check;
                if (pos < n_prompt) prompt_time += dt;
                else {
                    gen_time += dt; gen_gpu += g_t_gpu - gpu1; gen_read += g_t_read - read1;
                    gen_bytes += g_bytes_read - bytes1; gen_hits += g_hits - hits1; gen_misses += g_misses - misses1;
                }
                if (pos < n_prompt - 1) continue;
                next = follow_next >= 0 ? follow_next : best;
                generated[n_generated++] = best;
                if ((stream || serve) && pass == 0) { printf("%d\n", best); fflush(stdout); }
                if (next == TOKEN_EOS || next == TOKEN_END_TURN || n_generated == n_gen) break;
                if (g_draft) break;                         /* from here on in blocks, below */
            }
            /* --draft. `next` is the model's last choice, the token of position p, which has not been through the
             * model. The block [next, d1 .. dn] runs at positions p .. p + n as one batch, a layer at a time, as a
             * prompt does, with a layer's reads for all its positions given together. The model's choice after
             * position p + i is right if the tokens up to there were: so d(i+1) is kept while it equals the choice
             * after d(i), and the first choice that no draft equals is the next real token. What was computed
             * past it is thrown away: the keys and values of those positions are written again when the positions
             * are computed, their streams are neither hashed nor given to the drafter, and their routers' choices
             * are neither logged nor counted as uses (the experts they brought in stay in the cards' memory as any
             * other, with the age of that moment). The kept positions' arithmetic is the plain run's. */
            if (g_n_follow)
                fprintf(stderr, "ds4-ergo: pass %d: followed %d tokens of another engine: this engine chose the same token at %d of %d positions%s",
                        pass + 1, n_generated < g_n_follow ? n_generated : g_n_follow, (n_generated < g_n_follow ? n_generated : g_n_follow) - f_differ,
                        n_generated < g_n_follow ? n_generated : g_n_follow, f_differ ? "" : "\n");
            if (g_n_follow && f_differ) fprintf(stderr, "; where it did not, the other engine's token was behind by %.5f at most\n", (double)f_worst);
            int d_passes = 0, d_given = 0, d_kept = 0;
            const double d_time0 = g_ds.t_context + g_ds.t_block + g_ds.t_walk;
            while (g_draft && !g_stop && n_generated > 0 && n_generated < n_gen && next != TOKEN_EOS && next != TOKEN_END_TURN) {
                static float Hb[DRAFT_ROWS * HID], tapsb[DRAFT_ROWS * DS_FEAT];
                static block_routes later;
                const int p = n_prompt + n_generated - 1;
                const double t1 = now_s(), gpu1 = g_t_gpu, read1 = g_t_read;
                const uint64_t bytes1 = g_bytes_read, hits1 = g_hits, misses1 = g_misses;
                int block[DRAFT_ROWS], choice[DRAFT_ROWS], drafts[DS_BLOCK], n = 0, kept_n = 0, stop = 0;
                float conf[DS_BLOCK];
                int k_max = n_gen - n_generated - 1;        /* a pass over 1 + n positions gives up to 1 + n tokens */
                if (k_max > g_draft_max) k_max = g_draft_max;
                if (k_max > st.n_ctx - 1 - p) k_max = st.n_ctx - 1 - p;
                if (k_max > 0 && g_draft == 1) {
                    dspark_draft(&g_ds, next, p, drafts, conf);
                    n = draft_count(conf, k_max, d_passes);
                } else if (k_max > 0) {
                    for (n = 0; n < k_max; n++) {
                        const int wrong = g_draft == 3 || (g_draft == 4 && n >= d_passes % DRAFT_ROWS);
                        drafts[n] = n_generated + n < g_n_given ? g_given[n_generated + n] ^ wrong : DS_MASK_ID;
                    }
                }
                block[0] = next;
                for (int i = 0; i < n; i++) block[1 + i] = drafts[i];
                if (g_draft == 1) memset(tapsb, 0, (size_t)(n + 1) * DS_FEAT * sizeof(float));
                prompt_by_layer(&m, &st, block, p, n + 1, NULL, Hb, g_draft == 1 ? tapsb : NULL, &later);
                block_heads(&m, Hb, n + 1, choice);
                for (int i = 0; i <= n && !stop; i++) {
                    if (i > 0 && block[i] != choice[i - 1]) break;      /* this draft is not what the model chose */
                    hash_stream(Hb + (size_t)i * HID);
                    for (int il = 1; il < g_n_layers; il++) {
                        note_route(&st, il, p + i, later.pick[il][i], later.weight[il][i]);
                        for (int k = 0; k < TOP_K; k++) g_uses[il][later.pick[il][i][k]]++;
                    }
                    generated[n_generated++] = choice[i];
                    kept_n++;
                    if ((stream || serve) && pass == 0) { printf("%d\n", choice[i]); fflush(stdout); }
                    stop = choice[i] == TOKEN_EOS || choice[i] == TOKEN_END_TURN || n_generated == n_gen;
                }
                if (g_draft == 1) dspark_context(&g_ds, tapsb, p, kept_n);
                next = generated[n_generated - 1];
                const double dt = now_s() - t1;
                pass_timed(n + 1, dt);
                d_passes++;
                d_given += n;
                d_kept += kept_n - 1;
                gen_time += dt; gen_gpu += g_t_gpu - gpu1; gen_read += g_t_read - read1;
                gen_bytes += g_bytes_read - bytes1; gen_hits += g_hits - hits1; gen_misses += g_misses - misses1;
                if (!quiet) {
                    fprintf(stderr, "ds4-ergo: positions %d-%d (token %d and %d drafts): %.3f s (GPU %.3f, reading %.3f: %llu experts, %.2f GiB); %d of the drafts kept; next tokens",
                            p, p + n, block[0], n, dt, g_t_gpu - gpu1, g_t_read - read1, (unsigned long long)(g_misses - misses1), (double)(g_bytes_read - bytes1) / GIB, kept_n - 1);
                    for (int i = 0; i < kept_n; i++) fprintf(stderr, "%s%d", i ? "," : " ", generated[n_generated - kept_n + i]);
                    fputc('\n', stderr);
                }
            }
            prompt_misses = g_misses - prompt_misses - gen_misses;
            fprintf(stderr, "ds4-ergo: pass %d: prompt %d tokens in %.2f s (%.3f tok/s, %llu experts read)", pass + 1, n_prompt - kept, prompt_time, (n_prompt - kept) / prompt_time,
                    (unsigned long long)prompt_misses);
            if (kept) fprintf(stderr, ", %d positions before them kept from the request before", kept);
            if (n_generated > 1)
                fprintf(stderr, "; generation %d tokens in %.2f s: %.3f tok/s (GPU %.2f s, reading %.2f s; %llu of %llu experts read from disk, %.1f GiB)",
                        n_generated - 1, gen_time, (n_generated - 1) / gen_time, gen_gpu, gen_read, (unsigned long long)gen_misses,
                        (unsigned long long)(gen_hits + gen_misses), (double)gen_bytes / GIB);
            fprintf(stderr, "; streams %016llx\n", (unsigned long long)g_stream_hash);
            if (g_draft && d_passes)
                fprintf(stderr, "ds4-ergo: pass %d: drafting: %d passes of the model for %d tokens (%.2f a pass); %d drafts given to it, %d kept; the drafter took %.2f s\n",
                        pass + 1, d_passes, d_kept + d_passes, (double)(d_kept + d_passes) / d_passes, d_given, d_kept, g_ds.t_context + g_ds.t_block + g_ds.t_walk - d_time0);
            fprintf(stderr, "ds4-ergo: pass %d: GPU time by work: query/key/value projections %.2f s, attention outputs %.2f s, MLP and experts %.2f s, output head %.2f s\n",
                    pass + 1, g_t_kind[W_QKV], g_t_kind[W_OUT], g_t_kind[W_FFN], g_t_kind[W_HEAD]);
            memset(g_t_kind, 0, sizeof(g_t_kind));
            if (pass == 0) { memcpy(first_pass, generated, (size_t)n_generated * sizeof(int)); n_first = n_generated; }
            else if (!g_stop && (n_generated != n_first || memcmp(first_pass, generated, (size_t)n_generated * sizeof(int)) != 0))
                die("pass %d generated other tokens than the first pass", pass + 1);
            if (st.routes) { fclose(st.routes); st.routes = NULL; }             /* the first pass's routes only */
        }
        /* what the state holds now: the prompt, and the generated tokens that were fed back in */
        n_have = n_prompt + (n_generated > 0 ? n_generated - 1 : 0);
        memcpy(have, prompt, (size_t)n_prompt * sizeof(int));
        for (int i = 0; i + 1 < n_generated; i++) have[n_prompt + i] = generated[i];
        if (serve) { printf("end\n"); fflush(stdout); }
        if (g_imx && serve && request % 4 == 3) imx_save();
        if (g_lg) { fflush(g_lg); fflush(g_lg_nllf); }
        if (g_lg_kl) fflush(g_lg_kl);
    }
    if (g_dump && fclose(g_dump) != 0) die("--dump: cannot write");
    int distinct = 0;
    double distinct_bytes = 0;
    for (int i = 0; i < N_LAYER * N_EXPERT; i++)
        if (st.expert_seen[i]) { distinct++; distinct_bytes += g_x[i / N_EXPERT][i % N_EXPERT].bytes; }
    fprintf(stderr, "ds4-ergo: %d different experts used (%.1f GiB); %llu read from disk, %llu gave up their slab\n", distinct,
            distinct_bytes / GIB, (unsigned long long)g_misses, (unsigned long long)g_evictions);
    if (g_n_host)
    {
        int entries = 0, used = 0;
        for (int i = 0; i < g_n_host; i++) if (g_host_owner[i] >= 0) { used++; entries += g_host_units[i] != 0; }
        fprintf(stderr, "ds4-ergo: host memory: %llu experts copied back to it from the cards, %llu came from it without a read; at the end it held %d experts in %d of its %d slabs\n",
                (unsigned long long)g_host_kept, (unsigned long long)g_host_hits, entries, used, g_n_host);
    }
    if (g_rd.read_s > 0) {
        if (getenv("DS4_ERGO_READ_STATS"))
            fprintf(stderr, "ds4-ergo: reads: %llu lists; a list's last expert was on its card %.2f ms after its last read; the readers were %.1f s in reads and %.1f s giving pieces to the cards; pieces of %zu KiB, a read of %d on the first drive\n",
                    (unsigned long long)g_rd.lists, g_rd.lists ? 1e3 * g_rd.tail_s / (double)g_rd.lists : 0.0, g_rd.in_reads_s, g_rd.in_copies_s, g_rd.piece >> 10, g_rd.run[0]);
        fprintf(stderr, "ds4-ergo: %.1f GiB read at %.1f GiB/s (from a list of reads given to its last piece read)", g_rd.read_bytes / GIB, g_rd.read_bytes / GIB / g_rd.read_s);
        if (g_rd.up_s > 0) fprintf(stderr, "; experts from host memory copied to the cards at %.1f GiB/s of their threads' time", g_rd.up_bytes / GIB / g_rd.up_s);
        if (g_rd.down_s > 0) fprintf(stderr, ", copied back to host memory at %.1f GiB/s", g_rd.down_bytes / GIB / g_rd.down_s);
        fputc('\n', stderr);
    }
    if (getenv("DS4_ERGO_READ_STATS") && g_dx.experts) {
        fprintf(stderr, "ds4-ergo: experts' way (%s): %llu read or from host memory; planning and victim scans %.2f s; the dispatcher waited %llu times, %.2f s on the drive "
                "and %.2f s for copies to complete; last piece read to copy complete %.3f ms on average (at most %.2f), then to its first launch %.3f ms (at most %.2f)",
                g_dispatch_order ? "launched in the router's order" : "launched as they land", (unsigned long long)g_dx.experts, g_dx.plan_s, (unsigned long long)g_dx.waits,
                g_dx.drive_s, g_dx.copy_wait_s, 1e3 * g_dx.copy_s / (double)g_dx.experts, 1e3 * g_dx.copy_max, 1e3 * g_dx.launch_s / (double)g_dx.experts, 1e3 * g_dx.launch_max);
        if (g_dispatch_order) fprintf(stderr, "; a later expert was ready when a wait for an earlier one ended %llu times (%.3f s of their waits in all)", (unsigned long long)g_dx.later_ready, g_dx.later_ready_s);
        if (g_n_host) fprintf(stderr, "; host-tier entries the list itself asked for were the worst victim %llu times (%s)", (unsigned long long)g_dx.host_victims,
                              g_host_protect ? "kept: another entry went" : "DS4_ERGO_HOST_PROTECT=0: read again from the drive");
        fputc('\n', stderr);
    }
    if (g_n_drives > 1) {
        double all = 0;
        for (int d = 0; d < g_n_drives; d++) all += (double)g_bytes_from[d];
        fprintf(stderr, "ds4-ergo: read by drive:");
        for (int d = 0; d < g_n_drives; d++)
            fprintf(stderr, " %s%.1f GiB (%.0f %%, %d readers)", d ? "+ " : "", (double)g_bytes_from[d] / GIB,
                    100.0 * (double)g_bytes_from[d] / (all > 0 ? all : 1), g_rd.per_drive[d]);
        fprintf(stderr, "\n");
    }
    if (getenv("DS4_ERGO_PROMPT_STATS") && g_ahead_asked)
        fprintf(stderr, "ds4-ergo: experts asked for before their layer's router had chosen: %llu read, of them %llu that no token then used\n",
                (unsigned long long)g_ahead_asked, (unsigned long long)g_ahead_unused);
    if (getenv("DS4_ERGO_PROMPT_STATS"))
        fprintf(stderr, "ds4-ergo: the prompt pass by work: dense products %.2f s; attention %.2f s (of it %.2f s waiting for the cards); router's choice and the lists of who uses which expert %.2f s; "
                "slabs for a layer's experts %.2f s; experts read and their products given to the cards %.2f s; products still running after a layer's last read %.2f s; the host's stages %.2f s\n",
                g_pp[PP_DENSE], g_pp[PP_ATTN], g_t_attn_card, g_pp[PP_ROUTER], g_pp[PP_LIST], g_pp[PP_EXPERTS], g_pp[PP_AFTER], g_pp[PP_HOST]);
    if (getenv("DS4_ERGO_CPU_STATS"))
        fprintf(stderr, "ds4-ergo: the host's own time by stage: attention input %.2f s, attention over the keys and values %.2f s, attention into the stream %.2f s, "
                "experts' input %.2f s, router's choice %.2f s, experts' combine %.2f s, experts into the stream %.2f s\n", g_t_cpu[C_ATTN_IN], g_t_cpu[C_ATTN_MIX],
                g_t_cpu[C_ATTN_OUT], g_t_cpu[C_FFN_IN], g_t_cpu[C_ROUTE], g_t_cpu[C_COMBINE], g_t_cpu[C_FFN_OUT]);
    if (g_cache_gib > 0)
        fprintf(stderr, "ds4-ergo: --read-cache: %.1f GiB of the experts read were in the file cache, %.1f GiB came from the drive into it\n",
                (double)g_cache_hit_bytes / GIB, (double)g_cache_miss_bytes / GIB);
    if (pool_save_to) pool_save(pool_save_to);
    if (g_imx) imx_save();
    if (g_lg) {
        if (fclose(g_lg) != 0 || fclose(g_lg_nllf) != 0) die("DS4_ERGO_LOGITS: cannot write");
        fprintf(stderr, "ds4-ergo: DS4_ERGO_LOGITS: %d requests written to %s.lg\n", g_lg_request, getenv("DS4_ERGO_LOGITS"));
        if (g_lg_kl) {
            fclose(g_lg_kl);
            fprintf(stderr, "ds4-ergo: against %s: %llu positions, mean KL %.5f, the same most likely token at %.2f %%; perplexity %.4f, the reference's %.4f (%llu next tokens)\n",
                    getenv("DS4_ERGO_LOGITS_REF"), (unsigned long long)g_lg_n, g_lg_n ? g_lg_kl_sum / (double)g_lg_n : 0.0,
                    g_lg_n ? 100.0 * (double)g_lg_top1 / (double)g_lg_n : 0.0, g_lg_n_next ? exp(g_lg_nll / (double)g_lg_n_next) : 0.0,
                    g_lg_n_next ? exp(g_lg_nll_ref / (double)g_lg_n_next) : 0.0, (unsigned long long)g_lg_n_next);
        }
    }
    if (g_asks) fclose(g_asks);
    if (check) fprintf(stderr, "ds4-ergo: furthest from the reference over the run: %.2g of the largest value\n", worst_check);
    for (int i = 0; i < n_generated && !stream && !serve; i++) printf("%s%d", i ? "," : "", generated[i]);
    if (!stream && !serve) printf("\n");
    fflush(stdout);
    _exit(0);                               /* the cards' and the readers' threads are still waiting for work */
}
