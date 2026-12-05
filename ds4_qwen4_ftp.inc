/* ---- Qwen 4 on two cards: full tensor parallelism (DS4_QWEN4_FULL_TP=1; 4 Dec 2026) -------------------------------
 * Included by ds4.c inside QWEN4_SPLIT_BUILD, after the one-token helper (qwen4_tpd_*).
 *
 * Each card holds only what it computes and computes it in full: no output element is a sum of the two cards' parts.
 *   - GDN layers: card c owns key heads [c K/2, (c+1) K/2) and the value heads that read them (value head h reads
 *     key head h % K): its rows of the qkv and gate projections, its conv taps, its conv history and recurrent state.
 *   - Attention layers: card c owns query heads [c H/2, ..) (q and gate rows are per head) and the KV heads they read,
 *     with their KV cache. The indexer (its projections are small, and a block's score sums over the indexer heads)
 *     is computed whole on both cards.
 *   - The output projections of both layer kinds, and the output head, by output rows; routed experts whole, card c
 *     owning [c N/2, ..); the shared expert on one card, alternating by layer (the MTP block's on both).
 *   - Replicated (small): hyper-connection weights, norms, router, alpha/beta, the n-gram layer's projections, the
 *     indexer, the MTP block's own projections. The embedding and the n-gram table stay on the host.
 * A card keeps its rows of a matrix back to back in one allocation entered in its weight cache under the tensor's file
 * offset (ds4_gpu_ftp_install_packed), so the kernels run on it as on a narrower model: H/2 heads, N/2 experts.
 * Every product of a card's rows takes the kernel the whole product takes (the GEMVs by the whole row count,
 * select_m; the prompt pass's cuBLAS GEMMs by running the whole shape: ds4_gpu_ftp_dense_wide_tensor).
 *
 * Both cards run the same forward, each on its own view of the graph, fed by its own host thread. A layer gathers
 * three times: the GDN or attention output's heads (both cards then project their output rows from the whole of it),
 * the block output's rows (both cards then run the hyper-connection mixer on the whole stream, as one card does), and
 * the experts' rows (both cards then form the weighted sum in the one-card slot order and update the stream). */

enum { QWEN4_FTP_SLOT_HEADS = 0, QWEN4_FTP_SLOT_BLOCK = 1, QWEN4_FTP_SLOT_MOE = 2, QWEN4_FTP_SLOT_ARGMAX = 3,
       QWEN4_FTP_SLOT_SHARED = 4, QWEN4_FTP_SLOT_MOE_HALF = 5, QWEN4_FTP_SLOT_SHMID = 6,
       QWEN4_FTP_SLOT_SIDE = 7,   /* posted by a card's side stream to its own main stream */
       QWEN4_FTP_SEGS = 8, QWEN4_FTP_ROW_SEGS = 256 };

typedef struct {
    uint32_t k0, nk;     /* GDN key heads */
    uint32_t h0, nh;     /* attention query heads */
    uint32_t kv0, nkv;   /* attention KV heads */
    uint32_t e0, ne;     /* routed experts */
    uint32_t r0, nr;     /* rows of the layers' output projections (model width) */
    uint32_t v0, nv;     /* vocabulary rows of the output head */
} qwen4_ftp_shard;
static qwen4_ftp_shard g_qwen4_ftp_shard[2];
/* The layers' output projections (ssm_out, attn_output: 4.7 MB a layer here, 0.9% of a card's weights) are whole on
 * both cards by default, so the block output needs no hand-over: both cards project the gathered heads in full, the
 * one-card product (measured: 224 against 217 tok/s with them divided by rows). DS4_QWEN4_FTP_OUT_WHOLE=0 divides them
 * by output rows and hands the block output's halves over. */
static int g_qwen4_ftp_out_whole;

static bool qwen4_ftp_on(void) { return g_qwen4_ftp != 0; }
static const qwen4_ftp_shard *qwen4_ftp_me(void) { return &g_qwen4_ftp_shard[t_qwen4_ftp_card ? 1 : 0]; }

static bool qwen4_ftp_requested(void) {
    const char *s = getenv("DS4_QWEN4_FULL_TP");
    return s && s[0] && strcmp(s, "0") != 0;
}

static bool qwen4_ftp_placement_load(void);
static void qwen4_ftp_route_counts_init(void);

/* The shard of each card. Head counts must split evenly; experts and vocabulary rows split at the middle. */
static bool qwen4_ftp_plan(void) {
    const uint32_t K = DS4_N_LIN_K_HEAD, V = DS4_N_LIN_V_HEAD, H = DS4_N_HEAD, HKV = DS4_N_HEAD_KV;
    const uint32_t N = DS4_N_EXPERT, E = DS4_N_EMBD, VOC = DS4_N_VOCAB;
    if (!K || K % 2u || !V || V % K || !H || H % 2u || !HKV || HKV % 2u || H % HKV || E % 8u || N < 2u ||
        V / K > QWEN4_FTP_SEGS) {
        fprintf(stderr, "ds4: Qwen full TP needs even GDN key, query and KV head counts (have %u, %u, %u), value heads a "
                "multiple of key heads (%u) and an even width (%u)\n", K, H, HKV, V, E);
        return false;
    }
    {
        const char *e = getenv("DS4_QWEN4_FTP_OUT_WHOLE");
        g_qwen4_ftp_out_whole = !(e && e[0] && strcmp(e, "0") == 0);
    }
    if (!qwen4_ftp_placement_load()) return false;
    qwen4_ftp_route_counts_init();
    for (int c = 0; c < 2; c++) {
        qwen4_ftp_shard *s = &g_qwen4_ftp_shard[c];
        s->nk = K / 2u; s->k0 = (uint32_t)c * s->nk;
        s->nh = H / 2u; s->h0 = (uint32_t)c * s->nh;
        s->nkv = HKV / 2u; s->kv0 = (uint32_t)c * s->nkv;
        s->ne = c ? N - (N + 1u) / 2u : (N + 1u) / 2u; s->e0 = c ? (N + 1u) / 2u : 0u;
        s->nr = E / 2u; s->r0 = (uint32_t)c * s->nr;
        s->nv = c ? VOC - VOC / 2u : VOC / 2u; s->v0 = c ? VOC / 2u : 0u;
    }
    return true;
}

/* local dimensions of this thread's card (the whole model's without full TP) */
static uint32_t qwen4_l_lin_k(void) { return qwen4_ftp_on() ? qwen4_ftp_me()->nk : DS4_N_LIN_K_HEAD; }
static uint32_t qwen4_l_lin_v(void) {
    return qwen4_ftp_on() ? qwen4_ftp_me()->nk * (DS4_N_LIN_V_HEAD / DS4_N_LIN_K_HEAD) : DS4_N_LIN_V_HEAD;
}
static uint32_t qwen4_l_conv_dim(void) { return (2u * qwen4_l_lin_k() + qwen4_l_lin_v()) * DS4_N_LIN_HEAD_DIM; }
static uint32_t qwen4_l_head(void) { return qwen4_ftp_on() ? qwen4_ftp_me()->nh : DS4_N_HEAD; }
static uint32_t qwen4_l_head_kv(void) { return qwen4_ftp_on() ? qwen4_ftp_me()->nkv : DS4_N_HEAD_KV; }

/* The layer whose shared expert a card computes: the trunk's alternate between the cards; the MTP block's (read row
 * by row inside the experts' launch by the predictor's last-row step) is on both. */
static bool qwen4_ftp_shared_here(uint32_t il) {
    if (ds4_qwen4_layer_is_nextn(il)) return true;
    return (il & 1u) == (uint32_t)(t_qwen4_ftp_card ? 1 : 0);
}
static bool qwen4_ftp_shared_both(uint32_t il) { return ds4_qwen4_layer_is_nextn(il); }

/* the shared experts' weights on both cards (about 2 MiB a layer) */
static bool qwen4_ftp_shexp_both(void) {
    static int v = -1;
    if (v < 0) v = (int)qwen4_env_u32("DS4_QWEN4_FTP_SHEXP_BOTH", 1u);
    return v != 0;
}

/* Row segments (global row, rows), in shard order, of a card's part of a sharded matrix. 0: replicated. */
typedef struct { uint32_t n, g0[QWEN4_FTP_ROW_SEGS], len[QWEN4_FTP_ROW_SEGS]; } qwen4_ftp_rows;

static void qwen4_ftp_rows_add(qwen4_ftp_rows *r, uint32_t g0, uint32_t len) {
    if (r->n && r->g0[r->n - 1] + r->len[r->n - 1] == g0) { r->len[r->n - 1] += len; return; }   /* a run */
    if (r->n < QWEN4_FTP_ROW_SEGS) { r->g0[r->n] = g0; r->len[r->n] = len; r->n++; }
}

/* ---- Expert placement (DS4_QWEN4_FTP_PLACEMENT=file) ----
 * Which routed experts a card owns, per layer. Without a file: the first half of the experts on the first card. A file
 * names, for each layer, the 256 expert ids in a new order ("virtual" ids 0..255); the first card owns the first half of
 * that order. Its weights are installed in that order, and the router's choices are renamed to virtual ids (one small
 * kernel a layer) before the experts run: the slots, their weights and the order of the sum stay as they are, so the
 * output does not change; only which card computes an expert does. Lines: "layer e_0 e_1 ... e_255" (missing layers
 * keep the identity); tools/qwen4/ftp_placement.py writes such a file from expert counts
 * (DS4_QWEN4_FTP_ROUTE_COUNTS=file writes those). */
static int32_t *g_qwen4_ftp_order;   /* [layer][N]: physical expert at each virtual id, NULL: identity */
static int32_t *g_qwen4_ftp_virt;    /* [layer][N]: virtual id of each physical expert */
static ds4_gpu_tensor *g_qwen4_ftp_virt_dev[2];

static bool qwen4_ftp_placement_load(void) {
    const char *path = getenv("DS4_QWEN4_FTP_PLACEMENT");
    if (!path || !path[0]) return true;
    const uint32_t L = DS4_N_LAYER, N = DS4_N_EXPERT;
    FILE *fp = fopen(path, "r");
    if (!fp) { fprintf(stderr, "ds4: Qwen full TP placement %s: %s\n", path, strerror(errno)); return false; }
    g_qwen4_ftp_order = xmalloc((size_t)L * N * sizeof(int32_t));
    g_qwen4_ftp_virt = xmalloc((size_t)L * N * sizeof(int32_t));
    for (uint32_t l = 0; l < L; l++) for (uint32_t e = 0; e < N; e++) g_qwen4_ftp_order[(size_t)l * N + e] = (int32_t)e;
    unsigned layers = 0;
    int il;
    bool ok = true;
    while (ok && fscanf(fp, "%d", &il) == 1) {
        if (il < 0 || (uint32_t)il >= L) { ok = false; break; }
        bool seen[1024] = {false};
        for (uint32_t v = 0; v < N && ok; v++) {
            int e;
            ok = fscanf(fp, "%d", &e) == 1 && e >= 0 && (uint32_t)e < N && N <= 1024 && !seen[e];
            if (ok) { seen[e] = true; g_qwen4_ftp_order[(size_t)il * N + v] = e; }
        }
        layers++;
    }
    fclose(fp);
    if (!ok) {
        fprintf(stderr, "ds4: Qwen full TP placement %s: not a permutation of %u experts a layer\n", path, N);
        return false;
    }
    for (uint32_t l = 0; l < L; l++)
        for (uint32_t v = 0; v < N; v++) g_qwen4_ftp_virt[(size_t)l * N + g_qwen4_ftp_order[(size_t)l * N + v]] = (int32_t)v;
    fprintf(stderr, "ds4: Qwen full TP: expert placement from %s (%u layers)\n", path, layers);
    return true;
}

/* the virtual ids on both cards (at engine open, after ds4_gpu_ftp_init) */
static bool qwen4_ftp_placement_upload(void) {
    if (!g_qwen4_ftp_order) return true;
    const uint64_t bytes = (uint64_t)DS4_N_LAYER * DS4_N_EXPERT * sizeof(int32_t);
    for (int c = 0; c < 2; c++) {
        if (!g_qwen4_ftp_virt_dev[c]) g_qwen4_ftp_virt_dev[c] = ds4_gpu_tensor_alloc_ptr_on(c, bytes);
        if (!g_qwen4_ftp_virt_dev[c] || !ds4_gpu_tensor_write(g_qwen4_ftp_virt_dev[c], 0, g_qwen4_ftp_virt, bytes))
            return false;
    }
    return true;
}

/* card c's experts of layer il as row segments of the expert tensors, in its virtual order */
static void qwen4_ftp_expert_rows(qwen4_ftp_rows *r, const qwen4_ftp_shard *s, int il) {
    if (!g_qwen4_ftp_order || il < 0) { qwen4_ftp_rows_add(r, s->e0, s->ne); return; }
    const int32_t *ord = g_qwen4_ftp_order + (size_t)il * DS4_N_EXPERT;
    for (uint32_t v = s->e0; v < s->e0 + s->ne; v++) qwen4_ftp_rows_add(r, (uint32_t)ord[v], 1u);
}


/* GDN value heads of a card: (j K + k0 .. j K + k0 + nk - 1) for j < V / K, scaled by `unit` rows a head */
static void qwen4_ftp_value_rows(qwen4_ftp_rows *r, const qwen4_ftp_shard *s, uint32_t base, uint32_t unit) {
    const uint32_t K = DS4_N_LIN_K_HEAD, rep = DS4_N_LIN_V_HEAD / DS4_N_LIN_K_HEAD;
    for (uint32_t j = 0; j < rep; j++) qwen4_ftp_rows_add(r, base + (j * K + s->k0) * unit, s->nk * unit);
}

static void qwen4_ftp_qkv_rows(qwen4_ftp_rows *r, const qwen4_ftp_shard *s) {
    const uint32_t K = DS4_N_LIN_K_HEAD, D = DS4_N_LIN_HEAD_DIM;
    memset(r, 0, sizeof(*r));
    qwen4_ftp_rows_add(r, s->k0 * D, s->nk * D);
    qwen4_ftp_rows_add(r, K * D + s->k0 * D, s->nk * D);
    qwen4_ftp_value_rows(r, s, 2u * K * D, D);
}

/* What a card holds of tensor t of layer il (il < 0: not a layer tensor): rows (and `unit`, the rows of the tensor's
 * second dimension a row of the plan stands for; experts: the expert range in rows of whole experts). Returns
 * 0 replicated, 1 sharded by rows, 2 on this card only (whole), 3 not on the card. */
static int qwen4_ftp_tensor_plan(const ds4_weights *w, const ds4_tensor *t, int il, int card, qwen4_ftp_rows *r) {
    const qwen4_ftp_shard *s = &g_qwen4_ftp_shard[card ? 1 : 0];
    memset(r, 0, sizeof(*r));
    if (t == w->token_embd) return 3;   /* rows are read on the host */
    if (t == w->output) { qwen4_ftp_rows_add(r, s->v0, s->nv); return 1; }
    if (il < 0 || il >= (int)DS4_N_LAYER) return 0;
    const ds4_layer_weights *l = &w->layer[il];
    const uint32_t D = DS4_N_HEAD_DIM;
    if (ds4_qwen4_layer_is_linear((uint32_t)il)) {
        if (t == l->lin_qkv || t == l->lin_conv) { qwen4_ftp_qkv_rows(r, s); return 1; }
        if (t == l->lin_gate) { qwen4_ftp_value_rows(r, s, 0u, DS4_N_LIN_HEAD_DIM); return 1; }
        if (t == l->lin_out) {
            if (g_qwen4_ftp_out_whole) return 0;
            qwen4_ftp_rows_add(r, s->r0, s->nr);
            return 1;
        }
    } else {
        if (t == l->attn_q) { qwen4_ftp_rows_add(r, s->h0 * 2u * D, s->nh * 2u * D); return 1; }
        if (t == l->attn_k || t == l->attn_v) { qwen4_ftp_rows_add(r, s->kv0 * D, s->nkv * D); return 1; }
        if (t == l->attn_output) {
            if (g_qwen4_ftp_out_whole) return 0;
            qwen4_ftp_rows_add(r, s->r0, s->nr);
            return 1;
        }
    }
    if (t == l->ffn_gate_exps || t == l->ffn_up_exps || t == l->ffn_down_exps) {
        qwen4_ftp_expert_rows(r, s, il);
        return 1;
    }
    if (t == l->ffn_gate_shexp || t == l->ffn_up_shexp || t == l->ffn_down_shexp) {
        /* on both cards (a prompt chunk splits it between them: qwen4_ftp_moe), or on the card that runs it in decode
         * (DS4_QWEN4_FTP_SHEXP_BOTH=0) */
        if (ds4_qwen4_layer_is_nextn((uint32_t)il) || qwen4_ftp_shexp_both()) return 0;
        return ((uint32_t)il & 1u) == (uint32_t)(card ? 1 : 0) ? 2 : 3;
    }
    return 0;
}

/* Bytes of one plan row of t: a matrix row (dim 1 rows of dim 0 elements), or a whole expert (dim 2 experts). */
static uint64_t qwen4_ftp_unit_bytes(const ds4_tensor *t, bool experts) {
    if (experts) return t->ndim >= 3 && t->dim[2] ? t->bytes / t->dim[2] : 0;
    return t->ndim >= 2 && t->dim[1] ? t->bytes / t->dim[1] : 0;
}

/* Install the weights of both cards: replicated tensors into each card's list of cache ranges (append; the caller
 * uploads them), or, with `packed`, each card's shards of the others (after that upload: a later growth of a card's
 * slab moves only the entries inside it). Returns -1 on error; adds each card's bytes to bytes[card]. */
typedef int (*qwen4_ftp_append_fn)(void *ctx, int tier, uint64_t off, uint64_t bytes);
static int qwen4_ftp_install(const ds4_model *model, const ds4_weights *w, qwen4_ftp_append_fn append, void *ctx,
                             uint64_t bytes[2], bool packed) {
    for (uint64_t i = 0; i < model->n_tensors; i++) {
        const ds4_tensor *t = &model->tensors[i];
        if (t->bytes == 0 || t == model->ngram_tensor) continue;
        const int entry = tensor_to_entry(t, DS4_N_LAYER);
        const int il = entry >= 1 && entry <= (int)DS4_N_LAYER ? entry - 1 : -1;
        bool experts = false;
        if (il >= 0) {
            const ds4_layer_weights *l = &w->layer[il];
            experts = t == l->ffn_gate_exps || t == l->ffn_up_exps || t == l->ffn_down_exps;
        }
        for (int card = 0; card < 2; card++) {
            qwen4_ftp_rows r;
            const int how = qwen4_ftp_tensor_plan(w, t, il, card, &r);
            if (how == 3) continue;
            if (how == 0 || how == 2) {
                if (packed) continue;
                if (append(ctx, card, t->abs_offset, t->bytes) != 0) return -1;
                bytes[card] += t->bytes;
                continue;
            }
            if (!packed) continue;
            const uint64_t ub = qwen4_ftp_unit_bytes(t, experts);
            if (!ub) {
                fprintf(stderr, "ds4: Qwen full TP: cannot divide %.*s\n", (int)t->name.len, t->name.ptr);
                return -1;
            }
            uint64_t offs[QWEN4_FTP_ROW_SEGS], lens[QWEN4_FTP_ROW_SEGS];
            for (uint32_t k = 0; k < r.n; k++) {
                offs[k] = t->abs_offset + (uint64_t)r.g0[k] * ub;
                lens[k] = (uint64_t)r.len[k] * ub;
                if (offs[k] + lens[k] > t->abs_offset + t->bytes) {
                    fprintf(stderr, "ds4: Qwen full TP: shard past the end of %.*s\n", (int)t->name.len, t->name.ptr);
                    return -1;
                }
            }
            if (!ds4_gpu_ftp_install_packed(card, t->abs_offset, r.n, offs, lens, &bytes[card])) {
                fprintf(stderr, "ds4: Qwen full TP: cannot install card %d's part of %.*s\n", card,
                        (int)t->name.len, t->name.ptr);
                return -1;
            }
        }
    }
    return 0;
}

/* ---- the second card's view of a graph ----
 * Card 0's graph g holds card 1's graph in g->ftp_peer: the same transients, state and caches allocated on card 1
 * (its own scalars are unused). A call that runs on both cards gives card 1 a view: g's scalars with card 1's
 * tensors and per-card host buffers; afterwards the view's tensors go back to ftp_peer (a call may swap them). */
#define QWEN4_FTP_CARD_PTRS(X) \
    X(R) X(xn) X(lo) X(inj) X(mixed) X(blk) X(qkv) X(z) X(ga) X(gb) X(lin_o) X(ple_emb) X(ple_key) X(ple_val) \
    X(ple_gated) X(ple_normed) X(ple_hist) X(qg) X(kp) X(vp) X(iq) X(ik) X(q) X(gate) X(iqn) X(attn_o) X(score) \
    X(tile_max) X(sel_blocks) X(sel_tokens) X(n_sel) X(attn_part) X(router) X(selected) X(weights) X(mid) X(part) \
    X(sh_gate_logit) X(moe_lists) X(moe_counts) X(sh_gate) X(sh_up) X(sh_mid) X(sh_out) X(hc_u) X(hc_lo_act) \
    X(tok_ids) X(logits) X(batch_logits) X(batch_attn_rows) X(batch_attn_part) X(batch_head_x) X(batch_gdn_rows) \
    X(inj_alt) X(mtp_e) X(mtp_cat) X(mtp_proj) X(mtp_R) X(mtp_argmax) X(mtp_argmax_tmp) X(mtp_tail_R) \
    X(snap_tail_R) X(snap2_tail_R) X(snap0_tail_R) X(draft_head) X(snap_ple_hist) X(snap2_ple_hist) \
    X(snap0_ple_hist) X(pos3) X(host_pos3) X(host_row) X(ngram_ahead) X(pin_base) X(pin_ngram) \
    X(pin_top) X(steer_dirs) X(other_set) X(pos3_other) X(tw_ple_hist) X(tw_logits) \
    X(ftp_full) X(ftp_wide) X(ftp_part_in) X(ftp_sel) X(ftp_ga) X(ftp_gb) X(ftp_pairs) \
    X(ftp_x_full) X(ftp_x_blk) X(ftp_x_part_in) X(ftp_x_sh) X(ftp_x_shmid) X(ftp_x_pairs)
#define QWEN4_FTP_CARD_ARRAYS(X) \
    X(layer_lin_state) X(layer_lin_hist) X(layer_k_cache) X(layer_v_cache) X(layer_ik_cache) X(layer_block_key) \
    X(snap_lin_state) X(snap_lin_hist) X(snap2_lin_state) X(snap2_lin_hist) X(snap0_lin_state) X(snap0_lin_hist) \
    X(tw_lin_state) X(tw_lin_hist) X(tw_k_cache) X(tw_v_cache) X(tw_ik_cache) X(tw_block_key)

static void qwen4_ftp_view(ds4_qwen4_gpu_graph *v, const ds4_qwen4_gpu_graph *g, const ds4_qwen4_gpu_graph *card1) {
    *v = *g;
#define QWEN4_FTP_TAKE(f_) v->f_ = card1->f_;
    QWEN4_FTP_CARD_PTRS(QWEN4_FTP_TAKE)
#undef QWEN4_FTP_TAKE
#define QWEN4_FTP_TAKE_A(f_) memcpy(v->f_, card1->f_, sizeof(v->f_));
    QWEN4_FTP_CARD_ARRAYS(QWEN4_FTP_TAKE_A)
#undef QWEN4_FTP_TAKE_A
    v->tier = 1;
    v->owns_scratch = card1->owns_scratch;
    v->ftp_peer = NULL;
    v->top_out = NULL;   /* the first card hands the ids to the host */
}

static void qwen4_ftp_unview(ds4_qwen4_gpu_graph *card1, const ds4_qwen4_gpu_graph *v) {
#define QWEN4_FTP_GIVE(f_) card1->f_ = v->f_;
    QWEN4_FTP_CARD_PTRS(QWEN4_FTP_GIVE)
#undef QWEN4_FTP_GIVE
#define QWEN4_FTP_GIVE_A(f_) memcpy(card1->f_, v->f_, sizeof(card1->f_));
    QWEN4_FTP_CARD_ARRAYS(QWEN4_FTP_GIVE_A)
#undef QWEN4_FTP_GIVE_A
}

/* ---- calls on both cards ----
 * A job names a graph call and its arguments; card 1's half runs on a standing worker thread (spinning while
 * jobs come close together, so a decode step does not wait for a thread to wake). */
/* (the job kinds: QWEN4_FTP_JOB_* beside the full-TP globals in ds4.c) */
typedef struct qwen4_ftp_job {
    int kind;
    ds4_qwen4_gpu_graph *g;
    const ds4_model *m;
    const ds4_weights *w;
    const int *tokens;
    uint32_t T, row, idx;
    float *logits_out;
    int *draft_out;
    bool all_rows, staged, save, want_logits;
    int token;
    double stage_start;
    bool (*fn)(ds4_qwen4_gpu_graph *g, void *arg);
    void *arg;
    bool ok;
} qwen4_ftp_job;

static bool qwen4_graph_forward_tokens_impl(ds4_qwen4_gpu_graph *g,
        const ds4_model *m, const ds4_weights *w, const int *tokens, uint32_t T,
        float *logits_out, bool all_rows, bool inputs_staged, double stage_start);
static void qwen4_graph_reset(ds4_qwen4_gpu_graph *g);
static bool qwen4_graph_state_copy(ds4_qwen4_gpu_graph *g, bool save);
static bool qwen4_graph_state_copy2(ds4_qwen4_gpu_graph *g, bool save);
static bool qwen4_graph_state_copy0(ds4_qwen4_gpu_graph *g, bool save);
static bool qwen4_graph_state_swap(ds4_qwen4_gpu_graph *g);
static bool qwen4_graph_state_swap2(ds4_qwen4_gpu_graph *g);
static bool qwen4_graph_ensure_snap2(ds4_qwen4_gpu_graph *g);
static bool qwen4_graph_ensure_snap0(ds4_qwen4_gpu_graph *g);
static bool qwen4_graph_mtp_cache_steps(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                        const ds4_weights *w, uint32_t row,
                                        const int *next_tokens, uint32_t T, uint32_t idx);
static bool qwen4_graph_mtp_cache_cold(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                      const ds4_weights *w, uint32_t idx, uint32_t T);
static bool qwen4_graph_mtp_steps(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                 uint32_t row, const int *next_tokens, uint32_t T, uint32_t idx, bool want_logits,
                                 float *logits_out, int *draft_out);
static bool qwen4_graph_mtp_boundary(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                     const ds4_weights *w, int next_token);

static void qwen4_ftp_run(qwen4_ftp_job *j) {
    ds4_qwen4_gpu_graph *g = j->g;
    int draft_sink = 0;
    int *draft_out = t_qwen4_ftp_card && j->draft_out ? &draft_sink : j->draft_out;
    switch (j->kind) {
    case QWEN4_FTP_JOB_FORWARD:
        j->ok = qwen4_graph_forward_tokens_impl(g, j->m, j->w, j->tokens, j->T, j->logits_out, j->all_rows, j->staged,
                                                j->stage_start);
        break;
    case QWEN4_FTP_JOB_RESET: qwen4_graph_reset(g); j->ok = true; break;
    case QWEN4_FTP_JOB_STATE_COPY: j->ok = qwen4_graph_state_copy(g, j->save); break;
    case QWEN4_FTP_JOB_STATE_COPY2: j->ok = qwen4_graph_state_copy2(g, j->save); break;
    case QWEN4_FTP_JOB_STATE_COPY0: j->ok = qwen4_graph_state_copy0(g, j->save); break;
    case QWEN4_FTP_JOB_STATE_SWAP: j->ok = qwen4_graph_state_swap(g); break;
    case QWEN4_FTP_JOB_STATE_SWAP2: j->ok = qwen4_graph_state_swap2(g); break;
    case QWEN4_FTP_JOB_SNAP2: j->ok = qwen4_graph_ensure_snap2(g); break;
    case QWEN4_FTP_JOB_SNAP0: j->ok = qwen4_graph_ensure_snap0(g); break;
    case QWEN4_FTP_JOB_MTP_CACHE_STEPS:
        j->ok = qwen4_graph_mtp_cache_steps(g, j->m, j->w, j->row, j->tokens, j->T, j->idx);
        break;
    case QWEN4_FTP_JOB_MTP_CACHE_COLD: j->ok = qwen4_graph_mtp_cache_cold(g, j->m, j->w, j->idx, j->T); break;
    case QWEN4_FTP_JOB_MTP_STEPS:
        j->ok = qwen4_graph_mtp_steps(g, j->m, j->w, j->row, j->tokens, j->T, j->idx, j->want_logits, j->logits_out,
                                      draft_out);
        break;
    case QWEN4_FTP_JOB_MTP_BOUNDARY: j->ok = qwen4_graph_mtp_boundary(g, j->m, j->w, j->token); break;
    case QWEN4_FTP_JOB_FN: j->ok = j->fn(g, j->arg); break;
    default: j->ok = false; break;
    }
}

static struct {
    pthread_t thread;
    bool started;
    pthread_mutex_t lock;
    pthread_cond_t cond;
    qwen4_ftp_job *volatile job;   /* posted by the caller; NULL once done */
    volatile uint64_t posted, done;
} g_qwen4_ftp_worker = { .lock = PTHREAD_MUTEX_INITIALIZER, .cond = PTHREAD_COND_INITIALIZER };

static void *qwen4_ftp_worker_main(void *arg) {
    (void)arg;
    t_qwen4_ftp_card = 1;
    t_qwen4_ftp_dual = true;
    uint64_t seen = 0;
    for (;;) {
        /* spin for a while (a decode step posts its next job within milliseconds), then sleep */
        double t0 = 0.0;
        unsigned spins = 0;
        while (__atomic_load_n(&g_qwen4_ftp_worker.posted, __ATOMIC_ACQUIRE) == seen) {
            if ((++spins & 255u) == 0u) {
                if (t0 == 0.0) t0 = now_sec();
                else if (now_sec() - t0 > 0.2) {
                    pthread_mutex_lock(&g_qwen4_ftp_worker.lock);
                    while (__atomic_load_n(&g_qwen4_ftp_worker.posted, __ATOMIC_ACQUIRE) == seen)
                        pthread_cond_wait(&g_qwen4_ftp_worker.cond, &g_qwen4_ftp_worker.lock);
                    pthread_mutex_unlock(&g_qwen4_ftp_worker.lock);
                    break;
                }
                sched_yield();
            }
        }
        seen = __atomic_load_n(&g_qwen4_ftp_worker.posted, __ATOMIC_ACQUIRE);
        qwen4_ftp_job *j = g_qwen4_ftp_worker.job;
        if (j) {
            if (ds4_gpu_set_current_device(1) != 0) j->ok = false;
            else qwen4_ftp_run(j);
        }
        __atomic_store_n(&g_qwen4_ftp_worker.done, seen, __ATOMIC_RELEASE);
    }
    return NULL;
}

static bool qwen4_ftp_worker_start(void) {
    if (g_qwen4_ftp_worker.started) return true;
    if (pthread_create(&g_qwen4_ftp_worker.thread, NULL, qwen4_ftp_worker_main, NULL) != 0) return false;
    pthread_detach(g_qwen4_ftp_worker.thread);
    g_qwen4_ftp_worker.started = true;
    return true;
}

/* The call of the outermost level on the first card's graph: run it on both cards. Calls made inside one (on either
 * card's thread) run where they are. */
static bool qwen4_ftp_outer(const ds4_qwen4_gpu_graph *g) {
    return g_qwen4_ftp && !t_qwen4_ftp_dual && g && g->ftp_peer;
}

static bool qwen4_ftp_dual(ds4_qwen4_gpu_graph *g, qwen4_ftp_job *job) {
    if (!qwen4_ftp_worker_start()) return false;
    ds4_qwen4_gpu_graph *v1 = xmalloc(sizeof(*v1));
    qwen4_ftp_view(v1, g, g->ftp_peer);
    qwen4_ftp_job j1 = *job;
    j1.g = v1;
    g_qwen4_ftp_worker.job = &j1;
    pthread_mutex_lock(&g_qwen4_ftp_worker.lock);
    const uint64_t seq = __atomic_add_fetch(&g_qwen4_ftp_worker.posted, 1, __ATOMIC_ACQ_REL);
    pthread_cond_signal(&g_qwen4_ftp_worker.cond);
    pthread_mutex_unlock(&g_qwen4_ftp_worker.lock);
    t_qwen4_ftp_dual = true;
    t_qwen4_ftp_card = 0;
    job->g = g;
    if (ds4_gpu_set_current_device(0) != 0) job->ok = false;
    else qwen4_ftp_run(job);
    t_qwen4_ftp_dual = false;
    unsigned spins = 0;
    while (__atomic_load_n(&g_qwen4_ftp_worker.done, __ATOMIC_ACQUIRE) != seq)
        if ((++spins & 63u) == 0u) sched_yield();
    g_qwen4_ftp_worker.job = NULL;
    qwen4_ftp_unview(g->ftp_peer, v1);
    free(v1);
    (void)ds4_gpu_set_current_device(0);
    if (!j1.ok && job->ok) fprintf(stderr, "ds4: Qwen full TP: the second card's half of a call failed\n");
    static unsigned n_tok;   /* DS4_QWEN4_FTP_STATS: a line every 256 one-row forwards in a row */
    if (job->kind != QWEN4_FTP_JOB_FORWARD || job->T != 1u) {
        uint64_t a[4];
        if (ds4_gpu_ftp_stats(0, a) && ds4_gpu_ftp_stats(1, a)) n_tok = 0;   /* other calls: not counted */
    } else {
        if (++n_tok % 256u == 0u) {
            uint64_t a[4], b[4];
            if (ds4_gpu_ftp_stats(0, a) && ds4_gpu_ftp_stats(1, b))
                fprintf(stderr, "ds4: Qwen full TP, a token (avg of 256 one-row forwards): waits %.1f / %.1f us on "
                        "GPU0 / GPU1 in %.1f / %.1f hand-overs; %.1f / %.1f KiB sent in %.1f / %.1f pushes\n",
                        a[0] / 256e3, b[0] / 256e3, a[1] / 256.0, b[1] / 256.0, a[2] / 256.0 / 1024.0,
                        b[2] / 256.0 / 1024.0, a[3] / 256.0, b[3] / 256.0);
        }
    }
    if (ds4_gpu_ftp_failed()) {
        fprintf(stderr, "ds4: Qwen full TP: a hand-over between the cards timed out\n");
        return false;
    }
    return job->ok && j1.ok;
}

/* A call with no arguments but the graph (and a save flag) on both cards. */
static bool qwen4_ftp_simple(ds4_qwen4_gpu_graph *g, int kind, bool save) {
    qwen4_ftp_job j;
    memset(&j, 0, sizeof(j));
    j.kind = kind;
    j.save = save;
    return qwen4_ftp_dual(g, &j);
}

/* A call given as a function and its argument, on both cards. */
static bool qwen4_ftp_fn(ds4_qwen4_gpu_graph *g, bool (*fn)(ds4_qwen4_gpu_graph *g, void *arg), void *arg) {
    qwen4_ftp_job j;
    memset(&j, 0, sizeof(j));
    j.kind = QWEN4_FTP_JOB_FN;
    j.fn = fn;
    j.arg = arg;
    return qwen4_ftp_dual(g, &j);
}

/* ---- the per-layer work of a card ---- */

/* rows (compact, shard order) of a sharded product over T rows of x: the kernels of the whole product. Decode rows
 * (fewer than 32): the GEMVs, chosen by the whole matrix's rows. A prompt chunk: the whole shape's GEMMs (wide), then
 * this card's rows out of them. */
static bool qwen4_ftp_rows_path(uint32_t T) { return qwen4_select_rows(T) < 32u; }

static bool qwen4_ftp_proj(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_tensor *w, ds4_gpu_tensor *out,
                           const ds4_gpu_tensor *x, uint32_t T, const qwen4_ftp_rows *r) {
    const uint32_t K = (uint32_t)w->dim[0], M = (uint32_t)w->dim[1];
    uint32_t Ml = 0;
    for (uint32_t k = 0; k < r->n; k++) Ml += r->len[k];
    if (!Ml) return false;
    if (w->type == DS4_TENSOR_Q8_0 || w->type == DS4_TENSOR_F16) {
        /* their 4..32-row tensor-core kernels are not chosen by row count here: not supported yet */
        if (T >= 4u && T <= 32u) {
            fprintf(stderr, "ds4: Qwen full TP: %u-row products of Q8_0/F16 matrices are not supported\n", T);
            return false;
        }
    }
    if (qwen4_ftp_rows_path(T)) {
        if (!ds4_gpu_qwen4_dense_mm_rows_tensor(out, x, m->map, m->size, w->abs_offset, w->type, T, K, Ml, M)) {
            fprintf(stderr, "ds4: Qwen full TP: %.*s rows failed\n", (int)w->name.len, w->name.ptr);
            return false;
        }
        return true;
    }
    /* a prompt chunk: the card's rows alone with the kernel of the whole shape (cuBLASLt, checked), else the whole
     * shape's GEMMs with only this card's rows unpacked */
    const int part = ds4_gpu_ftp_dense_part_tensor(out, Ml, 0, x, m->map, m->size, w->abs_offset, w->type, T, K, M, r->n,
                                                   r->g0, r->len);
    if (part >= 0) {
        if (!part) fprintf(stderr, "ds4: Qwen full TP: %.*s rows failed (T=%u)\n", (int)w->name.len, w->name.ptr, T);
        return part > 0;
    }
    if (!ds4_gpu_ftp_dense_wide_tensor(g->ftp_wide, x, m->map, m->size, w->abs_offset, w->type, T, K, M, r->n, r->g0,
                                       r->len)) {
        fprintf(stderr, "ds4: Qwen full TP: %.*s whole-shape product failed (T=%u)\n", (int)w->name.len, w->name.ptr, T);
        return false;
    }
    uint32_t dst[QWEN4_FTP_ROW_SEGS], at = 0;
    for (uint32_t k = 0; k < r->n; k++) { dst[k] = at; at += r->len[k]; }
    return ds4_gpu_ftp_push_rows(UINT32_MAX, g->ftp_wide, 0, M, out, NULL, 0, Ml, T, r->n, r->g0, dst, r->len) != 0;
}

/* The wait for the other card's heads before the output projection. (Measured 4 Dec 2026 and not kept: the wait taken
 * by the projection's GEMV into its own start, 222.4 against 226.5 tok/s, every block of the GEMV polling the counter;
 * and taken by the push of this card's heads at its end, no faster.) */
static bool qwen4_ftp_wait_heads(uint32_t T) {
    (void)T;
    return ds4_gpu_ftp_wait(QWEN4_FTP_SLOT_HEADS) != 0;
}

/* The block output: this card's output rows of w over the gathered input `full` (T rows of K), handed to both cards'
 * blk; then the wait for the other card's rows. */
static bool qwen4_ftp_out_rows(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_tensor *w,
                               const ds4_gpu_tensor *full, uint32_t T) {
    const qwen4_ftp_shard *s = qwen4_ftp_me();
    const uint32_t K = (uint32_t)w->dim[0], M = (uint32_t)w->dim[1];
    if (M != DS4_N_EMBD) return false;
    bool ok;
    uint32_t src_col, src_stride;
    if (g_qwen4_ftp_out_whole) {
        /* the one-card product on both cards; a prompt chunk whose GEMM kernel runs on a card's rows alone: each card
         * its rows of the whole matrix, then both halves to both cards (DS4_QWEN4_FTP_OUT_SPLIT=0: whole on both) */
        static int split = -1;
        if (split < 0) split = (int)qwen4_env_u32("DS4_QWEN4_FTP_OUT_SPLIT", 1u);
        const uint64_t rb = qwen4_ftp_unit_bytes(w, false);
        const uint32_t g0 = s->r0, len = s->nr;
        const int part = !split || qwen4_ftp_rows_path(T) || !rb ? -1 :
            ds4_gpu_ftp_dense_part_tensor(g->ftp_wide, s->nr, 0, full, m->map, m->size, w->abs_offset + (uint64_t)s->r0 * rb,
                                          w->type, T, K, M, 1, &g0, &len);
        if (part < 0) return qwen4_gemv(g->blk, m, w, full, T);
        ok = part > 0;
        src_col = 0;
        src_stride = s->nr;
    } else if (qwen4_ftp_rows_path(T)) {
        ok = ds4_gpu_qwen4_dense_mm_rows_tensor(g->ftp_wide, full, m->map, m->size, w->abs_offset, w->type, T, K,
                                                s->nr, M) != 0;
        src_col = 0;
        src_stride = s->nr;
    } else {
        const uint32_t g0 = s->r0, len = s->nr;
        const int part = ds4_gpu_ftp_dense_part_tensor(g->ftp_wide, s->nr, 0, full, m->map, m->size, w->abs_offset, w->type,
                                                       T, K, M, 1, &g0, &len);
        if (part >= 0) {
            ok = part > 0;
            src_col = 0;
            src_stride = s->nr;
        } else {
            ok = ds4_gpu_ftp_dense_wide_tensor(g->ftp_wide, full, m->map, m->size, w->abs_offset, w->type, T, K, M, 1,
                                               &g0, &len) != 0;
            src_col = s->r0;
            src_stride = M;
        }
    }
    if (!ok) {
        fprintf(stderr, "ds4: Qwen full TP: %.*s output rows failed (T=%u)\n", (int)w->name.len, w->name.ptr, T);
        return false;
    }
    const uint32_t dst = s->r0, len = s->nr;
    return ds4_gpu_ftp_push_rows(QWEN4_FTP_SLOT_BLOCK, g->ftp_wide, 0, src_stride, g->blk, g->ftp_x_blk, 0, M, T, 1,
                                 &src_col, &dst, &len) &&
           ds4_gpu_ftp_wait(QWEN4_FTP_SLOT_BLOCK);
}

/* A GDN layer on this card's heads (qwen4_graph_linear_ex for one card: projections, conv, prep, scan, output norm,
 * output projection), with the one-card kernels at the local widths. */
static bool qwen4_ftp_linear(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                             uint32_t il, uint32_t T) {
    const qwen4_ftp_shard *s = qwen4_ftp_me();
    const uint32_t K = DS4_N_LIN_K_HEAD, V = DS4_N_LIN_V_HEAD, D = DS4_N_LIN_HEAD_DIM, E = DS4_N_EMBD;
    const uint32_t rep = V / K, nk = s->nk, nv = nk * rep, Cl = (2u * nk + nv) * D;
    qwen4_ftp_rows rq, rz;
    qwen4_ftp_qkv_rows(&rq, s);
    memset(&rz, 0, sizeof(rz));
    qwen4_ftp_value_rows(&rz, s, 0u, D);
    if (l->lin_qkv->dim[0] != E || l->lin_gate->dim[0] != E || l->lin_qkv->dim[1] != DS4_N_LIN_CONV_DIM ||
        l->lin_gate->dim[1] != (uint64_t)V * D) return false;
    bool ok = qwen4_ftp_proj(g, m, l->lin_qkv, g->qkv, g->mixed, T, &rq) &&
              qwen4_ftp_proj(g, m, l->lin_gate, g->z, g->mixed, T, &rz) &&
              /* the whole layer's alpha/beta rows (replicated; both one-card paths launch these products) */
              ds4_gpu_qwen4_dense_mm_tensor(g->ftp_ga, g->mixed, m->map, m->size, l->lin_alpha->abs_offset,
                                            l->lin_alpha->type, T, E, V) &&
              ds4_gpu_qwen4_dense_mm_tensor(g->ftp_gb, g->mixed, m->map, m->size, l->lin_beta->abs_offset,
                                            l->lin_beta->type, T, E, V);
    if (ok && qwen4_graph_fused(g, T)) {
        ok = ds4_gpu_ftp_conv_tensor(g->qkv, g->layer_lin_hist[il], m->map, m->size, l->lin_conv->abs_offset, T, Cl,
                                     DS4_N_LIN_CONV, g->snap_after_first ? g->snap_lin_hist[il] : NULL, 0u,
                                     g->snap_after_second ? g->snap2_lin_hist[il] : NULL, 1u) != 0;
    } else if (ok) {
        ok = ds4_gpu_qwen4_conv_stream_tensor(g->qkv, g->layer_lin_hist[il], m->map, m->size, l->lin_conv->abs_offset,
                                              T, Cl, DS4_N_LIN_CONV, true) != 0;
    }
    ok = ok &&
         ds4_gpu_ftp_gdn_prep_tensor(g->qkv, g->ga, g->gb, g->ftp_ga, g->ftp_gb, m->map, m->size, l->lin_a->abs_offset,
                                     l->lin_dt_bias->abs_offset, T, nk, nv, D, V, K, s->k0) &&
         ds4_gpu_qwen4_gdn_scan_tensor(g->lin_o, g->layer_lin_state[il], g->qkv, g->ga, g->gb, T, nk, nv, D,
                                       g->snap_after_first ? g->snap_lin_state[il] : NULL, 0u,
                                       g->snap_after_second ? g->snap2_lin_state[il] : NULL, 1u) &&
         /* the output norm writes the heads straight to both cards, at their places in the layer's value heads */
         ds4_gpu_ftp_gdn_out_push(QWEN4_FTP_SLOT_HEADS, g->lin_o, g->z, m->map, m->size, l->lin_norm->abs_offset, T,
                                  nv, D, DS4_RMS_EPS, g->ftp_full, g->ftp_x_full, V, K, nk, s->k0) &&
         qwen4_ftp_wait_heads(T);
    return ok && qwen4_ftp_out_rows(g, m, l->lin_out, g->ftp_full, T);
}

/* The projections and cache update of an attention layer on this card's heads (qwen4_graph_attention_cache for one
 * card on CUDA: the query projection, then K, V and the indexer's, then attn_prep and the pooled block keys). */
static bool qwen4_ftp_attention_cache(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                      uint32_t il, uint32_t pos0, uint32_t T) {
    const qwen4_ftp_shard *s = qwen4_ftp_me();
    const uint32_t D = DS4_N_HEAD_DIM, E = DS4_N_EMBD;
    qwen4_ftp_rows rq, rkv;
    memset(&rq, 0, sizeof(rq));
    memset(&rkv, 0, sizeof(rkv));
    qwen4_ftp_rows_add(&rq, s->h0 * 2u * D, s->nh * 2u * D);
    qwen4_ftp_rows_add(&rkv, s->kv0 * D, s->nkv * D);
    bool ok = qwen4_ftp_proj(g, m, l->attn_q, g->qg, g->mixed, T, &rq) &&
              qwen4_ftp_proj(g, m, l->attn_k, g->kp, g->mixed, T, &rkv) &&
              qwen4_ftp_proj(g, m, l->attn_v, g->vp, g->mixed, T, &rkv) &&
              qwen4_gemv(g->iq, m, l->indexer_q_proj, g->mixed, T) &&
              qwen4_gemv(g->ik, m, l->indexer_k_proj, g->mixed, T);
    (void)E;
    if (!ok) return false;
    const uint32_t ratio = 4u, last = pos0 + T - 1u;
    if (!ds4_gpu_qwen4_attn_prep_tensor(g->q, g->gate, g->layer_k_cache[il], g->layer_v_cache[il], g->iqn,
                                        g->layer_ik_cache[il], g->qg, g->kp, g->vp, g->iq, g->ik, g->pos3,
                                        m->map, m->size, l->attn_q_norm->abs_offset, l->attn_k_norm->abs_offset,
                                        l->indexer_q_norm->abs_offset, T, s->nh, s->nkv,
                                        D, DS4_N_ROT, DS4_N_INDEXER_HEAD, DS4_N_INDEXER_HEAD_DIM,
                                        pos0, g->ctx_cap, DS4_ROPE_FREQ_BASE, DS4_RMS_EPS)) return false;
    const uint32_t first_block = pos0 / ratio, n_blocks_after = (last + 1u) / ratio;
    if (n_blocks_after > first_block &&
        !ds4_gpu_qwen4_idx_block_key_tensor(g->layer_block_key[il], g->layer_ik_cache[il], g->pos3, m->map, m->size,
                                            l->indexer_k_norm->abs_offset, first_block,
                                            n_blocks_after - first_block, ratio, DS4_N_INDEXER_HEAD_DIM,
                                            DS4_N_ROT, DS4_ROPE_FREQ_BASE, DS4_RMS_EPS)) return false;
    return true;
}

/* attn_o [rows][this card's heads] of `rows` rows to both cards' whole-head tensor, then the output rows */
static bool qwen4_ftp_attention_out(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                    const ds4_gpu_tensor *attn_o, uint32_t rows) {
    const qwen4_ftp_shard *s = qwen4_ftp_me();
    const uint32_t D = DS4_N_HEAD_DIM, H = DS4_N_HEAD;
    const uint32_t src = 0, dst = s->h0 * D, len = s->nh * D;
    return ds4_gpu_ftp_push_rows(QWEN4_FTP_SLOT_HEADS, attn_o, 0, s->nh * D, g->ftp_full, g->ftp_x_full, 0, H * D,
                                 rows, 1, &src, &dst, &len) &&
           qwen4_ftp_wait_heads(rows) &&
           qwen4_ftp_out_rows(g, m, l->attn_output, g->ftp_full, rows);
}

/* The routed and shared experts of a layer on this card and the weighted sum on both (qwen4_graph_moe_impl for one
 * card on CUDA). last_only: only the last row's experts and sum (the predictor's catch-up). */
/* DS4_QWEN4_FTP_ROUTE_COUNTS=file (a measurement: a read of the router's choices a layer): how often each expert of
 * each layer was chosen, by the first card's thread, written at exit as "layer count_0 ... count_255" lines plus a
 * "rows R" line; the input of tools/qwen4/ftp_placement.py */
static uint64_t *g_qwen4_ftp_route_counts, g_qwen4_ftp_route_rows;
static const char *g_qwen4_ftp_route_path;

static void qwen4_ftp_route_counts_write(void) {
    FILE *fp = g_qwen4_ftp_route_path ? fopen(g_qwen4_ftp_route_path, "w") : NULL;
    if (!fp) return;
    fprintf(fp, "rows %llu\n", (unsigned long long)g_qwen4_ftp_route_rows);
    for (uint32_t l = 0; l < DS4_N_LAYER; l++) {
        fprintf(fp, "%u", l);
        for (uint32_t e = 0; e < DS4_N_EXPERT; e++)
            fprintf(fp, " %llu", (unsigned long long)g_qwen4_ftp_route_counts[(size_t)l * DS4_N_EXPERT + e]);
        fputc('\n', fp);
    }
    fclose(fp);
}

static void qwen4_ftp_route_counts_init(void) {
    const char *p = getenv("DS4_QWEN4_FTP_ROUTE_COUNTS");
    if (!p || !p[0] || g_qwen4_ftp_route_counts) return;
    g_qwen4_ftp_route_path = p;
    g_qwen4_ftp_route_counts = calloc((size_t)DS4_N_LAYER * DS4_N_EXPERT, sizeof(uint64_t));
    if (g_qwen4_ftp_route_counts) atexit(qwen4_ftp_route_counts_write);
}

static void qwen4_ftp_count_routes(ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t T) {
    if (t_qwen4_ftp_card || il >= DS4_N_LAYER) return;
    const uint32_t n = T * DS4_N_EXPERT_USED;
    int32_t *ids = xmalloc((size_t)n * sizeof(int32_t));
    if (ds4_gpu_tensor_read(g->selected, 0, ids, (uint64_t)n * sizeof(int32_t))) {
        for (uint32_t i = 0; i < n; i++)
            if (ids[i] >= 0 && (uint32_t)ids[i] < DS4_N_EXPERT) g_qwen4_ftp_route_counts[(size_t)il * DS4_N_EXPERT + ids[i]]++;
        if (il == 0) g_qwen4_ftp_route_rows += T;
    }
    free(ids);
}

static bool qwen4_ftp_moe(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l, uint32_t il,
                          uint32_t T, bool last_only) {
    const qwen4_ftp_shard *s = qwen4_ftp_me();
    const uint32_t NS = DS4_N_EXPERT_USED, E = DS4_N_EMBD, F = DS4_N_FF_EXP, NEl = s->ne;
    bool ok = qwen4_gemv(g->router, m, l->ffn_gate_inp, g->mixed, T) &&
              ds4_gpu_qwen4_router_topk_tensor(g->selected, g->weights, g->router, g->mixed, m->map, m->size,
                                               l->ffn_gate_inp_shexp->abs_offset, l->ffn_gate_inp_shexp->type,
                                               DS4_N_EMBD, g->sh_gate_logit, T, DS4_N_EXPERT, NS);
    if (ok && g_qwen4_ftp_route_counts) qwen4_ftp_count_routes(g, il, T);
    /* the router's choices as virtual expert ids (expert placement) */
    if (ok && g_qwen4_ftp_order)
        ok = ds4_gpu_ftp_remap(g->selected, g_qwen4_ftp_virt_dev[t_qwen4_ftp_card], (uint32_t)(il * DS4_N_EXPERT),
                               T * NS) != 0;
    ds4_gpu_tensor **fields[] = { &g->mixed, &g->selected, &g->weights, &g->sh_gate_logit, &g->R, &g->inj };
    ds4_gpu_tensor *saved[6] = {0}, *views[6] = {0};
    bool bound = false;
    if (ok && last_only && T > 1u) {
        const uint64_t row_bytes[] = {
            (uint64_t)E * sizeof(float), (uint64_t)NS * sizeof(int32_t), (uint64_t)NS * sizeof(float), sizeof(float),
            (uint64_t)DS4_N_HC * E * sizeof(float), (uint64_t)DS4_N_HC * DS4_QWEN4_HC_CHUNKS * DS4_N_HC * sizeof(float),
        };
        for (uint32_t i = 0; i < 6u; i++) {
            saved[i] = *fields[i];
            views[i] = ds4_gpu_tensor_view(saved[i], (uint64_t)(T - 1u) * row_bytes[i], row_bytes[i]);
            if (!views[i]) { ok = false; break; }
        }
        if (ok) {
            for (uint32_t i = 0; i < 6u; i++) *fields[i] = views[i];
            bound = true;
            T = 1u;
        }
    }
    /* the one-card choices (qwen4_graph_moe_impl, CUDA) */
    const bool mm = qwen4_select_rows(T) > 32u && (DS4_N_EMBD % 64u) == 0 && (DS4_N_FF_EXP % 64u) == 0 &&
        qwen4_expert_type_has_mm(l->ffn_gate_exps->type) && l->ffn_up_exps->type == l->ffn_gate_exps->type &&
        qwen4_expert_type_has_mm(l->ffn_down_exps->type) &&
        qwen4_graph_dense_ok(l->ffn_gate_shexp) && qwen4_graph_dense_ok(l->ffn_up_shexp) &&
        qwen4_graph_dense_ok(l->ffn_down_shexp);
    static int shared_apart = -1;
    if (shared_apart < 0) shared_apart = (int)qwen4_env_u32("DS4_QWEN4_SHARED_APART", 1u);
    const bool shared_dense = (qwen4_select_rows(T) >= 8u ||
                               (shared_apart && !last_only && l->ffn_gate_shexp->type != DS4_TENSOR_Q8_0)) &&
        qwen4_graph_dense_ok(l->ffn_gate_shexp) && qwen4_graph_dense_ok(l->ffn_up_shexp) &&
        qwen4_graph_dense_ok(l->ffn_down_shexp);
    const bool grouped = shared_dense && l->ffn_gate_exps->type == DS4_TENSOR_Q4_K &&
        l->ffn_up_exps->type == DS4_TENSOR_Q4_K && l->ffn_down_exps->type == DS4_TENSOR_MXFP4;
    static int eg_min = -1;
    if (eg_min < 0) eg_min = (int)qwen4_env_u32("DS4_QWEN4_EXACT_GROUPED", 4u);
    const bool exact_grouped = !mm && !grouped && !last_only && !shared_dense && eg_min >= 2 && T >= (uint32_t)eg_min &&
        g->verify_rows_exact && T <= g->cap_tokens && l->ffn_gate_exps->type == DS4_TENSOR_Q4_K &&
        l->ffn_up_exps->type == DS4_TENSOR_Q4_K && l->ffn_down_exps->type == DS4_TENSOR_MXFP4;
    const bool sh_here = qwen4_ftp_shared_here(il), sh_both = qwen4_ftp_shared_both(il);
    /* a decode step's shared expert runs on its card's side stream beside the routed experts (its three GEMVs are a
     * chain of their own; one card runs them before the routed ones). DS4_QWEN4_FTP_SIDE=0: in line. */
    static int side_env = -1;
    if (side_env < 0) side_env = (int)qwen4_env_u32("DS4_QWEN4_FTP_SIDE", 1u);
    const bool side = side_env && !mm && shared_dense && !exact_grouped && !grouped && qwen4_ftp_rows_path(T);
    /* the fused hand-over and sum (below) of a card that runs the shared expert on its side stream: it sends its rows
     * first and then holds for the side stream's post, instead of the main stream waiting for the side stream before
     * it (DS4_QWEN4_FTP_SIDE_SELF=0: the wait) */
    static int fused_env = -1, side_self_env = -1;
    if (fused_env < 0) fused_env = (int)qwen4_env_u32("DS4_QWEN4_FTP_FUSED", 1u);
    if (side_self_env < 0) side_self_env = (int)qwen4_env_u32("DS4_QWEN4_FTP_SIDE_SELF", 1u);
    const bool side_self = side && sh_here && fused_env && side_self_env && ds4_gpu_ftp_fused_fits(T, DS4_N_EMBD);
    /* where the shared expert's rows end up: sh_out (dense, or the exact block's slot kernels) or the experts'
     * launch's own slot NS (the row kernels with the shared expert as a slot) */
    const bool sh_slot = !mm && !shared_dense && !exact_grouped;
    if (sh_slot && !sh_both) {
        fprintf(stderr, "ds4: Qwen full TP: the shared expert as a slot of the experts' launch is supported for the "
                "MTP block only (layer %u)\n", il);
        ok = false;
    }
    const uint32_t NO = mm ? NS : NS + (sh_slot ? 1u : 0u);
    /* the decode kernels read the router's ids through the card's expert window (ds4_gpu_ftp_set_expert_window);
     * the kernels that build lists of a card's experts take its own numbers */
    const bool lists = mm || exact_grouped || grouped;
    if (lists) ok = ok && ds4_gpu_ftp_localize(g->ftp_sel, g->selected, T * NS, s->e0, s->e0 + NEl);
    /* A prompt chunk sums by elements: each card sums its half of the model width whole (the rows' elements of that
     * half are all it needs from the other card) and hands its sums to the other card (DS4_QWEN4_FTP_ESPLIT=0: each
     * card sums every element). Then the shared expert is split as well, so neither card waits for the other's
     * (DS4_QWEN4_FTP_SHSPLIT=0: on one card): each card the products of half its FF rows, swapped, then the rows of
     * its half of the model width, each with the GEMM kernel of the whole shape; and the expert down projection writes
     * the other card's elements straight to it (DS4_QWEN4_FTP_PEER_DOWN=0: a copy afterwards). */
    static int esplit_env = -1, shsplit_env = -1, peer_down_env = -1;
    if (esplit_env < 0) esplit_env = (int)qwen4_env_u32("DS4_QWEN4_FTP_ESPLIT", 1u);
    if (shsplit_env < 0) shsplit_env = (int)qwen4_env_u32("DS4_QWEN4_FTP_SHSPLIT", 1u);
    if (peer_down_env < 0) peer_down_env = (int)qwen4_env_u32("DS4_QWEN4_FTP_PEER_DOWN", 1u);
    const qwen4_ftp_shard *po = &g_qwen4_ftp_shard[t_qwen4_ftp_card ? 0 : 1];
    const bool esplit = esplit_env && mm && s->nr && po->nr && !((s->r0 | s->nr | po->r0 | po->nr) & 3u) &&
                        s->r0 + s->nr <= E && po->r0 + po->nr <= E;
    const uint32_t Fs = (uint32_t)l->ffn_gate_shexp->dim[1];   /* the shared expert's FF rows (sh_* hold F a row) */
    const bool shsplit = esplit && shsplit_env && !sh_both && qwen4_ftp_shexp_both() && Fs >= 2u && Fs <= F &&
        (uint32_t)l->ffn_up_shexp->dim[1] == Fs && (uint32_t)l->ffn_down_shexp->dim[0] == Fs &&
        ds4_gpu_ftp_part_ok(l->ffn_gate_shexp->type, T, E, Fs) && ds4_gpu_ftp_part_ok(l->ffn_up_shexp->type, T, E, Fs) &&
        ds4_gpu_ftp_part_ok(l->ffn_down_shexp->type, T, Fs, E);
    const bool peer_down = esplit && peer_down_env && (shsplit || sh_both);
    bool moe_sent = false;
    if (ok && mm) {
        ok = ds4_gpu_qwen4_moe_build_lists_tensor(g->moe_lists, g->moe_counts, g->ftp_sel, T, NS, NEl, g->cap_tokens) &&
             ds4_gpu_qwen4_moe_mm_mid_tensor(g->mid, g->mixed, g->moe_lists, g->moe_counts, m->map, m->size,
                                             l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset,
                                             l->ffn_gate_exps->type, NEl, T, NS, NS, E, F, g->cap_tokens);
        if (ok && peer_down) ok = ds4_gpu_ftp_mm_peer_begin(g->ftp_x_part_in, po->r0, po->r0 + po->nr) != 0;
        ok = ok && ds4_gpu_qwen4_moe_mm_down_tensor(g->part, g->mid, g->moe_lists, g->moe_counts, m->map, m->size,
                                                    l->ffn_down_exps->abs_offset, l->ffn_down_exps->type, NEl, T, NS, NS,
                                                    F, E, g->cap_tokens);
        if (peer_down) {   /* this card's rows are on the other card (or a copy sends them) */
            const bool wrote = ds4_gpu_ftp_mm_peer_end() != 0;
            ok = ok && (wrote ? ds4_gpu_ftp_post(QWEN4_FTP_SLOT_MOE) :
                        ds4_gpu_ftp_push_moe(QWEN4_FTP_SLOT_MOE, g->part, g->ftp_x_part_in, g->selected, (int32_t)s->e0,
                                             (int32_t)(s->e0 + NEl), T, NS, NO, E, po->r0, po->nr, NULL, NULL)) != 0;
            moe_sent = true;
        }
        if (ok && shsplit) {
            const uint32_t fh = Fs / 2u, f0 = t_qwen4_ftp_card ? fh : 0u, fn = t_qwen4_ftp_card ? Fs - fh : fh;
            const uint64_t rg = qwen4_ftp_unit_bytes(l->ffn_gate_shexp, false), ru = qwen4_ftp_unit_bytes(l->ffn_up_shexp, false),
                           rd = qwen4_ftp_unit_bytes(l->ffn_down_shexp, false);
            const uint32_t d0 = s->r0, dn = s->nr;
            /* ([T][Fs] rows in the sh_* tensors, as one card's products leave them) */
            ok = ds4_gpu_ftp_dense_part_tensor(g->sh_gate, Fs, f0, g->mixed, m->map, m->size,
                                               l->ffn_gate_shexp->abs_offset + (uint64_t)f0 * rg, l->ffn_gate_shexp->type,
                                               T, E, Fs, 1, &f0, &fn) > 0 &&
                 ds4_gpu_ftp_dense_part_tensor(g->sh_up, Fs, f0, g->mixed, m->map, m->size,
                                               l->ffn_up_shexp->abs_offset + (uint64_t)f0 * ru, l->ffn_up_shexp->type,
                                               T, E, Fs, 1, &f0, &fn) > 0 &&
                 ds4_gpu_ftp_swiglu_push(QWEN4_FTP_SLOT_SHMID, g->sh_gate, g->sh_up, g->sh_mid, g->ftp_x_shmid, T, Fs, f0,
                                         fn) &&
                 ds4_gpu_ftp_wait(QWEN4_FTP_SLOT_SHMID) &&
                 ds4_gpu_ftp_dense_part_tensor(g->sh_out, E, d0, g->sh_mid, m->map, m->size,
                                               l->ffn_down_shexp->abs_offset + (uint64_t)d0 * rd, l->ffn_down_shexp->type,
                                               T, Fs, E, 1, &d0, &dn) > 0;
            if (!ok) fprintf(stderr, "ds4: Qwen full TP: the split shared expert failed (layer %u, T=%u)\n", il, T);
        } else if (ok && sh_here)
            ok = qwen4_gemv_pair(g->sh_gate, g->sh_up, m, l->ffn_gate_shexp, l->ffn_up_shexp, g->mixed, T) &&
                 ds4_gpu_swiglu_tensor(g->sh_mid, g->sh_gate, g->sh_up, T * F, 0.0f, 1.0f) &&
                 qwen4_gemv(g->sh_out, m, l->ffn_down_shexp, g->sh_mid, T);
    } else if (ok) {
        if (shared_dense && sh_here && side) {
            /* beside the routed experts, on the card's side stream (the same three products), and from there to the
             * other card */
            ok = ds4_gpu_ftp_side_begin() &&
                 qwen4_gemv_pair(g->sh_gate, g->sh_up, m, l->ffn_gate_shexp, l->ffn_up_shexp, g->mixed, T) &&
                 ds4_gpu_swiglu_tensor(g->sh_mid, g->sh_gate, g->sh_up, T * F, 0.0f, 1.0f) &&
                 qwen4_gemv(g->sh_out, m, l->ffn_down_shexp, g->sh_mid, T);
            if (ok && !sh_both) {
                const uint32_t z = 0, len = E;
                ok = ds4_gpu_ftp_push_rows(QWEN4_FTP_SLOT_SHARED, g->sh_out, 0, E, NULL, g->ftp_x_sh, 0, E, T, 1, &z, &z,
                                           &len) != 0;
            }
            if (ok && side_self) ok = ds4_gpu_ftp_post_self(QWEN4_FTP_SLOT_SIDE) != 0;   /* (the fused sum holds for it) */
            if (!ds4_gpu_ftp_side_end()) ok = false;
        } else if (shared_dense && sh_here)
            ok = qwen4_gemv_pair(g->sh_gate, g->sh_up, m, l->ffn_gate_shexp, l->ffn_up_shexp, g->mixed, T) &&
                 ds4_gpu_swiglu_tensor(g->sh_mid, g->sh_gate, g->sh_up, T * F, 0.0f, 1.0f) &&
                 qwen4_gemv(g->sh_out, m, l->ffn_down_shexp, g->sh_mid, T);
        if (ok && exact_grouped) {
            ok = ds4_gpu_qwen4_moe_build_lists_tensor(g->moe_lists, g->moe_counts, g->ftp_sel, T, NS, NEl, g->cap_tokens) &&
                 ds4_gpu_qwen4_moe_mid_grouped_tensor(g->mid, g->mixed, g->ftp_sel, g->moe_lists, g->moe_counts,
                                                      g->cap_tokens, m->map, m->size, l->ffn_gate_exps->abs_offset,
                                                      l->ffn_up_exps->abs_offset, l->ffn_gate_exps->type, NEl, T, NS, E, F) &&
                 ds4_gpu_qwen4_moe_down_grouped_tensor(g->part, g->mid, g->ftp_sel, g->moe_lists, g->moe_counts,
                                                       g->cap_tokens, m->map, m->size, l->ffn_down_exps->abs_offset,
                                                       l->ffn_down_exps->type, NEl, T, NS, F, E);
            if (ok && sh_here)
                ok = ds4_gpu_qwen4_moe_shared_slot_tensor(g->sh_mid, g->sh_out, g->mixed, m->map, m->size,
                        l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset, l->ffn_gate_exps->type,
                        l->ffn_down_exps->abs_offset, l->ffn_down_exps->type, NEl, T, E, F,
                        l->ffn_gate_shexp->abs_offset, l->ffn_up_shexp->abs_offset, l->ffn_gate_shexp->type,
                        l->ffn_down_shexp->abs_offset, l->ffn_down_shexp->type) != 0;
        } else if (ok && grouped) {
            ok = ds4_gpu_qwen4_moe_build_lists_tensor(g->moe_lists, g->moe_counts, g->ftp_sel, T, NS, NEl, g->cap_tokens) &&
                 ds4_gpu_qwen4_moe_mid_grouped_tensor(g->mid, g->mixed, g->ftp_sel, g->moe_lists, g->moe_counts,
                                                      g->cap_tokens, m->map, m->size, l->ffn_gate_exps->abs_offset,
                                                      l->ffn_up_exps->abs_offset, l->ffn_gate_exps->type, NEl, T, NS, E, F) &&
                 ds4_gpu_qwen4_moe_down_grouped_tensor(g->part, g->mid, g->ftp_sel, g->moe_lists, g->moe_counts,
                                                       g->cap_tokens, m->map, m->size, l->ffn_down_exps->abs_offset,
                                                       l->ffn_down_exps->type, NEl, T, NS, F, E);
        } else if (ok) {
            ok = ds4_gpu_qwen4_moe_mid_prefetch_tensor(g->mid, g->mixed, g->selected, m->map, m->size,
                                          l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset,
                                          l->ffn_gate_exps->type, NEl, T, NS, E, F,
                                          shared_dense ? 0u : l->ffn_gate_shexp->abs_offset,
                                          shared_dense ? 0u : l->ffn_up_shexp->abs_offset,
                                          shared_dense ? UINT32_MAX : l->ffn_gate_shexp->type,
                                          shared_dense ? 0u : l->ffn_down_shexp->abs_offset,
                                          shared_dense ? UINT32_MAX : l->ffn_down_shexp->type) != 0 &&
                 ds4_gpu_qwen4_moe_down_tensor(g->part, g->mid, g->selected, m->map, m->size,
                                               l->ffn_down_exps->abs_offset, l->ffn_down_exps->type, NEl, T, NS, F, E,
                                               shared_dense ? 0u : l->ffn_down_shexp->abs_offset,
                                               shared_dense ? UINT32_MAX : l->ffn_down_shexp->type) != 0;
        }
    }
    /* this card's expert rows (and the shared expert's from its card) to the other card; both sum in slot order */
    const bool push_sh = !sh_both && sh_here && !side && !shsplit;   /* (from the side stream it went on its own) */
    /* a few rows: the hand-over and the sum as one kernel (DS4_QWEN4_FTP_FUSED=0: two) */
    if (ok && fused_env && !esplit) {
        ds4_gpu_tensor *sh = NULL;
        if (sh_slot) sh = ds4_gpu_tensor_view(g->part, (uint64_t)NS * E * sizeof(float), (uint64_t)E * sizeof(float));
        if (side && sh_here && !side_self) ok = ds4_gpu_ftp_side_join() && ok;   /* the shared expert's rows of this card */
        /* its second wait: the other card's shared expert from its side stream, or this card's own side stream */
        const uint32_t slot2 = side_self ? (uint32_t)QWEN4_FTP_SLOT_SIDE :
                               side && !sh_here && !sh_both ? (uint32_t)QWEN4_FTP_SLOT_SHARED : UINT32_MAX;
        const int r = !ok ? 0 :
            ds4_gpu_ftp_moe_push_reduce(QWEN4_FTP_SLOT_MOE, slot2, g->blk, g->R, g->inj, g->part, g->ftp_x_part_in,
                                        g->ftp_part_in, g->selected, (int32_t)s->e0, (int32_t)(s->e0 + NEl), g->weights,
                                        g->sh_gate_logit, sh_slot ? sh : g->sh_out, push_sh ? g->ftp_x_sh : NULL, T, NS,
                                        NO, E, DS4_N_HC);
        ds4_gpu_tensor_free(sh);
        if (r >= 0) {
            if (bound) for (uint32_t i = 0; i < 6u; i++) *fields[i] = saved[i];
            for (uint32_t i = 0; i < 6u; i++) ds4_gpu_tensor_free(views[i]);
            return ok && r > 0;
        }
    }   /* (too many rows for one kernel: the two below; a second join of the side stream is a no-op) */
    ok = ok && (moe_sent ||
                ds4_gpu_ftp_push_moe(QWEN4_FTP_SLOT_MOE, g->part, g->ftp_x_part_in, g->selected, (int32_t)s->e0,
                                     (int32_t)(s->e0 + NEl), T, NS, NO, E, esplit ? po->r0 : 0u, esplit ? po->nr : E,
                                     push_sh ? g->sh_out : NULL, push_sh ? g->ftp_x_sh : NULL));
    if (ok && esplit) {
        ok = ds4_gpu_ftp_moe_reduce_half(QWEN4_FTP_SLOT_MOE, QWEN4_FTP_SLOT_MOE_HALF, g->blk, g->ftp_x_blk, g->R, g->inj,
                                         g->part, g->ftp_part_in, g->selected, (int32_t)s->e0, (int32_t)(s->e0 + NEl),
                                         g->weights, g->sh_gate_logit, g->sh_out, T, NS, NO, E, s->r0, s->nr,
                                         DS4_N_HC) &&
             ds4_gpu_ftp_moe_combine(QWEN4_FTP_SLOT_MOE_HALF, g->R, g->inj, g->blk, T, E, po->r0, po->nr, DS4_N_HC);
    } else if (ok) {
        ds4_gpu_tensor *sh = NULL;
        if (sh_slot) sh = ds4_gpu_tensor_view(g->part, (uint64_t)NS * E * sizeof(float), (uint64_t)E * sizeof(float));
        if (side && sh_here) ok = ds4_gpu_ftp_side_join() && ok;   /* the shared expert's rows of this card */
        /* the other card's shared expert, sent from its side stream: a second wait of the sum */
        const uint32_t slot2 = side && !sh_here && !sh_both ? (uint32_t)QWEN4_FTP_SLOT_SHARED : UINT32_MAX;
        ok = ok && ds4_gpu_ftp_moe_reduce(QWEN4_FTP_SLOT_MOE, slot2, g->blk, g->R, g->inj, g->part, g->ftp_part_in, g->selected,
                                    (int32_t)s->e0, (int32_t)(s->e0 + NEl), g->weights, g->sh_gate_logit, sh_slot ? sh : g->sh_out, T, NS, NO, E,
                                    DS4_N_HC) != 0;   /* it holds for the other card's rows at its start */
        ds4_gpu_tensor_free(sh);
    }
    if (bound) for (uint32_t i = 0; i < 6u; i++) *fields[i] = saved[i];
    for (uint32_t i = 0; i < 6u; i++) ds4_gpu_tensor_free(views[i]);
    return ok;
}

/* where each card's head left its logits (row r of card c at element r * ld[c] + col0[c] of its g->logits) */
static uint32_t g_qwen4_ftp_head_ld[2], g_qwen4_ftp_head_col0[2];

static uint64_t qwen4_ftp_logit_byte(int card, uint32_t row) {
    return ((uint64_t)row * g_qwen4_ftp_head_ld[card] + g_qwen4_ftp_head_col0[card]) * sizeof(float);
}

static bool qwen4_ftp_head_at(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_tensor *w, uint32_t rows,
                              uint32_t *ld, uint32_t *col0);

static bool qwen4_ftp_head(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_tensor *w, uint32_t rows,
                           uint32_t *ld, uint32_t *col0) {
    const bool ok = qwen4_ftp_head_at(g, m, w, rows, ld, col0);
    g_qwen4_ftp_head_ld[t_qwen4_ftp_card] = *ld;
    g_qwen4_ftp_head_col0[t_qwen4_ftp_card] = *col0;
    return ok;
}

/* The output head on this card's vocabulary rows: rows x [this card's columns] of the logits. Decode rows, and a
 * prompt chunk whose GEMM kernel runs on a card's rows alone: compact ([rows][nv], ld nv, column 0); else the whole
 * shape ([rows][V], ld V, column v0). */
static bool qwen4_ftp_head_at(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_tensor *w, uint32_t rows,
                              uint32_t *ld, uint32_t *col0) {
    const qwen4_ftp_shard *s = qwen4_ftp_me();
    const uint32_t K = (uint32_t)w->dim[0], V = (uint32_t)w->dim[1];
    if (qwen4_ftp_rows_path(rows)) {
        *ld = s->nv;
        *col0 = 0;
        return ds4_gpu_qwen4_dense_mm_rows_tensor(g->logits, g->mixed, m->map, m->size, w->abs_offset, w->type, rows,
                                                  K, s->nv, V) != 0;
    }
    const uint32_t g0 = s->v0, len = s->nv;
    const int part = ds4_gpu_ftp_dense_part_tensor(g->logits, s->nv, 0, g->mixed, m->map, m->size, w->abs_offset, w->type,
                                                   rows, K, V, 1, &g0, &len);
    if (part >= 0) {
        *ld = s->nv;
        *col0 = 0;
        return part > 0;
    }
    *ld = V;
    *col0 = s->v0;
    return ds4_gpu_ftp_dense_wide_tensor(g->logits, g->mixed, m->map, m->size, w->abs_offset, w->type, rows, K, V, 1,
                                         &g0, &len) != 0;
}

/* this card's columns of `rows` logit rows into the host rows (stride V) */
static bool qwen4_ftp_read_logits(ds4_qwen4_gpu_graph *g, uint32_t rows, uint32_t ld, uint32_t col0, float *out) {
    const qwen4_ftp_shard *s = qwen4_ftp_me();
    const uint64_t V = DS4_N_VOCAB;
    bool ok = true;
    for (uint32_t r = 0; r < rows && ok; r++)
        ok = ds4_gpu_tensor_read(g->logits, ((uint64_t)r * ld + col0) * sizeof(float), out + (uint64_t)r * V + s->v0,
                                 (uint64_t)s->nv * sizeof(float)) != 0;
    return ok;
}

/* The MTP head over the first `rows` vocabulary rows (the one-card product has `rows` rows: its kernel is chosen by
 * that count) on this card's part of them, and the greedy id of those rows on both cards into g->mtp_argmax.
 * host != NULL: the rows' logits instead go to the host (this card's columns; rows must be the whole vocabulary). */
static bool qwen4_ftp_draft_head(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_tensor *w, uint32_t rows,
                                 bool argmax, float *host) {
    const qwen4_ftp_shard *s = qwen4_ftp_me();
    const uint32_t K = (uint32_t)w->dim[0];
    const uint32_t end = rows < s->v0 + s->nv ? rows : s->v0 + s->nv, n = end > s->v0 ? end - s->v0 : 0u;
    bool ok = !n || ds4_gpu_qwen4_dense_mm_rows_tensor(g->logits, g->mixed, m->map, m->size, w->abs_offset, w->type,
                                                       1u, K, n, rows) != 0;
    if (ok && argmax)
        ok = ds4_gpu_ftp_argmax_rows(g->mtp_argmax, g->mtp_argmax_tmp, g->logits, 0, n ? n : 1u, n, 1u, s->v0,
                                     g->ftp_pairs, g->ftp_x_pairs, QWEN4_FTP_SLOT_ARGMAX, NULL) != 0;
    if (ok && host) {
        if (rows != DS4_N_VOCAB || !ds4_gpu_end_commands()) return false;
        ok = qwen4_ftp_read_logits(g, 1u, s->nv, 0u, host);
    }
    return ok;
}

/* the extra transients of a card's graph (cap rows) */
static bool qwen4_ftp_alloc_extra(ds4_qwen4_gpu_graph *g) {
    const uint64_t T = g->cap_tokens;
    const uint64_t full = (uint64_t)DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM > (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM ?
                          (uint64_t)DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM : (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM;
    uint64_t wide = DS4_N_LIN_CONV_DIM;
    if ((uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM * 2u > wide) wide = (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM * 2u;
    if (DS4_N_EMBD > wide) wide = DS4_N_EMBD;
    g->ftp_full = qwen4_graph_alloc_f32(T * full);
    g->ftp_wide = qwen4_graph_alloc_f32(T * wide);
    g->ftp_part_in = qwen4_graph_alloc_f32(T * (DS4_N_EXPERT_USED + 1u) * DS4_N_EMBD);
    g->ftp_sel = qwen4_graph_alloc_f32(T * DS4_N_EXPERT_USED);
    g->ftp_ga = qwen4_graph_alloc_f32(T * DS4_N_LIN_V_HEAD);
    g->ftp_gb = qwen4_graph_alloc_f32(T * DS4_N_LIN_V_HEAD);
    g->ftp_pairs = qwen4_graph_alloc_f32((T > 64u ? T : 64u) * 4u);
    return g->ftp_full && g->ftp_wide && g->ftp_part_in && g->ftp_sel && g->ftp_ga && g->ftp_gb && g->ftp_pairs;
}

static void qwen4_ftp_free_extra(ds4_qwen4_gpu_graph *g) {
    ds4_gpu_tensor **t[] = { &g->ftp_full, &g->ftp_wide, &g->ftp_part_in, &g->ftp_sel, &g->ftp_ga, &g->ftp_gb,
                             &g->ftp_pairs };
    for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) { ds4_gpu_tensor_free(*t[i]); *t[i] = NULL; }
    g->ftp_x_full = g->ftp_x_blk = g->ftp_x_part_in = g->ftp_x_sh = g->ftp_x_shmid = g->ftp_x_pairs = NULL;
}

/* Both cards' graphs built: each names the other's hand-over targets. */
static void qwen4_ftp_link(ds4_qwen4_gpu_graph *g0, ds4_qwen4_gpu_graph *g1) {
    g0->ftp_x_full = g1->ftp_full; g1->ftp_x_full = g0->ftp_full;
    g0->ftp_x_blk = g1->blk; g1->ftp_x_blk = g0->blk;
    g0->ftp_x_part_in = g1->ftp_part_in; g1->ftp_x_part_in = g0->ftp_part_in;
    g0->ftp_x_sh = g1->sh_out; g1->ftp_x_sh = g0->sh_out;
    g0->ftp_x_shmid = g1->sh_mid; g1->ftp_x_shmid = g0->sh_mid;
    g0->ftp_x_pairs = g1->ftp_pairs; g1->ftp_x_pairs = g0->ftp_pairs;
}
