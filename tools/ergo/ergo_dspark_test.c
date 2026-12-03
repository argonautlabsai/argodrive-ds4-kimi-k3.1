/* ergo_dspark_test.c: the drafter of Amazon Ergo (ds4_ergo_dspark.h) on its own, from an export of the big model.
 *
 * An export is what the big model's engine wrote of a greedy generation (ergo/dspark-ref/server/dspark_ref.py,
 * load_export): PREFIX.json {"n_pos": N, "dtype": "f32" | "bf16", "n_prompt": P, "tokens": [...]} and PREFIX.taps,
 * for each position the stream after layers 1, 16, 31, 46, 61. For every generated position p this program drafts
 * the block from the token at p with the context of the positions before it, prints the 8 drafted tokens and the
 * confidence head's figures, and counts how many drafts the big model would have accepted: the ones that equal the
 * tokens it went on to generate, up to the first that does not.
 *
 *   make ergo-dspark-test
 *   ./ergo-dspark-test MODEL_DIR EXPORT_PREFIX --drafter Ergo-dspark/model.safetensors [--gpu N] [--first P] [--json FILE]
 *   ./ergo-dspark-test MODEL_DIR EXPORT_PREFIX --drafter FILE --golden TRACE.safetensors
 *
 * MODEL_DIR  the big model's directory; only its first shard is used (the token embedding and the output head)
 * --first P  the first anchor position (default: the first generated one)
 * --json F   every anchor's draft, confidences and accepted count, for tools/ergo/ergo_dspark_compare.py
 * --golden T check every stage against a trace of the reference (dspark_ref.py --gemm f64 --trace T on the same
 *            export): each stage is given the reference's input and its output compared with the reference's
 * --share-card  run although another program holds memory on the card
 */
#include "ds4_ergo.h"
#include "ds4_ergo_cuda.h"
#include "ds4_ergo_dspark.h"

static const void *g_head_dev;              /* the big model's output.weight on the card */

/* the head for the drafter's rows: on its own card, the base logits left there */
static int head_on_card(dspark *d, void *arg) {
    (void)arg;
    eg_put(d->g, d->S + DSS_X, d->host + DSS_Y, (size_t)DS_BLOCK * HID * sizeof(float));
    eg_bf16(d->g, g_head_dev, d->S + DSS_X, d->S + DSS_BASE, VOCAB, HID, EG_ROUND, DS_BLOCK, HID, VOCAB);
    eg_wait(d->g);
    return 1;
}

/* the value of "key" in a flat JSON text; dies if it is not there */
static const char *json_at(const char *text, const char *key) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(text, pat);
    if (!p) die("the export's .json has no %s", pat);
    p += strlen(pat);
    while (*p == ' ' || *p == ':' || *p == '\t' || *p == '\n') p++;
    return p;
}

static int g_failed;

/* how far `mine` is from the reference's values: share of values that differ and the largest difference, as a
 * share of the reference's largest value. exact: every value must be equal. */
static void compare(const char *what, const float *ref, const float *mine, size_t n, int exact) {
    size_t differ = 0;
    double worst = 0, scale = 0;
    for (size_t i = 0; i < n; i++) {
        if (memcmp(&ref[i], &mine[i], 4) != 0 && !(ref[i] == 0 && mine[i] == 0)) differ++;
        const double dd = fabs((double)ref[i] - (double)mine[i]);
        if (dd > worst) worst = dd;
        if (fabs((double)ref[i]) > scale) scale = fabs((double)ref[i]);
    }
    if (exact && differ) g_failed++;
    printf("  %-34s %7zu of %8zu values differ (%.4f %%), the largest by %.3g of the largest value%s\n", what, differ, n, 100.0 * (double)differ / (double)n,
           scale > 0 ? worst / scale : 0.0, exact ? (differ ? "   NOT EQUAL" : "   equal") : "");
}

/* a bfloat16 tensor of the trace as float32 */
static float *golden(const st_file *f, uint64_t count, const char *fmt, ...) {
    char name[96];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof(name), fmt, ap);
    va_end(ap);
    const uint16_t *h = st_data(f, "BF16", count, 1, "%s", name);
    float *out = xmalloc(count * sizeof(float));
    for (uint64_t i = 0; i < count; i++) out[i] = ds_f(h[i]);
    return out;
}

static void check_golden(dspark *d, const char *path, const float *taps, int n_pos) {
    st_file f;
    st_open(&f, path);
    const int p = *(const int32_t *)st_data(&f, "I32", 1, 1, "anchor_position");
    const int32_t *tokens = NULL, *ref_tokens = st_data(&f, "I32", DS_BLOCK, 1, "draft_tokens");
    for (int i = 0; i < f.n; i++)
        if (!strcmp(f.e[i].name, "tokens")) tokens = (const int32_t *)(f.map + f.data0 + f.e[i].begin);
    if (!tokens || p >= n_pos) die("%s: no tokens, or its anchor %d is past the export's %d positions", path, p, n_pos);
    const int anchor = tokens[p];
    const size_t rows = (size_t)DS_BLOCK * HID, all = rows * sizeof(float);
    printf("the reference's trace %s: anchor token %d at position %d, the context of %d positions\n", path, anchor, p, n_pos);
    printf("each stage from the reference's input of that stage:\n");

    /* the context */
    if (n_pos > DS_BLOCK) die("the trace check takes an export of at most %d positions", DS_BLOCK);
    static float feat[DS_BLOCK * DS_FEAT], ctx[DS_BLOCK * HID];
    static uint16_t K[DS_LAYERS * DS_BLOCK * DS_KV], V[DS_LAYERS * DS_BLOCK * DS_KV];
    static float Kf[DS_LAYERS * DS_BLOCK * DS_KV], Vf[DS_LAYERS * DS_BLOCK * DS_KV];
    int pos[DS_BLOCK];
    for (int t = 0; t < n_pos; t++) pos[t] = t;
    for (size_t i = 0; i < (size_t)n_pos * DS_FEAT; i++) feat[i] = bf16r(taps[i]);
    ds_ctx_vectors(d, feat, n_pos, ctx);
    float *g_ctx = golden(&f, (uint64_t)n_pos * HID, "ctx");
    compare("ctx (fc, hidden_norm)", g_ctx, ctx, (size_t)n_pos * HID, 0);
    ds_ctx_kv(d, g_ctx, pos, n_pos, K, V);
    float *g_K = golden(&f, (uint64_t)DS_LAYERS * n_pos * DS_KV, "K"), *g_V = golden(&f, (uint64_t)DS_LAYERS * n_pos * DS_KV, "V");
    for (size_t i = 0; i < (size_t)DS_LAYERS * n_pos * DS_KV; i++) { Kf[i] = ds_f(K[i]); Vf[i] = ds_f(V[i]); }
    compare("K (k_proj, k_norm, rotation)", g_K, Kf, (size_t)DS_LAYERS * n_pos * DS_KV, 0);
    compare("V (v_proj)", g_V, Vf, (size_t)DS_LAYERS * n_pos * DS_KV, 0);
    /* the reference's own keys and values onto the card, for the attention stages below */
    const uint16_t *raw_K = st_data(&f, "BF16", (uint64_t)DS_LAYERS * n_pos * DS_KV, 1, "K"), *raw_V = st_data(&f, "BF16", (uint64_t)DS_LAYERS * n_pos * DS_KV, 1, "V");
    for (int l = 0; l < DS_LAYERS; l++) {
        memcpy(d->kv_host, raw_K + (size_t)l * n_pos * DS_KV, (size_t)n_pos * DS_KV * 2);
        memcpy(d->kv_host + DS_BLOCK * DS_KV, raw_V + (size_t)l * n_pos * DS_KV, (size_t)n_pos * DS_KV * 2);
        eg_put(d->g, d->K[l], d->kv_host, (size_t)n_pos * DS_KV * 2);
        eg_put(d->g, d->V[l], d->kv_host + DS_BLOCK * DS_KV, (size_t)n_pos * DS_KV * 2);
        eg_wait(d->g);
    }
    d->n_have = n_pos;

    /* the block */
    static float h[DS_BLOCK * HID], x[DS_BLOCK * HID], residual[DS_BLOCK * HID], q[DS_BLOCK * HID], k[DS_BLOCK * DS_KV], v[DS_BLOCK * DS_KV], mix[DS_BLOCK * HID];
    ds_embed(d, anchor, h);
    float *g_embed = golden(&f, rows, "embed");
    compare("embed", g_embed, h, rows, 1);
    for (int l = 0; l < DS_LAYERS; l++) {
        char what[64];
        float *g_in = golden(&f, rows, "L%d.attn_in", l), *g_q = golden(&f, rows, "L%d.q", l), *g_k = golden(&f, (uint64_t)DS_BLOCK * DS_KV, "L%d.k", l);
        float *g_v = golden(&f, (uint64_t)DS_BLOCK * DS_KV, "L%d.v", l), *g_mix = golden(&f, rows, "L%d.attn_mix", l), *g_out = golden(&f, rows, "L%d.attn_out", l);
        float *g_mid = golden(&f, rows, "L%d.residual_mid", l), *g_mlp_in = golden(&f, rows, "L%d.mlp_in", l), *g_mlp_out = golden(&f, rows, "L%d.mlp_out", l);
        if (l == 0) {
            memcpy(residual, g_embed, all);
            for (int r = 0; r < DS_BLOCK; r++) ds_rms(x + (size_t)r * HID, g_embed + (size_t)r * HID, d->in_norm[l], HID);
        } else {
            float *prev_out = golden(&f, rows, "L%d.mlp_out", l - 1), *prev_mid = golden(&f, rows, "L%d.residual_mid", l - 1);
            memcpy(residual, prev_mid, all);
            for (int r = 0; r < DS_BLOCK; r++) ds_rms_residual(x + (size_t)r * HID, residual + (size_t)r * HID, prev_out + (size_t)r * HID, d->in_norm[l], HID);
            free(prev_out);
            free(prev_mid);
        }
        snprintf(what, sizeof(what), "L%d.attn_in (residual, norm)", l);
        compare(what, g_in, x, rows, 0);
        ds_qkv(d, l, g_in, p, q, k, v);
        snprintf(what, sizeof(what), "L%d.q (q_proj, norm, rotation)", l);
        compare(what, g_q, q, rows, 0);
        snprintf(what, sizeof(what), "L%d.k", l);
        compare(what, g_k, k, (size_t)DS_BLOCK * DS_KV, 0);
        snprintf(what, sizeof(what), "L%d.v", l);
        compare(what, g_v, v, (size_t)DS_BLOCK * DS_KV, 0);
        ds_attention(d, l, g_q, g_k, g_v, p, mix, NULL, h);
        snprintf(what, sizeof(what), "L%d.attn_mix (attention)", l);
        compare(what, g_mix, mix, rows, 0);
        ds_attention(d, l, NULL, NULL, NULL, p, NULL, g_mix, h);
        snprintf(what, sizeof(what), "L%d.attn_out (o_proj)", l);
        compare(what, g_out, h, rows, 0);
        for (int r = 0; r < DS_BLOCK; r++) ds_rms_residual(x + (size_t)r * HID, residual + (size_t)r * HID, g_out + (size_t)r * HID, d->post_norm[l], HID);
        snprintf(what, sizeof(what), "L%d.residual_mid", l);
        compare(what, g_mid, residual, rows, 0);
        snprintf(what, sizeof(what), "L%d.mlp_in (norm)", l);
        compare(what, g_mlp_in, x, rows, 0);
        ds_mlp(d, l, g_mlp_in, h);
        snprintf(what, sizeof(what), "L%d.mlp_out (gate, up, silu, down)", l);
        compare(what, g_mlp_out, h, rows, 0);
        free(g_in); free(g_q); free(g_k); free(g_v); free(g_mix); free(g_out); free(g_mid); free(g_mlp_in); free(g_mlp_out);
    }
    float *last_out = golden(&f, rows, "L%d.mlp_out", DS_LAYERS - 1), *last_mid = golden(&f, rows, "L%d.residual_mid", DS_LAYERS - 1);
    float *g_final = golden(&f, rows, "final_hidden");
    memcpy(residual, last_mid, all);
    for (int r = 0; r < DS_BLOCK; r++) ds_rms_residual(x + (size_t)r * HID, residual + (size_t)r * HID, last_out + (size_t)r * HID, d->norm, HID);
    compare("final_hidden (residual, norm)", g_final, x, rows, 0);

    /* the head, the walk, the confidence */
    float *g_base = golden(&f, (uint64_t)DS_BLOCK * VOCAB, "base_logits");
    float *base = xmalloc((size_t)DS_BLOCK * VOCAB * sizeof(float));
    memcpy(d->host + DSS_Y, g_final, all);
    d->head(d, d->head_arg);
    eg_get(d->g, d->host + DSS_BASE, d->S + DSS_BASE, (size_t)DS_BLOCK * VOCAB * sizeof(float));
    eg_wait(d->g);
    memcpy(base, d->host + DSS_BASE, (size_t)DS_BLOCK * VOCAB * sizeof(float));
    compare("base_logits (output head)", g_base, base, (size_t)DS_BLOCK * VOCAB, 0);
    memcpy(d->host + DSS_BASE, g_base, (size_t)DS_BLOCK * VOCAB * sizeof(float));
    eg_put(d->g, d->S + DSS_BASE, d->host + DSS_BASE, (size_t)DS_BLOCK * VOCAB * sizeof(float));
    eg_wait(d->g);
    int walk[DS_BLOCK], same = 0;
    float raw[DS_BLOCK];
    ds_walk(d, anchor, g_final, walk, raw);
    for (int j = 0; j < DS_BLOCK; j++) same += walk[j] == ref_tokens[j];
    if (same != DS_BLOCK) g_failed++;
    printf("  %-34s %d of %d tokens equal:", "draft_tokens (the walk)", same, DS_BLOCK);
    for (int j = 0; j < DS_BLOCK; j++) printf(" %d%s", walk[j], walk[j] == ref_tokens[j] ? "" : "(!)");
    printf("%s\n", same == DS_BLOCK ? "   equal" : "   NOT EQUAL");
    const float *g_raw = st_data(&f, "F32", DS_BLOCK, 1, "confidence_raw");
    double worst = 0;
    for (int j = 0; j < DS_BLOCK; j++) if (fabs((double)raw[j] - (double)g_raw[j]) > worst) worst = fabs((double)raw[j] - (double)g_raw[j]);
    printf("  %-34s largest difference %.3g (values %.4f .. )\n", "confidence_raw", worst, (double)g_raw[0]);

    /* the whole drafter from the export's own streams */
    printf("the whole drafter from the export's streams (every stage on its own output of the stage before):\n");
    d->n_have = 0;
    dspark_context(d, taps, 0, n_pos);
    static dspark_trace tr;
    static float hidden[DS_BLOCK * HID];
    ds_block(d, anchor, p, hidden, &tr);
    for (int l = 0; l < DS_LAYERS; l++) {
        char what[64];
        float *g_out = golden(&f, rows, "L%d.mlp_out", l);
        snprintf(what, sizeof(what), "L%d.mlp_out", l);
        compare(what, g_out, tr.mlp_out[l], rows, 0);
        free(g_out);
    }
    compare("final_hidden", g_final, hidden, rows, 0);
    int tokens_out[DS_BLOCK];
    float conf[DS_BLOCK];
    dspark_draft(d, anchor, p, tokens_out, conf);
    same = 0;
    for (int j = 0; j < DS_BLOCK; j++) same += tokens_out[j] == ref_tokens[j];
    printf("  %-34s %d of %d equal to the reference's:", "the draft", same, DS_BLOCK);
    for (int j = 0; j < DS_BLOCK; j++) printf(" %d%s", tokens_out[j], tokens_out[j] == ref_tokens[j] ? "" : "(!)");
    printf("\n  %-34s", "confidence, and the reference's");
    for (int j = 0; j < DS_BLOCK; j++) printf(" %.3f/%.3f", (double)conf[j], 1.0 / (1.0 + exp(-(double)g_raw[j])));
    printf("\n");
    printf(g_failed ? "%d stages that must be equal are NOT\n" : "every stage that must be equal is\n", g_failed);
}

int main(int argc, char **argv) {
    const char *dir = NULL, *prefix = NULL, *drafter = NULL, *json_out = NULL, *golden_path = NULL;
    int gpu = 0, first = -1, share = 0, quiet = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--drafter") && i + 1 < argc) drafter = argv[++i];
        else if (!strcmp(argv[i], "--gpu") && i + 1 < argc) gpu = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--first") && i + 1 < argc) first = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--json") && i + 1 < argc) json_out = argv[++i];
        else if (!strcmp(argv[i], "--golden") && i + 1 < argc) golden_path = argv[++i];
        else if (!strcmp(argv[i], "--share-card")) share = 1;
        else if (!strcmp(argv[i], "--quiet")) quiet = 1;
        else if (argv[i][0] != '-' && !dir) dir = argv[i];
        else if (argv[i][0] != '-' && !prefix) prefix = argv[i];
        else die("unknown argument %s", argv[i]);
    }
    if (!dir || !prefix || !drafter) die("usage: ergo-dspark-test MODEL_DIR EXPORT_PREFIX --drafter FILE [--gpu N] [--first P] [--json FILE] [--golden TRACE]");

    /* the export */
    char path[1300];
    snprintf(path, sizeof(path), "%s.json", prefix);
    FILE *jf = fopen(path, "rb");
    if (!jf) die("cannot read %s: %s", path, strerror(errno));
    static char meta[1 << 20];
    const size_t meta_len = fread(meta, 1, sizeof(meta) - 1, jf);
    fclose(jf);
    meta[meta_len] = 0;
    const int n_pos = atoi(json_at(meta, "n_pos")), n_prompt = atoi(json_at(meta, "n_prompt"));
    const int is_bf16 = !strncmp(json_at(meta, "dtype"), "\"bf16\"", 6);
    static int64_t ids[65536];
    js s = {json_at(meta, "tokens"), meta + meta_len};
    const int n_tokens = js_int_array(&s, ids, 65536);
    if (n_pos < 1 || n_tokens < n_pos || n_tokens > 65536) die("%s: %d positions, %d tokens", path, n_pos, n_tokens);
    snprintf(path, sizeof(path), "%s.taps", prefix);
    const int tf = open(path, O_RDONLY);
    struct stat st;
    if (tf < 0 || fstat(tf, &st) != 0) die("cannot read %s: %s", path, strerror(errno));
    const size_t want = (size_t)n_pos * DS_FEAT * (is_bf16 ? 2 : 4);
    if ((size_t)st.st_size != want) die("%s is %lld bytes, %d positions are %zu", path, (long long)st.st_size, n_pos, want);
    const void *map = mmap(NULL, want, PROT_READ, MAP_PRIVATE, tf, 0);
    if (map == MAP_FAILED) die("cannot map %s", path);
    float *taps = xmalloc((size_t)n_pos * DS_FEAT * sizeof(float));
    if (is_bf16) for (size_t i = 0; i < (size_t)n_pos * DS_FEAT; i++) taps[i] = ds_f(((const uint16_t *)map)[i]);
    else memcpy(taps, map, want);

    /* the big model's two tensors, and the card */
    g_layers_needed = 1;
    open_shards(dir);
    const float *embed = tensor_data("F32", 2, VOCAB, HID, 0, "tok_embeddings.weight");
    const uint8_t *head = tensor_data("BF16", 2, VOCAB, HID, 0, "output.weight");
    eg_dev *g = eg_open(gpu);
    size_t free_bytes, total_bytes;
    eg_memory(g, &free_bytes, &total_bytes);
    if (total_bytes - free_bytes > ((size_t)3 << 29) && !share)
        die("card %d: %.1f GiB of its memory is held by another program; not started (--share-card to run beside it)", gpu, (double)(total_bytes - free_bytes) / 1073741824.0);
    static dspark d;
    dspark_open(&d, g, drafter, n_pos + DS_BLOCK, embed, head_on_card, NULL);
    {
        int shard = -1;
        for (int i = 0; i < g_n_shards; i++) if (head >= g_shards[i].map && head < g_shards[i].map + g_shards[i].size) shard = i;
        const int fd_cached = open(g_shards[shard].path, O_RDONLY), fd_direct = open(g_shards[shard].path, O_RDONLY | O_DIRECT);
        uint8_t *buf = eg_host_alloc(DS_LOAD_BYTES + DS_BLOCK_BYTES);
        void *dev = eg_alloc(g, (size_t)VOCAB * HID * 2);
        if (!dev || fd_cached < 0) die("no room on the card for the output head, or %s cannot be opened", g_shards[shard].path);
        ds_file_to_card(g, buf, fd_direct, fd_cached, g_shards[shard].size, g_shards[shard].path, dev, (uint64_t)(head - g_shards[shard].map), (size_t)VOCAB * HID * 2);
        eg_host_free(buf);
        g_head_dev = dev;
    }
    if (golden_path) {
        check_golden(&d, golden_path, taps, n_pos);
        return g_failed != 0;
    }

    /* every anchor in turn */
    const double t0 = now_s();
    dspark_context(&d, taps, 0, n_pos);
    const double t_ctx = now_s() - t0;
    if (first < 0) first = n_prompt;
    const int last = n_tokens - 2 < n_pos - 1 ? n_tokens - 2 : n_pos - 1;      /* an anchor needs a known next token */
    if (first > last) die("nothing to draft: anchors %d..%d", first, last);
    FILE *out = json_out ? fopen(json_out, "w") : NULL;
    if (json_out && !out) die("cannot write %s: %s", json_out, strerror(errno));
    if (out) fprintf(out, "{\"export\": \"%s\", \"n_pos\": %d, \"n_tokens\": %d, \"n_prompt\": %d, \"first_anchor\": %d, \"last_anchor\": %d, \"anchors\": [", prefix, n_pos, n_tokens, n_prompt, first, last);
    int hist[DS_BLOCK + 1] = {0}, full = 0;
    int *accepted_at = xmalloc((size_t)(last + 1) * sizeof(int)), *known_at = xmalloc((size_t)(last + 1) * sizeof(int));
    double sum = 0, reach[DS_BLOCK] = {0}, taken[DS_BLOCK] = {0}, conf_sum[DS_BLOCK] = {0};
    for (int p = first; p <= last; p++) {
        int tokens[DS_BLOCK], known = n_tokens - 1 - p < DS_BLOCK ? n_tokens - 1 - p : DS_BLOCK, k = 0;
        float conf[DS_BLOCK];
        dspark_draft(&d, (int)ids[p], p, tokens, conf);
        while (k < known && tokens[k] == (int)ids[p + 1 + k]) k++;
        accepted_at[p] = k;
        known_at[p] = known;
        if (!quiet) {
            printf("position %d (token %lld): draft", p, (long long)ids[p]);
            for (int j = 0; j < DS_BLOCK; j++) printf("%s%d", j ? "," : " ", tokens[j]);
            printf("; confidence");
            for (int j = 0; j < DS_BLOCK; j++) printf(" %.3f", (double)conf[j]);
            printf("; %d accepted of %d\n", k, known);
        }
        if (out) {
            fprintf(out, "%s\n{\"position\": %d, \"draft\": [", p == first ? "" : ",", p);
            for (int j = 0; j < DS_BLOCK; j++) fprintf(out, "%s%d", j ? ", " : "", tokens[j]);
            fprintf(out, "], \"confidence\": [");
            for (int j = 0; j < DS_BLOCK; j++) fprintf(out, "%s%.6f", j ? ", " : "", (double)conf[j]);
            fprintf(out, "], \"available\": %d, \"accepted\": %d}", known, k);
        }
        if (known == DS_BLOCK) {
            full++;
            hist[k]++;
            sum += k;
            for (int j = 0; j < DS_BLOCK && j <= k; j++) {
                reach[j]++;
                conf_sum[j] += conf[j];
                if (k > j) taken[j]++;
            }
        }
    }
    if (out) { fprintf(out, "\n]}\n"); fclose(out); }
    const double t_all = now_s() - t0 - t_ctx;
    printf("anchors: %d positions (%d .. %d), %d of them with all 8 next tokens known\n", last - first + 1, first, last, full);
    if (full) {
        printf("1. every position: %.3f drafts accepted of 8 on average\n   accepted  ", sum / full);
        for (int i = 0; i <= DS_BLOCK; i++) printf(" %6d", i);
        printf("\n   positions ");
        for (int i = 0; i <= DS_BLOCK; i++) printf(" %6d", hist[i]);
        printf("\n   draft     ");
        for (int j = 0; j < DS_BLOCK; j++) printf(" %6d", j + 1);
        printf("\n   accepted if the ones before were ");
        for (int j = 0; j < DS_BLOCK; j++) printf(" %6.3f", reach[j] ? taken[j] / reach[j] : 0.0);
        printf("\n   the head's confidence there      ");
        for (int j = 0; j < DS_BLOCK; j++) printf(" %6.3f", reach[j] ? conf_sum[j] / reach[j] : 0.0);
        printf("\n");
    }
    int passes = 0, p = first;
    while (p <= last) {                                     /* as a decoder would go: k kept drafts and the big model's own token after them */
        passes++;
        p += accepted_at[p] + 1;
    }
    const int covered = (p < n_tokens - 1 ? p : n_tokens - 1) - first;
    printf("2. chained, all 8 drafts submitted: %d tokens in %d big-model passes = %.3f tokens a pass\n", covered, passes, passes ? (double)covered / passes : 0.0);
    printf("time: the context of %d positions %.1f ms; a block %.2f ms (5 layers %.2f ms, head and walk %.2f ms)\n", n_pos, t_ctx * 1e3,
           t_all * 1e3 / (double)(last - first + 1), d.t_block * 1e3 / (double)d.n_blocks, d.t_walk * 1e3 / (double)d.n_blocks);
    return 0;
}
