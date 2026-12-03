/* ergo_ref.c: Amazon Ergo on the CPU, one token at a time, straight from the released safetensors shards.
 *
 * The reference the engine's Ergo path is checked against. The model's arithmetic is in ds4_ergo.h; this file is
 * the loop over tokens. The file cache is the only memory the weights take: a token reads 8 x 63 experts of about
 * 34 MiB, asked for ahead of use (madvise), and they stay in the file cache while there is room.
 *
 *   cc -O3 -I. -o ergo_ref tools/ergo/ergo_ref.c -lm
 *   ./ergo_ref MODEL_DIR --ids 4536,7,... [--gen N] [--score] [--dump PREFIX] [--layers N]
 *
 * --ids      the prompt's token ids (tools/ergo/ergo_tok.py writes them)
 * --gen N    greedy tokens to generate after the prompt (default 8; stops at <eos> or <ctrl100>)
 * --score    also print, for every prompt position, how the model rated the token that actually follows
 * --dump P   write P.hidden.f32 (per token: the embedding, then the stream after each layer, 8192 float32 each)
 *            and P.routes.txt (per token and layer: the 8 experts and their weights)
 * --layers N stop after N layers (timing and debugging only: the output is then not the model's)
 */
#include "ds4_ergo.h"

int main(int argc, char **argv) {
    const char *dir = NULL, *ids_text = NULL, *dump = NULL;
    int n_gen = 8, n_layers = N_LAYER, score_prompt = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--ids") && i + 1 < argc) ids_text = argv[++i];
        else if (!strcmp(argv[i], "--gen") && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
        else if (!strcmp(argv[i], "--layers") && i + 1 < argc) n_layers = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--score")) score_prompt = 1;
        else if (argv[i][0] != '-' && !dir) dir = argv[i];
        else die("unknown argument %s", argv[i]);
    }
    if (!dir || !ids_text) die("usage: ergo_ref MODEL_DIR --ids 1,2,3 [--gen N] [--score] [--dump PREFIX] [--layers N]");
    if (n_layers < 1 || n_layers > N_LAYER || n_gen < 0) die("--layers is 1..%d and --gen is not negative", N_LAYER);

    int *prompt;
    const int n_prompt = parse_ids(ids_text, &prompt);
    if (!n_prompt) die("--ids is empty");

    double t0 = now_s();
    g_layers_needed = n_layers;
    open_shards(dir);
    static model m;
    load_model(&m);
    fprintf(stderr, "ergo_ref: %d shards, %d tensors, mapped and checked in %.2f s\n", g_n_shards, g_n_tensors, now_s() - t0);

    state st = {0};
    st.n_ctx = n_prompt + (n_gen > 0 ? n_gen - 1 : 0);      /* the last generated token is not fed back */
    const size_t cache = (size_t)N_LAYER * (size_t)st.n_ctx * N_KV_HEAD * HEAD_DIM * sizeof(float);
    st.k = xmalloc(cache);
    st.v = xmalloc(cache);
    st.expert_seen = calloc((size_t)N_LAYER * N_EXPERT, 1);
    for (int i = 0; i < HEAD_DIM / 2; i++) st.inv_freq[i] = 1.0 / pow(ROPE_THETA, (double)(2 * i) / (double)HEAD_DIM);
    FILE *hidden = NULL;
    if (dump) {
        char path[1200];
        snprintf(path, sizeof(path), "%s.hidden.f32", dump);
        hidden = fopen(path, "wb");
        snprintf(path, sizeof(path), "%s.routes.txt", dump);
        st.routes = fopen(path, "w");
        if (!hidden || !st.routes) die("cannot write %s.*: %s", dump, strerror(errno));
    }

    const int lean = getenv("DS4_ERGO_REF_LEAN") != NULL;
    (void)lean;
    static float h[HID], x[HID];
    float *logits = xmalloc((size_t)VOCAB * sizeof(float));
    int *generated = xmalloc((size_t)(n_gen + 1) * sizeof(int));
    int n_generated = 0, next = -1;
    for (int pos = 0; pos < st.n_ctx; pos++) {
        const int id = pos < n_prompt ? prompt[pos] : next;
        const double t1 = now_s();
        memcpy(h, m.embed + (size_t)id * HID, HID * sizeof(float));
        if (hidden) fwrite(h, sizeof(float), HID, hidden);
        for (int il = 0; il < n_layers; il++) {
            layer_forward(&m, &st, il, pos, h);
            if (hidden) fwrite(h, sizeof(float), HID, hidden);
#ifdef __linux__
            /* DS4_ERGO_REF_LEAN=1: after every layer the process lets go of the weights' pages it has touched (they
             * stay in the file cache while there is room), so that it never holds a token's 39 GiB of them at once */
            if (lean)
                for (int i = 0; i < g_n_shards; i++) madvise((void *)g_shards[i].map, g_shards[i].size, MADV_DONTNEED);
#endif
        }
        const double t2 = now_s();
        const int generating = pos >= n_prompt - 1 && n_gen > 0;
        if (!generating && (!score_prompt || pos >= n_prompt - 1)) {
            fprintf(stderr, "ergo_ref: position %d (token %d): %.2f s\n", pos, id, t2 - t1);
            continue;
        }
        rms_norm(x, h, m.norm, HID);
        bf16_round(x, HID);
        matvec_bf16(logits, m.head, x, VOCAB, HID);
        int best = 0;
        double top = logits[0];
        for (int i = 1; i < VOCAB; i++) if (logits[i] > top) { top = logits[i]; best = i; }
        double lse = 0;
        for (int i = 0; i < VOCAB; i++) lse += exp((double)logits[i] - top);
        lse = top + log(lse);
        if (!generating) {
            const int truth = prompt[pos + 1];
            int rank = 1;
            for (int i = 0; i < VOCAB; i++) if (logits[i] > logits[truth]) rank++;
            fprintf(stderr, "ergo_ref: position %d (token %d): %.2f s; next token %d rated rank %d, log-probability %.3f; model's first choice %d (%.3f)\n",
                    pos, id, t2 - t1, truth, rank, (double)logits[truth] - lse, best, top - lse);
            continue;
        }
        fprintf(stderr, "ergo_ref: position %d (token %d): %.2f s + head %.2f s; next token %d, log-probability %.3f\n",
                pos, id, t2 - t1, now_s() - t2, best, top - lse);
        next = best;
        generated[n_generated++] = best;
        if (best == TOKEN_EOS || best == TOKEN_END_TURN || n_generated == n_gen) break;
    }
    int distinct = 0;
    for (int i = 0; i < N_LAYER * N_EXPERT; i++) distinct += st.expert_seen[i];
    fprintf(stderr, "ergo_ref: %llu expert uses, %d different experts (%.1f GiB of expert weights touched)\n",
            (unsigned long long)st.expert_uses, distinct, (double)distinct * 35651584.0 / 1073741824.0);
    for (int i = 0; i < n_generated; i++) printf("%s%d", i ? "," : "", generated[i]);
    printf("\n");
    if (hidden) fclose(hidden);
    if (st.routes) fclose(st.routes);
    return 0;
}
