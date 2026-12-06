/* ergo_read_test.c: what the drives give the engine's readers, without the engine: uncached reads (O_DIRECT) of
 * expert-sized runs of the shards, scattered over them, by reader threads that each belong to one drive and take
 * the next piece off one list, as ds4_ergo_cuda_host.c's readers do. No card, nothing kept: every thread reads into
 * a buffer of its own.
 *
 *   cc -O2 -pthread -o ergo-read-test tools/ergo/ergo_read_test.c
 *   ./ergo-read-test DIR [--mirror DIR2 ...] [--drives 0,1] [--readers 16:8] [--kb 1024] [--gib 40] [--seed 1]
 *
 * DIR        the model's directory (or one with links to the shards that may be read)
 * --mirror   a further copy of the same shards on another drive (the same file names); only shards that every
 *            drive in use holds whole (the same size) are read
 * --drives   which copies have readers: 0 the first, 1 the first mirror, ... (default: all)
 * --readers  reader threads of each copy, in order (default 16 for each)
 * --kb       KiB a read asks for, one figure or one for each copy (4096:1024); the list is cut in pieces of the
 *            smallest and a drive's reader takes as many as make its size, as the engine's readers do (default 1024)
 * --gib      how much to read in all (default 40)
 * --files P,S   the files of DIR to read: names that begin with P and end in S (default model-,.safetensors: the
 *            shards of 8 GiB and more, runs of 34 MiB from 1 GiB on at any 4096-byte boundary)
 * --slot-kib N  runs of N KiB at whole multiples of N in the files (an expert's slot: 19200 for a 2-bit expert in a
 *            layer file of the 2-bit variant, layer-NN.q2), every file of at least one slot
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { MAX_DRIVES = 4, MAX_SHARDS = 256 };
static size_t RUN_BYTES = (size_t)34 << 20;

static char g_names[MAX_SHARDS][128];
static uint64_t g_size[MAX_SHARDS];
static int g_fd[MAX_DRIVES][MAX_SHARDS], g_n_shards, g_n_drives = 1;
typedef struct { int shard; off_t off; size_t len; } piece;
static piece *g_list;
static size_t g_n, g_next, g_piece;
static int g_run[MAX_DRIVES];
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_bytes[MAX_DRIVES];

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void die(const char *what, const char *arg) {
    fprintf(stderr, "ergo-read-test: %s %s%s%s\n", what, arg ? arg : "", errno ? ": " : "", errno ? strerror(errno) : "");
    exit(1);
}

static void *reader(void *arg) {
    const int drive = (int)(intptr_t)arg;
    void *buf = NULL;
    uint64_t mine = 0;
    if (posix_memalign(&buf, 4096, g_piece * (size_t)g_run[drive]) != 0) die("out of memory", NULL);
    for (;;) {
        pthread_mutex_lock(&g_mu);
        if (g_next >= g_n) { pthread_mutex_unlock(&g_mu); break; }
        piece p = g_list[g_next++];
        for (int taken = 1; taken < g_run[drive] && g_next < g_n; taken++) {
            const piece *q = &g_list[g_next];
            if (q->shard != p.shard || q->off != p.off + (off_t)p.len) break;
            p.len += q->len;
            g_next++;
        }
        pthread_mutex_unlock(&g_mu);
        size_t done = 0;
        while (done < p.len) {
            const ssize_t n = pread(g_fd[drive][p.shard], (char *)buf + done, p.len - done, p.off + (off_t)done);
            if (n <= 0) die("reading", g_names[p.shard]);
            done += (size_t)n;
        }
        mine += p.len;
    }
    __atomic_fetch_add(&g_bytes[drive], mine, __ATOMIC_RELAXED);
    free(buf);
    return NULL;
}

static int cmp_names(const void *a, const void *b) { return strcmp((const char *)a, (const char *)b); }

int main(int argc, char **argv) {
    const char *dirs[MAX_DRIVES] = {NULL}, *drives_text = NULL, *readers_text = NULL;
    double gib = 40;
    const char *kb_text = NULL;
    int kb = 1024, per_drive[MAX_DRIVES], use[MAX_DRIVES], kbs[MAX_DRIVES];
    uint64_t seed = 1;
    const char *prefix = "model-", *suffix = ".safetensors";
    char files_buf[256];
    size_t slot = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mirror") && i + 1 < argc && g_n_drives < MAX_DRIVES) dirs[g_n_drives++] = argv[++i];
        else if (!strcmp(argv[i], "--drives") && i + 1 < argc) drives_text = argv[++i];
        else if (!strcmp(argv[i], "--readers") && i + 1 < argc) readers_text = argv[++i];
        else if (!strcmp(argv[i], "--kb") && i + 1 < argc) kb_text = argv[++i];
        else if (!strcmp(argv[i], "--gib") && i + 1 < argc) gib = atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--files") && i + 1 < argc) {
            snprintf(files_buf, sizeof(files_buf), "%s", argv[++i]);
            char *comma = strchr(files_buf, ',');
            if (!comma) die("--files is PREFIX,SUFFIX:", files_buf);
            *comma = 0;
            prefix = files_buf;
            suffix = comma + 1;
        }
        else if (!strcmp(argv[i], "--slot-kib") && i + 1 < argc) { slot = (size_t)atol(argv[++i]) << 10; if (!slot || (slot & 4095)) die("--slot-kib: a multiple of 4 KiB:", argv[i]); }
        else if (argv[i][0] != '-' && !dirs[0]) dirs[0] = argv[i];
        else die("unknown argument", argv[i]);
    }
    if (!dirs[0] || gib <= 0) die("usage: ergo-read-test DIR [--mirror DIR2] [--drives 0,1] [--readers 16:8] [--kb 4096:1024] [--gib 40] [--files P,S] [--slot-kib N]", NULL);
    for (int d = 0; d < MAX_DRIVES; d++) { per_drive[d] = 16; use[d] = !drives_text; }
    for (int d = 0; d < g_n_drives; d++) {
        kbs[d] = d ? kbs[d - 1] : 1024;
        if (kb_text && atoi(kb_text) >= 4) kbs[d] = atoi(kb_text) & ~3;
        if (kb_text) { kb_text = strchr(kb_text, ':'); if (kb_text) kb_text++; }
        if (!d || kbs[d] < kb) kb = kbs[d];
    }
    for (int d = 0; d < g_n_drives; d++) g_run[d] = kbs[d] / kb > 0 ? kbs[d] / kb : 1;
    for (const char *p = drives_text; p && *p; p++) if (*p >= '0' && *p < '0' + g_n_drives) use[*p - '0'] = 1;
    for (int d = 0; readers_text && d < g_n_drives; d++) {
        if (atoi(readers_text) > 0) per_drive[d] = atoi(readers_text);
        readers_text = strchr(readers_text, ':');
        if (readers_text) readers_text++;
    }

    DIR *dir = opendir(dirs[0]);
    if (!dir) die("cannot open", dirs[0]);
    struct dirent *e;
    while ((e = readdir(dir)) != NULL) {
        const size_t len = strlen(e->d_name);
        const size_t lp = strlen(prefix), ls = strlen(suffix);
        if (!strncmp(e->d_name, prefix, lp) && len > lp + ls && len < 120 && !strcmp(e->d_name + len - ls, suffix) && g_n_shards < MAX_SHARDS)
            snprintf(g_names[g_n_shards++], sizeof(g_names[0]), "%s", e->d_name);
    }
    closedir(dir);
    qsort(g_names, (size_t)g_n_shards, sizeof(g_names[0]), cmp_names);
    int usable[MAX_SHARDS], n_usable = 0;
    for (int s = 0; s < g_n_shards; s++) {
        int everywhere = 1;
        for (int d = 0; d < g_n_drives; d++) {
            char path[2048];
            struct stat st;
            snprintf(path, sizeof(path), "%.1800s/%s", dirs[d], g_names[s]);
            g_fd[d][s] = use[d] ? open(path, O_RDONLY | O_DIRECT) : -1;
            if (!use[d]) continue;
            if (g_fd[d][s] < 0 || fstat(g_fd[d][s], &st) != 0 || (g_size[s] && (uint64_t)st.st_size != g_size[s])) { everywhere = 0; continue; }
            g_size[s] = (uint64_t)st.st_size;
        }
        /* the shards with experts are 9 GiB and more; the first two hold other tensors */
        if (everywhere && (slot ? g_size[s] >= slot : g_size[s] > ((uint64_t)8 << 30))) usable[n_usable++] = s;
    }
    errno = 0;
    if (!n_usable) die("no file to read is whole on every drive in use", NULL);
    if (slot) RUN_BYTES = slot;

    g_piece = (size_t)kb << 10;
    const size_t n_runs = (size_t)(gib * 1073741824.0 / RUN_BYTES);
    g_list = malloc(n_runs * (RUN_BYTES / g_piece + 1) * sizeof(piece));
    if (!g_list) die("out of memory", NULL);
    for (size_t r = 0; r < n_runs; r++) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        const int s = usable[(seed >> 33) % (uint64_t)n_usable];
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        off_t at;
        if (slot) at = (off_t)(((seed >> 20) % (g_size[s] / slot)) * slot);
        else {
            const uint64_t room = (g_size[s] - RUN_BYTES - ((uint64_t)1 << 30)) / 4096;
            at = (off_t)(((uint64_t)1 << 30) + ((seed >> 20) % room) * 4096);
        }
        for (size_t o = 0; o < RUN_BYTES; o += g_piece) {
            g_list[g_n].shard = s;
            g_list[g_n].off = at + (off_t)o;
            g_list[g_n].len = RUN_BYTES - o < g_piece ? RUN_BYTES - o : g_piece;
            g_n++;
        }
    }

    pthread_t threads[MAX_DRIVES * 256];
    int n_threads = 0;
    const double t0 = now_s();
    for (int d = 0; d < g_n_drives; d++)
        for (int i = 0; use[d] && i < per_drive[d] && i < 256; i++)
            if (pthread_create(&threads[n_threads++], NULL, reader, (void *)(intptr_t)d) != 0) die("cannot start a thread", NULL);
    for (int i = 0; i < n_threads; i++) pthread_join(threads[i], NULL);
    const double dt = now_s() - t0;
    double all = 0;
    for (int d = 0; d < g_n_drives; d++) all += (double)g_bytes[d];
    printf("%.1f GiB in %zu runs of %.2f MiB over %d files: %.2f s = %.1f GiB/s;", all / 1073741824.0, n_runs, (double)RUN_BYTES / 1048576.0, n_usable, dt, all / 1073741824.0 / dt);
    for (int d = 0; d < g_n_drives; d++)
        if (use[d]) printf(" drive %d (%d readers, %d KiB a read) %.1f GiB/s, %.0f %%;", d, per_drive[d], kbs[d], (double)g_bytes[d] / 1073741824.0 / dt, 100.0 * (double)g_bytes[d] / all);
    printf("\n");
    return 0;
}
