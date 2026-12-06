/* ergo_copy_test.c: the link between host memory and the cards, with the engine's own calls: page-locked host memory
 * to a card's memory on the queue that carries experts (eg_up_put) and back on the queue that carries them to the host
 * tier (eg_down_get), each card alone and all cards at once. The ceiling for what the engine's host tier and staging
 * slots can give the cards.
 *
 *   make ergo-copy-test
 *   ./ergo-copy-test [--gib G] [--mib M]        (G GiB a card and direction, default 8; copies of M MiB, default 34)
 */
#include "ds4_ergo.h"
#include "ds4_ergo_cuda.h"

enum { MAX = 4 };

int main(int argc, char **argv) {
    double gib = 8, mib = 34;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--gib") && i + 1 < argc) gib = atof(argv[++i]);
        else if (!strcmp(argv[i], "--mib") && i + 1 < argc) mib = atof(argv[++i]);
        else die("usage: ergo-copy-test [--gib G] [--mib M]");
    }
    int n = eg_count();
    if (n < 1) die("no card");
    if (n > MAX) n = MAX;
    const size_t chunk = (size_t)(mib * 1048576.0) & ~(size_t)4095;
    const int reps = (int)(gib * 1073741824.0 / (double)chunk);
    eg_dev *d[MAX];
    uint8_t *host[MAX], *dev[MAX];
    for (int c = 0; c < n; c++) {
        d[c] = eg_open(c);
        host[c] = eg_host_alloc(chunk);
        memset(host[c], c + 1, chunk);
        dev[c] = eg_alloc(d[c], chunk);
        if (!dev[c]) die("card %d has no room", c);
        eg_up_put(d[c], dev[c], host[c], chunk);
        eg_up_wait(d[c]);
        eg_down_get(d[c], host[c], dev[c], chunk);
        eg_down_wait(d[c]);
    }
    printf("ergo-copy-test: %d card(s), copies of %.1f MiB, %.1f GiB a card and direction\n", n, (double)chunk / 1048576.0, (double)chunk * reps / 1073741824.0);
    for (int down = 0; down < 2; down++) {
        for (int c = 0; c < n; c++) {
            const double t0 = now_s();
            for (int r = 0; r < reps; r++) {
                if (down) eg_down_get(d[c], host[c], dev[c], chunk); else eg_up_put(d[c], dev[c], host[c], chunk);
            }
            if (down) eg_down_wait(d[c]); else eg_up_wait(d[c]);
            const double dt = now_s() - t0;
            printf("  %s card %d alone: %.1f GiB/s\n", down ? "card -> host," : "host -> card,", c, (double)chunk * reps / 1073741824.0 / dt);
        }
        if (n > 1) {
            const double t0 = now_s();
            for (int r = 0; r < reps; r++)
                for (int c = 0; c < n; c++) {
                    if (down) eg_down_get(d[c], host[c], dev[c], chunk); else eg_up_put(d[c], dev[c], host[c], chunk);
                }
            for (int c = 0; c < n; c++) { if (down) eg_down_wait(d[c]); else eg_up_wait(d[c]); }
            const double dt = now_s() - t0;
            printf("  %s all %d cards at once: %.1f GiB/s in all\n", down ? "card -> host," : "host -> card,", n, (double)chunk * reps * n / 1073741824.0 / dt);
        }
    }
    return 0;
}
