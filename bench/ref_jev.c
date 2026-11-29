/*
 * Reference benchmark harness wrapping alesha-pro/llm.asm 05-ebpf-jev's
 * UNMODIFIED bpf/ebpf_jev_common.h forward pass (jev_gram, jev_hidden, jev_head).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define __VMLINUX_H__
typedef uint8_t  __u8;
typedef int8_t   __s8;
typedef uint16_t __u16;
typedef int16_t  __s16;
typedef uint32_t __u32;
typedef int32_t  __s32;
typedef uint64_t __u64;

#include "../reference/llm.asm/05-ebpf-jev/bpf/ebpf_jev_common.h"

struct vec_record {
    char name[65];
    uint8_t pad[3];
    int8_t x[32];
    int8_t h[32];
    int8_t h_next[32];
    int8_t logit[4];
    uint8_t scores[4];
    uint8_t pad2[20];
};
_Static_assert(sizeof(struct vec_record) == 192, "vec_record size");

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static __attribute__((noinline)) void run_one_ref(
    const struct vec_record *v,
    struct jev_model_weights *w,
    struct jev_scratch *s
) {
    memset(s->sums, 0, sizeof(s->sums));
    memcpy(s->name, v->name, 65);
    memcpy(s->in, v->x, 16);
    memcpy(s->in + 32, v->h, 32);
    struct jev_math c = { s, w };
    for (unsigned j = 0; j < 62 && !jev_gram(j, &c); j++) {}
    for (int d = 0; d < 16; d++) s->in[16 + d] = clamp_byte(s->sums[d] >> w->emb_shift);
    for (int j = 0; j < 64; j++) jev_hidden(j, &c);
    for (int j = 0; j < 4; j++) jev_head(j, &c);
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    const char *model_path = argc > 1 ? argv[1] : "reference/llm.asm/05-ebpf-jev/ml/out/ebpf_jev_model.bin";
    const char *vec_path   = argc > 2 ? argv[2] : "data/parity_vectors.bin";
    int iters              = argc > 3 ? atoi(argv[3]) : 200;

    static struct jev_model_weights w;
    FILE *fm = fopen(model_path, "rb");
    if (!fm || fread(&w, 1, sizeof(w), fm) != sizeof(w)) {
        fprintf(stderr, "failed to load model %s\n", model_path);
        return 2;
    }
    fclose(fm);

    FILE *fv = fopen(vec_path, "rb");
    if (!fv) { fprintf(stderr, "failed to open %s\n", vec_path); return 2; }
    uint32_t count = 0;
    if (fread(&count, 4, 1, fv) != 1) return 2;
    fseek(fv, 64, SEEK_SET);
    struct vec_record *vecs = calloc(count, sizeof(struct vec_record));
    if (fread(vecs, sizeof(struct vec_record), count, fv) != count) return 2;
    fclose(fv);

    /* 1. Parity verification */
    struct jev_scratch s;
    for (uint32_t i = 0; i < count; i++) {
        run_one_ref(&vecs[i], &w, &s);
        if (memcmp(s.in, vecs[i].x, 32) ||
            memcmp(s.hidden, vecs[i].h_next, 32) ||
            memcmp(s.scores, vecs[i].scores, 4)) {
            fprintf(stderr, "REF PARITY FAIL at %u\n", i);
            return 1;
        }
    }

    /* 2. Warmup */
    uint64_t sink = 0;
    for (int r = 0; r < 10; r++) {
        for (uint32_t i = 0; i < count; i++) {
            run_one_ref(&vecs[i], &w, &s);
            sink += s.scores[0];
        }
    }

    /* 3. Timed batch + per-inference sampling */
    uint64_t *samples = malloc((size_t)iters * count * sizeof(uint64_t));
    uint64_t t_total_start = now_ns();
    size_t idx = 0;
    for (int r = 0; r < iters; r++) {
        for (uint32_t i = 0; i < count; i++) {
            uint64_t t0 = now_ns();
            run_one_ref(&vecs[i], &w, &s);
            uint64_t t1 = now_ns();
            samples[idx++] = t1 - t0;
            sink += s.scores[0] ^ s.hidden[0];
        }
    }
    uint64_t t_total_end = now_ns();

    /* 4. Tight batch timing (no per-call clock overhead) */
    uint64_t t_batch_start = now_ns();
    for (int r = 0; r < iters; r++) {
        for (uint32_t i = 0; i < count; i++) {
            run_one_ref(&vecs[i], &w, &s);
            sink += s.scores[0] ^ s.hidden[0];
        }
    }
    uint64_t t_batch_end = now_ns();

    size_t n = (size_t)iters * count;
    qsort(samples, n, sizeof(uint64_t), cmp_u64);
    double batch_ns = (double)(t_batch_end - t_batch_start) / (double)n;
    double throughput = 1e9 / batch_ns;

    printf("REF_C parity=%u/%u total_inferences=%zu batch_avg_ns=%.2f p50_ns=%llu p95_ns=%llu p99_ns=%llu throughput_ips=%.0f sink=%llu\n",
           count, count, n, batch_ns,
           (unsigned long long)samples[n / 2],
           (unsigned long long)samples[(n * 95) / 100],
           (unsigned long long)samples[(n * 99) / 100],
           throughput, (unsigned long long)sink);

    free(samples);
    free(vecs);
    return 0;
}
