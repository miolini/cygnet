/* Reference C Qwen3 Q8_0 inference baseline for comparative QEMU x86_64 Linux 6.12 benchmarking */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define L 4
#define D 128
#define NQ 4
#define NKV 2
#define HD 32
#define KV_DIM 64
#define FF 256
#define V 256
#define GEN_STEPS 16
#define LAYER_STRIDE 167168

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void q8_matvec(const float *x, const int8_t *q, const float *s, float *out, int rows, int cols) {
    int nb = cols / 32;
    for (int r = 0; r < rows; r++) {
        const int8_t *qr = q + (size_t)r * cols;
        const float *sr = s + (size_t)r * nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            float dot = 0.0f;
            for (int i = 0; i < 32; i++) dot += (float)qr[b * 32 + i] * x[b * 32 + i];
            acc += dot * sr[b];
        }
        out[r] = acc;
    }
}

static void fp32_matvec(const float *x, const float *w, float *out, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        const float *wr = w + (size_t)r * cols;
        float acc = 0.0f;
        for (int i = 0; i < cols; i++) acc += wr[i] * x[i];
        out[r] = acc;
    }
}

static void rmsnorm(const float *x, const float *w, float *out, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + 1e-6f);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

static void qknorm_rope(float *x, const float *wn, int pos, int nheads, int hd) {
    int half = hd / 2;
    float tmp[HD];
    for (int h = 0; h < nheads; h++) {
        rmsnorm(x + h * hd, wn, tmp, hd);
        for (int i = 0; i < half; i++) {
            double freq = 1.0 / pow(1e6, (2.0 * i) / (double)hd);
            double ang = (double)pos * freq;
            float c = (float)cos(ang), s = (float)sin(ang);
            float x0 = tmp[i], x1 = tmp[i + half];
            x[h * hd + i]        = x0 * c - x1 * s;
            x[h * hd + i + half] = x0 * s + x1 * c;
        }
    }
}

static float kcache[L][64][KV_DIM], vcache[L][64][KV_DIM];

static int forward_one(const uint8_t *m, int tok, int pos, float *logits_out) {
    const float *tok_emb = (const float *)(m + 64);
    const float *rms_final = (const float *)(m + 64 + V * D * 4);
    const uint8_t *layers = m + 64 + V * D * 4 + D * 4;
    float x[D], xn[D], q[D], k[KV_DIM], v[KV_DIM], att[D], tmp[D], g[FF], u[FF], ff[FF];
    memcpy(x, tok_emb + tok * D, D * 4);
    float inv_sqrt = 1.0f / sqrtf((float)HD);

    for (int li = 0; li < L; li++) {
        const uint8_t *lb = layers + (size_t)li * LAYER_STRIDE;
        rmsnorm(x, (const float *)(lb + 0), xn, D);
        q8_matvec(xn, (const int8_t *)(lb + 512),   (const float *)(lb + 16896), q, D, D);
        q8_matvec(xn, (const int8_t *)(lb + 18944), (const float *)(lb + 27136), k, KV_DIM, D);
        q8_matvec(xn, (const int8_t *)(lb + 28160), (const float *)(lb + 36352), v, KV_DIM, D);
        qknorm_rope(q, (const float *)(lb + 55808), pos, NQ, HD);
        qknorm_rope(k, (const float *)(lb + 55936), pos, NKV, HD);
        memcpy(kcache[li][pos], k, KV_DIM * 4);
        memcpy(vcache[li][pos], v, KV_DIM * 4);

        for (int h = 0; h < NQ; h++) {
            int kvh = h / (NQ / NKV);
            const float *qh = q + h * HD;
            float scores[64], mx = -1e30f;
            for (int t = 0; t <= pos; t++) {
                float sc = 0.0f;
                const float *kh = kcache[li][t] + kvh * HD;
                for (int j = 0; j < HD; j++) sc += qh[j] * kh[j];
                sc *= inv_sqrt;
                scores[t] = sc;
                if (sc > mx) mx = sc;
            }
            float sm = 0.0f;
            for (int t = 0; t <= pos; t++) { scores[t] = expf(scores[t] - mx); sm += scores[t]; }
            float inv_sm = 1.0f / sm;
            for (int j = 0; j < HD; j++) {
                float acc = 0.0f;
                for (int t = 0; t <= pos; t++) acc += (scores[t] * inv_sm) * vcache[li][t][kvh * HD + j];
                att[h * HD + j] = acc;
            }
        }
        q8_matvec(att, (const int8_t *)(lb + 37376), (const float *)(lb + 53760), tmp, D, D);
        for (int i = 0; i < D; i++) x[i] += tmp[i];
        rmsnorm(x, (const float *)(lb + 56064), xn, D);
        q8_matvec(xn, (const int8_t *)(lb + 56576), (const float *)(lb + 89344), g, FF, D);
        q8_matvec(xn, (const int8_t *)(lb + 93440), (const float *)(lb + 126208), u, FF, D);
        for (int i = 0; i < FF; i++) ff[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
        q8_matvec(ff, (const int8_t *)(lb + 130304), (const float *)(lb + 163072), tmp, D, FF);
        for (int i = 0; i < D; i++) x[i] += tmp[i];
    }
    rmsnorm(x, rms_final, xn, D);
    fp32_matvec(xn, tok_emb, logits_out, V, D);
    int best = 0;
    for (int i = 1; i < V; i++) if (logits_out[i] > logits_out[best]) best = i;
    return best;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "data/qwen3_q8.bin";
    int reps = argc > 2 ? atoi(argv[2]) : 5;
    FILE *f = fopen(path, "rb");
    if (!f) return 2;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *m = malloc((size_t)sz);
    if (fread(m, 1, (size_t)sz, f) != (size_t)sz) return 2;
    fclose(f);

    uint32_t ref_off = *(uint32_t *)(m + 40);
    const int32_t *ref_toks = (const int32_t *)(m + ref_off);
    const float *ref_logits = (const float *)(m + ref_off + GEN_STEPS * 4);

    float logits[V];
    int match = 0, tok = 42;
    for (int p = 0; p < GEN_STEPS; p++) {
        tok = forward_one(m, tok, p, logits);
        if (tok == ref_toks[p]) match++;
    }
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < V; i++) {
        dot += (double)logits[i] * ref_logits[i];
        na += (double)logits[i] * logits[i];
        nb += (double)ref_logits[i] * ref_logits[i];
    }
    double cos_sim = dot / (sqrt(na) * sqrt(nb));

    uint64_t t0 = now_ns();
    int sink = 0;
    for (int r = 0; r < reps; r++) {
        tok = 42;
        for (int p = 0; p < GEN_STEPS; p++) {
            tok = forward_one(m, tok, p, logits);
            sink += tok;
        }
    }
    uint64_t dt = now_ns() - t0;
    double tok_s = (double)(reps * GEN_STEPS) * 1e9 / (double)dt;
    printf("PHASE01_REF_C tokens=%d/%d cosine=%.7f tok_per_sec=%.2f ms_per_tok=%.3f sink=%d\n",
           match, GEN_STEPS, cos_sim, tok_s, (double)dt / (reps * GEN_STEPS * 1e6), sink);
    free(m);
    return 0;
}
