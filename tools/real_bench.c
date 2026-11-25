/* Harness de matrices reales (y sintetica de referencia) para los 5 kernels.
 *
 * Misma metodologia que src/bench.c: 1 calentamiento + mejor de T corridas,
 * error max_abs de cada kernel contra spmm_csr_std (salida completa), B con
 * semilla fija. Lee CSR binario generado por tools/prepare_real_matrices.py.
 *
 * Uso:
 *   real_bench --matrix <file.bin> [--K 32] [--trials 5] [--threads 2]
 *              [--chunk C --mode M] [--csv out.csv]
 *   real_bench --synthetic N density seed [--dump out.bin] [--K ...]
 *     (generate_sparse de spmm.c; --dump escribe el mismo formato .bin)
 *
 * --chunk/--mode: schedule de spmm_hbag_core_omp64_adaptive (lo decide el
 * driver con SOLARTEngine.decide_schedule, igual que spmm_hbag_adaptive).
 */
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/spmm.h"

typedef struct {
    char name[64];
    int rows, cols, nnz;
    int *rp, *ci;
    float *v;
    long long *rp64, *ci64;
} Mat;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void add_64bit(Mat *m) {
    m->rp64 = malloc((size_t)(m->rows + 1) * sizeof(long long));
    m->ci64 = malloc((size_t)m->nnz * sizeof(long long));
    for (int i = 0; i <= m->rows; i++) m->rp64[i] = m->rp[i];
    for (int j = 0; j < m->nnz; j++) m->ci64[j] = m->ci[j];
}

static int load_bin(const char *path, Mat *m) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return 1; }
    long long hdr[3];
    if (fread(hdr, sizeof(long long), 3, f) != 3) { fclose(f); return 1; }
    m->rows = (int)hdr[0];
    m->cols = (int)hdr[1];
    m->nnz = (int)hdr[2];
    m->rp = malloc((size_t)(m->rows + 1) * sizeof(int));
    m->ci = malloc((size_t)m->nnz * sizeof(int));
    m->v = malloc((size_t)m->nnz * sizeof(float));
    size_t ok = fread(m->rp, sizeof(int), m->rows + 1, f);
    ok += fread(m->ci, sizeof(int), m->nnz, f);
    ok += fread(m->v, sizeof(float), m->nnz, f);
    fclose(f);
    if (ok != (size_t)(m->rows + 1) + 2 * (size_t)m->nnz) {
        fprintf(stderr, "%s: archivo truncado\n", path);
        return 1;
    }
    add_64bit(m);
    return 0;
}

/* generate_sparse escribe hasta nnz esperado = n^2 * density * 1.607
 * (factor medio de los bloques de 32 filas). Reservamos el doble. */
static int dump_bin(const Mat *m, const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return 1; }
    long long hdr[3] = { m->rows, m->cols, m->nnz };
    fwrite(hdr, sizeof(long long), 3, f);
    fwrite(m->rp, sizeof(int), (size_t)m->rows + 1, f);
    fwrite(m->ci, sizeof(int), (size_t)m->nnz, f);
    fwrite(m->v, sizeof(float), (size_t)m->nnz, f);
    fclose(f);
    return 0;
}

static void gen_synthetic(Mat *m, int n, double density, unsigned seed) {
    size_t cap = (size_t)((double)n * n * density * 2.0) + 1024;
    m->rows = m->cols = n;
    m->rp = malloc((size_t)(n + 1) * sizeof(int));
    m->ci = malloc(cap * sizeof(int));
    m->v = malloc(cap * sizeof(float));
    CSRMatrix A = { m->rp, m->ci, m->v, 0 };
    generate_sparse(&A, n, density, seed);
    m->nnz = A.nnz;
    add_64bit(m);
}

/* B determinista en [-1, 1): xorshift32 con semilla fija. */
static void fill_B(float *B, size_t count, uint32_t seed) {
    uint32_t x = seed ? seed : 1u;
    for (size_t i = 0; i < count; i++) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        B[i] = (float)((x >> 8) * (1.0 / 8388608.0)) - 1.0f;
    }
}

static double max_abs_err(const float *ref, const float *got, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)ref[i] - (double)got[i]);
        if (d > m) m = d;
    }
    return m;
}

static const char *KN[5] = {
    "std", "hbag_core", "omp", "omp64", "omp64_adaptive"
};

static void run_kernel(int k, const Mat *m, const float *B, float *C,
                       int K, int nth, int chunk, int mode) {
    CSRMatrix A = { m->rp, m->ci, m->v, m->nnz };
    switch (k) {
        case 0: spmm_csr_std(&A, B, C, m->rows, K); break;
        case 1: spmm_hbag_core(&A, B, C, m->rows, K); break;
        case 2: spmm_hbag_core_omp(&A, B, C, m->rows, K); break;
        case 3: spmm_hbag_core_omp64(m->v, m->ci64, m->rp64, B, C,
                    m->rows, K, nth); break;
        case 4: spmm_hbag_core_omp64_adaptive(m->v, m->ci64, m->rp64, B, C,
                    m->rows, K, nth, chunk, mode); break;
    }
}

static double time_kernel(int k, const Mat *m, const float *B, float *C,
                          int K, int nth, int chunk, int mode, int trials) {
    run_kernel(k, m, B, C, K, nth, chunk, mode); /* calentamiento */
    double best = 1e18;
    for (int t = 0; t < trials; t++) {
        double t0 = now_sec();
        run_kernel(k, m, B, C, K, nth, chunk, mode);
        double dt = now_sec() - t0;
        if (dt < best) best = dt;
    }
    return best;
}

int main(int argc, char **argv) {
    const char *matrix = NULL, *csv_path = NULL;
    int synth = 0, syn_n = 0; double syn_d = 0; unsigned syn_seed = 42;
    const char *dump = NULL;
    int K = 32, trials = 5, nth = 2, chunk = 64, mode = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--matrix") && i + 1 < argc) matrix = argv[++i];
        else if (!strcmp(argv[i], "--synthetic") && i + 3 < argc) {
            synth = 1;
            syn_n = atoi(argv[++i]);
            syn_d = atof(argv[++i]);
            syn_seed = (unsigned)atoi(argv[++i]);
        }
        else if (!strcmp(argv[i], "--K") && i + 1 < argc) K = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--trials") && i + 1 < argc) trials = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) nth = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--chunk") && i + 1 < argc) chunk = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--csv") && i + 1 < argc) csv_path = argv[++i];
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
        else { fprintf(stderr, "argumento desconocido: %s\n", argv[i]); return 2; }
    }
    if (!matrix && !synth) { fprintf(stderr, "falta --matrix o --synthetic\n"); return 2; }

    Mat m; memset(&m, 0, sizeof m);
    if (synth) {
        snprintf(m.name, sizeof m.name, "synthetic_N%d_d%g", syn_n, syn_d);
        gen_synthetic(&m, syn_n, syn_d, syn_seed);
    } else {
        if (load_bin(matrix, &m)) return 1;
        const char *base = strrchr(matrix, '/');
        base = base ? base + 1 : matrix;
        snprintf(m.name, sizeof m.name, "%s", base);
        char *dot = strrchr(m.name, '.');   /* quita solo la extension final */
        if (dot) *dot = 0;
    }
    if (dump) {
        if (dump_bin(&m, dump)) return 1;
        fprintf(stderr, "%s: volcado %s (nnz=%d)\n", m.name, dump, m.nnz);
    }
    omp_set_num_threads(nth);

    size_t nB = (size_t)m.cols * K, nC = (size_t)m.rows * K;
    float *B = malloc(nB * sizeof(float));
    float *Cref = malloc(nC * sizeof(float));
    float *Ck = malloc(nC * sizeof(float));
    fill_B(B, nB, 42u);

    double t_ms[5], err[5], scale = 0.0;
    run_kernel(0, &m, B, Cref, K, nth, chunk, mode);
    for (size_t i = 0; i < nC; i++) if (fabs((double)Cref[i]) > scale) scale = fabs((double)Cref[i]);
    for (int k = 0; k < 5; k++) {
        t_ms[k] = time_kernel(k, &m, B, Ck, K, nth, chunk, mode, trials) * 1e3;
        if (k == 0) err[k] = 0.0;
        else {
            run_kernel(k, &m, B, Ck, K, nth, chunk, mode);
            err[k] = max_abs_err(Cref, Ck, nC);
        }
    }

    FILE *out = csv_path ? fopen(csv_path, "a") : stdout;
    if (!out) { perror("csv"); return 1; }
    for (int k = 0; k < 5; k++) {
        fprintf(out, "%s,%d,%d,%d,%d,%d,%d,%d,%s,%.3f,%.3f,%.3e,%.3e,%.3e\n",
                m.name, m.rows, m.cols, m.nnz, K, nth, chunk, mode,
                KN[k], t_ms[k], t_ms[0] / t_ms[k], err[k],
                scale > 0 ? err[k] / scale : 0.0, scale);
    }
    if (csv_path) fclose(out);
    fprintf(stderr, "%s: max|C_ref|=%.6e\n", m.name, scale);

    free(B); free(Cref); free(Ck);
    free(m.rp); free(m.ci); free(m.v); free(m.rp64); free(m.ci64);
    return 0;
}
