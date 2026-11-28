#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "spmm.h"

void spmm_csr_std(const CSRMatrix *A, const float *B, float *C, int n, int k) {
    for (int i = 0; i < n; i++) {
        int row_start = A->row_ptr[i];
        int row_end = A->row_ptr[i + 1];
        for (int c = 0; c < k; c++) {
            float sum = 0.0f;
            for (int j = row_start; j < row_end; j++) {
                sum += A->values[j] * B[A->col_idx[j] * k + c];
            }
            C[i * k + c] = sum;
        }
    }
}

void spmm_hbag_core(const CSRMatrix *A, const float *B, float *C, int n, int k) {
    for (int i = 0; i < n; i++) {
        int row_start = A->row_ptr[i];
        int row_end = A->row_ptr[i + 1];
        float *c_row = &C[i * k];
        memset(c_row, 0, k * sizeof(float));
        for (int j = row_start; j < row_end; j++) {
            float val = A->values[j];
            int col = A->col_idx[j];
            const float *b_row = &B[col * k];
            for (int c = 0; c < k; c++) {
                c_row[c] += val * b_row[c];
            }
        }
    }
}

/* Cota de error acotada por entrada (ver spmm.h). Serial y OpenMP.
 *
 * Modelo: cada producto y cada suma se redondean a binary32 (round to
 * nearest, unidad de redondeo u = 2^-24). Para la entrada (i,c) con
 * q_j = A[i,j]*B[j,c] (exacto en reales) y s_j la suma parcial calculada:
 *   |p_j - q_j| <= u|q_j|                    (producto sin FMA)
 *   |s_j - (s_{j-1}+p_j)| <= u|s_j|/(1-u)    (suma)
 * Con E_j = s_j - sum_{t<=j} q_t se obtiene el paso de propagacion
 *   |E_j| <= |E_{j-1}| + 2u(|q_j| + |s_j|),
 * que cubre ambos casos: con FMA (s_j = fl(s_{j-1} + q_j), un solo
 * redondeo) el termino de producto sobra y la cota sigue siendo valida,
 * solo mas holgada. |q_j| se calcula en double: el producto de dos floats
 * es exacto en double (24+24 bits < 53).
 *
 * La acumulacion de la cota se hace en double. Cada suma/multiplicacion
 * de la cota redondea con error relativo <= 2^-53; se infla el resultado
 * por (1 + (2*nnz_fila + 4)*2^-53) para absorberlo.
 *
 * C es bit-exacto a spmm_hbag_core: el mismo orden de suma (j ascendente)
 * y, cuando el compilador contrae a*b+c en FMA (__FMA__, -mfma), aqui se
 * usa fmaf explicitamente; sin FMA se usa producto y suma separados, igual
 * que el clasico sin contraccion. La version OpenMP reparte filas: cada
 * fila es independiente, asi que su resultado es identico al serial. */
static inline void bounded_row(
    const CSRMatrix *A, const float *B, float *C, double *Bound,
    int i, int k, double *acc
) {
    const double two_u = 0x1p-23; /* 2 * 2^-24 */
    int row_start = A->row_ptr[i];
    int row_end = A->row_ptr[i + 1];
    float *c_row = &C[(size_t)i * k];
    double *b_out = &Bound[(size_t)i * k];
    memset(c_row, 0, (size_t)k * sizeof(float));

    if (row_start == row_end) {
        for (int c = 0; c < k; c++) b_out[c] = 0.0;
        return;
    }

    if (row_end - row_start > 1000000) {
        /* overflow guard: cota infinita, C sigue calculandose */
        for (int j = row_start; j < row_end; j++) {
            float val = A->values[j];
            const float *b_row = &B[(size_t)A->col_idx[j] * k];
            for (int c = 0; c < k; c++) c_row[c] += val * b_row[c];
        }
        for (int c = 0; c < k; c++) b_out[c] = INFINITY;
        return;
    }

    for (int c = 0; c < k; c++) acc[c] = 0.0;
    for (int j = row_start; j < row_end; j++) {
        float val = A->values[j];
        const float *b_row = &B[(size_t)A->col_idx[j] * k];
        for (int c = 0; c < k; c++) {
            float s;
#if defined(__FMA__)
            s = fmaf(val, b_row[c], c_row[c]);
#else
            float p = val * b_row[c];
            s = c_row[c] + p;
#endif
            c_row[c] = s;
            double q = (double)val * (double)b_row[c];
            acc[c] += fabs(q) + fabs((double)s);
        }
    }

    double row_nnz = (double)(row_end - row_start);
    double infl = 1.0 + (2.0 * row_nnz + 4.0) * 0x1p-53;
    for (int c = 0; c < k; c++) b_out[c] = two_u * acc[c] * infl;
}

void spmm_hbag_core_bounded(const CSRMatrix *A, const float *B, float *C,
                            double *Bound, int n, int k) {
    double *acc = (double *)malloc((size_t)k * sizeof(double));
    for (int i = 0; i < n; i++) {
        bounded_row(A, B, C, Bound, i, k, acc);
    }
    free(acc);
}

void spmm_hbag_core_bounded_omp(const CSRMatrix *A, const float *B, float *C,
                                double *Bound, int n, int k) {
#ifdef _OPENMP
    #pragma omp parallel
    {
        double *acc = (double *)malloc((size_t)k * sizeof(double));
        #pragma omp for schedule(dynamic, 64)
        for (int i = 0; i < n; i++) {
            bounded_row(A, B, C, Bound, i, k, acc);
        }
        free(acc);
    }
#else
    /* Fallback serial: mismo resultado bit-exacto */
    spmm_hbag_core_bounded(A, B, C, Bound, n, k);
#endif
}

void generate_sparse(CSRMatrix *A, int n, double density, unsigned int seed) {
    srand(seed);
    int current_nnz = 0;
    A->row_ptr[0] = 0;
    int block = 32;
    for (int i = 0; i < n; i++) {
        double row_density = density * (0.3 + 1.4 * ((i / block) % 3 == 0 ? 1.6 : 0.6));
        for (int j = 0; j < n; j++) {
            if ((double)rand() / RAND_MAX < row_density) {
                A->col_idx[current_nnz] = j;
                A->values[current_nnz] = (float)(rand() % 10) + 1.0f;
                current_nnz++;
            }
        }
        A->row_ptr[i + 1] = current_nnz;
    }
    A->nnz = current_nnz;
}

void spmm_hbag_core_omp(const CSRMatrix *A, const float *B, float *C, int n, int k) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < n; i++) {
        int row_start = A->row_ptr[i];
        int row_end = A->row_ptr[i + 1];
        float *c_row = &C[i * k];
        memset(c_row, 0, k * sizeof(float));

        for (int j = row_start; j < row_end; j++) {
            float val = A->values[j];
            int col = A->col_idx[j];
            const float *b_row = &B[col * k];
            for (int c = 0; c < k; c++) {
                c_row[c] += val * b_row[c];
            }
        }
    }
#else
    /* Fallback serial */
    spmm_hbag_core(A, B, C, n, k);
#endif
}

/* Nucleo compartido de una fila: identico orden de suma en los 3 modos
 * (siempre j = row_start..row_end sobre la misma fila), por eso el
 * resultado es bit-exact sin importar como se repartan las filas entre
 * hilos -- lo unico que cambia entre modos es el *reparto de filas*,
 * nunca el orden de acumulacion dentro de una fila. */
static inline void spmm_row64(
    long long i, const float *data, const long long *indices,
    const long long *indptr, const float *B, float *C, long long K
) {
    long long row_start = indptr[i];
    long long row_end = indptr[i + 1];
    float *c_row = &C[i * K];
    memset(c_row, 0, (size_t)K * sizeof(float));
    for (long long j = row_start; j < row_end; j++) {
        float val = data[j];
        long long col = indices[j];
        const float *b_row = &B[col * K];
        for (long long c = 0; c < K; c++) {
            c_row[c] += val * b_row[c];
        }
    }
}

void spmm_hbag_core_omp64(
    const float *data, const long long *indices, const long long *indptr,
    const float *B, float *C, long long rows, long long K, int num_threads
) {
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);

    #pragma omp parallel for schedule(dynamic, 64)
    for (long long i = 0; i < rows; i++) {
        spmm_row64(i, data, indices, indptr, B, C, K);
    }
#else
    (void)num_threads;
    for (long long i = 0; i < rows; i++) {
        spmm_row64(i, data, indices, indptr, B, C, K);
    }
#endif
}

/* Particion EXACTA por nnz acumulado (modo 3, "balanced"): biseccion sobre
 * indptr para que cada hilo reciba un tramo de filas con ~el mismo total
 * de no-ceros. No es heuristica de scheduler -- es una cota deterministica
 * calculada antes de arrancar, tal como documenta spmm.h. */
#ifdef _OPENMP
static void balanced_row_ranges(
    const long long *indptr, long long rows, int num_threads, long long *starts
) {
    long long total_nnz = indptr[rows];
    starts[0] = 0;
    for (int t = 1; t < num_threads; t++) {
        long long target = (total_nnz * (long long)t) / (long long)num_threads;
        long long lo = starts[t - 1], hi = rows;
        while (lo < hi) {
            long long mid = lo + (hi - lo) / 2;
            if (indptr[mid] < target) lo = mid + 1;
            else hi = mid;
        }
        starts[t] = lo;
    }
    starts[num_threads] = rows;
}
#endif

void spmm_hbag_core_omp64_adaptive(
    const float *data, const long long *indices, const long long *indptr,
    const float *B, float *C, long long rows, long long K,
    int num_threads, int chunk, int schedule_mode
) {
#ifdef _OPENMP
    int nth = (num_threads > 0) ? num_threads : omp_get_max_threads();
    int eff_chunk = (chunk > 0) ? chunk : 64;

    if (schedule_mode == 3) {
        /* balanced: reparto exacto por nnz, sin schedule() de OpenMP */
        long long *starts = (long long *)malloc((size_t)(nth + 1) * sizeof(long long));
        balanced_row_ranges(indptr, rows, nth, starts);

        #pragma omp parallel num_threads(nth)
        {
            int tid = omp_get_thread_num();
            long long r0 = starts[tid], r1 = starts[tid + 1];
            for (long long i = r0; i < r1; i++) {
                spmm_row64(i, data, indices, indptr, B, C, K);
            }
        }
        free(starts);
        return;
    }

    /* modos 0/1/2 (dynamic/guided/static): schedule(runtime) + omp_set_schedule
     * para que chunk y tipo sean parametros de entrada, no constantes de
     * compilacion -- eso es lo que permite elegirlos en tiempo de ejecucion
     * desde SOLARTEngine (Python) via TERM_U. */
    omp_sched_t kind;
    switch (schedule_mode) {
        case 1:  kind = omp_sched_guided; break;
        case 2:  kind = omp_sched_static; break;
        default: kind = omp_sched_dynamic; break;
    }
    omp_set_num_threads(nth);
    omp_set_schedule(kind, eff_chunk);

    #pragma omp parallel for schedule(runtime)
    for (long long i = 0; i < rows; i++) {
        spmm_row64(i, data, indices, indptr, B, C, K);
    }
#else
    /* Fallback serial: ignora schedule_mode / chunk / num_threads */
    (void)num_threads;
    (void)chunk;
    (void)schedule_mode;
    for (long long i = 0; i < rows; i++) {
        spmm_row64(i, data, indices, indptr, B, C, K);
    }
#endif
}
