#include "bench.h"

#include <immintrin.h>
#include <omp.h>
#include <unistd.h>

__attribute__((noinline))
static double avx_chunk(int iters) {
    __m256d s0 = _mm256_set1_pd(bench_seed(0));
    __m256d s1 = _mm256_set1_pd(bench_seed(1));
    __m256d s2 = _mm256_set1_pd(bench_seed(2));
    __m256d s3 = _mm256_set1_pd(bench_seed(3));
    __m256d s4 = _mm256_set1_pd(bench_seed(4));
    __m256d s5 = _mm256_set1_pd(bench_seed(5));
    __m256d s6 = _mm256_set1_pd(bench_seed(6));
    __m256d s7 = _mm256_set1_pd(bench_seed(7));
    __m256d scale = _mm256_set1_pd(BENCH_SCALE);
    __m256d i0 = _mm256_set1_pd(bench_inc(0));
    __m256d i1 = _mm256_set1_pd(bench_inc(1));
    __m256d i2 = _mm256_set1_pd(bench_inc(2));
    __m256d i3 = _mm256_set1_pd(bench_inc(3));
    __m256d i4 = _mm256_set1_pd(bench_inc(4));
    __m256d i5 = _mm256_set1_pd(bench_inc(5));
    __m256d i6 = _mm256_set1_pd(bench_inc(6));
    __m256d i7 = _mm256_set1_pd(bench_inc(7));
    double lane[4];
    double sum = 0.0;

    for (int k = 0; k < iters; k++) {
        s0 = _mm256_fmadd_pd(s0, scale, i0);
        asm volatile("" : "+v"(s0));
        s1 = _mm256_fmadd_pd(s1, scale, i1);
        asm volatile("" : "+v"(s1));
        s2 = _mm256_fmadd_pd(s2, scale, i2);
        asm volatile("" : "+v"(s2));
        s3 = _mm256_fmadd_pd(s3, scale, i3);
        asm volatile("" : "+v"(s3));
        s4 = _mm256_fmadd_pd(s4, scale, i4);
        asm volatile("" : "+v"(s4));
        s5 = _mm256_fmadd_pd(s5, scale, i5);
        asm volatile("" : "+v"(s5));
        s6 = _mm256_fmadd_pd(s6, scale, i6);
        asm volatile("" : "+v"(s6));
        s7 = _mm256_fmadd_pd(s7, scale, i7);
        asm volatile("" : "+v"(s7));
    }

    _mm256_storeu_pd(lane, s0);
    sum += lane[0] + lane[1] + lane[2] + lane[3];
    _mm256_storeu_pd(lane, s1);
    sum += lane[0] + lane[1] + lane[2] + lane[3];
    _mm256_storeu_pd(lane, s2);
    sum += lane[0] + lane[1] + lane[2] + lane[3];
    _mm256_storeu_pd(lane, s3);
    sum += lane[0] + lane[1] + lane[2] + lane[3];
    _mm256_storeu_pd(lane, s4);
    sum += lane[0] + lane[1] + lane[2] + lane[3];
    _mm256_storeu_pd(lane, s5);
    sum += lane[0] + lane[1] + lane[2] + lane[3];
    _mm256_storeu_pd(lane, s6);
    sum += lane[0] + lane[1] + lane[2] + lane[3];
    _mm256_storeu_pd(lane, s7);
    sum += lane[0] + lane[1] + lane[2] + lane[3];
    return sum;
}

static int run_scalar(int threads) {
    double sink = 0.0;
    double start = bench_now();
    long long c;

    if (threads == 1) {
        for (c = 0; c < BENCH_CHUNKS; c++) {
            sink += bench_scalar_chunk();
        }
    } else {
        omp_set_num_threads(threads);
        #pragma omp parallel for schedule(dynamic, 1) reduction(+:sink)
        for (c = 0; c < BENCH_CHUNKS; c++) {
            sink += bench_scalar_chunk();
        }
    }

    return bench_report(threads == 1 ? "scalar" : "mt-scalar", "fp64", threads,
                        bench_now() - start, bench_total_flops(), sink);
}

static int run_avx(int threads) {
    /* Each AVX step retires 4 lanes. Same flop total as the scalar kernels. */
    const int vec_iters = BENCH_CHUNK / 4;
    double sink = 0.0;
    double start = bench_now();
    long long c;

    if (threads == 1) {
        for (c = 0; c < BENCH_CHUNKS; c++) {
            sink += avx_chunk(vec_iters);
        }
    } else {
        omp_set_num_threads(threads);
        #pragma omp parallel for schedule(dynamic, 1) reduction(+:sink)
        for (c = 0; c < BENCH_CHUNKS; c++) {
            sink += avx_chunk(vec_iters);
        }
    }

    return bench_report(threads == 1 ? "avx2" : "mt-avx2", "fp64", threads,
                        bench_now() - start, bench_total_flops(), sink);
}

int main(void) {
    long threads = sysconf(_SC_NPROCESSORS_ONLN);
    int rc = 0;

    if (threads < 1) {
        threads = 1;
    }

    printf("=== Vectorized FLOPS Benchmark ===\n");
    bench_print_cpu();
    printf("Hardware threads: %ld\n", threads);
    printf("Precision: fp64\n");

    printf("\n1. Single-thread scalar\n");
    rc |= run_scalar(1);

    printf("\n2. Single-thread AVX2/FMA\n");
    rc |= run_avx(1);

    printf("\n3. Multi-thread scalar (%ld hardware threads)\n", threads);
    rc |= run_scalar((int)threads);

    printf("\n4. Multi-thread AVX2/FMA (%ld hardware threads)\n", threads);
    rc |= run_avx((int)threads);

    return rc == 0 ? 0 : 1;
}
