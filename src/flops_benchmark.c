#include "bench.h"

int main(void) {
    double sink = 0.0;
    double start;
    double elapsed;
    long long c;

    printf("=== Basic FLOPS Benchmark ===\n");
    printf("Precision: fp64\n");
    printf("Hardware threads: 1\n");

    start = bench_now();
    for (c = 0; c < BENCH_CHUNKS; c++) {
        sink += bench_scalar_chunk();
    }
    elapsed = bench_now() - start;

    return bench_report("basic", "fp64", 1, elapsed, bench_total_flops(), sink);
}
