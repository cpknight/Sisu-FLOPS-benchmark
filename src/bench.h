#ifndef SISU_BENCH_H
#define SISU_BENCH_H

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

/* Eight independent FMAs give the FMA units more than one latency chain.
   scale < 1 and inc = seed * (1 - scale) keeps every accumulator near its
   seed, so a long run stays finite. Each FMA counts as 2 flops. */
#define BENCH_ACCUMULATORS 8
#define BENCH_SCALE 0.999999
#define BENCH_FLOPS_PER_STEP 2.0
#define BENCH_CHUNK 65536
#define BENCH_CHUNKS 40000L

static inline double bench_now(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return -1.0;
    }
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static inline double bench_seed(int i) {
    return 1.0 + 0.1 * (double)i;
}

static inline double bench_inc(int i) {
    return bench_seed(i) * (1.0 - BENCH_SCALE);
}

static inline double bench_total_flops(void) {
    return (double)BENCH_CHUNKS * (double)BENCH_CHUNK *
           (double)BENCH_ACCUMULATORS * BENCH_FLOPS_PER_STEP;
}

/* Named accumulators plus an empty asm operand keep the FMAs in xmm registers.
   An array sink lets GCC delete the loop, because the fixed point is visible. */
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-vectorize"), noinline, unused))
#elif defined(__clang__)
__attribute__((noinline, unused))
#endif
static double bench_scalar_chunk(void) {
    double s0 = bench_seed(0), s1 = bench_seed(1), s2 = bench_seed(2), s3 = bench_seed(3);
    double s4 = bench_seed(4), s5 = bench_seed(5), s6 = bench_seed(6), s7 = bench_seed(7);
    const double scale = BENCH_SCALE;
    const double i0 = bench_inc(0), i1 = bench_inc(1), i2 = bench_inc(2), i3 = bench_inc(3);
    const double i4 = bench_inc(4), i5 = bench_inc(5), i6 = bench_inc(6), i7 = bench_inc(7);

#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#elif defined(__GNUC__)
#pragma GCC novector
#endif
    for (int k = 0; k < BENCH_CHUNK; k++) {
        s0 = fma(s0, scale, i0);
        asm volatile("" : "+x"(s0));
        s1 = fma(s1, scale, i1);
        asm volatile("" : "+x"(s1));
        s2 = fma(s2, scale, i2);
        asm volatile("" : "+x"(s2));
        s3 = fma(s3, scale, i3);
        asm volatile("" : "+x"(s3));
        s4 = fma(s4, scale, i4);
        asm volatile("" : "+x"(s4));
        s5 = fma(s5, scale, i5);
        asm volatile("" : "+x"(s5));
        s6 = fma(s6, scale, i6);
        asm volatile("" : "+x"(s6));
        s7 = fma(s7, scale, i7);
        asm volatile("" : "+x"(s7));
    }
    return s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7;
}

static inline void bench_print_cpu(void) {
    FILE *f = fopen("/proc/cpuinfo", "r");
    char line[512];

    if (f) {
        while (fgets(line, sizeof line, f)) {
            if (strncmp(line, "model name", 10) == 0) {
                char *colon = strchr(line, ':');
                if (colon) {
                    char *model = colon + 1;
                    char *nl;
                    while (*model == ' ' || *model == '\t') {
                        model++;
                    }
                    nl = strchr(model, '\n');
                    if (nl) {
                        *nl = '\0';
                    }
                    printf("CPU: %s\n", model);
                    fclose(f);
                    return;
                }
            }
        }
        fclose(f);
    }

#if defined(__APPLE__)
    {
        FILE *pipe = popen("sysctl -n machdep.cpu.brand_string", "r");
        if (pipe) {
            if (fgets(line, sizeof line, pipe) && line[0] != '\0') {
                char *nl = strchr(line, '\n');
                if (nl) {
                    *nl = '\0';
                }
                printf("CPU: %s\n", line);
                pclose(pipe);
                return;
            }
            pclose(pipe);
        }
    }
#endif

    printf("CPU: unknown\n");
}

/* 0 when the sample is a real positive rate. */
static inline int bench_report(const char *name, const char *precision, int threads,
                               double elapsed, double total_flops, double sink) {
    double mflops;

    if (!(elapsed > 0.0) || !isfinite(elapsed) || !isfinite(total_flops) || !isfinite(sink)) {
        fprintf(stderr, "%s: invalid timing or non-finite result (elapsed=%g sink=%g)\n",
                name, elapsed, sink);
        return 1;
    }

    mflops = (total_flops / elapsed) / 1e6;
    if (!isfinite(mflops)) {
        fprintf(stderr, "%s: non-finite rate\n", name);
        return 1;
    }

    printf("Elapsed time: %.6f seconds\n", elapsed);
    printf("Total operations: %.0f\n", total_flops);
    printf("MFLOPS: %.2f\n", mflops);
    printf("RESULT name=%s precision=%s threads=%d time_s=%.6f mflops=%.2f\n",
           name, precision, threads, elapsed, mflops);
    return 0;
}

#endif
