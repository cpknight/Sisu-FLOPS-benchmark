#include <immintrin.h>

int main(void) {
    __m256d a = _mm256_set1_pd(1.25);
    __m256d b = _mm256_set1_pd(0.5);
    __m256d c = _mm256_set1_pd(0.25);
    __m256d r = _mm256_fmadd_pd(a, b, c);
    double out[4];

    _mm256_storeu_pd(out, r);
    /* 1.25 * 0.5 + 0.25 = 0.875. A SIGILL never gets this far. */
    return (out[0] > 0.8 && out[0] < 0.9) ? 0 : 1;
}
