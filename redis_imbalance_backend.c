/*
 * redis_imbalance_backend.c
 *
 * C acceleration backend for calculate_imbalance.py.
 *
 * This file contains only numerical kernels. Compilation flags and output
 * paths are owned by build_backend.sh.
 */

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

static void poly_mul_c(
    const double *restrict p1,
    int len1,
    const double *restrict p2,
    int len2,
    double *restrict result,
    int max_degree
) {
    const int result_len = max_degree + 1;
    memset(result, 0, (size_t)result_len * sizeof(*result));

    for (int i = 0; i < len1; ++i) {
        const double c1 = p1[i];
        if (c1 == 0.0) {
            continue;
        }

        int limit = max_degree - i + 1;
        if (limit > len2) {
            limit = len2;
        }

        double *restrict destination = result + i;
        for (int j = 0; j < limit; ++j) {
            destination[j] += c1 * p2[j];
        }
    }
}


static int poly_pow_c(
    const double *poly,
    int poly_len,
    int exponent,
    int max_degree,
    double *result
) {
    const int full_len = max_degree + 1;

    double *base = calloc((size_t)full_len, sizeof(*base));
    double *temporary = calloc((size_t)full_len, sizeof(*temporary));

    if (base == NULL || temporary == NULL) {
        free(base);
        free(temporary);
        return -1;
    }

    memset(result, 0, (size_t)full_len * sizeof(*result));
    result[0] = 1.0;

    int copy_len = poly_len < full_len ? poly_len : full_len;
    memcpy(base, poly, (size_t)copy_len * sizeof(*base));

    int base_len = copy_len;
    int result_len = 1;

    while (exponent > 0) {
        if ((exponent & 1) != 0) {
            poly_mul_c(
                result,
                result_len,
                base,
                base_len,
                temporary,
                max_degree
            );

            result_len += base_len - 1;
            if (result_len > full_len) {
                result_len = full_len;
            }
            memcpy(result, temporary, (size_t)result_len * sizeof(*result));
        }

        exponent >>= 1;
        if (exponent > 0) {
            poly_mul_c(
                base,
                base_len,
                base,
                base_len,
                temporary,
                max_degree
            );

            base_len += base_len - 1;
            if (base_len > full_len) {
                base_len = full_len;
            }
            memcpy(base, temporary, (size_t)base_len * sizeof(*base));
        }
    }

    free(base);
    free(temporary);
    return 0;
}


/*
 * Return values:
 *   0  success
 *  -1  invalid arguments
 *  -2  memory-allocation failure
 *  -3  polynomial-power failure
 */
int compute_cum_probabilities_two_group_c(
    int low_nodes,
    int high_nodes,
    int k,
    int ideal_min,
    const double *p_low,
    const double *p_high,
    double probability_total_k,
    double *output_probabilities
) {
    if (
        low_nodes < 0 ||
        high_nodes < 0 ||
        k < 0 ||
        ideal_min < 0 ||
        ideal_min > k ||
        p_low == NULL ||
        p_high == NULL ||
        output_probabilities == NULL ||
        probability_total_k <= 0.0
    ) {
        return -1;
    }

    const int full_len = k + 1;
    double *low_power = malloc((size_t)full_len * sizeof(*low_power));
    double *high_power = malloc((size_t)full_len * sizeof(*high_power));
    double *product = malloc((size_t)full_len * sizeof(*product));

    if (low_power == NULL || high_power == NULL || product == NULL) {
        free(low_power);
        free(high_power);
        free(product);
        return -2;
    }

    for (int m = ideal_min; m < k; ++m) {
        if (poly_pow_c(p_low, m + 1, low_nodes, k, low_power) != 0) {
            free(low_power);
            free(high_power);
            free(product);
            return -3;
        }

        if (poly_pow_c(p_high, m + 1, high_nodes, k, high_power) != 0) {
            free(low_power);
            free(high_power);
            free(product);
            return -3;
        }

        poly_mul_c(
            low_power,
            full_len,
            high_power,
            full_len,
            product,
            k
        );

        double probability = product[k] / probability_total_k;
        if (probability > 1.0) {
            probability = 1.0;
        } else if (probability < 0.0) {
            probability = 0.0;
        }

        output_probabilities[m - ideal_min] = probability;
    }

    free(low_power);
    free(high_power);
    free(product);
    return 0;
}
