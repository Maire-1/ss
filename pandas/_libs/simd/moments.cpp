/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

#include "pandas/moments.h"
#include "pandas/simd/moments_simd.hpp"
#include <optional>
#include <span>

Moments moments_reduce(const double *values, size_t n, bool skipna,
                       const uint8_t *mask, int max_moment) {
  auto moments_dispatch = xsimd::dispatch<pandas::moments::arch_list>(
      pandas::moments::accumulate_moments_simd{});
  std::span<const double> values_span(values, n);
  std::optional<std::span<const uint8_t>> mask_span{};
  if (mask != nullptr)
    mask_span = std::span(mask, n);
  return moments_dispatch(values_span, skipna, mask_span, max_moment);
}

/// https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Higher-order_statistics
void moments_merge(Moments *acc, const Moments *src, int max_moment) {
  if (acc->n == 0) {
    memcpy(acc, src, sizeof(Moments));
    return;
  }
  if (src->n == 0) {
    return;
  }

  auto n_a = static_cast<double>(acc->n);
  auto n_b = static_cast<double>(src->n);
  acc->n += src->n;
  double delta = src->mean - acc->mean;
  double delta_n = delta / static_cast<double>(acc->n);
  double term1 = delta * delta_n * n_a * n_b;

  if (max_moment >= 4) {
    double m3_term = (n_a * src->m3) - (n_b * acc->m3);
    double m2_term = (n_a * n_a * src->m2) + (n_b * n_b * acc->m2);
    double m0_term = (n_a * n_a) - (n_a * n_b) + (n_b * n_b);
    acc->m4 +=
        src->m4 +
        delta_n * (4.0 * m3_term + delta_n * (6.0 * m2_term + term1 * m0_term));
  }
  if (max_moment >= 3) {
    acc->m3 += src->m3 + delta_n * (3.0 * (n_a * src->m2 - n_b * acc->m2) +
                                    term1 * (n_a - n_b));
  }
  acc->m2 += src->m2 + term1;
  acc->mean += delta_n * n_b;
}
