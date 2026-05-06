/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

#pragma once

#include "pandas/moments.h"
#include "pandas_simd_config.h"
#include "xsimd/xsimd.hpp"
#include <cassert>
#include <cmath>
#include <optional>
#include <span>

namespace pandas::moments {

namespace detail {

static inline void moments_add_valuem(Moments &moments, double val,
                                      int max_moment) {
  double delta = val - moments.mean;
  moments.n++;
  auto n = static_cast<double>(moments.n);
  double delta_n = delta / n;
  double term1 = delta * delta_n * (n - 1.0);

  if (max_moment >= 4) {
    const double m3_term = -4.0 * moments.m3;
    const double m2_term = 6.0 * moments.m2;
    const double m0_term = (n * (n - 3.0)) + 3.0;
    moments.m4 +=
        delta_n * (m3_term + (delta_n * (m2_term + (term1 * m0_term))));
  }
  if (max_moment >= 3) {
    const double m2_term = -3.0 * moments.m2;
    const double m0_term = n - 2.0;
    moments.m3 += delta_n * (m2_term + (term1 * m0_term));
  }
  moments.m2 += term1;
  moments.mean += delta_n;
}

inline uint64_t get_mask_bits(std::span<const uint8_t> mask) {
  uint64_t mask_bits = 0;
  for (std::size_t j = 0; j < mask.size(); j++) {
    if (mask[j] != 0) {
      mask_bits |= (1ULL << j);
    }
  }
  return mask_bits;
}

template <class batch_type>
void update_moments_batch(batch_type &mean, batch_type &m2, batch_type &m3,
                          batch_type &m4, batch_type &nobs, batch_type val,
                          typename batch_type::batch_bool_type nan_mask,
                          int max_moment) {
  const batch_type six(6.0);
  const batch_type two(2.0);
  const batch_type mfour(-4.0);
  const batch_type three(3.0);
  const batch_type one(1.0);
  const batch_type zero(0.0);

  const batch_type nobs_increment = xsimd::select(nan_mask, zero, one);
  nobs += nobs_increment;
  const batch_type n_nonzero = xsimd::max(nobs, one);
  const batch_type delta = xsimd::select(nan_mask, zero, val - mean);
  const batch_type delta_n = delta / n_nonzero;
  const batch_type delta_n2 = delta * delta_n;
  const batch_type term1 = delta_n2 * (nobs - one);

  if (max_moment >= 4) {
    const batch_type m3_term = mfour * m3;
    const batch_type m2_term = six * m2;
    const batch_type m0_term = (nobs * (nobs - three)) + three;
    m4 += delta_n * (m3_term + (delta_n * (m2_term + (term1 * m0_term))));
  }

  if (max_moment >= 3) {
    const batch_type m2_term = three * m2;
    const batch_type m0_term = nobs - two;
    m3 += delta_n * ((term1 * m0_term) - m2_term);
  }

  m2 += term1;
  mean += delta_n;
}

/// Merge results from moments accumulators.
/// It computes $$M_{p; N} =
///   \sum_{k=1}^l \sum_{j=0}^p
///   \binom{p}{j} M_{p-j; k} (-\frac{\delta_k}{n})^j.$$
///   Where $k$ represent a group (batch) and
///   $delta_i = sum_{j=1}^k n_j * (\bar x_j - \bar x_i)$
///   $M_p = \sum_{i=1}^n (x_i - \bar x)^p$ is the $p$th central moment.
template <class batch_type, std::size_t step>
Moments merge_batches(batch_type &nobs, batch_type &mean, batch_type &m2,
                      batch_type &m3, batch_type &m4, int max_moment) {
  Moments result{};
  double n = xsimd::reduce_add(nobs);
  assert(n >= 0);
  result.n = static_cast<std::uint64_t>(n);
  if (n == 0) {
    return result;
  }

  batch_type mean_copy = mean;
  batch_type delta(0);
  for (size_t i = 0; i + 1 < step; ++i) {
    mean = xsimd::rotate_left<1>(mean);
    nobs = xsimd::rotate_left<1>(nobs);
    delta += nobs * (mean - mean_copy);
  }
  // rotate once more to go back to original position
  mean = xsimd::rotate_left<1>(mean);
  nobs = xsimd::rotate_left<1>(nobs);

  batch_type total_v(n);
  batch_type delta_n = delta / total_v;
  batch_type delta2_n = delta_n * delta_n;

  if (max_moment >= 4) {
    const batch_type m3_term = batch_type(-4.0) * m3;
    const batch_type m2_term = batch_type(6.0) * m2;
    const batch_type m4_acc =
        m4 + (delta_n * (m3_term + (delta_n * (m2_term + (delta2_n * nobs)))));
    result.m4 = xsimd::reduce_add(m4_acc);
  }

  if (max_moment >= 3) {
    const batch_type m2_term = batch_type(-3.0) * m2;
    const batch_type m3_acc = m3 + (delta_n * (m2_term - (nobs * delta2_n)));
    result.m3 = xsimd::reduce_add(m3_acc);
  }

  const batch_type m2_acc = m2 + (nobs * delta2_n);
  result.m2 = xsimd::reduce_add(m2_acc);

  const batch_type mean_v = mean + delta_n;
  result.mean = mean_v.first();

  assert(xsimd::all(xsimd::abs(mean_v - result.mean) <
                    (1e-12 * xsimd::abs(result.mean) + 1e-8)) &&
         "mean lanes aren't homogeneous (rtol=1e-12, atol=1e-8)");

  return result;
}

/// https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Higher-order_statistics
inline void moments_merge(Moments &acc, const Moments &src, int max_moment) {
  if (acc.n == 0) {
    acc = src;
    return;
  }
  if (src.n == 0) {
    return;
  }

  auto n_a = static_cast<double>(acc.n);
  auto n_b = static_cast<double>(src.n);
  acc.n += src.n;
  double delta = src.mean - acc.mean;
  double delta_n = delta / static_cast<double>(acc.n);
  double term1 = delta * delta_n * n_a * n_b;

  if (max_moment >= 4) {
    double m3_term = (n_a * src.m3) - (n_b * acc.m3);
    double m2_term = (n_a * n_a * src.m2) + (n_b * n_b * acc.m2);
    double m0_term = (n_a * n_a) - (n_a * n_b) + (n_b * n_b);
    acc.m4 += src.m4 + delta_n * (4.0 * m3_term +
                                  delta_n * (6.0 * m2_term + term1 * m0_term));
  }
  if (max_moment >= 3) {
    acc.m3 += src.m3 + delta_n * (3.0 * (n_a * src.m2 - n_b * acc.m2) +
                                  term1 * (n_a - n_b));
  }
  acc.m2 += src.m2 + term1;
  acc.mean += delta_n * n_b;
}

} // namespace detail

struct accumulate_moments_simd {
  template <class Arch>
  Moments operator()(Arch, std::span<const double> values, int skipna,
                     std::optional<std::span<const uint8_t>> mask,
                     int max_moment) noexcept;
};

template <>
inline Moments accumulate_moments_simd::operator()<xsimd::common>(
    xsimd::common, std::span<const double> values, int skipna,
    std::optional<std::span<const uint8_t>> mask, int max_moment) noexcept {
  Moments m{};
  for (std::size_t i = 0; i < values.size(); i++) {
    double val = values[i];
    bool isna_entry = mask.has_value() ? mask.value()[i] != 0 : std::isnan(val);
    if (skipna && isna_entry) [[unlikely]]
      continue;
    if (isna_entry) [[unlikely]]
      return {.n = values.size(), .mean = NAN, .m2 = NAN, .m3 = NAN, .m4 = NAN};
    detail::moments_add_valuem(m, val, max_moment);
  }
  return m;
}

template <class Arch>
Moments accumulate_moments_simd::operator()(
    Arch, std::span<const double> values, int skipna,
    std::optional<std::span<const uint8_t>> mask, int max_moment) noexcept {
  using batch_type = xsimd::batch<double, Arch>;
  constexpr std::size_t step = batch_type::size;

  batch_type mean(0.0);
  batch_type m2(0.0);
  batch_type m3(0.0);
  batch_type m4(0.0);
  batch_type nobs(0.0);

  std::size_t n = values.size();
  std::size_t tail_size = n % step;
  std::size_t vec_size = n - tail_size;
  for (std::size_t i = 0; i != vec_size; i += step) {
    batch_type val = xsimd::load_unaligned<Arch>(&values[i]);
    auto nan_mask = xsimd::isnan(val);

    if (mask.has_value()) {
      uint64_t mask_bits = detail::get_mask_bits(mask->subspan(i, step));
      auto mmask = xsimd::batch_bool<double, Arch>::from_mask(mask_bits);
      auto nan_value_not_masked = xsimd::bitwise_andnot(nan_mask, mmask);

      if (xsimd::any(nan_value_not_masked)) [[unlikely]] {
        // values contains a NaN entry that won't be skipped.
        return {.n = static_cast<uint64_t>(n),
                .mean = NAN,
                .m2 = NAN,
                .m3 = NAN,
                .m4 = NAN};
      }
      nan_mask = mmask;
    }

    if (!skipna && xsimd::any(nan_mask)) [[unlikely]] {
      return {.n = static_cast<uint64_t>(n),
              .mean = NAN,
              .m2 = NAN,
              .m3 = NAN,
              .m4 = NAN};
    }

    detail::update_moments_batch(mean, m2, m3, m4, nobs, val, nan_mask,
                                 max_moment);
  }

  Moments moments_acc = detail::merge_batches<batch_type, step>(
      nobs, mean, m2, m3, m4, max_moment);
  Moments tail = accumulate_moments_simd{}(
      xsimd::common{}, values.subspan(vec_size, tail_size), skipna,
      mask ? std::optional(mask->subspan(vec_size, tail_size)) : std::nullopt,
      max_moment);
  detail::moments_merge(moments_acc, tail, max_moment);
  return moments_acc;
}

#if PANDAS_HAVE_AVX512CD
extern template Moments accumulate_moments_simd::operator()<xsimd::avx512cd>(
    xsimd::avx512cd, std::span<const double>, int,
    std::optional<std::span<const uint8_t>>, int) noexcept;
#endif
#if PANDAS_HAVE_AVX2
extern template Moments accumulate_moments_simd::operator()<xsimd::avx2>(
    xsimd::avx2, std::span<const double>, int,
    std::optional<std::span<const uint8_t>>, int) noexcept;
#endif
#if PANDAS_HAVE_SSE2
extern template Moments accumulate_moments_simd::operator()<xsimd::sse2>(
    xsimd::sse2, std::span<const double>, int,
    std::optional<std::span<const uint8_t>>, int) noexcept;
#endif
#if PANDAS_HAVE_NEON
extern template Moments accumulate_moments_simd::operator()<xsimd::neon64>(
    xsimd::neon64, std::span<const double>, int,
    std::optional<std::span<const uint8_t>>, int) noexcept;
#endif

using arch_list = xsimd::arch_list<>
#if PANDAS_HAVE_AVX512CD
    ::add<xsimd::avx512cd>
#endif
#if PANDAS_HAVE_AVX2
    ::add<xsimd::avx2>
#endif
#if PANDAS_HAVE_SSE2
    ::add<xsimd::sse2>
#endif
#if PANDAS_HAVE_NEON
    ::add<xsimd::neon64>
#endif
#if PANDAS_HAVE_SCALAR
    ::add<xsimd::common>
#endif
    ;
} // namespace pandas::moments
