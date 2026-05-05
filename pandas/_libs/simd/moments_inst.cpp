/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

#include "pandas/simd/moments_simd.hpp"

namespace pandas::moments {

#if defined(PANDAS_SIMD_AVX512CD)
MOMENTS_INSTANTIATE(xsimd::avx512cd);
#endif

#if defined(PANDAS_SIMD_AVX2)
MOMENTS_INSTANTIATE(xsimd::avx2);
#endif

#if defined(PANDAS_SIMD_SSE2)
MOMENTS_INSTANTIATE(xsimd::sse2);
#endif

#if defined(PANDAS_SIMD_NEON)
MOMENTS_INSTANTIATE(xsimd::neon64);
#endif

} // namespace pandas::moments
