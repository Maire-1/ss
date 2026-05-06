/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

#include "pandas/simd/moments_simd.hpp"

namespace pandas::moments {

MOMENTS_INSTANTIATE(xsimd::avx512cd);

} // namespace pandas::moments
