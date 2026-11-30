/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

#ifndef TRITON_DISCRETE_MASK_ALLOCATION_BOUNDS_H
#define TRITON_DISCRETE_MASK_ALLOCATION_BOUNDS_H

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"

#include <cstdint>
#include <string>

namespace mlir {
namespace triton {

// Hidden i64 arguments describe the addressable storage interval relative to
// the corresponding pointer argument's data_ptr().  The interval is half-open
// [lower, upper).  launcher.py must use untyped_storage(), never numel() or
// the logical tensor shape, to produce these values.
inline constexpr llvm::StringLiteral kDiscreteMaskAllocationBoundsAttr =
    "hacc.discrete_mask_allocation_bounds";
inline constexpr llvm::StringLiteral kDiscreteMaskLowerArgPrefix =
    "__discrete_mask_allocation_lower_";
inline constexpr llvm::StringLiteral kDiscreteMaskUpperArgPrefix =
    "__discrete_mask_allocation_upper_";
inline constexpr int64_t kDiscreteMaskUnknownLower = 1;
inline constexpr int64_t kDiscreteMaskUnknownUpper = 0;

inline std::string getDiscreteMaskLowerArgName(unsigned pointerArgIndex) {
  return (kDiscreteMaskLowerArgPrefix + llvm::Twine(pointerArgIndex)).str();
}

inline std::string getDiscreteMaskUpperArgName(unsigned pointerArgIndex) {
  return (kDiscreteMaskUpperArgPrefix + llvm::Twine(pointerArgIndex)).str();
}

} // namespace triton
} // namespace mlir

#endif // TRITON_DISCRETE_MASK_ALLOCATION_BOUNDS_H
