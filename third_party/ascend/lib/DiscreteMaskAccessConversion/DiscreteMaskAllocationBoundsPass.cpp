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

#include "ascend/include/DiscreteMaskAccessConversion/DiscreteMaskAllocationBounds.h"
#include "ascend/include/DiscreteMaskAccessConversion/DiscreteMaskAccessConversionPass.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Location.h"
#include "mlir/Pass/Pass.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>

namespace mlir {
namespace triton {
#define GEN_PASS_DEF_DISCRETEMASKALLOCATIONBOUNDS
#include "ascend/include/DiscreteMaskAccessConversion/Passes.h.inc"
} // namespace triton
} // namespace mlir

#define DEBUG_TYPE "discrete-mask-allocation-bounds"

using namespace mlir;

namespace {

static bool hasName(BlockArgument argument, StringRef name) {
  auto location = dyn_cast<NameLoc>(argument.getLoc());
  return location && location.getName().getValue() == name;
}

static bool hasProgramGridHiddenArgs(triton::FuncOp function) {
  if (function.getNumArguments() < 2)
    return false;
  unsigned last = function.getNumArguments();
  return hasName(function.getArgument(last - 2),
                 "__hacc_original_grid_x") &&
         hasName(function.getArgument(last - 1),
                 "__hacc_original_grid_y");
}

static bool hasMaskedLoad(triton::FuncOp function) {
  bool found = false;
  function.walk([&](triton::LoadOp load) {
    if (load.getMask())
      found = true;
  });
  return found;
}

static bool hasAllocationBoundsArgs(triton::FuncOp function,
                                    unsigned pointerArgIndex) {
  if (pointerArgIndex >= function.getNumArguments())
    return false;
  if (hasName(function.getArgument(pointerArgIndex),
              getDiscreteMaskLowerArgName(pointerArgIndex)))
    return true;
  // The lower/upper names are attached to the inserted arguments themselves,
  // not to the original pointer argument.  Scan once because an existing
  // contract can be carried by modules that have already been transformed.
  for (BlockArgument argument : function.getArguments()) {
    auto location = dyn_cast<NameLoc>(argument.getLoc());
    if (!location)
      continue;
    StringRef name = location.getName().getValue();
    if (name.starts_with(kDiscreteMaskLowerArgPrefix))
      return true;
  }
  return false;
}

struct AllocationBoundsContract {
  unsigned pointerArgCount = 0;
  unsigned insertedAt = 0;
  SmallVector<unsigned> pointerArgIndices;
  SmallVector<std::string> hiddenNames;
};

static void writeContract(ModuleOp module,
                          const AllocationBoundsContract &contract) {
  if (contract.pointerArgCount == 0)
    return;

  std::string json;
  llvm::raw_string_ostream stream(json);
  stream << "{\"version\":1,\"extent_source\":\"runtime_storage\","
         << "\"unknown_lower\":" << kDiscreteMaskUnknownLower
         << ",\"unknown_upper\":" << kDiscreteMaskUnknownUpper
         << ",\"pointer_arg_count\":" << contract.pointerArgCount
         << ",\"insert_index\":" << contract.insertedAt
         << ",\"hidden_argument_order\":[";
  for (auto [index, name] : llvm::enumerate(contract.hiddenNames)) {
    if (index)
      stream << ",";
    stream << "\"" << name << "\"";
  }
  stream << "],\"hidden_argument_types\":[";
  for (unsigned index = 0; index < contract.hiddenNames.size(); ++index) {
    if (index)
      stream << ",";
    stream << "\"i64\"";
  }
  stream << "],\"pointer_arg_indices\":[";
  for (auto [index, argIndex] : llvm::enumerate(contract.pointerArgIndices)) {
    if (index)
      stream << ",";
    stream << argIndex;
  }
  stream << "]}";
  stream.flush();
  module->setAttr(kDiscreteMaskAllocationBoundsAttr,
                  StringAttr::get(module.getContext(), json));
}

static LogicalResult addBoundsToEntry(triton::FuncOp function,
                                      AllocationBoundsContract &contract) {
  if (!hasMaskedLoad(function))
    return success();

  SmallVector<unsigned> pointerArgs;
  for (auto [index, argument] : llvm::enumerate(function.getArguments())) {
    if (isa<triton::PointerType>(argument.getType()))
      pointerArgs.push_back(index);
  }
  if (pointerArgs.empty() || hasAllocationBoundsArgs(function, pointerArgs[0]))
    return success();

  unsigned insertAt = function.getNumArguments();
  if (hasProgramGridHiddenArgs(function))
    insertAt -= 2;

  SmallVector<DictionaryAttr> originalArgAttrs;
  const bool hasArgAttrs = static_cast<bool>(function.getAllArgAttrs());
  if (hasArgAttrs) {
    function.getAllArgAttrs(originalArgAttrs);
    if (originalArgAttrs.size() != function.getNumArguments())
      return function.emitError("argument attribute count does not match "
                                "tt.func signature");
  }

  MLIRContext *context = function.getContext();
  Type i64Type = IntegerType::get(context, 64);
  DictionaryAttr hiddenAttrs =
      hasArgAttrs ? DictionaryAttr::get(context) : DictionaryAttr();

  SmallVector<DictionaryAttr> newArgAttrs;
  if (hasArgAttrs)
    newArgAttrs.append(originalArgAttrs.begin(),
                       originalArgAttrs.begin() + insertAt);

  unsigned cursor = insertAt;
  for (unsigned pointerArgIndex : pointerArgs) {
    std::string lowerName = getDiscreteMaskLowerArgName(pointerArgIndex);
    std::string upperName = getDiscreteMaskUpperArgName(pointerArgIndex);
    if (failed(function.insertArgument(
            cursor, i64Type, hiddenAttrs,
            NameLoc::get(StringAttr::get(context, lowerName),
                         function.getLoc())))
        || failed(function.insertArgument(
            cursor + 1, i64Type, hiddenAttrs,
            NameLoc::get(StringAttr::get(context, upperName),
                         function.getLoc()))))
      return function.emitError(
          "failed to insert discrete-mask allocation bounds arguments");
    cursor += 2;
    if (hasArgAttrs) {
      newArgAttrs.push_back(hiddenAttrs);
      newArgAttrs.push_back(hiddenAttrs);
    }
    contract.pointerArgIndices.push_back(pointerArgIndex);
    contract.hiddenNames.push_back(std::move(lowerName));
    contract.hiddenNames.push_back(std::move(upperName));
  }

  if (hasArgAttrs) {
    newArgAttrs.append(originalArgAttrs.begin() + insertAt,
                       originalArgAttrs.end());
    function.setAllArgAttrs(newArgAttrs);
  } else {
    function->removeAttr("arg_attrs");
  }

  contract.pointerArgCount += pointerArgs.size();
  contract.insertedAt = insertAt;
  return success();
}

class DiscreteMaskAllocationBoundsPass
    : public triton::impl::DiscreteMaskAllocationBoundsBase<
          DiscreteMaskAllocationBoundsPass> {
public:
  void runOnOperation() override {
    ModuleOp module = getOperation();
    triton::FuncOp entry;
    for (triton::FuncOp function : module.getOps<triton::FuncOp>()) {
      if (!function.isPublic() || function.isDeclaration())
        continue;
      if (entry) {
        module.emitError("discrete-mask-allocation-bounds requires exactly one "
                         "public tt.func");
        signalPassFailure();
        return;
      }
      entry = function;
    }
    if (!entry)
      return;

    AllocationBoundsContract contract;
    if (failed(addBoundsToEntry(entry, contract))) {
      signalPassFailure();
      return;
    }
    writeContract(module, contract);
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, triton::TritonDialect>();
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createDiscreteMaskAllocationBoundsPass() {
  return std::make_unique<DiscreteMaskAllocationBoundsPass>();
}
