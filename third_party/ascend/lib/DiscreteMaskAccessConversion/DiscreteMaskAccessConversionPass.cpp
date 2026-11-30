/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

#include "Utils/Utils.h"
#include "ascend/include/DiscreteMaskAccessConversion/DiscreteMaskAllocationBounds.h"
#include "ascend/include/DiscreteMaskAccessConversion/Passes.h"

#include "TritonControlFlowOpt/ControlFlowRewrite.h"
#include "ascend/include/TritonToLinalg/LoadStoreConverter.h"
#include "ascend/include/TritonToLinalg/MaskAnalysis.h"
#include "ascend/include/TritonToStructured/MemOpConverter.h"
#include "ascend/include/TritonToUnstructure/OffsetAnalysis.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/LogicalResult.h"

#include <algorithm>
#include <functional>
#include <limits>

namespace mlir {
namespace triton {
#define GEN_PASS_DEF_DISCRETEMASKACCESSCONVERSION
#include "ascend/include/DiscreteMaskAccessConversion/Passes.h.inc"
} // namespace triton
} // namespace mlir

#define DEBUG_TYPE "discrete-mask-access-conversion"

using namespace mlir;
using namespace hivm;

// File-scope flags set by DiscreteMaskAccessConversionPass::runOnOperation()
// before pattern application, so that OpRewritePattern subclasses can read
// them.
static bool compileOn91095Flag = false;
static triton::ascend::CompileMode compileModeFlag =
    triton::ascend::CompileMode::Simd;
static bool useSyncBlockLockFlag = true;
static bool allowUnsafeDiscreteMaskFallbackFlag = false;

static constexpr const char *kDiscreteMaskLoweringFailedAttr =
    "DiscreteMaskLoweringFailed";
static constexpr const char *kSafeFullAccessAttr = "safe_full_access";

// Mark the op and report success so the greedy driver keeps the attribute and
// stops re-matching the op.  The pass fails after pattern application if any
// such marker remains.
static void markDiscreteMaskLoweringFailure(Operation *op, StringRef reason) {
  op->setAttr(kDiscreteMaskLoweringFailedAttr,
              StringAttr::get(op->getContext(), reason));
}

// Largest tensor rank the per-lane scalar fallback can lower reliably.  The
// back end fails at run time on the deep scalar loop nest that a rank>5
// discrete mask generates, so those ranks keep the existing SIMD lowering.
static constexpr int64_t kPerLaneMaxRank = 5;
static constexpr int64_t kBlockTargetBytes = 256;
static constexpr int64_t kBlockMaxElements = 256;

static bool supportsPerLaneLowering(RankedTensorType type) {
  return type && type.getRank() <= kPerLaneMaxRank;
}

// Rank>5 pure discrete masks cannot use the guarded scalar fallback and keep
// the unguarded SIMD access.  Say so instead of silently accepting possible
// out-of-bounds accesses.
static void warnUnsafeRankFallback(Operation *op, RankedTensorType ptrType) {
  if (ptrType && ptrType.getRank() > kPerLaneMaxRank)
    op->emitWarning(
        "pure discrete mask with rank > 5 falls back to the unguarded SIMD "
        "access, which may touch masked-out addresses; use a rank <= 5 "
        "tensor mask to get the guarded per-lane lowering");
}

// Only signed comparisons against the same fixed, zero-based range are
// accepted. Preserve the original bound's integer semantics, including
// negative values; MaskState clamps the eventual access extent.
static OpFoldResult getPrefixBound(Value mask, Value range) {
  auto cmp = mask.getDefiningOp<arith::CmpIOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
      cmp.getLhs() != range)
    return {};
  if (auto splat = cmp.getRhs().getDefiningOp<triton::SplatOp>())
    return splat.getSrc();
  if (auto constant = cmp.getRhs().getDefiningOp<arith::ConstantOp>()) {
    auto dense = dyn_cast<DenseIntElementsAttr>(constant.getValue());
    if (dense && dense.isSplat())
      return IntegerAttr::get(dense.getElementType(),
                              dense.getSplatValue<APInt>());
  }
  return {};
}

// (lane < bound) & (lane < limit) == lane < min(bound, limit).
// Carry the exact scalar boundary instead of a tensor<i1>. This retains the
// history even when limits grow again, and lets the existing range lowering
// keep using subview/copy. Do not change CFO-owned descriptor signatures.
struct CanonicalizeLoopPrefixMask : OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rewriter) const override {
    if (loop->hasAttr(triton::controlflow::kPointerDescriptorBoundaryAttr))
      return failure();

    std::optional<unsigned> maskSlot;
    for (auto [slot, init] : llvm::enumerate(loop.getInitArgs())) {
      auto type = dyn_cast<RankedTensorType>(init.getType());
      if (!type || !type.getElementType().isInteger(1))
        continue;
      if (maskSlot || type.getRank() != 1 || !type.hasStaticShape())
        return failure();
      maskSlot = slot;
    }
    if (!maskSlot)
      return failure();

    unsigned slot = *maskSlot;
    auto iterMask = loop.getRegionIterArgs()[slot];
    auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    auto update = yield.getOperand(slot).getDefiningOp<arith::AndIOp>();
    if (!update || update->getBlock() != loop.getBody())
      return failure();
    Value condition;
    if (update.getLhs() == iterMask)
      condition = update.getRhs();
    else if (update.getRhs() == iterMask)
      condition = update.getLhs();
    else
      return failure();

    auto cmp = condition.getDefiningOp<arith::CmpIOp>();
    if (!cmp)
      return failure();
    auto range = cmp.getLhs().getDefiningOp<triton::MakeRangeOp>();
    auto maskType = cast<RankedTensorType>(iterMask.getType());
    if (!range || range.getStart() != 0 || range.getEnd() <= 0 ||
        range.getEnd() != maskType.getDimSize(0) ||
        !loop.isDefinedOutsideOfLoop(range.getResult()))
      return failure();
    OpFoldResult limit = getPrefixBound(condition, range);
    if (!limit)
      return failure();

    Value init = loop.getInitArgs()[slot];
    OpFoldResult initialBound = getPrefixBound(init, range);
    if (!initialBound) {
      auto constant = init.getDefiningOp<arith::ConstantOp>();
      auto dense = constant
                       ? dyn_cast<DenseIntElementsAttr>(constant.getValue())
                       : DenseIntElementsAttr();
      if (!dense || !dense.isSplat())
        return failure();
      initialBound = rewriter.getI32IntegerAttr(
          dense.getSplatValue<APInt>().isZero() ? 0 : range.getEnd());
    }

    IRMapping mapping;
    auto materializeBound = [&](OpFoldResult bound) -> Value {
      if (auto value = dyn_cast<Value>(bound))
        return mapping.lookupOrDefault(value);
      return rewriter.create<arith::ConstantOp>(
          loop.getLoc(), cast<IntegerAttr>(cast<Attribute>(bound)));
    };
    auto makeMask = [&](Value bound) -> Value {
      auto splat = rewriter.create<triton::SplatOp>(loop.getLoc(),
                                                    range.getType(), bound);
      return rewriter.create<arith::CmpIOp>(
          loop.getLoc(), arith::CmpIPredicate::slt, range.getResult(), splat);
    };

    SmallVector<Value> inits(loop.getInitArgs());
    inits[slot] = materializeBound(initialBound);
    auto newLoop = rewriter.create<scf::ForOp>(
        loop.getLoc(), loop.getLowerBound(), loop.getUpperBound(),
        loop.getStep(), inits);
    newLoop->setAttrs(loop->getAttrs());
    if (!newLoop.getBody()->empty())
      rewriter.eraseOp(newLoop.getBody()->getTerminator());
    rewriter.setInsertionPointToStart(newLoop.getBody());
    mapping.map(loop.getInductionVar(), newLoop.getInductionVar());
    for (auto [index, argument] : llvm::enumerate(loop.getRegionIterArgs())) {
      Value replacement = newLoop.getRegionIterArgs()[index];
      if (index == slot)
        replacement = makeMask(replacement);
      mapping.map(argument, replacement);
    }

    Value nextBound;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (&op == update.getOperation()) {
        nextBound = rewriter.create<arith::MinSIOp>(
            update.getLoc(), newLoop.getRegionIterArgs()[slot],
            materializeBound(limit));
        mapping.map(update.getResult(), makeMask(nextBound));
      } else {
        rewriter.clone(op, mapping);
      }
    }
    SmallVector<Value> yielded;
    for (auto [index, value] : llvm::enumerate(yield.getOperands()))
      yielded.push_back(index == slot ? nextBound
                                      : mapping.lookupOrDefault(value));
    rewriter.create<scf::YieldOp>(yield.getLoc(), yielded);

    rewriter.setInsertionPointAfter(newLoop);
    SmallVector<Value> results(newLoop.getResults());
    // Reconstruct the initial mask too when the loop executes zero times.
    results[slot] = makeMask(results[slot]);
    rewriter.replaceOp(loop, results);
    return success();
  }
};

static bool dependsOnLoopMask(Value mask) {
  if (!mask)
    return false;
  SmallVector<Value> worklist{mask};
  llvm::SmallPtrSet<Value, 16> visited;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (!visited.insert(value).second)
      continue;
    auto type = dyn_cast<RankedTensorType>(value.getType());
    bool isMask = type && type.getElementType().isInteger(1);
    if (auto argument = dyn_cast<BlockArgument>(value)) {
      if (isMask &&
          isa<LoopLikeOpInterface>(argument.getOwner()->getParentOp()))
        return true;
      continue;
    }
    Operation *producer = value.getDefiningOp();
    if (!producer)
      continue;
    if (isMask && isa<LoopLikeOpInterface>(producer))
      return true;
    llvm::append_range(worklist, producer->getOperands());
    // Follow captured masks through region results, e.g. scf.if yields.
    for (Region &region : producer->getRegions())
      for (Block &block : region)
        llvm::append_range(worklist, block.getTerminator()->getOperands());
  }
  return false;
}

static void markRuntimeLoopMasks(ModuleOp module) {
  module.walk([](Operation *op) {
    Value mask;
    if (auto load = dyn_cast<triton::LoadOp>(op))
      mask = load.getMask();
    else if (auto store = dyn_cast<triton::StoreOp>(op))
      mask = store.getMask();
    else if (auto atomic = dyn_cast<triton::AtomicRMWOp>(op))
      mask = atomic.getMask();
    if (!dependsOnLoopMask(mask))
      return;
    OpBuilder builder(op);
    MaskState state;
    if (succeeded(state.parse(mask, op->getLoc(), builder)))
      return;
    // Unknown loop masks must reach a lowering that consumes the actual mask.
    // In particular, do not use the SIMD full-load-and-select fallback.
    op->setAttr(ConverterUtils::runtimeLoopMaskAttrName, builder.getUnitAttr());
    op->setAttr(ConverterUtils::mixCompileDiscreteMaskAttrName,
                builder.getUnitAttr());
  });
}

static void markSyncBlockLockUnordered(Operation *op) {
  op->setAttr(hivm::SyncBlockLockUnorderedAttr::name,
              UnitAttr::get(op->getContext()));
}

static bool traceUserToTargetOp(Value val) {
  llvm::SmallVector<Value, 32> worklist;
  llvm::SmallPtrSet<Value, 32> visited;
  worklist.push_back(val);

  while (!worklist.empty()) {
    Value currVal = worklist.pop_back_val();
    if (!visited.insert(currVal).second)
      continue;

    for (Operation *user : currVal.getUsers()) {
      if (auto mulOp = dyn_cast<arith::MulIOp>(user)) {
        Value lhs = mulOp.getLhs();
        Value rhs = mulOp.getRhs();
        Value constVal;
        if (lhs.getDefiningOp<arith::ConstantOp>()) {
          constVal = lhs;
        } else if (rhs.getDefiningOp<arith::ConstantOp>()) {
          constVal = rhs;
        } else {
          continue;
        }

        auto constDef = constVal.getDefiningOp<arith::ConstantOp>();
        int64_t blockSize = 0;
        if (auto intAttr = mlir::dyn_cast<IntegerAttr>(constDef.getValue())) {
          blockSize = intAttr.getInt();
        }

        llvm::SmallVector<Value, 8> searchQueue;
        llvm::SmallPtrSet<Value, 8> searchVis;
        for (Value mulRes : mulOp->getResults()) {
          searchQueue.push_back(mulRes);
          searchVis.insert(mulRes);
        }

        bool findMatch = false;
        while (!searchQueue.empty()) {
          Value checkVal = searchQueue.pop_back_val();
          for (Operation *subUser : checkVal.getUsers()) {
            if (auto addOp = dyn_cast<arith::AddIOp>(subUser)) {
              Value otherOperand = (addOp.getLhs() == checkVal)
                                       ? addOp.getRhs()
                                       : addOp.getLhs();

              Value curSrc = otherOperand;
              bool hitRange = false;
              int depth = 0;
              while (curSrc.getDefiningOp() && depth < 5) {
                Operation *defOp = curSrc.getDefiningOp();
                if (auto rangeOp = dyn_cast<triton::MakeRangeOp>(defOp)) {
                  if (rangeOp.getEnd() == blockSize) {
                    hitRange = true;
                    break;
                  }
                }

                if (isa<arith::ExtSIOp, triton::SplatOp, triton::ExpandDimsOp,
                        triton::BroadcastOp>(defOp)) {
                  curSrc = defOp->getOperand(0);
                  depth++;
                  continue;
                }
                break;
              }
              if (hitRange) {
                findMatch = true;
                break;
              }
            }
            if (isa<arith::ExtSIOp, triton::SplatOp, triton::ExpandDimsOp,
                    triton::BroadcastOp>(subUser)) {
              for (Value subRes : subUser->getResults()) {
                if (!searchVis.count(subRes)) {
                  searchVis.insert(subRes);
                  searchQueue.push_back(subRes);
                }
              }
            }
          }
          if (findMatch)
            break;
        }
        if (findMatch) {
          return true;
        }

        for (Value mulRes : mulOp->getResults()) {
          worklist.push_back(mulRes);
        }
      }

      if (isa<arith::ExtSIOp, triton::SplatOp, triton::ExpandDimsOp,
              triton::BroadcastOp>(user)) {
        for (Value res : user->getResults()) {
          worklist.push_back(res);
        }
      }
    }
  }
  return false;
}

static bool checkAllProgramIdNonOverlap(ModuleOp module) {
  bool allNonOverlap = true;
  module.walk([&](triton::GetProgramIdOp pidOp) {
    if (!traceUserToTargetOp(pidOp.getResult())) {
      allNonOverlap = false;
    }
  });
  return allNonOverlap;
}

LogicalResult isDiscreteMask(Operation *op, Value mask,
                             PatternRewriter &rewriter) {
  if (!mask || op->hasAttr(ConverterUtils::mixCompileDiscreteMaskAttrName)) {
    return failure();
  }

  MaskState mstate;
  auto isContMask = mstate.parse(mask, op->getLoc(), rewriter);
  if (!isContMask.failed()) {
    mstate.eraseInsertedOps(op, rewriter);
    return failure();
  }
  return success();
}

// Recursively collect all leaf operands of a nested arith::AndIOp tree.
// This function also normalizes masks by distributing broadcast over andi
//   broadcast(andi(a, b)) = andi(broadcast(a), broadcast(b))
// so that inner AND operands nested inside a broadcast are still reachable.
static void collectAndLeaves(Value mask, SmallVectorImpl<Value> &leaves,
                             Location loc, PatternRewriter &rewriter) {
  if (auto andOp = mask.getDefiningOp<arith::AndIOp>()) {
    collectAndLeaves(andOp.getLhs(), leaves, loc, rewriter);
    collectAndLeaves(andOp.getRhs(), leaves, loc, rewriter);
  } else if (auto broadcastOp = mask.getDefiningOp<triton::BroadcastOp>()) {
    // Distribute broadcast over andi so we can inspect each factor separately.
    if (auto innerAnd = broadcastOp.getSrc().getDefiningOp<arith::AndIOp>()) {
      Type dstType = mask.getType();
      Value broadcastA =
          rewriter.create<triton::BroadcastOp>(loc, dstType, innerAnd.getLhs())
              .getResult();
      Value broadcastB =
          rewriter.create<triton::BroadcastOp>(loc, dstType, innerAnd.getRhs())
              .getResult();
      collectAndLeaves(broadcastA, leaves, loc, rewriter);
      collectAndLeaves(broadcastB, leaves, loc, rewriter);
    } else {
      leaves.push_back(mask);
    }
  } else {
    leaves.push_back(mask);
  }
}

struct MaskDecomposition {
  // AND of all leaves that MaskState::parse() can analyze as a rectangle mask.
  // nullptr when no such leaves exist.
  Value contMask;
  // AND of all leaves that MaskState::parse() cannot analyze
  // (discrete/runtime). nullptr when no such leaves exist.
  Value discMask;
};

// Decompose an AND-tree mask into its continuous and discrete leaf components
// so that we can use contMask to bound GM accesses while discMask still drives
// the per-element selection.
static MaskDecomposition decomposeAndMask(Operation *op, Value mask,
                                          const Location &loc,
                                          PatternRewriter &rewriter) {
  SmallVector<Value> leaves;
  collectAndLeaves(mask, leaves, loc, rewriter);

  SmallVector<Value> contLeaves;
  SmallVector<Value> discLeaves;

  for (Value leaf : leaves) {
    MaskState st;
    if (st.parse(leaf, loc, rewriter).succeeded()) {
      if (st.isMask())
        contLeaves.push_back(leaf);
      else
        discLeaves.push_back(leaf);
    } else {
      discLeaves.push_back(leaf);
    }
  }

  Value contMask = nullptr;
  for (Value v : contLeaves)
    contMask =
        contMask ? rewriter.create<arith::AndIOp>(loc, contMask, v).getResult()
                 : v;

  Value discMask = nullptr;
  for (Value v : discLeaves)
    discMask =
        discMask ? rewriter.create<arith::AndIOp>(loc, discMask, v).getResult()
                 : v;

  return {contMask, discMask};
}

static LogicalResult getStaticLaneBounds(RankedTensorType type, Location loc,
                                         PatternRewriter &rewriter,
                                         SmallVectorImpl<Value> &bounds) {
  if (!type.hasStaticShape())
    return failure();
  bounds.reserve(type.getRank());
  for (int64_t dim : type.getShape()) {
    if (ShapedType::isDynamic(dim) || dim < 0)
      return failure();
    bounds.push_back(rewriter.create<arith::ConstantIndexOp>(loc, dim));
  }
  return success();
}

// tensor.extract on an i1 mask tensor that comes from a region-based op (for
// example the scf.if that picks between two runtime masks) is miscompiled by
// the downstream scalar lowering: the extracted lane no longer matches the
// mask.  Re-materialize every mask through an elementwise extension so the
// extracted lane goes through a regular linalg op, and compare it back to zero.
static Value prepareLaneMaskTensor(Value mask, Location loc,
                                   OpBuilder &rewriter) {
  auto type = dyn_cast<RankedTensorType>(mask.getType());
  if (!type || !type.hasStaticShape() || !type.getElementType().isInteger(1))
    return mask;
  return rewriter.create<arith::ExtUIOp>(loc, type.clone(rewriter.getI8Type()),
                                         mask);
}

static Value extractLaneMask(Value mask, ArrayRef<Value> indices, Location loc,
                             OpBuilder &builder) {
  Value lane = builder.create<tensor::ExtractOp>(loc, mask, indices);
  if (lane.getType().isInteger(1))
    return lane;
  Value zero = builder.create<arith::ConstantOp>(
      loc, builder.getIntegerAttr(lane.getType(), 0));
  return builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, lane,
                                       zero);
}

// Validate the shape invariants shared by the per-lane load/store fallbacks.
static LogicalResult validatePerLaneMaskAndPtr(Operation *op, Value mask,
                                               Value ptr, Value value,
                                               RankedTensorType &ptrType,
                                               RankedTensorType &maskType) {
  ptrType = dyn_cast<RankedTensorType>(ptr.getType());
  maskType = dyn_cast<RankedTensorType>(mask.getType());
  if (!ptrType || !maskType)
    return failure();
  if (!ptrType.hasStaticShape() || !maskType.hasStaticShape())
    return failure();
  if (ptrType.getRank() != maskType.getRank() ||
      ptrType.getShape() != maskType.getShape())
    return failure();
  if (!maskType.getElementType().isInteger(1))
    return failure();
  if (value) {
    auto valueType = dyn_cast<RankedTensorType>(value.getType());
    if (!valueType || valueType.getShape() != ptrType.getShape())
      return failure();
  }
  return success();
}

struct ScalarPtrSource {
  Value base;
  Value offset;
};

// Recover a scalar base pointer plus a lane offset tensor.  A scalar
// tt.load/tt.store whose pointer is directly a tensor.extract cannot be
// lowered by TritonToUnstructure; keeping the addptr explicit lets the normal
// scalar-pointer pipeline consume the access.
static FailureOr<ScalarPtrSource>
getScalarPtrSource(Value ptr, Location loc, PatternRewriter &rewriter) {
  llvm::DenseMap<Value, PtrOffsetInfo> offsetMap;
  triton::parse(ptr, loc, rewriter, offsetMap);
  auto it = offsetMap.find(ptr);
  if (it == offsetMap.end())
    return failure();

  Value base = it->second.getPtr();
  Value offset = it->second.getOffset();
  if (!base || !offset)
    return failure();
  // A scalar access must have a scalar base pointer.  If the analysis can only
  // describe the pointer as a tensor (for example an indirect load of a
  // pointer tensor), let the caller fail closed: extracting the pointer from
  // that tensor is not a form TritonToUnstructure can lower as a scalar access.
  if (!isa<triton::PointerType>(base.getType()))
    return failure();
  auto offsetType = dyn_cast<RankedTensorType>(offset.getType());
  if (!offsetType || !offsetType.getElementType().isInteger())
    return failure();
  auto ptrTensorType = dyn_cast<RankedTensorType>(ptr.getType());
  if (!ptrTensorType || offsetType.getShape() != ptrTensorType.getShape())
    return failure();
  return ScalarPtrSource{base, offset};
}

static Value materializeScalarPtr(const ScalarPtrSource &source,
                                  ArrayRef<Value> indices, Location loc,
                                  OpBuilder &builder) {
  Value offset = builder.create<tensor::ExtractOp>(loc, source.offset, indices);
  return builder.create<triton::AddPtrOp>(loc, source.base.getType(),
                                          source.base, offset);
}

static int64_t getScalarTypeBitWidth(Type type) {
  if (auto integer = dyn_cast<IntegerType>(type))
    return integer.getWidth();
  if (auto floating = dyn_cast<FloatType>(type))
    return floating.getWidth();
  if (isa<triton::PointerType>(type))
    return 64;
  return 8;
}

static Value sliceBlock(Value source, RankedTensorType sourceType,
                        int64_t blockStart, int64_t blockSize, Location loc,
                        OpBuilder &builder);

// Only pointer-preserving casts are transparent for allocation bounds.  In
// particular, do not walk through a scalar addptr: some of its offset would
// then be missing from the range checked by the guard.
static Value getPointerRootValue(Value ptr) {
  if (!ptr)
    return {};
  if (isa<BlockArgument>(ptr) && isa<triton::PointerType>(ptr.getType()))
    return ptr;
  if (auto bitcast = ptr.getDefiningOp<triton::BitcastOp>())
    return getPointerRootValue(bitcast.getSrc());
  if (auto cast = ptr.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (cast.getInputs().size() == 1 &&
        isa<triton::PointerType>(cast.getInputs().front().getType()))
      return getPointerRootValue(cast.getInputs().front());
  }
  return {};
}

static FailureOr<std::pair<Value, Value>>
getAllocationBoundsArgs(Value base, Operation *accessOp) {
  Value root = getPointerRootValue(base);
  if (!root)
    return failure();
  BlockArgument argument = dyn_cast<BlockArgument>(root);
  auto function = accessOp->getParentOfType<triton::FuncOp>();
  if (!argument || !function || argument.getOwner() != &function.getBody().front())
    return failure();

  unsigned pointerArgIndex = argument.getArgNumber();
  Value lower;
  Value upper;
  for (BlockArgument candidate : function.getArguments()) {
    auto location = dyn_cast<NameLoc>(candidate.getLoc());
    auto integerType = dyn_cast<IntegerType>(candidate.getType());
    if (!location || !integerType || integerType.getWidth() != 64)
      continue;
    StringRef name = location.getName().getValue();
    if (name == getDiscreteMaskLowerArgName(pointerArgIndex))
      lower = candidate;
    else if (name == getDiscreteMaskUpperArgName(pointerArgIndex))
      upper = candidate;
  }
  if (!lower || !upper)
    return failure();
  return std::make_pair(lower, upper);
}

static Value reduceOffsetRange(Value values, bool wantMax, Location loc,
                               OpBuilder &builder) {
  auto valuesType = dyn_cast<RankedTensorType>(values.getType());
  if (!valuesType || valuesType.getRank() == 0)
    return {};
  Type i64Type = builder.getI64Type();
  Value current = builder.create<arith::ExtSIOp>(
      loc, valuesType.clone(i64Type), values);
  auto currentType = dyn_cast<RankedTensorType>(current.getType());
  if (!currentType)
    return {};
  for (int64_t axis = currentType.getRank() - 1; axis >= 0; --axis) {
    auto reduce =
        builder.create<triton::ReduceOp>(loc, ValueRange{current}, axis);
    {
      OpBuilder::InsertionGuard guard(builder);
      Block *combine = builder.createBlock(&reduce.getCombineOp());
      SmallVector<Type> argumentTypes(2, i64Type);
      SmallVector<Location> argumentLocations(2, loc);
      combine->addArguments(argumentTypes, argumentLocations);
      builder.setInsertionPointToStart(combine);
      Value reduced =
          wantMax ? builder
                        .create<arith::MaxSIOp>(loc, combine->getArgument(0),
                                                combine->getArgument(1))
                        .getResult()
                  : builder
                        .create<arith::MinSIOp>(loc, combine->getArgument(0),
                                                combine->getArgument(1))
                        .getResult();
      builder.create<triton::ReduceReturnOp>(loc, reduced);
    }
    builder.setInsertionPointAfter(reduce);
    current = reduce->getResult(0);
    currentType = dyn_cast<RankedTensorType>(current.getType());
    if (!currentType || currentType.getRank() == 0)
      break;
  }
  return current;
}

static int64_t getPointerAccessBytes(RankedTensorType ptrType) {
  auto pointerType = dyn_cast<triton::PointerType>(ptrType.getElementType());
  if (!pointerType)
    return 0;
  return std::max<int64_t>(
      1, (getScalarTypeBitWidth(pointerType.getPointeeType()) + 7) / 8);
}

static FailureOr<Value> buildAllocationRangeGuard(
    Value base, Value offset, RankedTensorType offsetType, bool useBlock,
    int64_t blockStart, int64_t blockSize, int64_t accessBytes, Location loc,
    OpBuilder &builder, Operation *accessOp) {
  if (accessBytes <= 0)
    return failure();
  FailureOr<std::pair<Value, Value>> bounds =
      getAllocationBoundsArgs(base, accessOp);
  if (failed(bounds))
    return failure();

  Value rangeOffset = offset;
  if (useBlock)
    rangeOffset = sliceBlock(offset, offsetType, blockStart, blockSize, loc,
                             builder);
  Value minOffset = reduceOffsetRange(rangeOffset, false, loc, builder);
  Value maxOffset = reduceOffsetRange(rangeOffset, true, loc, builder);
  if (!minOffset || !maxOffset)
    return failure();

  Type i64Type = builder.getI64Type();
  Value elementBytes =
      builder.create<arith::ConstantIntOp>(loc, accessBytes, 64);
  Value minByte =
      builder.create<arith::MulIOp>(loc, minOffset, elementBytes);
  Value maxByte =
      builder.create<arith::MulIOp>(loc, maxOffset, elementBytes);
  Value accessSize =
      builder.create<arith::ConstantIntOp>(loc, accessBytes, 64);
  Value accessEnd = builder.create<arith::AddIOp>(loc, maxByte, accessSize);

  Value validInterval = builder.create<arith::CmpIOp>(
      loc, arith::CmpIPredicate::sle, bounds->first, bounds->second);
  Value lowerOk = builder.create<arith::CmpIOp>(
      loc, arith::CmpIPredicate::sge, minByte, bounds->first);
  Value upperOk = builder.create<arith::CmpIOp>(
      loc, arith::CmpIPredicate::sle, accessEnd, bounds->second);
  Value inBounds =
      builder.create<arith::AndIOp>(loc, lowerOk, upperOk);
  return builder.create<arith::AndIOp>(loc, validInterval, inBounds)
      .getResult();
}

// The guard covers every lane in the selected range, including lanes for which
// the mask is false.  A false/unknown storage interval (lower > upper) makes
// the guard false before comparing addresses.
static FailureOr<Value>
buildWholeTileAllocationGuard(triton::LoadOp op,
                              const ScalarPtrSource &ptrSource,
                              RankedTensorType ptrType, Location loc,
                              OpBuilder &builder) {
  if (op.getIsVolatile())
    return failure();
  auto offsetType = dyn_cast<RankedTensorType>(ptrSource.offset.getType());
  if (!offsetType)
    return failure();
  return buildAllocationRangeGuard(
      ptrSource.base, ptrSource.offset, offsetType, /*useBlock=*/false, 0, 0,
      getPointerAccessBytes(ptrType), loc, builder, op);
}

static FailureOr<Value> buildBlockAllocationGuard(
    triton::LoadOp op, const ScalarPtrSource &ptrSource,
    RankedTensorType ptrType, int64_t blockStart, int64_t blockSize,
    Location loc, OpBuilder &builder) {
  if (op.getIsVolatile())
    return failure();
  auto offsetType = dyn_cast<RankedTensorType>(ptrSource.offset.getType());
  if (!offsetType)
    return failure();
  return buildAllocationRangeGuard(ptrSource.base, ptrSource.offset, offsetType,
                                   /*useBlock=*/true, blockStart, blockSize,
                                   getPointerAccessBytes(ptrType), loc, builder,
                                   op);
}

static int64_t getBlockElementCount(RankedTensorType ptrType,
                                    int64_t lastDim) {
  auto pointerType = dyn_cast<triton::PointerType>(ptrType.getElementType());
  if (!pointerType)
    return 0;
  int64_t elementBytes = std::max<int64_t>(
      1, (getScalarTypeBitWidth(pointerType.getPointeeType()) + 7) / 8);
  int64_t elements = std::max<int64_t>(1, kBlockTargetBytes / elementBytes);
  elements = std::min(elements, kBlockMaxElements);
  return std::min(elements, lastDim);
}

static Value sliceBlock(Value source, RankedTensorType sourceType,
                        int64_t blockStart, int64_t blockSize, Location loc,
                        OpBuilder &builder) {
  int64_t rank = sourceType.getRank();
  SmallVector<OpFoldResult> offsets;
  SmallVector<OpFoldResult> sizes;
  SmallVector<OpFoldResult> strides;
  offsets.reserve(rank);
  sizes.reserve(rank);
  strides.reserve(rank);
  for (int64_t dim = 0; dim < rank; ++dim) {
    bool last = dim == rank - 1;
    offsets.push_back(builder.getIndexAttr(last ? blockStart : 0));
    sizes.push_back(builder.getIndexAttr(last ? blockSize
                                              : sourceType.getDimSize(dim)));
    strides.push_back(builder.getIndexAttr(1));
  }
  return builder.create<tensor::ExtractSliceOp>(loc, source, offsets, sizes,
                                                strides);
}

// TritonToLinalg does not preserve lanes when the pointer operand of a tt.load
// or tt.store is a tensor.extract_slice: it lowers that slice to a single
// scalar address and broadcasts the result. Rebuild the block pointer from the
// scalar base plus the sliced *offset* tensor so downstream sees a regular
// splat + addptr pointer tensor.
static Value buildBlockPtr(const ScalarPtrSource &ptrSource,
                           RankedTensorType ptrType, int64_t blockStart,
                           int64_t blockSize, Location loc, OpBuilder &builder) {
  auto offsetType = cast<RankedTensorType>(ptrSource.offset.getType());
  Value blockOffset = sliceBlock(ptrSource.offset, offsetType, blockStart,
                                 blockSize, loc, builder);
  auto blockOffsetType = cast<RankedTensorType>(blockOffset.getType());
  auto blockPtrType = RankedTensorType::get(
      blockOffsetType.getShape(), ptrType.getElementType(),
      blockOffsetType.getEncoding());
  Value base =
      builder.create<triton::SplatOp>(loc, blockPtrType, ptrSource.base);
  return builder.create<triton::AddPtrOp>(loc, blockPtrType, base, blockOffset);
}

static Value insertBlock(Value destination, RankedTensorType destinationType,
                         Value block, int64_t blockStart, Location loc,
                         OpBuilder &builder) {
  auto blockType = cast<RankedTensorType>(block.getType());
  int64_t rank = destinationType.getRank();
  SmallVector<OpFoldResult> offsets;
  SmallVector<OpFoldResult> sizes;
  SmallVector<OpFoldResult> strides;
  offsets.reserve(rank);
  sizes.reserve(rank);
  strides.reserve(rank);
  for (int64_t dim = 0; dim < rank; ++dim) {
    bool last = dim == rank - 1;
    offsets.push_back(builder.getIndexAttr(last ? blockStart : 0));
    sizes.push_back(builder.getIndexAttr(blockType.getDimSize(dim)));
    strides.push_back(builder.getIndexAttr(1));
  }
  return builder.create<tensor::InsertSliceOp>(loc, block, destination,
                                               offsets, sizes, strides);
}

static Value buildBlockFill(Value other, RankedTensorType otherType,
                            RankedTensorType blockType, int64_t blockStart,
                            int64_t blockSize, Location loc,
                            OpBuilder &builder) {
  if (other && otherType)
    return sliceBlock(other, otherType, blockStart, blockSize, loc, builder);
  Value scalar = other;
  if (!scalar) {
    scalar = builder.create<arith::ConstantOp>(
        loc, builder.getZeroAttr(blockType.getElementType()));
  }
  return builder.create<triton::SplatOp>(loc, blockType, scalar);
}

static Value buildBlockMaskSum(Value maskBlock, Location loc,
                               OpBuilder &builder) {
  auto maskType = cast<RankedTensorType>(maskBlock.getType());
  Type i32Type = builder.getI32Type();
  Value current = builder.create<arith::ExtUIOp>(
      loc, maskType.clone(i32Type), maskBlock);
  for (int64_t axis = maskType.getRank() - 1; axis >= 0; --axis) {
    auto reduce = builder.create<triton::ReduceOp>(
        loc, ValueRange{current}, static_cast<int>(axis));
    {
      OpBuilder::InsertionGuard guard(builder);
      Block *combine = builder.createBlock(&reduce.getCombineOp());
      SmallVector<Type> argumentTypes(2, i32Type);
      SmallVector<Location> argumentLocations(2, loc);
      combine->addArguments(argumentTypes, argumentLocations);
      builder.setInsertionPointToStart(combine);
      Value sum = builder.create<arith::AddIOp>(
          loc, combine->getArgument(0), combine->getArgument(1));
      builder.create<triton::ReduceReturnOp>(loc, sum);
    }
    builder.setInsertionPointAfter(reduce);
    current = reduce->getResult(0);
  }
  return current;
}

static std::pair<Value, Value> buildBlockMaskState(
    Value maskBlock, int64_t elementCount, Location loc, OpBuilder &builder) {
  Value sum = buildBlockMaskSum(maskBlock, loc, builder);
  Value zero = builder.create<arith::ConstantOp>(
      loc, builder.getI32IntegerAttr(0));
  Value count = builder.create<arith::ConstantOp>(
      loc, builder.getI32IntegerAttr(elementCount));
  Value anyTrue = builder.create<arith::CmpIOp>(
      loc, arith::CmpIPredicate::ne, sum, zero);
  Value allTrue = builder.create<arith::CmpIOp>(
      loc, arith::CmpIPredicate::eq, sum, count);
  return {allTrue, anyTrue};
}

static Value buildLaneLoadBlock(Value mask, const ScalarPtrSource &ptrSource,
                                Value other, Value otherZero,
                                RankedTensorType blockType,
                                int64_t blockStart,
                                triton::CacheModifier cache,
                                triton::EvictionPolicy evict, bool isVolatile,
                                Location loc, OpBuilder &builder) {
  Type elementType = blockType.getElementType();
  Value result =
      builder.create<tensor::EmptyOp>(loc, blockType.getShape(), elementType);
  Value zeroIndex = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value oneIndex = builder.create<arith::ConstantIndexOp>(loc, 1);
  Value blockStartIndex =
      builder.create<arith::ConstantIndexOp>(loc, blockStart);
  int64_t rank = blockType.getRank();

  auto getOtherAt = [&](ArrayRef<Value> globalIndices) -> Value {
    if (other && isa<RankedTensorType>(other.getType()))
      return builder.create<tensor::ExtractOp>(loc, other, globalIndices);
    return other ? other : otherZero;
  };

  std::function<Value(unsigned, ArrayRef<Value>, Value)> build =
      [&](unsigned dim, ArrayRef<Value> indices, Value iterArg) -> Value {
    if (dim == static_cast<unsigned>(rank)) {
      SmallVector<Value> globalIndices(indices.begin(), indices.end());
      globalIndices.back() = builder.create<arith::AddIOp>(
          loc, blockStartIndex, globalIndices.back());
      Value laneMask = extractLaneMask(mask, globalIndices, loc, builder);
      Value lanePtr =
          materializeScalarPtr(ptrSource, globalIndices, loc, builder);
      Value laneOther = getOtherAt(globalIndices);
      auto guarded = builder.create<scf::IfOp>(
          loc, laneMask,
          [&](OpBuilder &nested, Location ifLoc) {
            auto load = nested.create<triton::LoadOp>(ifLoc, lanePtr, cache,
                                                      evict, isVolatile);
            nested.create<scf::YieldOp>(ifLoc, load.getResult());
          },
          [&](OpBuilder &nested, Location ifLoc) {
            nested.create<scf::YieldOp>(ifLoc, laneOther);
          });
      return builder.create<tensor::InsertOp>(loc, guarded.getResult(0),
                                              iterArg, indices);
    }

    auto loop = builder.create<scf::ForOp>(
        loc, zeroIndex, builder.create<arith::ConstantIndexOp>(
                            loc, blockType.getDimSize(dim)),
        oneIndex, ValueRange{iterArg});
    if (loop.getBody()->mightHaveTerminator())
      loop.getBody()->getTerminator()->erase();
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(loop.getBody());
    SmallVector<Value> nextIndices(indices.begin(), indices.end());
    nextIndices.push_back(loop.getInductionVar());
    Value next = build(dim + 1, nextIndices, loop.getRegionIterArg(0));
    builder.create<scf::YieldOp>(loc, next);
    return loop.getResult(0);
  };

  return build(0, {}, result);
}

static void buildLaneStoreBlock(Value mask, const ScalarPtrSource &ptrSource,
                                Value value, RankedTensorType blockType,
                                int64_t blockStart,
                                triton::CacheModifier cache,
                                triton::EvictionPolicy evict, Location loc,
                                OpBuilder &builder) {
  int64_t rank = blockType.getRank();
  Value zeroIndex = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value oneIndex = builder.create<arith::ConstantIndexOp>(loc, 1);
  Value blockStartIndex =
      builder.create<arith::ConstantIndexOp>(loc, blockStart);

  std::function<void(unsigned, ArrayRef<Value>)> build =
      [&](unsigned dim, ArrayRef<Value> indices) {
        if (dim == static_cast<unsigned>(rank)) {
          SmallVector<Value> globalIndices(indices.begin(), indices.end());
          globalIndices.back() = builder.create<arith::AddIOp>(
              loc, blockStartIndex, globalIndices.back());
          Value laneMask = extractLaneMask(mask, globalIndices, loc, builder);
          Value lanePtr =
              materializeScalarPtr(ptrSource, globalIndices, loc, builder);
          Value laneValue =
              builder.create<tensor::ExtractOp>(loc, value, globalIndices);
          builder.create<scf::IfOp>(
              loc, laneMask,
              [&](OpBuilder &nested, Location ifLoc) {
                nested.create<triton::StoreOp>(ifLoc, lanePtr, laneValue,
                                               cache, evict);
                nested.create<scf::YieldOp>(ifLoc);
              },
              [&](OpBuilder &nested, Location ifLoc) {
                nested.create<scf::YieldOp>(ifLoc);
              });
          return;
        }

        auto loop = builder.create<scf::ForOp>(
            loc, zeroIndex,
            builder.create<arith::ConstantIndexOp>(loc,
                                                   blockType.getDimSize(dim)),
            oneIndex);
        if (loop.getBody()->mightHaveTerminator())
          loop.getBody()->getTerminator()->erase();
        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToStart(loop.getBody());
        SmallVector<Value> nextIndices(indices.begin(), indices.end());
        nextIndices.push_back(loop.getInductionVar());
        build(dim + 1, nextIndices);
        builder.create<scf::YieldOp>(loc);
      };

  build(0, {});
}

static Value buildBlockLoad(triton::LoadOp op, RankedTensorType ptrType,
                            Value mask, const ScalarPtrSource &ptrSource,
                            Value other, RankedTensorType otherType,
                            RankedTensorType resultType, int64_t blockStart,
                            int64_t blockSize, Location loc,
                            OpBuilder &builder) {
  const triton::CacheModifier cache = op.getCache();
  const triton::EvictionPolicy evict = op.getEvict();
  const bool isVolatile = op.getIsVolatile();
  Value ptrBlock = buildBlockPtr(ptrSource, ptrType, blockStart, blockSize, loc,
                                 builder);
  auto ptrBlockType = cast<RankedTensorType>(ptrBlock.getType());
  auto blockType = ptrBlockType.clone(resultType.getElementType());
  auto maskType = cast<RankedTensorType>(mask.getType());
  Value maskBlock = sliceBlock(mask, maskType, blockStart, blockSize, loc, builder);
  auto maskBlockType = cast<RankedTensorType>(maskBlock.getType());
  int64_t elementCount = 1;
  for (int64_t dim : blockType.getShape())
    elementCount *= dim;
  auto maskState =
      buildBlockMaskState(maskBlock, elementCount, loc, builder);
  Value allTrue = maskState.first;
  Value anyTrue = maskState.second;
  Value otherZero = builder.create<arith::ConstantOp>(
      loc, builder.getZeroAttr(resultType.getElementType()));
  Value otherBlock = buildBlockFill(other, otherType, blockType, blockStart,
                                    blockSize, loc, builder);

  return builder
      .create<scf::IfOp>(
          loc, allTrue,
          [&](OpBuilder &nested, Location ifLoc) {
            Value loaded = nested.create<triton::LoadOp>(
                ifLoc, ptrBlock, cache, evict, isVolatile);
            nested.create<scf::YieldOp>(ifLoc, loaded);
          },
          [&](OpBuilder &nested, Location ifLoc) {
            auto mixed = nested.create<scf::IfOp>(
                loc, anyTrue,
                [&](OpBuilder &inner, Location innerLoc) {
                  FailureOr<Value> guard = buildBlockAllocationGuard(
                      op, ptrSource, ptrType, blockStart, blockSize, innerLoc,
                      inner);
                  if (failed(guard)) {
                    Value loaded = buildLaneLoadBlock(
                        mask, ptrSource, other, otherZero, blockType,
                        blockStart, cache, evict, isVolatile, innerLoc, inner);
                    inner.create<scf::YieldOp>(innerLoc, loaded);
                    return;
                  }

                  auto guarded = inner.create<scf::IfOp>(
                      innerLoc, *guard,
                      [&](OpBuilder &safe, Location safeLoc) {
                        auto fullLoad = safe.create<triton::LoadOp>(
                            safeLoc, ptrBlock, cache, evict, false);
                        fullLoad->setAttr(
                            kSafeFullAccessAttr,
                            safe.getStringAttr("dynamic"));
                        Value selectMask = maskBlock;
                        if (!maskBlockType.getElementType().isInteger(1)) {
                          Value zero = safe.create<arith::ConstantOp>(
                              safeLoc, safe.getZeroAttr(maskBlockType));
                          selectMask = safe.create<arith::CmpIOp>(
                              safeLoc, arith::CmpIPredicate::ne, maskBlock,
                              zero);
                        }
                        Value selected = safe.create<arith::SelectOp>(
                            safeLoc, selectMask, fullLoad.getResult(),
                            otherBlock);
                        safe.create<scf::YieldOp>(safeLoc, selected);
                      },
                      [&](OpBuilder &unsafe, Location unsafeLoc) {
                        Value loaded = buildLaneLoadBlock(
                            mask, ptrSource, other, otherZero, blockType,
                            blockStart, cache, evict, isVolatile, unsafeLoc,
                            unsafe);
                        unsafe.create<scf::YieldOp>(unsafeLoc, loaded);
                      });
                  inner.create<scf::YieldOp>(innerLoc, guarded.getResult(0));
                },
                [&](OpBuilder &inner, Location innerLoc) {
                  inner.create<scf::YieldOp>(innerLoc, otherBlock);
                });
            nested.create<scf::YieldOp>(ifLoc, mixed.getResult(0));
          })
      .getResult(0);
}

static void buildBlockStore(RankedTensorType ptrType, Value mask,
                            const ScalarPtrSource &ptrSource, Value value,
                            RankedTensorType valueType, int64_t blockStart,
                            int64_t blockSize, triton::CacheModifier cache,
                            triton::EvictionPolicy evict, Location loc,
                            OpBuilder &builder) {
  Value ptrBlock = buildBlockPtr(ptrSource, ptrType, blockStart, blockSize, loc,
                                 builder);
  auto ptrBlockType = cast<RankedTensorType>(ptrBlock.getType());
  auto blockType = ptrBlockType.clone(valueType.getElementType());
  auto maskType = cast<RankedTensorType>(mask.getType());
  Value maskBlock = sliceBlock(mask, maskType, blockStart, blockSize, loc, builder);
  int64_t elementCount = 1;
  for (int64_t dim : blockType.getShape())
    elementCount *= dim;
  auto maskState =
      buildBlockMaskState(maskBlock, elementCount, loc, builder);
  Value allTrue = maskState.first;
  Value anyTrue = maskState.second;
  Value valueBlock =
      sliceBlock(value, valueType, blockStart, blockSize, loc, builder);

  builder.create<scf::IfOp>(
      loc, allTrue,
      [&](OpBuilder &nested, Location ifLoc) {
        nested.create<triton::StoreOp>(ifLoc, ptrBlock, valueBlock, cache,
                                       evict);
        nested.create<scf::YieldOp>(ifLoc);
      },
      [&](OpBuilder &nested, Location ifLoc) {
        nested.create<scf::IfOp>(
            loc, anyTrue,
            [&](OpBuilder &inner, Location innerLoc) {
              buildLaneStoreBlock(mask, ptrSource, value, blockType, blockStart,
                                  cache, evict, innerLoc, inner);
              inner.create<scf::YieldOp>(innerLoc);
            },
            [&](OpBuilder &inner, Location innerLoc) {
              inner.create<scf::YieldOp>(innerLoc);
            });
        nested.create<scf::YieldOp>(ifLoc);
      });
}

static Value buildBlockedLoadResult(triton::LoadOp op,
                                    RankedTensorType ptrType,
                                    const ScalarPtrSource &ptrSource,
                                    Value other, RankedTensorType otherType,
                                    RankedTensorType resultType,
                                    int64_t blockSize, int64_t lastDim,
                                    Location loc, OpBuilder &builder) {
  Value maskTensor = prepareLaneMaskTensor(op.getMask(), loc, builder);
  Value result = builder.create<tensor::EmptyOp>(
      loc, resultType.getShape(), resultType.getElementType());
  for (int64_t blockStart = 0; blockStart < lastDim;
       blockStart += blockSize) {
    int64_t currentSize = std::min(blockSize, lastDim - blockStart);
    Value block = buildBlockLoad(op, ptrType, maskTensor, ptrSource, other,
                                 otherType, resultType, blockStart, currentSize,
                                 loc, builder);
    result = insertBlock(result, resultType, block, blockStart, loc, builder);
  }
  return result;
}

static LogicalResult emitBlockedLoad(triton::LoadOp op,
                                     PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value mask = op.getMask();
  Value ptr = op.getPtr();
  Value other = op.getOther();
  RankedTensorType ptrType;
  RankedTensorType maskType;
  if (failed(
          validatePerLaneMaskAndPtr(op, mask, ptr, other, ptrType, maskType)))
    return failure();

  auto resultType = dyn_cast<RankedTensorType>(op.getType());
  if (!resultType || !resultType.hasStaticShape() ||
      resultType.getShape() != ptrType.getShape() || ptrType.getRank() == 0 ||
      ptrType.getRank() > kPerLaneMaxRank || !op.getBoundaryCheck().empty())
    return failure();

  FailureOr<ScalarPtrSource> ptrSource = getScalarPtrSource(ptr, loc, rewriter);
  if (failed(ptrSource))
    return failure();

  int64_t lastDim = ptrType.getDimSize(ptrType.getRank() - 1);
  int64_t blockSize = getBlockElementCount(ptrType, lastDim);
  if (blockSize <= 0)
    return failure();

  int64_t outerElements = 1;
  for (int64_t dim = 0; dim < maskType.getRank() - 1; ++dim)
    outerElements *= maskType.getDimSize(dim);
  if (outerElements > std::numeric_limits<int32_t>::max() / blockSize)
    return failure();
  // Keep the original masked select semantics for the true branch of the
  // whole-tile guard.  A missing other value is the element zero, matching the
  // legacy fallback.
  if (!other) {
    FailureOr<Value> constant = specializeTypelessValueToConstant(
        TypelessValue::Zero, ptr.getType(), loc, rewriter);
    if (failed(constant))
      return failure();
    other = *constant;
  }

  RankedTensorType otherType;
  if (isa<RankedTensorType>(other.getType()))
    otherType = cast<RankedTensorType>(other.getType());

  auto buildFallback = [&](OpBuilder &builder, Location fallbackLoc) -> Value {
    return buildBlockedLoadResult(op, ptrType, *ptrSource, other, otherType,
                                  resultType, blockSize, lastDim, fallbackLoc,
                                  builder);
  };

  FailureOr<Value> wholeTileGuard =
      buildWholeTileAllocationGuard(op, *ptrSource, ptrType, loc, rewriter);
  if (succeeded(wholeTileGuard)) {
    auto guarded = rewriter.create<scf::IfOp>(
        loc, *wholeTileGuard,
        [&](OpBuilder &nested, Location ifLoc) {
          auto fullLoad = nested.create<triton::LoadOp>(
              ifLoc, ptr, op.getCache(), op.getEvict(), false);
          fullLoad->setAttr(kSafeFullAccessAttr,
                            nested.getStringAttr("dynamic"));
          Value selected = nested.create<arith::SelectOp>(
              ifLoc, mask, fullLoad.getResult(), other);
          nested.create<scf::YieldOp>(ifLoc, selected);
        },
        [&](OpBuilder &nested, Location ifLoc) {
          nested.create<scf::YieldOp>(ifLoc, buildFallback(nested, ifLoc));
        });
    rewriter.replaceOp(op, guarded.getResult(0));
    return success();
  }

  rewriter.replaceOp(op, buildFallback(rewriter, loc));
  return success();
}

static LogicalResult emitBlockedStore(triton::StoreOp op,
                                      PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value mask = op.getMask();
  Value ptr = op.getPtr();
  Value value = op.getValue();
  RankedTensorType ptrType;
  RankedTensorType maskType;
  if (failed(
          validatePerLaneMaskAndPtr(op, mask, ptr, value, ptrType, maskType)))
    return failure();

  if (ptrType.getRank() == 0 || ptrType.getRank() > kPerLaneMaxRank ||
      !op.getBoundaryCheck().empty())
    return failure();

  FailureOr<ScalarPtrSource> ptrSource = getScalarPtrSource(ptr, loc, rewriter);
  if (failed(ptrSource))
    return failure();

  int64_t lastDim = ptrType.getDimSize(ptrType.getRank() - 1);
  int64_t blockSize = getBlockElementCount(ptrType, lastDim);
  if (blockSize <= 0)
    return failure();

  auto valueType = cast<RankedTensorType>(value.getType());
  Value maskTensor = prepareLaneMaskTensor(mask, loc, rewriter);
  auto maskTensorType = cast<RankedTensorType>(maskTensor.getType());
  int64_t outerElements = 1;
  for (int64_t dim = 0; dim < maskTensorType.getRank() - 1; ++dim)
    outerElements *= maskTensorType.getDimSize(dim);
  if (outerElements > std::numeric_limits<int32_t>::max() / blockSize)
    return failure();

  hivm::CreateSyncBlockLockOp lockVar;
  if (useSyncBlockLockFlag) {
    lockVar = MemOpConverter::createSyncBlockLockVar(rewriter, loc);
    markSyncBlockLockUnordered(lockVar.getOperation());
    rewriter.create<hivm::PipeBarrierOp>(
        loc, hivm::PipeAttr::get(rewriter.getContext(), hivm::PIPE::PIPE_ALL));
    auto lockOp = rewriter.create<hivm::SyncBlockLockOp>(loc, lockVar);
    markSyncBlockLockUnordered(lockOp.getOperation());
  }

  for (int64_t blockStart = 0; blockStart < lastDim;
       blockStart += blockSize) {
    int64_t currentSize = std::min(blockSize, lastDim - blockStart);
    buildBlockStore(ptrType, maskTensor, *ptrSource, value, valueType,
                    blockStart, currentSize, op.getCache(), op.getEvict(), loc,
                    rewriter);
  }

  if (useSyncBlockLockFlag) {
    auto unlockOp = rewriter.create<hivm::SyncBlockUnlockOp>(loc, lockVar);
    markSyncBlockLockUnordered(unlockOp.getOperation());
  }

  rewriter.eraseOp(op);
  return success();
}

// Emit a lane-by-lane load.  Every access is guarded by an scf.if, so a
// masked-out lane never issues a scalar tt.load.  This is deliberately the
// last-resort path: it preserves semantics at the cost of vectorization.
static LogicalResult emitPerLaneLoad(triton::LoadOp op,
                                     PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value mask = op.getMask();
  Value ptr = op.getPtr();
  Value other = op.getOther();
  RankedTensorType ptrType;
  RankedTensorType maskType;
  if (failed(
          validatePerLaneMaskAndPtr(op, mask, ptr, other, ptrType, maskType)))
    return failure();

  auto resultType = dyn_cast<RankedTensorType>(op.getType());
  if (!resultType || !resultType.hasStaticShape() ||
      resultType.getShape() != ptrType.getShape())
    return failure();

  if (other) {
    if (auto otherType = dyn_cast<RankedTensorType>(other.getType())) {
      if (otherType.getShape() != ptrType.getShape())
        return failure();
    } else if (other.getType() != resultType.getElementType()) {
      return failure();
    }
  }

  SmallVector<Value> bounds;
  if (failed(getStaticLaneBounds(ptrType, loc, rewriter, bounds)))
    return failure();

  FailureOr<ScalarPtrSource> ptrSource = getScalarPtrSource(ptr, loc, rewriter);
  if (failed(ptrSource))
    return failure();

  mask = prepareLaneMaskTensor(mask, loc, rewriter);

  Value zero;
  if (!other) {
    FailureOr<Value> constant = specializeTypelessValueToConstant(
        TypelessValue::Zero, ptr.getType(), loc, rewriter);
    if (failed(constant))
      return failure();
    zero = *constant;
  }

  Value result = rewriter.create<tensor::EmptyOp>(loc, resultType.getShape(),
                                                  resultType.getElementType());
  Value zeroIndex = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  Value oneIndex = rewriter.create<arith::ConstantIndexOp>(loc, 1);

  auto getOtherAt = [&](ArrayRef<Value> indices) -> Value {
    if (!other)
      return rewriter.create<tensor::ExtractOp>(loc, zero, indices);
    if (isa<RankedTensorType>(other.getType()))
      return rewriter.create<tensor::ExtractOp>(loc, other, indices);
    return other;
  };

  std::function<Value(unsigned, ArrayRef<Value>, Value)> build =
      [&](unsigned dim, ArrayRef<Value> indices, Value iterArg) -> Value {
    if (dim == ptrType.getRank()) {
      Value laneMask = extractLaneMask(mask, indices, loc, rewriter);
      Value lanePtr = materializeScalarPtr(*ptrSource, indices, loc, rewriter);
      Value laneOther = getOtherAt(indices);
      auto guarded = rewriter.create<scf::IfOp>(
          loc, laneMask,
          [&](OpBuilder &builder, Location ifLoc) {
            auto load = builder.create<triton::LoadOp>(
                ifLoc, lanePtr, op.getCache(), op.getEvict(),
                op.getIsVolatile());
            builder.create<scf::YieldOp>(ifLoc, load.getResult());
          },
          [&](OpBuilder &builder, Location ifLoc) {
            builder.create<scf::YieldOp>(ifLoc, laneOther);
          });
      return rewriter.create<tensor::InsertOp>(loc, guarded.getResult(0),
                                               iterArg, indices);
    }

    auto loop = rewriter.create<scf::ForOp>(loc, zeroIndex, bounds[dim],
                                            oneIndex, ValueRange{iterArg});
    if (loop.getBody()->mightHaveTerminator())
      rewriter.eraseOp(loop.getBody()->getTerminator());
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(loop.getBody());
      SmallVector<Value> nextIndices(indices.begin(), indices.end());
      nextIndices.push_back(loop.getInductionVar());
      Value next = build(dim + 1, nextIndices, loop.getRegionIterArg(0));
      rewriter.create<scf::YieldOp>(loc, next);
    }
    return loop.getResult(0);
  };

  Value rewritten = build(0, {}, result);
  rewriter.replaceOp(op, rewritten);
  return success();
}

// Emit a lane-by-lane store.  A false lane performs no read and no write, so
// the read-modify-write fallback disappears entirely.  The store window can
// still share cache lines with another program's window, so keep the same
// block lock the legacy lowering used to serialize overlapping windows;
// without it a concurrent program's partially overlapping writes can be lost.
static LogicalResult emitPerLaneStore(triton::StoreOp op,
                                      PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value mask = op.getMask();
  Value ptr = op.getPtr();
  Value value = op.getValue();
  RankedTensorType ptrType;
  RankedTensorType maskType;
  if (failed(
          validatePerLaneMaskAndPtr(op, mask, ptr, value, ptrType, maskType)))
    return failure();

  SmallVector<Value> bounds;
  if (failed(getStaticLaneBounds(ptrType, loc, rewriter, bounds)))
    return failure();

  FailureOr<ScalarPtrSource> ptrSource = getScalarPtrSource(ptr, loc, rewriter);
  if (failed(ptrSource))
    return failure();

  mask = prepareLaneMaskTensor(mask, loc, rewriter);

  // Serialize the store window exactly like the legacy read-modify-write path.
  hivm::CreateSyncBlockLockOp lockVar;
  if (useSyncBlockLockFlag) {
    lockVar = MemOpConverter::createSyncBlockLockVar(rewriter, loc);
    markSyncBlockLockUnordered(lockVar.getOperation());
    rewriter.create<hivm::PipeBarrierOp>(
        loc, hivm::PipeAttr::get(rewriter.getContext(), hivm::PIPE::PIPE_ALL));
    auto lockOp = rewriter.create<hivm::SyncBlockLockOp>(loc, lockVar);
    markSyncBlockLockUnordered(lockOp.getOperation());
  }

  Value zeroIndex = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  Value oneIndex = rewriter.create<arith::ConstantIndexOp>(loc, 1);

  std::function<void(unsigned, ArrayRef<Value>)> build =
      [&](unsigned dim, ArrayRef<Value> indices) {
        if (dim == ptrType.getRank()) {
          Value laneMask = extractLaneMask(mask, indices, loc, rewriter);
          Value lanePtr =
              materializeScalarPtr(*ptrSource, indices, loc, rewriter);
          Value laneValue =
              rewriter.create<tensor::ExtractOp>(loc, value, indices);
          rewriter.create<scf::IfOp>(
              loc, laneMask,
              [&](OpBuilder &builder, Location ifLoc) {
                builder.create<triton::StoreOp>(ifLoc, lanePtr, laneValue,
                                                op.getCache(), op.getEvict());
                builder.create<scf::YieldOp>(ifLoc);
              },
              [&](OpBuilder &builder, Location ifLoc) {
                builder.create<scf::YieldOp>(ifLoc);
              });
          return;
        }

        auto loop =
            rewriter.create<scf::ForOp>(loc, zeroIndex, bounds[dim], oneIndex);
        if (loop.getBody()->mightHaveTerminator())
          rewriter.eraseOp(loop.getBody()->getTerminator());
        {
          OpBuilder::InsertionGuard guard(rewriter);
          rewriter.setInsertionPointToStart(loop.getBody());
          SmallVector<Value> nextIndices(indices.begin(), indices.end());
          nextIndices.push_back(loop.getInductionVar());
          build(dim + 1, nextIndices);
          rewriter.create<scf::YieldOp>(loc);
        }
      };

  build(0, {});

  if (useSyncBlockLockFlag) {
    auto unlockOp = rewriter.create<hivm::SyncBlockUnlockOp>(loc, lockVar);
    markSyncBlockLockUnordered(unlockOp.getOperation());
  }

  rewriter.eraseOp(op);
  return success();
}

// Emit a lane-by-lane atomic.  The mask guards the atomic itself, so a false
// lane never reaches the pointer.  The false branch yields the RMW identity
// value, matching the value semantics of the previous select-based fallback
// without issuing an atomic transaction.
static LogicalResult emitPerLaneAtomic(triton::AtomicRMWOp op, Value fill,
                                       PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value mask = op.getMask();
  Value ptr = op.getPtr();
  Value value = op.getVal();
  RankedTensorType ptrType;
  RankedTensorType maskType;
  if (failed(
          validatePerLaneMaskAndPtr(op, mask, ptr, value, ptrType, maskType)))
    return failure();

  auto resultType = dyn_cast<RankedTensorType>(op.getType());
  auto fillType = dyn_cast<RankedTensorType>(fill.getType());
  if (!resultType || !resultType.hasStaticShape() ||
      resultType.getShape() != ptrType.getShape() || !fillType ||
      fillType.getShape() != ptrType.getShape())
    return failure();

  SmallVector<Value> bounds;
  if (failed(getStaticLaneBounds(ptrType, loc, rewriter, bounds)))
    return failure();

  FailureOr<ScalarPtrSource> ptrSource = getScalarPtrSource(ptr, loc, rewriter);
  if (failed(ptrSource))
    return failure();

  mask = prepareLaneMaskTensor(mask, loc, rewriter);

  Value result = rewriter.create<tensor::EmptyOp>(loc, resultType.getShape(),
                                                  resultType.getElementType());
  Value zeroIndex = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  Value oneIndex = rewriter.create<arith::ConstantIndexOp>(loc, 1);

  std::function<Value(unsigned, ArrayRef<Value>, Value)> build =
      [&](unsigned dim, ArrayRef<Value> indices, Value iterArg) -> Value {
    if (dim == ptrType.getRank()) {
      Value laneMask = extractLaneMask(mask, indices, loc, rewriter);
      Value lanePtr = materializeScalarPtr(*ptrSource, indices, loc, rewriter);
      Value laneValue = rewriter.create<tensor::ExtractOp>(loc, value, indices);
      Value laneFill = rewriter.create<tensor::ExtractOp>(loc, fill, indices);
      auto guarded = rewriter.create<scf::IfOp>(
          loc, laneMask,
          [&](OpBuilder &builder, Location ifLoc) {
            // ScalarAtomicRMWCanonicalizer in TritonToLinalg assumes the mask
            // operand is present.  We are already inside the guard, so pass an
            // explicit true mask instead of relying on a null operand.
            Value laneTrue = builder.create<arith::ConstantOp>(
                ifLoc, builder.getIntegerAttr(builder.getI1Type(), 1));
            auto atomic = builder.create<triton::AtomicRMWOp>(
                ifLoc, resultType.getElementType(), op.getAtomicRmwOp(),
                lanePtr, laneValue, laneTrue, op.getSem(), op.getScope());
            builder.create<scf::YieldOp>(ifLoc, atomic.getResult());
          },
          [&](OpBuilder &builder, Location ifLoc) {
            builder.create<scf::YieldOp>(ifLoc, laneFill);
          });
      return rewriter.create<tensor::InsertOp>(loc, guarded.getResult(0),
                                               iterArg, indices);
    }

    auto loop = rewriter.create<scf::ForOp>(loc, zeroIndex, bounds[dim],
                                            oneIndex, ValueRange{iterArg});
    if (loop.getBody()->mightHaveTerminator())
      rewriter.eraseOp(loop.getBody()->getTerminator());
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(loop.getBody());
      SmallVector<Value> nextIndices(indices.begin(), indices.end());
      nextIndices.push_back(loop.getInductionVar());
      Value next = build(dim + 1, nextIndices, loop.getRegionIterArg(0));
      rewriter.create<scf::YieldOp>(loc, next);
    }
    return loop.getResult(0);
  };

  Value rewritten = build(0, {}, result);
  rewriter.replaceOp(op, rewritten);
  return success();
}

struct DiscreteMaskStoreConversion : OpRewritePattern<triton::StoreOp> {
  using OpRewritePattern<triton::StoreOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::StoreOp op,
                                PatternRewriter &rewriter) const final {
    if (op->hasAttr(ConverterUtils::mixCompileDiscreteMaskAttrName) ||
        op->hasAttr(kDiscreteMaskLoweringFailedAttr))
      return failure();

    auto mask = op.getMask();
    auto loc = op.getLoc();
    auto dst = op.getPtr();
    auto src = op.getValue();

    if (failed(isDiscreteMask(op, mask, rewriter)))
      return failure();

    auto ptr = op.getPtr();
    auto ptrType = dyn_cast<RankedTensorType>(ptr.getType());
    bool rankWithinIndirectFastPathLimit =
        ptrType && ptrType.getShape().size() <= 5;
    if (compileOn91095Flag &&
        triton::ascend::isSimtTemplateMode(compileModeFlag) &&
        rankWithinIndirectFastPathLimit) {
      op->setAttr(ConverterUtils::mixCompileDiscreteMaskAttrName,
                  rewriter.getUnitAttr());
      return failure();
    }

    // When mask = contMask & discMask, use contMask to bound GM accesses and
    // discMask to select the final per-element value. This prevents the
    // unguarded full-load from reading past the tail-block boundary.
    auto [contMask, discMask] = decomposeAndMask(op, mask, loc, rewriter);
    if (contMask && discMask) {
      // insert sync_block_lock (unordered: see markSyncBlockLockUnordered)
      auto lockVar = MemOpConverter::createSyncBlockLockVar(rewriter, loc);
      markSyncBlockLockUnordered(lockVar.getOperation());
      if (useSyncBlockLockFlag) {
        rewriter.create<hivm::PipeBarrierOp>(
            loc,
            hivm::PipeAttr::get(rewriter.getContext(), hivm::PIPE::PIPE_ALL));
        auto lockOp = rewriter.create<hivm::SyncBlockLockOp>(loc, lockVar);
        markSyncBlockLockUnordered(lockOp.getOperation());
      }
      auto safeLoad = rewriter.create<triton::LoadOp>(
          loc, dst, contMask, op.getCache(), op.getEvict(), false);
      auto selOp = rewriter.create<arith::SelectOp>(loc, discMask, src,
                                                    safeLoad.getResult());
      auto newStore = rewriter.create<triton::StoreOp>(
          loc, dst, selOp, contMask, op.getCache(), op.getEvict());
      newStore->setAttr(ConverterUtils::discreteMaskAttrName,
                        UnitAttr::get(rewriter.getContext()));
      if (useSyncBlockLockFlag) {
        auto unlockOp = rewriter.create<hivm::SyncBlockUnlockOp>(loc, lockVar);
        markSyncBlockLockUnordered(unlockOp.getOperation());
      }
      rewriter.replaceOp(op, newStore);
      return success();
    }

    // Pure discrete mask.  The legacy fallback below is a full read-modify-
    // write over every lane, including masked-out lanes.  It is only safe if
    // those addresses are known to be valid; the default is a guarded scalar
    // store, which never touches a false lane.
    if (!allowUnsafeDiscreteMaskFallbackFlag &&
        supportsPerLaneLowering(ptrType)) {
      if (succeeded(emitBlockedStore(op, rewriter)))
        return success();
      if (succeeded(emitPerLaneStore(op, rewriter)))
        return success();
      markDiscreteMaskLoweringFailure(
          op, "pure discrete store requires a static tensor shape and a "
              "pointer tensor with a recoverable scalar base");
      return success();
    }
    if (!allowUnsafeDiscreteMaskFallbackFlag)
      warnUnsafeRankFallback(op, ptrType);

    // Legacy SIMD fallback: original full load + select (contMask absent,
    // pure discrete). Has DDR OOB risk but no better option in pure simd mode.
    // insert sync_block_lock to serialize the read-modify-write window.
    auto lockVar = MemOpConverter::createSyncBlockLockVar(rewriter, loc);
    markSyncBlockLockUnordered(lockVar.getOperation());
    if (useSyncBlockLockFlag) {
      rewriter.create<hivm::PipeBarrierOp>(
          loc,
          hivm::PipeAttr::get(rewriter.getContext(), hivm::PIPE::PIPE_ALL));
      auto lockOp = rewriter.create<hivm::SyncBlockLockOp>(loc, lockVar);
      markSyncBlockLockUnordered(lockOp.getOperation());
    }
    auto loadFromDstOp = rewriter.create<triton::LoadOp>(
        loc, dst, op.getCache(), op.getEvict(), false);
    auto selOp = rewriter.create<arith::SelectOp>(loc, mask, src,
                                                  loadFromDstOp.getResult());
    auto newStore = rewriter.create<triton::StoreOp>(
        loc, dst, selOp, op.getCache(), op.getEvict());
    newStore->setAttr(ConverterUtils::discreteMaskAttrName,
                      UnitAttr::get(rewriter.getContext()));
    if (useSyncBlockLockFlag) {
      auto unlockOp = rewriter.create<hivm::SyncBlockUnlockOp>(loc, lockVar);
      markSyncBlockLockUnordered(unlockOp.getOperation());
    }
    rewriter.replaceOp(op, newStore);
    return success();
  }
};

struct DiscreteMaskLoadConversion : OpRewritePattern<triton::LoadOp> {
  using OpRewritePattern<triton::LoadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::LoadOp op,
                                PatternRewriter &rewriter) const final {
    if (op->hasAttr(ConverterUtils::mixCompileDiscreteMaskAttrName) ||
        op->hasAttr(kDiscreteMaskLoweringFailedAttr))
      return failure();

    auto loc = op.getLoc();
    auto other = op.getOther();
    auto mask = op.getMask();
    auto ptr = op.getPtr();

    if (failed(isDiscreteMask(op, mask, rewriter)))
      return failure();

    auto ptrType = dyn_cast<RankedTensorType>(ptr.getType());
    bool rankWithinIndirectFastPathLimit =
        ptrType && ptrType.getShape().size() <= 5;
    if (compileOn91095Flag &&
        triton::ascend::isSimtTemplateMode(compileModeFlag) &&
        rankWithinIndirectFastPathLimit) {
      op->setAttr(ConverterUtils::mixCompileDiscreteMaskAttrName,
                  rewriter.getUnitAttr());
      return failure();
    }

    // SIMD path: when mask = contMask & discMask, load only the safe range
    // defined by contMask and use discMask for the per-element select,
    // avoiding OOB reads.
    auto [contMask, discMask] = decomposeAndMask(op, mask, loc, rewriter);
    if (contMask && discMask) {
      if (!other) {
        FailureOr<Value> constant = specializeTypelessValueToConstant(
            TypelessValue::Zero, ptr.getType(), loc, rewriter);
        if (failed(constant)) {
          llvm_unreachable("Unsupported type for constant creation");
        }
        other = *constant;
      }
      auto safeLoad = rewriter.create<triton::LoadOp>(
          loc, ptr, contMask, op.getCache(), op.getEvict(), op.getIsVolatile());
      // Use combined mask to select the result, avoid the uninitialized memory
      // access.
      auto combinedMask =
          rewriter.create<arith::AndIOp>(loc, contMask, discMask);
      auto discreteMaskOp = rewriter.create<arith::SelectOp>(
          loc, combinedMask, safeLoad.getResult(), other);
      rewriter.replaceOp(op, discreteMaskOp);
      return success();
    }

    // Pure discrete mask.  Do not read masked-out lanes.  The per-lane
    // fallback emits a scalar load inside scf.if; the legacy unguarded load
    // remains available only through the explicit unsafe option.
    if (!allowUnsafeDiscreteMaskFallbackFlag &&
        supportsPerLaneLowering(ptrType)) {
      if (succeeded(emitBlockedLoad(op, rewriter)))
        return success();
      if (succeeded(emitPerLaneLoad(op, rewriter)))
        return success();
      markDiscreteMaskLoweringFailure(
          op, "pure discrete load requires a static tensor shape and a "
              "pointer tensor with a recoverable scalar base");
      return success();
    }
    if (!allowUnsafeDiscreteMaskFallbackFlag)
      warnUnsafeRankFallback(op, ptrType);

    // Legacy fallback: original full load + select (contMask absent, pure
    // discrete).
    if (!other) {
      FailureOr<Value> constant = specializeTypelessValueToConstant(
          TypelessValue::Zero, ptr.getType(), loc, rewriter);
      if (failed(constant))
        llvm_unreachable("Unsupported type for constant creation");
      other = *constant;
    }

    auto newLoadOp = rewriter.create<triton::LoadOp>(
        loc, ptr, op.getCache(), op.getEvict(), op.getIsVolatile());
    auto discreteMaskOp =
        rewriter.create<arith::SelectOp>(loc, mask, newLoadOp, other);
    rewriter.replaceOp(op, discreteMaskOp);
    return success();
  }
};

struct DiscreteMaskAtomicConversion
    : OpRewritePattern<mlir::triton::AtomicRMWOp> {
  using OpRewritePattern<mlir::triton::AtomicRMWOp>::OpRewritePattern;

  bool routeToSIMD(mlir::triton::AtomicRMWOp op,
                   PatternRewriter &rewriter) const {
    if (op->hasAttr(ConverterUtils::explicitRouteToSIMDAttrName)) {
      return op
          ->getAttrOfType<BoolAttr>(ConverterUtils::explicitRouteToSIMDAttrName)
          .getValue();
    }

    auto loc = op.getLoc();
    auto ptr = op.getPtr();
    llvm::DenseMap<Value, PtrOffsetInfo> offsetMap;
    triton::parse(ptr, loc, rewriter, offsetMap);
    auto it = offsetMap.find(ptr);
    auto toSimd = it != offsetMap.end() &&
                  llvm::all_of(it->second.getStructuredRef(), [](auto dim) {
                    return dim == PtrOffsetInfo::AxisInfo::structured;
                  });
    op->setAttr(ConverterUtils::explicitRouteToSIMDAttrName,
                rewriter.getBoolAttr(toSimd));
    return toSimd;
  }

  LogicalResult matchAndRewrite(mlir::triton::AtomicRMWOp op,
                                PatternRewriter &rewriter) const final {
    auto loc = op.getLoc();
    auto ptr = op.getPtr();
    auto src = op.getVal();
    auto mask = op.getMask();
    RMWOp rmwOp = op.getAtomicRmwOp();

    if (op->hasAttr(kDiscreteMaskLoweringFailedAttr))
      return failure();
    if (failed(isDiscreteMask(op, mask, rewriter)))
      return failure();

    // Keep the original mask for the SIMT atomic template when the pointer
    // needs the indirect atomic ABI. The unstructure pass flattens it together
    // with offsets and values; replacing it with a select here would lose that
    // lane mask. Structured pointers do not need the indirect ABI, so fall
    // through to the SIMD select+atomic rewrite below instead.
    if (compileOn91095Flag &&
        triton::ascend::isSimtTemplateMode(compileModeFlag) &&
        !routeToSIMD(op, rewriter)) {
      op->setAttr(ConverterUtils::mixCompileDiscreteMaskAttrName,
                  rewriter.getUnitAttr());
      return failure();
    }

    const std::map<RMWOp, TypelessValue> initMap = {
        {RMWOp::FADD, TypelessValue::Zero},
        {RMWOp::ADD, TypelessValue::Zero},
        {RMWOp::UMAX, TypelessValue::Zero},
        {RMWOp::OR, TypelessValue::Zero},
        {RMWOp::MIN, TypelessValue::Max},
        {RMWOp::UMIN, TypelessValue::Max},
        {RMWOp::AND, TypelessValue::Max},
        {RMWOp::MAX, TypelessValue::Min},
        {RMWOp::XOR, TypelessValue::Zero},
        {RMWOp::XCHG, TypelessValue::Undefined},
    };
    assert(initMap.find(rmwOp) != initMap.end());
    auto typelessVal = initMap.at(rmwOp);
    if (typelessVal == TypelessValue::Undefined) {
      // Undefined default value atomic op will be decomposed in AscendNPU-IR
      op->setAttr(ConverterUtils::discreteMaskAttrName,
                  UnitAttr::get(rewriter.getContext()));
      return failure();
    }

    auto [contMask, discMask] = decomposeAndMask(op, mask, loc, rewriter);
    FailureOr<mlir::Value> fill = specializeTypelessValueToConstant(
        typelessVal, src.getType(), loc, rewriter);
    if (failed(fill)) {
      LLVM_DEBUG({
        llvm::dbgs() << "Unsupported type for constant creation: "
                     << src.getType() << "\n";
      });
      op->emitError("Unsupported atomic operation.");
      return failure();
    }

    // Pure discrete mask: do not issue an atomic for a false lane.  The
    // identity-value + unguarded atomic form below is retained only for the
    // explicit unsafe option and for the bounded contMask & discMask path.
    auto ptrType = dyn_cast<RankedTensorType>(ptr.getType());
    if (!allowUnsafeDiscreteMaskFallbackFlag && !(contMask && discMask)) {
      if (supportsPerLaneLowering(ptrType)) {
        if (succeeded(emitPerLaneAtomic(op, *fill, rewriter)))
          return success();
        markDiscreteMaskLoweringFailure(
            op, "pure discrete atomic requires a static tensor shape and a "
                "pointer tensor with a recoverable scalar base");
        return success();
      }
      warnUnsafeRankFallback(op, ptrType);
    }

    // For mask = contMask & discMask, retain contMask as the memory-access
    // guard and replace only the discrete part with the RMW identity value.
    // The continuous mask can then be lowered to a bounded subview without
    // accessing the masked-off tail.
    Value valueMask = mask;
    Value accessMask = nullptr;
    if (contMask && discMask) {
      valueMask = discMask;
      accessMask = contMask;
    }

    auto maskedValue =
        rewriter.create<arith::SelectOp>(loc, valueMask, src, *fill);
    auto newAtomicOp = rewriter.create<mlir::triton::AtomicRMWOp>(
        loc, src.getType(), rmwOp, ptr, maskedValue, accessMask, op.getSem(),
        op.getScope());
    rewriter.replaceOp(op, newAtomicOp);
    return success();
  }
};

DiscreteMaskAccessConversionPass::DiscreteMaskAccessConversionPass(
    const DiscreteMaskAccessConversionOptions &options)
    : DiscreteMaskAccessConversionBase(options) {}

void DiscreteMaskAccessConversionPass::runOnOperation() {
  compileOn91095Flag = this->compileOn91095;
  allowUnsafeDiscreteMaskFallbackFlag = this->allowUnsafeFallback;
  auto compileMode = triton::ascend::parseCompileMode(this->compileMode);
  if (!compileMode) {
    getOperation().emitError()
        << "discrete-mask-access-conversion compile-mode is invalid: "
        << this->compileMode;
    signalPassFailure();
    return;
  }
  compileModeFlag = *compileMode;
  auto moduleOp = getOperation();
  RewritePatternSet loopMaskPatterns(&getContext());
  loopMaskPatterns.add<CanonicalizeLoopPrefixMask>(&getContext());
  if (failed(applyPatternsGreedily(moduleOp, std::move(loopMaskPatterns)))) {
    moduleOp.emitError("failed to canonicalize loop prefix masks");
    signalPassFailure();
    return;
  }
  markRuntimeLoopMasks(moduleOp);

  bool tileNonOverlap = checkAllProgramIdNonOverlap(moduleOp);
  useSyncBlockLockFlag = !tileNonOverlap;

  // Restore floating-point atomic max/min expanded by semantic.py before
  // discrete-mask rewriting changes the atomic value into arith.select.
  // Run this in a separate greedy-rewrite phase so that
  // DiscreteMaskAtomicConversion cannot consume the expanded form first.
  RewritePatternSet atomicMaxMinPatterns(&getContext());
  atomicMaxMinPatterns.add<LoadStoreConverter::AtomicMaxMinCanonicalizer>(
      atomicMaxMinPatterns.getContext());
  if (failed(
          applyPatternsGreedily(moduleOp, std::move(atomicMaxMinPatterns)))) {
    moduleOp->emitError("failed to canonicalize floating-point atomic max/min");
    signalPassFailure();
    return;
  }

  RewritePatternSet patterns(&getContext());
  patterns.add<DiscreteMaskLoadConversion, DiscreteMaskStoreConversion,
               DiscreteMaskAtomicConversion>(patterns.getContext());
  if (failed(applyPatternsGreedily(moduleOp, std::move(patterns)))) {
    moduleOp->emitError("failed to apply discrete mask access patterns");
    signalPassFailure();
    return;
  }

  bool loweringFailed = false;
  moduleOp.walk([&](Operation *op) {
    auto reason =
        op->getAttrOfType<StringAttr>(kDiscreteMaskLoweringFailedAttr);
    if (!reason)
      return;
    op->emitError()
        << "cannot lower pure discrete mask safely: " << reason.getValue()
        << "; rewrite the kernel to use an analyzable continuous mask, or "
           "explicitly enable allow-unsafe-discrete-mask-fallback to accept "
           "possible out-of-bounds accesses";
    loweringFailed = true;
  });
  if (loweringFailed) {
    signalPassFailure();
    return;
  }

  // Clean up dead analysis ops left behind by MaskState::parse().
  // These are trivially-dead auxiliary ops (constants, arithmetic) with no
  // users that parse() creates as side effects of mask analysis.
  PassManager pm(&getContext(), moduleOp.getOperationName());
  pm.addPass(createCSEPass());
  pm.addPass(createCanonicalizerPass());
  if (failed(runPipeline(pm, getOperation()))) {
    moduleOp->emitWarning(
        "DiscreteMaskAccessConversion: dead-code cleanup failed");
  }

  LLVM_DEBUG({
    llvm::dbgs() << "==============================================\n";
    llvm::dbgs() << "After DiscreteMaskAccessConversionPass:\n" << moduleOp;
    llvm::dbgs() << "\n==============================================\n";
  });
}

void DiscreteMaskAccessConversionPass::getDependentDialects(
    DialectRegistry &registry) const {
  registry.insert<arith::ArithDialect, scf::SCFDialect, triton::TritonDialect,
                  hivm::HIVMDialect>();
}

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createDiscreteMaskAccessConversionPass(
    const DiscreteMaskAccessConversionOptions &options) {
  return std::make_unique<DiscreteMaskAccessConversionPass>(options);
}
