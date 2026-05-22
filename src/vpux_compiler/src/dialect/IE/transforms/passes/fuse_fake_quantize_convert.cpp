//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// FuseFakeQuantizeConvert pass
//
// Pattern:  IE.FakeQuantize(levels=256, per-tensor, FP32 output)
//                    ↓
//           IE.Convert(→ i8)
//
// Replacement:
//           IE.QuantizeOp(!quant.uniform<si8:f32, scale:zero_point>)
//           IE.QuantizeCastOp(→ i8)
//
// Motivation: A standalone FakeQuantize(FP32) → Convert(i8) tail leaves
// Convert as a Shave SW kernel (~12–25 µs in MLP15, scaling with batch size).
// By rewriting to QuantizeOp, the existing ConvertQuantizeOpsToNceOps pass
// lowers it to a DPU NCE eltwise (Add) with I8 ODU output, eliminating the
// Shave kernel entirely.
//
// Scale / zero_point derivation from FQ parameters:
//   MLIR quant formula:  real = scale * (q - zero_point)
//   FQ input  range: [in_low,  in_high]  → real domain
//   FQ output range: [out_low, out_high] → integer-valued floats in [-128, 127]
//
//   scale      = (in_high - in_low) / (out_high - out_low)
//   zero_point = round(out_low - in_low / scale)
//
// For the MLP15 tail:
//   in_low=0, in_high=0.99609375, levels=256, out_low=-128, out_high=127
//   → scale ≈ 0.003906, zero_point = -128

#include "vpux/compiler/dialect/IE/IR/dialect.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/data_type.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/specialized.hpp"
#include "vpux/compiler/dialect/IE/transforms/passes.hpp"
#include "vpux/compiler/dialect/IE/utils/quantization.hpp"
#include "vpux/compiler/dialect/const/ops.hpp"
#include "vpux/compiler/utils/rewriter.hpp"
#include "vpux/compiler/utils/types.hpp"
#include "vpux/compiler/utils/walk_utils.hpp"

#include <mlir/Dialect/Quant/IR/QuantTypes.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

namespace vpux::IE {
#define GEN_PASS_DECL_FUSEFAKEQUANTIZECONVERT
#define GEN_PASS_DEF_FUSEFAKEQUANTIZECONVERT
#include "vpux/compiler/dialect/IE/passes.hpp.inc"
}  // namespace vpux::IE

using namespace vpux;

namespace {

//
// FuseFakeQuantizeConvertRewriter
//

class FuseFakeQuantizeConvertRewriter final : public mlir::OpRewritePattern<IE::ConvertOp> {
public:
    FuseFakeQuantizeConvertRewriter(mlir::MLIRContext* ctx, Logger log)
            : mlir::OpRewritePattern<IE::ConvertOp>(ctx), _log(log) {
        setDebugName("FuseFakeQuantizeConvertRewriter");
    }

    mlir::LogicalResult matchAndRewrite(IE::ConvertOp convertOp, mlir::PatternRewriter& rewriter) const final;

private:
    Logger _log;
};

mlir::LogicalResult FuseFakeQuantizeConvertRewriter::matchAndRewrite(IE::ConvertOp convertOp,
                                                                     mlir::PatternRewriter& rewriter) const {
    _log.trace("Checking ConvertOp at '{0}'", convertOp->getLoc());

    // Only fuse Convert targeting i8 (signed 8-bit integer)
    const auto dstElemType = convertOp.getDstElemType();
    if (!dstElemType.isSignedInteger(8)) {
        return mlir::failure();
    }

    // The Convert input must be a FakeQuantize op
    auto fqOp = convertOp.getInput().getDefiningOp<IE::FakeQuantizeOp>();
    if (fqOp == nullptr) {
        return mlir::failure();
    }

    // FQ output must be consumed only by this Convert — no other users
    if (!fqOp.getOutput().hasOneUse()) {
        _log.trace("FakeQuantize has multiple users — skipping");
        return mlir::failure();
    }

    // Only fuse 256-level FQ (maps exactly to int8 [-128, 127] range)
    if (!fqOp.getLevels().has_value() || static_cast<int>(fqOp.getLevels().value()) != 256) {
        return mlir::failure();
    }

    // FQ input must be floating-point (F16 after precision conversion, or F32 before)
    const auto fqInputType = mlir::cast<vpux::NDTypeInterface>(fqOp.getInput().getType());
    const auto expressedType = fqInputType.getElementType();
    if (!expressedType.isF16() && !expressedType.isF32()) {
        _log.trace("FakeQuantize input is not FP16 or FP32 — skipping");
        return mlir::failure();
    }

    // All four range inputs must be scalar (per-tensor) constant declarations
    auto inLowDecl   = fqOp.getInputLow().getDefiningOp<Const::DeclareOp>();
    auto inHighDecl  = fqOp.getInputHigh().getDefiningOp<Const::DeclareOp>();
    auto outLowDecl  = fqOp.getOutputLow().getDefiningOp<Const::DeclareOp>();
    auto outHighDecl = fqOp.getOutputHigh().getDefiningOp<Const::DeclareOp>();

    if (!inLowDecl || !inHighDecl || !outLowDecl || !outHighDecl) {
        _log.trace("FakeQuantize range inputs are not DeclareOps — skipping");
        return mlir::failure();
    }

    const auto inLowVals  = IE::getConst(inLowDecl);
    const auto inHighVals = IE::getConst(inHighDecl);
    const auto outLowVals = IE::getConst(outLowDecl);
    const auto outHighVals = IE::getConst(outHighDecl);

    // Per-tensor: all ranges must have exactly one element
    if (inLowVals.size() != 1 || inHighVals.size() != 1 ||
        outLowVals.size() != 1 || outHighVals.size() != 1) {
        _log.trace("FakeQuantize is not per-tensor — skipping");
        return mlir::failure();
    }

    const double inLow   = static_cast<double>(inLowVals[0]);
    const double inHigh  = static_cast<double>(inHighVals[0]);
    const double outLow  = static_cast<double>(outLowVals[0]);
    const double outHigh = static_cast<double>(outHighVals[0]);

    // MLIR quant formula: real = scale * (q - zero_point)
    // Mapping: in_low → out_low (integer), in_high → out_high (integer)
    // => scale      = (in_high - in_low) / (out_high - out_low)
    //    zero_point = round(out_low - in_low / scale)
    const double outRange = outHigh - outLow;
    if (outRange <= 0.0) {
        _log.trace("FakeQuantize output range <= 0 — skipping");
        return mlir::failure();
    }
    const double scale = (inHigh - inLow) / outRange;

    if (scale <= 0.0) {
        _log.trace("Computed scale <= 0 — skipping");
        return mlir::failure();
    }
    const int64_t zeroPt = static_cast<int64_t>(std::round(outLow - inLow / scale));

    _log.trace("Fusing FakeQuantize '{0}' + Convert(i8): scale={1}, zp={2}",
               fqOp->getLoc(), scale, zeroPt);

    // Build MLIR uniform quantized type: !quant.uniform<i8:expressedType, scale:zeroPt>
    auto* ctx = rewriter.getContext();
    const auto storageType = getSInt8Type(ctx);
    auto quantType = mlir::quant::UniformQuantizedType::getChecked(
            convertOp->getLoc(),
            mlir::quant::QuantizationFlags::Signed,
            storageType,
            expressedType,
            scale,
            zeroPt,
            /*storageTypeMin=*/-128,
            /*storageTypeMax=*/127);
    if (!quantType) {
        _log.trace("Failed to create UniformQuantizedType — skipping");
        return mlir::failure();
    }

    // QuantizeOp: FQ_input (FP16/FP32) → !quant.uniform<i8:expressedType, scale:zeroPt>
    // ConvertQuantizeOpsToNceOps will lower this to a DPU NCE eltwise with I8 ODU output.
    auto quantizeOp = rewriter.create<IE::QuantizeOp>(convertOp.getLoc(),
                                                      fqOp.getInput(), quantType);

    // QuantizeCastOp: cast the quantized type → raw si8 for downstream consumers
    rewriter.replaceOpWithNewOp<IE::QuantizeCastOp>(convertOp,
                                                    quantizeOp.getOutput(), dstElemType);

    // FakeQuantize is now dead (its sole user, ConvertOp, was just replaced)
    rewriter.eraseOp(fqOp);

    return mlir::success();
}

//
// FuseFakeQuantizeConvertPass
//

class FuseFakeQuantizeConvertPass final
        : public IE::impl::FuseFakeQuantizeConvertBase<FuseFakeQuantizeConvertPass> {
public:
    explicit FuseFakeQuantizeConvertPass(Logger log) {
        Base::initLogger(log, Base::getArgumentName());
    }

private:
    void safeRunOnFunc() final {
        auto& ctx = getContext();
        mlir::RewritePatternSet patterns(&ctx);
        patterns.add<FuseFakeQuantizeConvertRewriter>(&ctx, _log);
        auto func = getOperation();
        collectOpsAndApplyPatterns(func, std::move(patterns));
    }
};

}  // namespace

//
// createFuseFakeQuantizeConvertPass
//

std::unique_ptr<mlir::Pass> vpux::IE::createFuseFakeQuantizeConvertPass(Logger log) {
    return std::make_unique<FuseFakeQuantizeConvertPass>(log);
}
