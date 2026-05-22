//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="vpu-arch=%arch%" --fuse-fake-quantize-convert %s | FileCheck %s
// REQUIRES: arch-NPU40XX || arch-NPU50XX

// -----

// Fuse FQ(levels=256, per-tensor, FP16) -> Convert(si8) into Quantize + QuantizeCast.
// Parameters: in_low=-1.28, in_high=1.27, out_low=-128, out_high=127
//   scale = (1.27-(-1.28)) / (127-(-128)) = 2.55/255 = 0.01
//   zero_point = round(-128 - (-1.28)/0.01) = round(-128+128) = 0
// => !quant.uniform<i8:f16, 1.000000e-02>

// CHECK-DAG: [[QTYPE:!.+]] = !quant.uniform<i8:f16, 1.000000e-02>

// CHECK-LABEL: @FuseFakeQuantizeConvert
// CHECK-SAME:  ([[ARG0:%.+]]: tensor<1x128xf16>)
func.func @FuseFakeQuantizeConvert(%arg0: tensor<1x128xf16>) -> tensor<1x128xsi8> {
    %in_low  = const.Declare tensor<1x1x1x1xf16> = dense<-1.28> : tensor<f32>, [#const.CastElemType<f16>]
    %in_high = const.Declare tensor<1x1x1x1xf16> = dense<1.27>  : tensor<f32>, [#const.CastElemType<f16>]
    %out_low = const.Declare tensor<1x1x1x1xf16> = dense<-128.0> : tensor<f32>, [#const.CastElemType<f16>]
    %out_high = const.Declare tensor<1x1x1x1xf16> = dense<127.0>  : tensor<f32>, [#const.CastElemType<f16>]

    %fq = IE.FakeQuantize(%arg0, %in_low, %in_high, %out_low, %out_high)
            {auto_broadcast = #IE.auto_broadcast_type<NUMPY>, levels = 256 : i64}
            : tensor<1x128xf16>, tensor<1x1x1x1xf16>, tensor<1x1x1x1xf16>,
              tensor<1x1x1x1xf16>, tensor<1x1x1x1xf16> -> tensor<1x128xf16>

    %conv = IE.Convert(%fq) {dstElemType = si8} : tensor<1x128xf16> -> tensor<1x128xsi8>

    return %conv : tensor<1x128xsi8>

    // CHECK-NOT: IE.FakeQuantize
    // CHECK-NOT: IE.Convert
    // CHECK:     [[QUANTIZE:%.+]] = IE.Quantize([[ARG0]]) {dstElemType = [[QTYPE]]}
    // CHECK-SAME:    : tensor<1x128xf16> -> tensor<1x128x[[QTYPE]]>
    // CHECK:     [[QCAST:%.+]] = IE.QuantizeCast([[QUANTIZE]]) {dstElemType = si8}
    // CHECK-SAME:    : tensor<1x128x[[QTYPE]]> -> tensor<1x128xsi8>
    // CHECK:     return [[QCAST]] : tensor<1x128xsi8>
}

// -----

// Do NOT fuse when FakeQuantize has more than one consumer.

// CHECK-LABEL: @NoFuseMultipleUsers
// CHECK-SAME:  ([[ARG0:%.+]]: tensor<1x128xf16>)
func.func @NoFuseMultipleUsers(%arg0: tensor<1x128xf16>) -> (tensor<1x128xsi8>, tensor<1x128xf16>) {
    %in_low  = const.Declare tensor<1x1x1x1xf16> = dense<-1.28> : tensor<f32>, [#const.CastElemType<f16>]
    %in_high = const.Declare tensor<1x1x1x1xf16> = dense<1.27>  : tensor<f32>, [#const.CastElemType<f16>]
    %out_low = const.Declare tensor<1x1x1x1xf16> = dense<-128.0> : tensor<f32>, [#const.CastElemType<f16>]
    %out_high = const.Declare tensor<1x1x1x1xf16> = dense<127.0>  : tensor<f32>, [#const.CastElemType<f16>]

    %fq = IE.FakeQuantize(%arg0, %in_low, %in_high, %out_low, %out_high)
            {auto_broadcast = #IE.auto_broadcast_type<NUMPY>, levels = 256 : i64}
            : tensor<1x128xf16>, tensor<1x1x1x1xf16>, tensor<1x1x1x1xf16>,
              tensor<1x1x1x1xf16>, tensor<1x1x1x1xf16> -> tensor<1x128xf16>

    %conv = IE.Convert(%fq) {dstElemType = si8} : tensor<1x128xf16> -> tensor<1x128xsi8>

    // FQ result used by both Convert and returned directly -> multiple users -> no fusion
    return %conv, %fq : tensor<1x128xsi8>, tensor<1x128xf16>

    // CHECK:     IE.FakeQuantize
    // CHECK:     IE.Convert
    // CHECK-NOT: IE.Quantize
}

// -----

// Do NOT fuse when levels != 256.

// CHECK-LABEL: @NoFuseLevelsNot256
// CHECK-SAME:  ([[ARG0:%.+]]: tensor<1x128xf16>)
func.func @NoFuseLevelsNot256(%arg0: tensor<1x128xf16>) -> tensor<1x128xsi8> {
    %in_low  = const.Declare tensor<1x1x1x1xf16> = dense<-1.28> : tensor<f32>, [#const.CastElemType<f16>]
    %in_high = const.Declare tensor<1x1x1x1xf16> = dense<1.27>  : tensor<f32>, [#const.CastElemType<f16>]
    %out_low = const.Declare tensor<1x1x1x1xf16> = dense<-128.0> : tensor<f32>, [#const.CastElemType<f16>]
    %out_high = const.Declare tensor<1x1x1x1xf16> = dense<127.0>  : tensor<f32>, [#const.CastElemType<f16>]

    %fq = IE.FakeQuantize(%arg0, %in_low, %in_high, %out_low, %out_high)
            {auto_broadcast = #IE.auto_broadcast_type<NUMPY>, levels = 16 : i64}
            : tensor<1x128xf16>, tensor<1x1x1x1xf16>, tensor<1x1x1x1xf16>,
              tensor<1x1x1x1xf16>, tensor<1x1x1x1xf16> -> tensor<1x128xf16>

    %conv = IE.Convert(%fq) {dstElemType = si8} : tensor<1x128xf16> -> tensor<1x128xsi8>

    return %conv : tensor<1x128xsi8>

    // CHECK:     IE.FakeQuantize
    // CHECK:     IE.Convert
    // CHECK-NOT: IE.Quantize
}

// -----

// Do NOT fuse when Convert destination type is not si8.

// CHECK-LABEL: @NoFuseNonI8Dst
// CHECK-SAME:  ([[ARG0:%.+]]: tensor<1x128xf16>)
func.func @NoFuseNonI8Dst(%arg0: tensor<1x128xf16>) -> tensor<1x128xf32> {
    %in_low  = const.Declare tensor<1x1x1x1xf16> = dense<-1.28> : tensor<f32>, [#const.CastElemType<f16>]
    %in_high = const.Declare tensor<1x1x1x1xf16> = dense<1.27>  : tensor<f32>, [#const.CastElemType<f16>]
    %out_low = const.Declare tensor<1x1x1x1xf16> = dense<-128.0> : tensor<f32>, [#const.CastElemType<f16>]
    %out_high = const.Declare tensor<1x1x1x1xf16> = dense<127.0>  : tensor<f32>, [#const.CastElemType<f16>]

    %fq = IE.FakeQuantize(%arg0, %in_low, %in_high, %out_low, %out_high)
            {auto_broadcast = #IE.auto_broadcast_type<NUMPY>, levels = 256 : i64}
            : tensor<1x128xf16>, tensor<1x1x1x1xf16>, tensor<1x1x1x1xf16>,
              tensor<1x1x1x1xf16>, tensor<1x1x1x1xf16> -> tensor<1x128xf16>

    %conv = IE.Convert(%fq) {dstElemType = f32} : tensor<1x128xf16> -> tensor<1x128xf32>

    return %conv : tensor<1x128xf32>

    // CHECK:     IE.FakeQuantize
    // CHECK:     IE.Convert
    // CHECK-NOT: IE.Quantize
}

// -----

// Fuse also works for F32 inputs (pre-precision-conversion state).
// Parameters: in_low=0, in_high=1, out_low=-128, out_high=127
//   scale = (1-0)/(127-(-128)) = 1/255 ≈ 3.9215686274509802E-3, zero_point = -128

// CHECK-DAG: [[QTYPE_F32:!.+]] = !quant.uniform<i8:f32, 3.9215686274509802E-3:-128>

// CHECK-LABEL: @FuseFakeQuantizeConvertF32
// CHECK-SAME:  ([[ARG0:%.+]]: tensor<1x128xf32>)
func.func @FuseFakeQuantizeConvertF32(%arg0: tensor<1x128xf32>) -> tensor<1x128xsi8> {
    %in_low  = const.Declare tensor<1x1x1x1xf32> = dense<0.0>    : tensor<1x1x1x1xf32>
    %in_high = const.Declare tensor<1x1x1x1xf32> = dense<1.0>    : tensor<1x1x1x1xf32>
    %out_low = const.Declare tensor<1x1x1x1xf32> = dense<-128.0> : tensor<1x1x1x1xf32>
    %out_high = const.Declare tensor<1x1x1x1xf32> = dense<127.0>  : tensor<1x1x1x1xf32>

    %fq = IE.FakeQuantize(%arg0, %in_low, %in_high, %out_low, %out_high)
            {auto_broadcast = #IE.auto_broadcast_type<NUMPY>, levels = 256 : i64}
            : tensor<1x128xf32>, tensor<1x1x1x1xf32>, tensor<1x1x1x1xf32>,
              tensor<1x1x1x1xf32>, tensor<1x1x1x1xf32> -> tensor<1x128xf32>

    %conv = IE.Convert(%fq) {dstElemType = si8} : tensor<1x128xf32> -> tensor<1x128xsi8>

    return %conv : tensor<1x128xsi8>

    // CHECK-NOT: IE.FakeQuantize
    // CHECK-NOT: IE.Convert
    // CHECK:     [[QUANTIZE:%.+]] = IE.Quantize([[ARG0]]) {dstElemType = [[QTYPE_F32]]}
    // CHECK-SAME:    : tensor<1x128xf32> -> tensor<1x128x[[QTYPE_F32]]>
    // CHECK:     [[QCAST:%.+]] = IE.QuantizeCast([[QUANTIZE]]) {dstElemType = si8}
    // CHECK-SAME:    : tensor<1x128x[[QTYPE_F32]]> -> tensor<1x128xsi8>
    // CHECK:     return [[QCAST]] : tensor<1x128xsi8>
}
