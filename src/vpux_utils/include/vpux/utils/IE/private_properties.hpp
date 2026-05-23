//
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Properties that will be opensource in the future

#pragma once

#include <string_view>

// When the OV developer package exposes its source-tree headers (e.g. an in-tree
// gen5/openvino build), npu_private_properties.hpp is visible and already defines
// NPU5020. Use __has_include to avoid redefining it; NPU5000 is only in this file.
#if __has_include(<intel_npu/npu_private_properties.hpp>)
#  include <intel_npu/npu_private_properties.hpp>
// OV's header defines NPU5020 but not NPU5000 — add the missing one.
namespace ov {
namespace intel_npu {
namespace Platform {
constexpr std::string_view NPU5000 = "5000";
}  // namespace Platform
}  // namespace intel_npu
}  // namespace ov
#else
namespace ov {
namespace intel_npu {
namespace Platform {
constexpr std::string_view NPU5000 = "5000";
constexpr std::string_view NPU5020 = "5020";
}  // namespace Platform
}  // namespace intel_npu
}  // namespace ov
#endif
