# This file is part of the IndexSDK project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# IndexSDK is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Never silently build device kernels for a different chip than the deployment target.
if(NOT SOC_VERSION AND DEFINED ENV{SOC_VERSION})
    set(SOC_VERSION "$ENV{SOC_VERSION}" CACHE STRING "Target SoC for BinaryFlat TopK kernels")
endif()
if(NOT SOC_VERSION MATCHES "^Ascend910(B[1-4]|_93[0-9][0-9])$")
    message(FATAL_ERROR "BinaryFlat TopK requires an explicit A2/A3 SOC_VERSION, e.g. Ascend910B3 or Ascend910_9382")
endif()
set(ASCEND_CANN_PACKAGE_PATH ${ASCEND_TOOLKIT_PATH})
set(CMAKE_INSTALL_LIBDIR host/lib)
include(${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake)

ascendc_library(binary_flat_topk SHARED
    binary_flat_topk_prepare.cpp
    binary_flat_topk_gather.cpp
    binary_flat_topk_labels.cpp
    binary_flat_topk_merge.cpp
)
