# This file is part of the IndexSDK project.
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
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

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/func.cmake)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${bm25_kernel_dir}/bm25_fused_score_top_k_layout.h")
foreach(op IN LISTS bm25_ops)
    set(host_source "${CMAKE_CURRENT_SOURCE_DIR}/op_host/${op}.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${host_source}"
        "${CMAKE_CURRENT_SOURCE_DIR}/op_host/${op}_tiling.h")
    if(bm25_units MATCHES "ascend910b")
        set(wrapper "${CMAKE_CURRENT_BINARY_DIR}/${op}.cpp")
        file(WRITE "${wrapper}" "#define INDEXSDK_BM25_A2_A3 1\n#include \"${host_source}\"\n")
        set(host_source "${wrapper}")
    endif()
    list(APPEND bm25_host_sources "${host_source}")
    list(APPEND bm25_api_sources "${CMAKE_CURRENT_BINARY_DIR}/autogen/aclnn_${op}.cpp")
endforeach()

# CANN defines its own cust_optiling target in the external build.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.16)
    project(indexsdk_bm25_ops LANGUAGES C CXX)
    set(vendor_name mxIndex)
    set(ASCEND_COMPUTE_UNIT ${bm25_units})
    set(ASCEND_AUTOGEN_PATH ${CMAKE_CURRENT_BINARY_DIR}/autogen)
    find_package(ASC REQUIRED CONFIG)
    npu_op_package(${vendor_name} TYPE RUN CONFIG ENABLE_SOURCE_PACKAGE False
        ENABLE_BINARY_PACKAGE True ENABLE_CPACK False INSTALL_PATH ${CMAKE_INSTALL_PREFIX})
    npu_op_code_gen(SRC ${bm25_host_sources} OUT_DIR ${ASCEND_AUTOGEN_PATH} PACKAGE ${vendor_name})
    set_source_files_properties(${bm25_api_sources} PROPERTIES GENERATED TRUE)
    npu_op_library(cust_opapi ACLNN ${bm25_api_sources})
    npu_op_library(cust_optiling TILING ${bm25_host_sources})
    npu_op_package_add(${vendor_name} LIBRARY cust_opapi cust_optiling)
    bm25_stage_kernels("${CMAKE_CURRENT_BINARY_DIR}/op_kernel")
    npu_op_kernel_sources(bm25_kernels OP_TYPE Bm25FusedScoreTopK KERNEL_DIR ./ KERNEL_FILE bm25_fused_score_top_k.cpp)
    npu_op_kernel_sources(bm25_kernels OP_TYPE Bm25TopKMerge ${merge_headers} KERNEL_FILE bm25_top_k_merge.cpp)
    npu_op_kernel_sources(bm25_kernels OP_TYPE Bm25MergeSections ${merge_headers} KERNEL_FILE bm25_merge_sections.cpp)
    npu_op_kernel_library(bm25_kernels SRC_BASE "${CMAKE_CURRENT_BINARY_DIR}/op_kernel" TILING_LIBRARY cust_optiling)
    npu_op_package_add(${vendor_name} LIBRARY bm25_kernels)
    return()
endif()

set(CMAKE_COMPILE ${CMAKE_CXX_COMPILER})

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/config.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/intf.cmake)

option(BUILD_BM25_ACLNN "Build and package the BM25 operators for the target platform" ON)
if (BUILD_BM25_ACLNN AND bm25_units)
    set(bm25_aclnn_enabled ON)
else()
    set(bm25_aclnn_enabled OFF)
endif()

add_subdirectory(op_host)
add_subdirectory(op_kernel)

if (bm25_aclnn_enabled)
    set(bm25_asc_paths "${ASCEND_TOOLKIT_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
        "${ASCEND_TOOLKIT_PATH}/tools/tikcpp/ascendc_kernel_cmake")
    find_package(ASC QUIET CONFIG PATHS ${bm25_asc_paths} NO_DEFAULT_PATH)
    if (ASC_FOUND AND COMMAND npu_op_package)
        include(ExternalProject)
        ExternalProject_Add(bm25_aclnn_package
            SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}
            PREFIX ${CMAKE_CURRENT_BINARY_DIR}/bm25_package_${NPU_TYPE}
            INSTALL_DIR ${CMAKE_CURRENT_BINARY_DIR}/../bm25_aclnn_install/${NPU_TYPE}
            CMAKE_ARGS -DASC_DIR=${ASC_DIR} -DASCEND_CANN_PACKAGE_PATH=${ASCEND_TOOLKIT_PATH}
                -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER} -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
                -DNPU_TYPE=${NPU_TYPE} -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
            BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target binary
            INSTALL_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target install
            BUILD_ALWAYS TRUE)
    else()
        message(FATAL_ERROR "BM25 on ${NPU_TYPE} requires CANN Ascend C package tools. "
            "Searched: ${bm25_asc_paths}. Set -DBUILD_BM25_ACLNN=OFF to build without BM25 operators.")
    endif()
endif()

get_system_info(SYSTEM_INFO)

# gen version.info
add_custom_target(gen_version_info ALL
        COMMAND ${CMAKE_COMMAND} -E make_directory ${OPP_INSTALL_DIR}
        COMMAND bash ${GEN_VERSION_FINO_SH} ${ASCEND_TOOLKIT_PATH} ${OPP_INSTALL_DIR}
)
