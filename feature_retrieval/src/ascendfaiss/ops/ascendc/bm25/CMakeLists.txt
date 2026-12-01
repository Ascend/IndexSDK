# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under Mulan PSL v2. See the repository LICENSE for details.

cmake_minimum_required(VERSION 3.16)
project(indexsdk_bm25_ops LANGUAGES C CXX)

set(vendor_name mxIndex)
# SDK installer target Ascend950PR uses the CANN compute unit ascend950.
set(ASCEND_COMPUTE_UNIT ascend950)
set(ASCEND_AUTOGEN_PATH ${CMAKE_CURRENT_BINARY_DIR}/autogen)
find_package(ASC REQUIRED CONFIG)

npu_op_package(${vendor_name} TYPE RUN CONFIG
    ENABLE_SOURCE_PACKAGE False
    ENABLE_BINARY_PACKAGE True
    ENABLE_CPACK False
    INSTALL_PATH ${CMAKE_INSTALL_PREFIX})

set(host_sources
    ${CMAKE_CURRENT_LIST_DIR}/../op_host/bm25_fused_score_top_k.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../op_host/bm25_top_k_merge.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../op_host/bm25_merge_sections.cpp)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    ${host_sources}
    ${CMAKE_CURRENT_LIST_DIR}/../op_kernel/bm25_fused_score_top_k_layout.h
    ${CMAKE_CURRENT_LIST_DIR}/../op_host/bm25_fused_score_top_k_tiling.h
    ${CMAKE_CURRENT_LIST_DIR}/../op_host/bm25_top_k_merge_tiling.h
    ${CMAKE_CURRENT_LIST_DIR}/../op_host/bm25_merge_sections_tiling.h)
npu_op_code_gen(SRC ${host_sources} OUT_DIR ${ASCEND_AUTOGEN_PATH} PACKAGE ${vendor_name})

set(api_sources
    ${ASCEND_AUTOGEN_PATH}/aclnn_bm25_fused_score_top_k.cpp
    ${ASCEND_AUTOGEN_PATH}/aclnn_bm25_top_k_merge.cpp
    ${ASCEND_AUTOGEN_PATH}/aclnn_bm25_merge_sections.cpp)
set_source_files_properties(${api_sources} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN ${api_sources})
npu_op_library(cust_optiling TILING ${host_sources})
npu_op_package_add(${vendor_name} LIBRARY cust_opapi cust_optiling)

# CANN stages sibling headers only when the kernel source directory is declared.
npu_op_kernel_sources(bm25_kernels OP_TYPE Bm25FusedScoreTopK
    KERNEL_DIR ./ KERNEL_FILE bm25_fused_score_top_k.cpp)
npu_op_kernel_sources(bm25_kernels OP_TYPE Bm25TopKMerge KERNEL_FILE bm25_top_k_merge.cpp)
npu_op_kernel_sources(bm25_kernels OP_TYPE Bm25MergeSections KERNEL_FILE bm25_merge_sections.cpp)
npu_op_kernel_library(bm25_kernels SRC_BASE ${CMAKE_CURRENT_LIST_DIR}/../op_kernel TILING_LIBRARY cust_optiling)
npu_op_package_add(${vendor_name} LIBRARY bm25_kernels)
