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

set(CMAKE_COMPILE ${CMAKE_CXX_COMPILER})

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/config.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/func.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/intf.cmake)

option(BUILD_BM25_ACLNN "Build and package the Ascend950 BM25 operators" ON)
if (BUILD_BM25_ACLNN AND NPU_TYPE MATCHES "^[Aa]scend950(PR)?$")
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
            SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/bm25
            INSTALL_DIR ${CMAKE_CURRENT_BINARY_DIR}/../bm25_aclnn_install
            CMAKE_ARGS -DASC_DIR=${ASC_DIR} -DASCEND_CANN_PACKAGE_PATH=${ASCEND_TOOLKIT_PATH}
                -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER} -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
                -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
            BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target binary
            INSTALL_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target install
            BUILD_ALWAYS TRUE)
    else()
        message(FATAL_ERROR "Ascend950 BM25 requires CANN Ascend C package tools (validated with CANN 9.2). "
            "Searched: ${bm25_asc_paths}. Set -DBUILD_BM25_ACLNN=OFF to build without BM25 operators.")
    endif()
endif()

get_system_info(SYSTEM_INFO)

# gen version.info
add_custom_target(gen_version_info ALL
        COMMAND ${CMAKE_COMMAND} -E make_directory ${OPP_INSTALL_DIR}
        COMMAND bash ${GEN_VERSION_FINO_SH} ${ASCEND_TOOLKIT_PATH} ${OPP_INSTALL_DIR}
)
