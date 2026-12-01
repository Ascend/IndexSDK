# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under Mulan PSL v2. See the repository LICENSE for details.

file(GLOB_RECURSE libraries "${BM25_INSTALL_DIR}/libcust_opapi.so")
list(LENGTH libraries library_count)
if (NOT library_count EQUAL 1)
    message(FATAL_ERROR "Expected one BM25 ACLNN library under ${BM25_INSTALL_DIR}")
endif()
list(GET libraries 0 library)
get_filename_component(api_lib_dir "${library}" DIRECTORY)
get_filename_component(vendor "${api_lib_dir}/../.." ABSOLUTE)
if (NOT IS_DIRECTORY "${vendor}/op_api")
    message(FATAL_ERROR "Missing BM25 op_api directory under ${vendor}")
endif()
set(kernel_dir "${vendor}/op_impl/ai_core/tbe/kernel")
file(GLOB_RECURSE kernel_objects "${kernel_dir}/*.o")
if (NOT kernel_objects OR NOT EXISTS "${kernel_dir}/config/ascend950/binary_info_config.json")
    message(FATAL_ERROR "Missing Ascend950 BM25 kernel binaries under ${kernel_dir}")
endif()

# The regular SDK package already stages tiling and graph registrations for all operators.
file(INSTALL "${vendor}/op_api" DESTINATION "${OPP_INSTALL_DIR}")
file(INSTALL "${kernel_dir}" DESTINATION "${OPP_INSTALL_DIR}/op_impl/ai_core/tbe")
