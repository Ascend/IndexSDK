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

function(get_system_info SYSTEM_INFO)
  if (UNIX)
    execute_process(COMMAND grep -i ^id= /etc/os-release OUTPUT_VARIABLE TEMP)
    string(REGEX REPLACE "\n|id=|ID=|\"" "" SYSTEM_NAME ${TEMP})
    set(${SYSTEM_INFO} ${SYSTEM_NAME}_${CMAKE_SYSTEM_PROCESSOR} PARENT_SCOPE)
  elseif (WIN32)
    message(STATUS "System is Windows. Only for pre-build.")
  else ()
    message(FATAL_ERROR "${CMAKE_SYSTEM_NAME} not support.")
  endif ()
endfunction()

function(opbuild)
  message(STATUS "Opbuild generating sources")
  cmake_parse_arguments(OPBUILD "" "OUT_DIR;PROJECT_NAME;ACCESS_PREFIX" "OPS_SRC" ${ARGN})
  # Operator registration drives the metadata generated at configure time.
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${OPBUILD_OPS_SRC})
  execute_process(COMMAND ${CMAKE_COMPILE} -fPIC -shared -std=c++11 ${OPBUILD_OPS_SRC} -D_GLIBCXX_USE_CXX11_ABI=0
                  -I ${ASCEND_TOOLKIT_PATH}/include -L ${ASCEND_TOOLKIT_PATH}/lib64 -lexe_graph -lregister -ltiling_api
                  -o ${OPBUILD_OUT_DIR}/libascend_all_ops.so
                  RESULT_VARIABLE EXEC_RESULT
                  OUTPUT_VARIABLE EXEC_INFO
                  ERROR_VARIABLE  EXEC_ERROR
  )
  if (NOT "${EXEC_RESULT}" STREQUAL "0")
    message("build ops lib info: ${EXEC_INFO}")
    message("build ops lib error: ${EXEC_ERROR}")
    message(FATAL_ERROR "opbuild run failed!")
  endif()
  set(proj_env "")
  set(prefix_env "")
  if (NOT "${OPBUILD_PROJECT_NAME}x" STREQUAL "x")
    set(proj_env "OPS_PROJECT_NAME=${OPBUILD_PROJECT_NAME}")
  endif()
  if (NOT "${OPBUILD_ACCESS_PREFIX}x" STREQUAL "x")
    set(prefix_env "OPS_DIRECT_ACCESS_PREFIX=${OPBUILD_ACCESS_PREFIX}")
  endif()
  execute_process(COMMAND ${CMAKE_COMMAND} -E env OPS_ACLNN_GEN=0 ${proj_env} ${prefix_env}
                          ${ASCEND_TOOLKIT_PATH}/toolkit/tools/opbuild/op_build
                          ${OPBUILD_OUT_DIR}/libascend_all_ops.so ${OPBUILD_OUT_DIR}
                  RESULT_VARIABLE EXEC_RESULT
                  OUTPUT_VARIABLE EXEC_INFO
                  ERROR_VARIABLE  EXEC_ERROR
  )
  if (NOT "${EXEC_RESULT}" STREQUAL "0")
    message("opbuild ops info: ${EXEC_INFO}")
    message("opbuild ops error: ${EXEC_ERROR}")
    message(FATAL_ERROR "op_build failed to generate operator sources")
  endif()
  message(STATUS "Opbuild generating sources - done")
endfunction()

function(add_ops_info_target)
  cmake_parse_arguments(OPINFO "" "TARGET;OPS_INFO;OUTPUT;INSTALL_DIR" "" ${ARGN})
  get_filename_component(opinfo_file_path "${OPINFO_OUTPUT}" DIRECTORY)
  add_custom_command(OUTPUT ${OPINFO_OUTPUT}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${opinfo_file_path}
      COMMAND ${ASCEND_PYTHON_EXECUTABLE} ${INI_2_JSON_PY}
              ${OPINFO_OPS_INFO} ${OPINFO_OUTPUT}
      DEPENDS ${OPINFO_OPS_INFO} ${INI_2_JSON_PY}
      VERBATIM
  )
  add_custom_target(${OPINFO_TARGET} ALL
      DEPENDS ${OPINFO_OUTPUT}
  )
  install(FILES ${OPINFO_OUTPUT}
          DESTINATION ${OPINFO_INSTALL_DIR}
  )
endfunction()

function(add_ops_compile_options OP_TYPE)
  cmake_parse_arguments(OP_COMPILE "" "OP_TYPE" "COMPUTE_UNIT;OPTIONS" ${ARGN})
  file(APPEND ${ASCEND_AUTOGEN_PATH}/${CUSTOM_COMPILE_OPTIONS}
       "${OP_TYPE},${OP_COMPILE_COMPUTE_UNIT},${OP_COMPILE_OPTIONS}\n")
endfunction()

function(add_ops_impl_target)
  cmake_parse_arguments(OPIMPL "" "TARGET;IMPL_DIR;OUT_DIR;INSTALL_DIR" "OPS_INFO;OPS_BATCH;OPS_ITERATE" ${ARGN})
  add_custom_command(OUTPUT ${OPIMPL_OUT_DIR}/.impl_timestamp_${OPIMPL_TARGET}
      COMMAND mkdir -m 700 -p ${OPIMPL_OUT_DIR}/dynamic
      COMMAND ${ASCEND_PYTHON_EXECUTABLE} ${ASENDC_IMPL_BUILD_PY}
              "${OPIMPL_OPS_INFO}"
              "${OPIMPL_OPS_BATCH}" "${OPIMPL_OPS_ITERATE}"
              ${OPIMPL_IMPL_DIR}
              ${OPIMPL_OUT_DIR}/dynamic
              ${ASCEND_AUTOGEN_PATH}

      COMMAND rm -rf ${OPIMPL_OUT_DIR}/.impl_timestamp_${OPIMPL_TARGET}
      COMMAND touch ${OPIMPL_OUT_DIR}/.impl_timestamp_${OPIMPL_TARGET}
      DEPENDS ${OPIMPL_OPS_INFO}
              ${ASENDC_IMPL_BUILD_PY}
      VERBATIM
  )
  add_custom_target(${OPIMPL_TARGET} ALL
      DEPENDS ${OPIMPL_OUT_DIR}/.impl_timestamp_${OPIMPL_TARGET})
endfunction()

set(bm25_kernel_dir "${CMAKE_CURRENT_LIST_DIR}/../op_kernel")
set(bm25_ops bm25_fused_score_top_k bm25_top_k_merge bm25_merge_sections)
if(NPU_TYPE MATCHES "^(A2|A3|910B)$")
    set(bm25_units ascend910b ascend910_93)
    set(bm25_header bm25_top_k.h)
    set(merge_headers KERNEL_DIR ./)
elseif(NPU_TYPE MATCHES "^[Aa]scend950(PR)?$")
    set(bm25_units ascend950)
    set(bm25_suffix "_simt")
    set(bm25_header bm25_fused_score_top_k_layout.h)
endif()

# Keep the canonical CANN kernel names for binary builds and dynamic ATC sources.
function(bm25_stage_kernels dest)
    foreach(op IN LISTS bm25_ops)
        configure_file("${bm25_kernel_dir}/${op}${bm25_suffix}.cpp" "${dest}/${op}.cpp" COPYONLY)
    endforeach()
    configure_file("${bm25_kernel_dir}/${bm25_header}" "${dest}/${bm25_header}" COPYONLY)
endfunction()

# Called by prepare_op_package after the binary build.
if(CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
    cmake_minimum_required(VERSION 3.13)
    if(NOT bm25_units)
        message(FATAL_ERROR "Unsupported BM25 platform: ${NPU_TYPE}")
    endif()
    file(GLOB_RECURSE libraries "${BM25_INSTALL_DIR}/libcust_opapi.so")
    list(LENGTH libraries library_count)
    if (NOT library_count EQUAL 1)
        message(FATAL_ERROR "Expected one BM25 ACLNN library under ${BM25_INSTALL_DIR}")
    endif()
    get_filename_component(api_lib_dir "${libraries}" DIRECTORY)
    get_filename_component(vendor "${api_lib_dir}/../.." ABSOLUTE)
    set(kernel_dir "${vendor}/op_impl/ai_core/tbe/kernel")
    foreach(unit IN LISTS bm25_units)
        set(config "${kernel_dir}/config/${unit}/binary_info_config.json")
        if(unit STREQUAL "ascend950")
            file(GLOB_RECURSE objects "${kernel_dir}/*.o")
        else()
            file(GLOB_RECURSE objects RELATIVE "${kernel_dir}/${unit}" "${kernel_dir}/${unit}/*.o")
        endif()
        if(NOT objects OR NOT EXISTS "${config}")
            message(FATAL_ERROR "Missing ${unit} BM25 kernel binaries or configuration under ${kernel_dir}")
        endif()
        file(SIZE "${config}" config_size)
        if(config_size EQUAL 0)
            message(FATAL_ERROR "Empty BM25 kernel configuration: ${config}")
        endif()
        if(ascend910b IN_LIST bm25_units)
            string(TOLOWER "${objects}" names)
            string(REPLACE "_" "" names "${names}")
            foreach(op IN LISTS bm25_ops)
                string(REPLACE "_" "" key "${op}")
                if(NOT names MATCHES "${key}")
                    message(FATAL_ERROR "Missing ${unit} binary for ${op}")
                endif()
            endforeach()
        endif()
    endforeach()
    bm25_stage_kernels("${OPP_INSTALL_DIR}/op_impl/ai_core/tbe/${VENDOR_NAME}_impl/dynamic")
    file(INSTALL "${vendor}/op_api" DESTINATION "${OPP_INSTALL_DIR}")
    file(INSTALL "${kernel_dir}" DESTINATION "${OPP_INSTALL_DIR}/op_impl/ai_core/tbe")
endif()
