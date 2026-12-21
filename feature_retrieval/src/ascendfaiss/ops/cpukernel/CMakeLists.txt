INCLUDE(${CMAKE_CURRENT_LIST_DIR}/../../cmake/AscendToolchain.cmake)
SET(AICPU_INI_2_JSON_PY  ${CMAKE_CURRENT_LIST_DIR}/../cmake/util/aicpu_parser_ini.py)

MACRO(GEN_OPS_INFO_FILE  op_type  output_dir  output_file_name_prefix)
    SET(INI_PATH  ${CMAKE_CURRENT_SOURCE_DIR}/op_info_cfg)
    EXECUTE_PROCESS(COMMAND  ls -1  ${INI_PATH}  OUTPUT_VARIABLE  SUB_DIRS)
    STRING(REPLACE  "\n" ";"  SUB_DIRS  ${SUB_DIRS})
    FOREACH(SUB_DIR  ${SUB_DIRS})
        IF(IS_DIRECTORY  ${INI_PATH}/${SUB_DIR})
            EXECUTE_PROCESS(COMMAND  find  ${INI_PATH}/${SUB_DIR}  -name  "*.ini"  OUTPUT_VARIABLE  INI_FILES)
            IF(NOT "x${INI_FILES}" STREQUAL "x")
                STRING(REPLACE  "\n" "\t"  INI_FILES  ${INI_FILES})
            ENDIF()
            IF(NOT  "x${INI_FILES}"  STREQUAL  "x")
                SET(output_file_name  ${output_file_name_prefix}_aicpu_kernel.json)
                ADD_CUSTOM_COMMAND(OUTPUT ${output_file_name}
                        COMMAND  mkdir -p  ${output_dir}
                        COMMAND  python3  ${AICPU_INI_2_JSON_PY}  ${INI_FILES}  ${output_dir}/${output_file_name}
                        DEPENDS ${INI_FILES})
                SET(OUTPUT_FILES ${OUTPUT_FILES} ${output_file_name})
            ELSE()
                MESSAGE(STATUS "ini file not exists.")
                EXECUTE_PROCESS(COMMAND mkdir -p ${output_dir})
            ENDIF()
        ENDIF()
    ENDFOREACH()
ENDMACRO(GEN_OPS_INFO_FILE)

SET(OUTPUT_FILES "")
GEN_OPS_INFO_FILE("" ${AICPU_OP_INFO_CFG_OUT_DIR} cust)
ADD_CUSTOM_TARGET(aicpu_ops_config_json  ALL DEPENDS  ${OUTPUT_FILES})

# =========================kernel compile============================
SET(AICPU_LIB_SUB_DIR opp/built-in/op_impl/aicpu/aicpu_kernel/lib)

FILE(GLOB_RECURSE KERNELS_SRCS KERNELS_SRCS
    ${CMAKE_CURRENT_LIST_DIR}/impl/*.cpp
)

# IVFSP owns these SoC-independent AICPU kernels. Full package builds stage
# them beside this project; direct operator builds use the canonical sources.
IF(NOT EXISTS ${CMAKE_CURRENT_LIST_DIR}/impl/topk_ivf_sp_cpu_kernel.cpp)
    SET(INDEXSDK_ROOT_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../../.." CACHE PATH
        "Path to the IndexSDK source tree")
    SET(IVFSP_AICPU_IMPL_DIR "${INDEXSDK_ROOT_DIR}/ivfsp_utils/src/ops_IVFSP/cpukernel/impl" CACHE PATH
        "Path to the IVFSP AICPU kernel sources")
    IF(NOT EXISTS "${IVFSP_AICPU_IMPL_DIR}")
        MESSAGE(FATAL_ERROR "IVFSP AICPU source directory does not exist: ${IVFSP_AICPU_IMPL_DIR}. "
            "Set -DIVFSP_AICPU_IMPL_DIR=/path/to/ivfsp_utils/src/ops_IVFSP/cpukernel/impl. "
            "For a fresh build, -DINDEXSDK_ROOT_DIR=/path/to/IndexSDK also sets the default. "
            "Override IVFSP_AICPU_IMPL_DIR explicitly when reusing a CMake cache.")
    ENDIF()
    LIST(APPEND KERNELS_SRCS
        ${IVFSP_AICPU_IMPL_DIR}/topk_ivf_sp_cpu_kernel.cpp
        ${IVFSP_AICPU_IMPL_DIR}/topk_ivfsp_l1_cpu_kernel.cpp
        ${IVFSP_AICPU_IMPL_DIR}/topk_multisearch_ivf_v2_cpu_kernel.cpp
        ${IVFSP_AICPU_IMPL_DIR}/transdata_shaped_sp_cpu_kernel.cpp
        ${IVFSP_AICPU_IMPL_DIR}/vec_l2sqr_sp_cpu_kernel.cpp)
    INCLUDE_DIRECTORIES(${IVFSP_AICPU_IMPL_DIR})
ENDIF()
INCLUDE_DIRECTORIES(${ASCEND_TOOLKIT_PATH}/${AICPU_LIB_SUB_DIR}/../inc)
INCLUDE_DIRECTORIES(${DRIVER_HOME}/driver/include/dvpp)
INCLUDE_DIRECTORIES(${DRIVER_HOME}/driver/kernel/libc_sec/include)
INCLUDE_DIRECTORIES(${CMAKE_CURRENT_LIST_DIR}/impl/utils)
INCLUDE_DIRECTORIES(${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/utils)
INCLUDE_DIRECTORIES(${CMAKE_CURRENT_LIST_DIR}/../../common/utils)
IF(NOT DEFINED CROARING_AMALGAM_C)
    INCLUDE(${CMAKE_CURRENT_LIST_DIR}/../../cmake/CRoaringAmalgam.cmake)
ENDIF()
INCLUDE_DIRECTORIES(${CROARING_AMALGAM_INCLUDE_DIR})
SET(LIBRARY_OUTPUT_PATH ${AICPU_OP_IMPL_OUT_DIR})
ADD_LIBRARY(${AICPU_KERNEL_TARGET} SHARED
    ${KERNELS_SRCS}
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/utils/Random.cpp
    ${CROARING_AMALGAM_C}
)
SET_SOURCE_FILES_PROPERTIES(${CROARING_AMALGAM_C} PROPERTIES COMPILE_FLAGS "-w")

TARGET_LINK_LIBRARIES(${AICPU_KERNEL_TARGET} PRIVATE
    -Wl,--whole-archive
    ${ASCEND_TOOLKIT_PATH}/${AICPU_LIB_SUB_DIR}/Ascend/libascend_protobuf.a
    -Wl,--no-whole-archive
    -s
    -Wl,-Bsymbolic
    -Wl,--exclude-libs=libascend_protobuf.a)

TARGET_LINK_LIBRARIES(${AICPU_KERNEL_TARGET} PRIVATE
    -Wl,--whole-archive
    ${ASCEND_TOOLKIT_PATH}/${AICPU_LIB_SUB_DIR}/Ascend/libcpu_kernels_context.a
    -Wl,--no-whole-archive)
