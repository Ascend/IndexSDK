CMAKE_MINIMUM_REQUIRED(VERSION 3.13)
PROJECT(ascendhost_test)

INCLUDE(${CMAKE_CURRENT_LIST_DIR}/../../cmake/utils.cmake)

IF (NOT DEFINED ASCEND_HOME)
    SET(ASCEND_HOME  /usr/local/Ascend  CACHE  STRING "")
ENDIF()
IF (NOT DEFINED FAISS_HOME)
    SET(FAISS_HOME  /usr/local/  CACHE  STRING "")
ENDIF()
IF (NOT DEFINED ASCEND_TOOLKIT_PATH)
    SET(ASCEND_TOOLKIT_PATH  /usr/local/Ascend/ascend-toolkit/latest)
ENDIF()

SET(CMAKE_CXX_STANDARD 17)
SET(CMAKE_C_COMPILER   gcc)
SET(CMAKE_CXX_COMPILER g++)
SET(CMAKE_SKIP_BUILD_RPATH  TRUE)

ADD_COMPILE_OPTIONS(
    -fPIC  -fstack-protector-all  -Wall  -fno-strict-aliasing  -Wreturn-type
    -D_FORTIFY_SOURCE=2  -frename-registers  -fpeel-loops  -fopenmp  -O3
    -DHOSTCPU  -DUSE_ACL_INTERFACE_V2)

ADD_LINK_OPTIONS(
    -Wl,-z,relro  -Wl,-z,now  -Wl,-z,noexecstack  -s)

SET(TARGET_LIBRARY         ascendfaiss_host)
SET(TARGET_LIBRARY_RENAME  ascendfaiss)

IF(HITEST)
    SET_PROPERTY(GLOBAL PROPERTY RULE_LAUNCH_COMPILE hitestwrapper)
    SET_PROPERTY(GLOBAL PROPERTY RULE_LAUNCH_LINK hitestwrapper)
ENDIF()

# CMAKE_SOURCE_DIR: top level of the source tree
SET(ASCENDFAISS_HOST_SRC
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/AscendCloner.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/AscendClonerOptions.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/AscendIndex.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/AscendIndexFlat.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/AscendIndexInt8.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/AscendIndexInt8Flat.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/AscendIndexIVF.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/AscendIndexIVFSQ.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/AscendIndexSQ.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/AscendMultiIndexSearch.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/custom/AscendClustering.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/custom/AscendIndexFlatAT.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/custom/AscendIndexFlatATInt8.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/custom/AscendIndexIVFSQFuzzy.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/custom/AscendIndexIVFSQC.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/custom/AscendIndexIVFSQT.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/impl/AscendIndexFlatImpl.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/impl/AscendIndexImpl.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/impl/AscendIndexInt8Impl.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/impl/AscendIndexInt8FlatImpl.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/impl/AscendIndexIVFImpl.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/impl/AscendIndexIVFSQImpl.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/impl/AscendIndexSQImpl.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/custom/impl/AscendIndexFlatATImpl.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/custom/impl/AscendIndexFlatATInt8Impl.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/custom/impl/AscendIndexIVFSQFuzzyImpl.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/custom/impl/AscendIndexIVFSQCImpl.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/custom/impl/AscendIndexIVFSQTImpl.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/utils/fp16.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/utils/MergeResUtils.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/StandardAscendResources.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/ThreadSafeStandardAscendResources.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/impl/AuxIndexStructures.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/impl/Index.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/impl/IndexFlat.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/impl/IndexFlatIP.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/impl/IndexFlatL2.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/impl/IndexInt8.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/impl/IndexInt8Flat.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/impl/IndexInt8FlatL2.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/impl/IndexInt8FlatCos.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/impl/IndexIVF.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/impl/IndexIVFSQ.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/impl/IndexIVFSQL2.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/impl/Int8L2Norm.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/impl/IndexSQ.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/impl/IndexSQIP.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/impl/IndexSQL2.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/impl_custom/IndexFlatAT.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/impl_custom/IndexFlatATSub.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/impl_custom/IndexFlatATInt8.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/utils/AscendMemory.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/utils/AscendOpDesc.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/utils/AscendOperator.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/utils/AscendStackMemory.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/utils/AscendUtils.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/utils/AscendRWLock.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/utils/DeviceMemMng.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/utils/MemorySpace.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/utils/MemDebug.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/utils/DeviceMemArena.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/utils/DistComputeOpsManager.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/utils/ThreadSafeDistComputeOpsManager.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/utils/Random.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/utils/TopkOp.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/impl/AscendClusteringImpl.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/impl/HeteroBlockGroupMgrImpl.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/index/IndexFlatIPAicpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/index/IndexFlatL2Aicpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/index/IndexInt8FlatL2Aicpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/index/IndexInt8FlatCosAicpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/index/IndexIVFSQIPAicpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/index/IndexIVFSQL2Aicpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/index/IndexSQIPAicpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/index/IndexSQL2Aicpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/index_custom/IndexFlatAT.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/index_custom/IndexFlatATAicpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/index_custom/IndexFlatATInt8Aicpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/index_custom/IndexFlatATSubAicpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/index_custom/IndexIVFSQCIPAicpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/index_custom/IndexIVFSQTIPAicpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/index_custom/IndexInt8FlatApproxL2Aicpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/rpc-local/AscendRpcLocal.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/rpc-local/AscendRpcLocalIndexFlat.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/rpc-local/AscendRpcLocalIndexInt8Flat.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/rpc-local/AscendRpcLocalIndexInt8.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/rpc-local/AscendRpcLocalIndexFlatAT.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/rpc-local/AscendRpcLocalIndexFlatATInt8.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/rpc-local/AscendRpcLocalIndexIVF.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/rpc-local/AscendRpcLocalIndexIVFSQ.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/rpc-local/AscendRpcLocalIndexIVFSQC.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/rpc-local/AscendRpcLocalIndexIVFSQT.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/src/rpc-local/AscendRpcLocalIndexSQ.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../../common/threadpool/AscendThreadPool.cpp
)

INCLUDE_DIRECTORIES(ASCENDFAISS_HOST_INC_DIR
    ${CMAKE_CURRENT_LIST_DIR}/../../
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend
    ${CMAKE_CURRENT_LIST_DIR}/../../ascend/utils
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/impl
    ${CMAKE_CURRENT_LIST_DIR}/../../ascenddaemon/utils
    ${CMAKE_CURRENT_LIST_DIR}/../../common
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/include
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/include/impl
    ${CMAKE_CURRENT_LIST_DIR}/../../ascendhost/include/index
    ${FAISS_HOME}/include
    ${ASCEND_TOOLKIT_PATH}/include
    ${ASCEND_HOME}/driver/include/dvpp
)

LINK_DIRECTORIES(
    ${FAISS_HOME}/lib
    ${ASCEND_TOOLKIT_PATH}/lib64
    ${PROTOBUF_HOME}/lib
)

FILE(GLOB TEST_SRC_FILES "TestAscendIndex*.cpp")
LIST(FILTER TEST_SRC_FILES EXCLUDE REGEX "/TestAscendIndexBm25DT[.]cpp$")
FOREACH(FILE_PATH ${TEST_SRC_FILES})
    STRING(REGEX REPLACE ".+/(.+)\\..*" "\\1" FILE_NAME ${FILE_PATH})

    IF(TARGET ascendfaiss_host)
        ADD_EXECUTABLE(${FILE_NAME} ${FILE_PATH})
        TARGET_LINK_LIBRARIES(${FILE_NAME} ascendfaiss_host)
    ELSE()
        ADD_EXECUTABLE(${FILE_NAME} ${FILE_PATH} ${ASCENDFAISS_HOST_SRC})
    ENDIF()
    TARGET_LINK_LIBRARIES(${FILE_NAME} faiss protobuf ascendcl openblas gtest c_sec dl)

    ADD_TEST(NAME ${FILE_NAME}
        COMMAND ${FILE_NAME} --gtest_output=xml
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/test)
ENDFOREACH(FILE_PATH)

OPTION(ENABLE_BM25_DT "Include Ascend950PR BM25 device tests using ATC-generated OMs" OFF)
IF(ENABLE_BM25_DT)
    IF(NOT TARGET ascendfaiss_host)
        MESSAGE(FATAL_ERROR "ENABLE_BM25_DT requires the IndexSDK Host library target")
    ENDIF()
    ADD_EXECUTABLE(TestAscendIndexBm25DT TestAscendIndexBm25DT.cpp)
    TARGET_LINK_LIBRARIES(TestAscendIndexBm25DT ascendfaiss_host ascendcl gtest)
    TARGET_COMPILE_OPTIONS(TestAscendIndexBm25DT PRIVATE -ffp-contract=off -fno-fast-math)
    ADD_TEST(NAME TestAscendIndexBm25DT
        COMMAND ${CMAKE_COMMAND} -E env "BM25_DT_HOST_LIB=$<TARGET_FILE_DIR:ascendfaiss_host>"
            bash "${CMAKE_CURRENT_LIST_DIR}/../../../../test/run_dt.sh" --bm25
            "$<TARGET_FILE:TestAscendIndexBm25DT>" "${CMAKE_CURRENT_LIST_DIR}/../.." ""
            "${CMAKE_BINARY_DIR}/test"
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/test)
ENDIF()
