/*
 * -------------------------------------------------------------------------
 * This file is part of the IndexSDK project.
 * Copyright (c) 2025 Huawei Technologies Co.,Ltd.
 *
 * IndexSDK is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *
 *          http://license.coscl.org.cn/MulanPSL2
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 * -------------------------------------------------------------------------
 */

#include "index_custom/IndexIVFSPSQL2Aicpu.h"

#include <ascendsearch/ascend/utils/fp16.h>
#include <omp.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>

#include "ascend/AscendIndex.h"
#include "ascenddaemon/impl_custom/IndexIVFSPSQL2.h"
#include "ascenddaemon/utils/AscendTensor.h"
#include "ascenddaemon/utils/Limits.h"
#include "common/utils/CommonUtils.h"
#include "common/utils/SocUtils.h"
#include "index_custom/IndexIVFSPSQL2AicpuInternal.h"
#include "ops/cpukernel/impl/utils/kernel_shared_def.h"
namespace ascendSearch
{
using namespace ivfsp_internal;
namespace
{
const int FLAT_BLOCK_SIZE = 16384 * 16;
const int SP_SQ_BURST_LEN = 64;
using faiss::ascendSearch::SocUtils;
const int MASK_SIZE = 64;
const int ID_BLOCKS = 4;
const int TS_SIZE = 8;
const int BIT_OF_UINT16 = 16;
const int MAX_MULTI_INDEX_BATCH = 32;

APP_ERROR CopyMultiSearchChunkResults(int chunkBegin, int chunkSize, int n, int batchSize, int k,
                                      AscendTensor<float16_t, DIMS_3> &outDists,
                                      AscendTensor<int64_t, DIMS_3> &outIndices, float16_t *distances, idx_t *labels)
{
    const size_t resultElements = static_cast<size_t>(batchSize) * static_cast<size_t>(k);
    const size_t resultBytes = resultElements * sizeof(float16_t);
    const size_t labelBytes = resultElements * sizeof(idx_t);
    aclError ret = ACL_SUCCESS;
    if (chunkSize > 1 && batchSize == n)
    {
        const size_t resultOffset = static_cast<size_t>(chunkBegin) * resultElements;
        ret = aclrtMemcpy(distances + resultOffset, resultBytes * static_cast<size_t>(chunkSize), outDists.data(),
                          resultBytes * static_cast<size_t>(chunkSize), ACL_MEMCPY_DEVICE_TO_HOST);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Mem operator error %d", ret);
        ret = aclrtMemcpy(labels + resultOffset, labelBytes * static_cast<size_t>(chunkSize), outIndices.data(),
                          labelBytes * static_cast<size_t>(chunkSize), ACL_MEMCPY_DEVICE_TO_HOST);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Mem operator error %d", ret);
    }
    else if (chunkSize == 1)
    {
        const size_t resultOffset = static_cast<size_t>(chunkBegin) * static_cast<size_t>(n) * static_cast<size_t>(k);
        ret =
            aclrtMemcpy(distances + resultOffset, resultBytes, outDists.data(), resultBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Mem operator error %d", ret);
        ret = aclrtMemcpy(labels + resultOffset, labelBytes, outIndices.data(), labelBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Mem operator error %d", ret);
    }
    else
    {
        std::vector<float16_t> chunkDists(static_cast<size_t>(chunkSize) * resultElements);
        std::vector<idx_t> chunkLabels(static_cast<size_t>(chunkSize) * resultElements);
        ret = aclrtMemcpy(chunkDists.data(), resultBytes * static_cast<size_t>(chunkSize), outDists.data(),
                          resultBytes * static_cast<size_t>(chunkSize), ACL_MEMCPY_DEVICE_TO_HOST);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Mem operator error %d", ret);
        ret = aclrtMemcpy(chunkLabels.data(), labelBytes * static_cast<size_t>(chunkSize), outIndices.data(),
                          labelBytes * static_cast<size_t>(chunkSize), ACL_MEMCPY_DEVICE_TO_HOST);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Mem operator error %d", ret);
        for (int localIndex = 0; localIndex < chunkSize; ++localIndex)
        {
            const size_t indexId = static_cast<size_t>(chunkBegin + localIndex);
            const size_t resultOffset = indexId * static_cast<size_t>(n) * static_cast<size_t>(k);
            std::copy_n(chunkDists.data() + static_cast<size_t>(localIndex) * resultElements, resultElements,
                        distances + resultOffset);
            std::copy_n(chunkLabels.data() + static_cast<size_t>(localIndex) * resultElements, resultElements,
                        labels + resultOffset);
        }
    }
    return APP_ERR_OK;
}

struct MultiSearchBufferSizes
{
    uint32_t opFlagBytes;
    uint32_t attrsBytes;
    uint32_t opSizeBytes;
    uint32_t normOffsetBytes;
    uint32_t codeBookOffsetBytes;
    uint32_t listOffsetBytes;
    uint32_t totalBytes;
};

bool CheckedProduct(std::initializer_list<size_t> factors, size_t &result)
{
    result = 1;
    for (size_t factor : factors)
    {
        if (factor != 0 && result > std::numeric_limits<size_t>::max() / factor)
        {
            return false;
        }
        result *= factor;
    }
    return true;
}

bool CalculateMultiSearchBufferSizes(int n, int indexSize, int tiles, int maxScanSeg, int handleBatch,
                                     MultiSearchBufferSizes &sizes)
{
    if (n <= 0 || indexSize <= 0 || tiles <= 0 || maxScanSeg <= 0 || handleBatch <= 0)
    {
        return false;
    }

    size_t entryCount = 0;
    size_t opFlagBytes = 0;
    size_t attrsBytes = 0;
    size_t opSizeBytes = 0;
    size_t normOffsetBytes = 0;
    size_t codeBookOffsetBytes = 0;
    size_t listOffsetBytes = 0;
    size_t idsBytes = 0;
    if (!CheckedProduct({static_cast<size_t>(n), static_cast<size_t>(indexSize), static_cast<size_t>(tiles),
                         static_cast<size_t>(maxScanSeg), static_cast<size_t>(handleBatch)},
                        entryCount) ||
        !CheckedProduct({static_cast<size_t>(n), static_cast<size_t>(indexSize), static_cast<size_t>(tiles),
                         static_cast<size_t>(maxScanSeg), static_cast<size_t>(SocUtils::GetIVFSPCoreNum()),
                         static_cast<size_t>(FLAG_SIZE), sizeof(uint16_t)},
                        opFlagBytes) ||
        !CheckedProduct({static_cast<size_t>(aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_IDX_COUNT), sizeof(int64_t),
                         static_cast<size_t>(n)},
                        attrsBytes) ||
        !CheckedProduct({entryCount, sizeof(uint32_t)}, opSizeBytes) ||
        !CheckedProduct({entryCount, sizeof(uint64_t)}, normOffsetBytes) ||
        !CheckedProduct({entryCount, sizeof(uint64_t)}, codeBookOffsetBytes) ||
        !CheckedProduct({entryCount, sizeof(uint64_t)}, listOffsetBytes) ||
        !CheckedProduct({entryCount, sizeof(idx_t)}, idsBytes))
    {
        return false;
    }

    size_t totalBytes = 0;
    for (size_t bytes :
         {opFlagBytes, attrsBytes, opSizeBytes, normOffsetBytes, codeBookOffsetBytes, listOffsetBytes, idsBytes})
    {
        if (totalBytes > std::numeric_limits<size_t>::max() - bytes)
        {
            return false;
        }
        totalBytes += bytes;
    }

    const size_t maxUint32 = std::numeric_limits<uint32_t>::max();
    if (entryCount > static_cast<size_t>(std::numeric_limits<int>::max()) || totalBytes > maxUint32 ||
        opFlagBytes > maxUint32 || attrsBytes > maxUint32 || opSizeBytes > maxUint32 || normOffsetBytes > maxUint32 ||
        codeBookOffsetBytes > maxUint32 || listOffsetBytes > maxUint32 || idsBytes > maxUint32)
    {
        return false;
    }

    sizes = {static_cast<uint32_t>(opFlagBytes),         static_cast<uint32_t>(attrsBytes),
             static_cast<uint32_t>(opSizeBytes),         static_cast<uint32_t>(normOffsetBytes),
             static_cast<uint32_t>(codeBookOffsetBytes), static_cast<uint32_t>(listOffsetBytes),
             static_cast<uint32_t>(totalBytes)};
    return true;
}

void BuildCidMaskLut(const uint32_t *filters, int32_t *lut)
{
    for (int combination = 0; combination < (1 << ID_BLOCKS); ++combination)
    {
        uint32_t selectedMask = 0;
        for (int block = 0; block < ID_BLOCKS; ++block)
        {
            if ((combination & (1 << block)) != 0)
            {
                selectedMask |= filters[block];
            }
        }
        lut[combination] = static_cast<int32_t>(selectedMask);
    }
}

int GetCombinedPairBatch(int remaining)
{
    for (int batch : {16, 8, 4, 2})
    {
        if (remaining >= batch)
        {
            return batch;
        }
    }
    return 1;
}

const int HELPER_SIZE = 128;
const int QUERY_NUM = 1024;

int GetL2QueryBatch(int queryNum)
{
    if (queryNum == 9)
    {
        return 9;
    }
    if (queryNum >= 4)
    {
        return 4;
    }
    if (queryNum >= 2)
    {
        return 2;
    }
    return 1;
}
}  // namespace

IndexIVFSPSQL2Aicpu::IndexIVFSPSQL2Aicpu(int dim, int dim2, int k, int nlist, bool encodeResidual, int nprobes,
                                         int searchListSize, int handleBatch, bool filterable, int64_t resourceSize)
    : IndexIVFSPSQL2(dim, dim2, k, nlist, encodeResidual, nprobes, searchListSize, handleBatch, filterable,
                     resourceSize)
{
}

IndexIVFSPSQL2Aicpu::~IndexIVFSPSQL2Aicpu()
{
    // Pinned memory must outlive every asynchronous transfer, including errors.
    if (aclrtSynchronizeStream(resources.getDefaultStream()) != ACL_SUCCESS)
    {
        APP_LOG_ERROR("IVFSP stream did not drain; retaining pinned buffers for device teardown");
        return;
    }
    if (compactChunkEvent_ != nullptr)
    {
        (void)aclrtDestroyEvent(compactChunkEvent_);
        compactChunkEvent_ = nullptr;
    }
    if (compactHostBuffer_ != nullptr)
    {
        (void)aclrtFreeHost(compactHostBuffer_);
        compactHostBuffer_ = nullptr;
        compactHostBufferBytes_ = 0;
    }
    if (l1HostDistsPinned_ != nullptr)
    {
        (void)aclrtFreeHost(l1HostDistsPinned_);
        l1HostDistsPinned_ = nullptr;
        l1HostDistsPinnedBytes_ = 0;
    }
    if (compactMetaPinned_ != nullptr)
    {
        (void)aclrtFreeHost(compactMetaPinned_);
        compactMetaPinned_ = nullptr;
        compactMetaPinnedBytes_ = 0;
    }
}

APP_ERROR IndexIVFSPSQL2Aicpu::init()
{
    APPERR_RETURN_IF_NOT_OK(resetL1TopkOp());
    APPERR_RETURN_IF_NOT_OK(resetL2TopkOp());
    APPERR_RETURN_IF_NOT_OK(resetL2TopkMultiSearchOpV2());
    if (filterable && SocUtils::GetInstance().SupportsIVFSPBatchedAscendC())
    {
        APPERR_RETURN_IF_NOT_OK(resetCidFilterBatchOps());
    }
    APPERR_RETURN_IF_NOT_OK(initL1TopkAttrs());
    APPERR_RETURN_IF_NOT_OK(initL2TopkAttrs());
    return IndexIVFSPSQL2::init();
}

APP_ERROR IndexIVFSPSQL2Aicpu::initL1TopkAttrs()
{
    AscendTensor<int64_t, DIMS_1> attrsInput({aicpu::TOPK_IVFSP_L1_ATTR_IDX_COUNT});
    std::vector<int64_t> attrs(aicpu::TOPK_IVFSP_L1_ATTR_IDX_COUNT);
    attrs[aicpu::TOPK_IVFSP_L1_ATTR_ASC_IDX] = 0;
    attrs[aicpu::TOPK_IVFSP_L1_ATTR_K_IDX] = nprobe;
    attrs[aicpu::TOPK_IVFSP_L1_ATTR_QUICK_HEAP] = 0;
    auto ret = aclrtMemcpy(attrsInput.data(), attrs.size() * sizeof(int64_t), attrs.data(),
                           attrs.size() * sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_LOG(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Failed to copy attr to device");

    l1Attrs = std::move(attrsInput);
    return APP_ERR_OK;
}

APP_ERROR IndexIVFSPSQL2Aicpu::initL2TopkAttrs()
{
    int maxScanSeg = utils::divUp(maxListLength, searchListSize);
    int tiles = utils::divUp(nprobe, handleBatch);
    int topk = 100;
    AscendTensor<int64_t, DIMS_1> attrs({aicpu::TOPK_IVF_SP_ATTR_IDX_COUNT});
    std::vector<int64_t> attrsVec(aicpu::TOPK_IVF_SP_ATTR_IDX_COUNT);
    attrsVec[aicpu::TOPK_IVF_SP_ATTR_ASC_IDX] = 1;
    attrsVec[aicpu::TOPK_IVF_SP_ATTR_K_IDX] = topk;
    attrsVec[aicpu::TOPK_IVF_SP_ATTR_BURST_LEN_IDX] = burstLen;
    attrsVec[aicpu::TOPK_IVF_SP_ATTR_BLOCK_NUM_IDX] = tiles * maxScanSeg;
    attrsVec[aicpu::TOPK_IVF_SP_ATTR_FLAG_NUM_IDX] = SocUtils::GetIVFSPCoreNum();
    auto ret = aclrtMemcpy(attrs.data(), attrs.getSizeInBytes(), attrsVec.data(), attrsVec.size() * sizeof(int64_t),
                           ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_LOG(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Failed to copy attr to device");

    l2Attrs = std::move(attrs);
    return APP_ERR_OK;
}

void IndexIVFSPSQL2Aicpu::setNumProbes(int nprobes)
{
    IndexIVF::setNumProbes(nprobes);
    initL1TopkAttrs();
    initL2TopkAttrs();
    return;
}

APP_ERROR IndexIVFSPSQL2Aicpu::addBatched(int n, float *feature, float16_t *codeWord, idx_t *labels)
{
    VALUE_UNUSED(codeWord);
    auto &mem = resources.getMemoryManager();
    auto stream = resources.getDefaultStream();
    // If remaining batches to be processed > 16, we use the big batchsize QUERY_NUM because
    // we know QUERY_NUM is enough to process all batches; otherwise tailored to 16 for small batch add efficiency
    int actualQueryNum = (n > 16) ? QUERY_NUM : 16;
    AscendTensor<float16_t, DIMS_2> query(mem, {actualQueryNum, dims}, stream);

    AscendTensor<float, DIMS_2> featureFp(mem, {actualQueryNum, dims}, stream);
    auto ret = aclrtMemcpy(featureFp.data(), actualQueryNum * dims * sizeof(float), feature, n * dims * sizeof(float),
                           ACL_MEMCPY_DEVICE_TO_DEVICE);
    APPERR_RETURN_IF_NOT_LOG(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Failed to copy feature data to device");

    AscendTensor<float16_t, DIMS_2> featureFp16(mem, {actualQueryNum, dims}, stream);
    AscendTensor<uint16_t, DIMS_2> flag(mem, {SocUtils::GetIVFSPCoreNum(), FLAG_SIZE}, stream);
    runFpToFp16(featureFp, featureFp16, flag, stream);

    ret = aclrtSynchronizeStream(stream);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "aclrtSynchronizeStream default stream: %i\n",
                             ret);

    ret = aclrtMemcpy(query.data(), actualQueryNum * dims * sizeof(float16_t), featureFp16.data(),
                      n * dims * sizeof(float16_t), ACL_MEMCPY_DEVICE_TO_DEVICE);
    APPERR_RETURN_IF_NOT_LOG(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Failed to copy featureFp16 data to device");

    AscendTensor<int64_t, DIMS_2> l1TopKIndices(mem, {actualQueryNum, 1}, stream);
    addImplL1(query, l1TopKIndices);
    ret =
        aclrtMemcpy(labels, n * sizeof(int64_t), l1TopKIndices.data(), n * sizeof(int64_t), ACL_MEMCPY_DEVICE_TO_HOST);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Mem operator error %d", ret);
    return APP_ERR_OK;
}

APP_ERROR IndexIVFSPSQL2Aicpu::getCodeWord(int n, float *feature, float16_t *codeWord, idx_t *labels)
{
    APP_LOG_INFO("IndexIVFSPSQL2Aicpu::getCodeWord start\n");
    APP_ERROR ret = APP_ERR_OK;
    int searched = 0;
    size_t batches = utils::divUp(n, QUERY_NUM);
    for (size_t i = 0; i < batches; i++)
    {
        int batchSize = QUERY_NUM;
        if ((n - searched) >= batchSize)
        {
            int page = (n - searched) / batchSize;
            for (int j = 0; j < page; j++)
            {
                ret = addBatched(batchSize, feature + searched * this->dims, codeWord + searched * this->dim2,
                                 labels + searched);
                APPERR_RETURN_IF(ret, ret);
                searched += batchSize;
            }
        }
    }
    if (n - searched > 0)
    {
        ret = addBatched(n - searched, feature + searched * this->dims, codeWord + searched * this->dim2,
                         labels + searched);
        APPERR_RETURN_IF(ret, ret);
    }

    APP_LOG_INFO("IndexIVFSPSQL2Aicpu::getCodeWord end\n");
    return APP_ERR_OK;
}

APP_ERROR IndexIVFSPSQL2Aicpu::addImplL1(AscendTensor<float16_t, DIMS_2> &queries,
                                         AscendTensor<int64_t, DIMS_2> &l1TopKIndices)
{
    auto &mem = resources.getMemoryManager();
    auto stream = resources.getDefaultStream();
    auto streamAicpu = resources.getAlternateStreams()[0];
    int n = queries.getSize(0);
    AscendTensor<float16_t, DIMS_2> dists(mem, {n, codebookNum}, stream);
    AscendTensor<uint32_t, DIMS_2> opSize(mem, {SocUtils::GetIVFSPCoreNum(), SIZE_ALIGN}, stream);
    opSize[0][0] = codebookNum;
    AscendTensor<uint16_t, DIMS_2> opFlag(mem, {SocUtils::GetIVFSPCoreNum(), FLAG_SIZE}, stream);
    opFlag.zero();

    AscendTensor<float16_t, DIMS_2> l1TopNprobeDists(mem, {n, 1}, stream);
    AscendTensor<int64_t, DIMS_1> attrsInput({aicpu::TOPK_IVFSP_L1_ATTR_IDX_COUNT});
    std::vector<int64_t> attrs(aicpu::TOPK_IVFSP_L1_ATTR_IDX_COUNT);
    attrs[aicpu::TOPK_IVFSP_L1_ATTR_ASC_IDX] = 0;
    attrs[aicpu::TOPK_IVFSP_L1_ATTR_K_IDX] = 1;
    attrs[aicpu::TOPK_IVFSP_L1_ATTR_QUICK_HEAP] = 0;
    auto ret = aclrtMemcpy(attrsInput.data(), attrs.size() * sizeof(int64_t), attrs.data(),
                           attrs.size() * sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_LOG(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Failed to copy attr to device");

    runL1TopkOp1(dists, opSize, opFlag, attrsInput, l1TopNprobeDists, l1TopKIndices, streamAicpu);
    if (faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC())
    {
        runL1DistOp(queries, *coarseCentroidsIVFSPSQ, *normCoarseCentroids, dists, opFlag, stream);
    }
    else
    {
        runL1DistOp(queries, *coarseCentroidsShaped, *normCoarseCentroids, dists, opFlag, stream);
    }

    ret = aclrtSynchronizeStream(streamAicpu);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                             "aclrtSynchronizeStream aicpu stream failed: %i\n", ret);

    return APP_ERR_OK;
}

APP_ERROR IndexIVFSPSQL2Aicpu::searchImpl(int n, const float16_t *x, int k, float16_t *distances, idx_t *labels)
{
    APP_LOG_INFO("IndexIVFSPSQL2Aicpu::searchImpl start\n");
    APP_ERROR ret = APP_ERR_OK;
    auto stream = resources.getDefaultStream();
    auto &mem = resources.getMemoryManager();

    AscendTensor<float16_t, DIMS_2> queries(const_cast<float16_t *>(x), {n, dims});

    // L1 search, to find nprobe IVF list
    // L1 topk op output: top nprobe dist and top nprobe label
    std::vector<int64_t> l1TopNprobeIndicesVec(n * nprobe, 0);
    AscendTensor<int64_t, DIMS_2> l1TopNprobeIndicesHost(l1TopNprobeIndicesVec.data(), {n, nprobe});
    AscendTensor<float16_t, DIMS_2> projection(mem, {n, codebookNum * dim2}, stream);
    ret = searchImplL1(queries, l1TopNprobeIndicesHost, projection);
    APPERR_RETURN_IF(ret, ret);

    constexpr int COMPACT_TOPK_MAX_K = 128;
    if (faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC() && compactKernelSupported_ != 0 &&
        k > 0 && k <= COMPACT_TOPK_MAX_K && distsLen >= COMPACT_TOPK_MAX_K && maxesLen >= COMPACT_TOPK_MAX_K * 2 &&
        maxListLength <= searchListSize && n <= 64)
    {
        ret = searchImplL2Compact(queries, l1TopNprobeIndicesHost, projection, k, distances, labels);
        if (ret == APP_ERR_OK && compactKernelSupported_ == 1)
        {
            return APP_ERR_OK;
        }
        if (ret != APP_ERR_OK)
        {
            return ret;
        }
        // Fallback to legacy L2 path when loaded OM models predate compact TopK.
    }

    AscendTensor<float16_t, DIMS_2> outDists(mem, {n, k}, stream);
    AscendTensor<int64_t, DIMS_2> outIndices(mem, {n, k}, stream);
    ret = searchImplL2(queries, l1TopNprobeIndicesHost, projection, outDists, outIndices);
    APPERR_RETURN_IF(ret, ret);
    int outDistSize = n * k * sizeof(float16_t);
    int outIndicesSize = n * k * sizeof(int64_t);
    auto streamAicpu = resources.getAlternateStreams()[0];
    auto retAcl =
        aclrtMemcpyAsync(distances, outDistSize, outDists.data(), outDistSize, ACL_MEMCPY_DEVICE_TO_HOST, streamAicpu);
    APPERR_RETURN_IF_NOT_LOG(retAcl == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Failed to copy dists back to host");

    retAcl = aclrtMemcpyAsync(labels, outIndicesSize, outIndices.data(), outIndicesSize, ACL_MEMCPY_DEVICE_TO_HOST,
                              streamAicpu);
    APPERR_RETURN_IF_NOT_LOG(retAcl == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Failed to copy labels back to host");
    retAcl = aclrtSynchronizeStream(streamAicpu);
    APPERR_RETURN_IF_NOT_FMT(retAcl == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                             "aclrtSynchronizeStream aicpu stream failed: %i\n", retAcl);

    return APP_ERR_OK;
}

APP_ERROR IndexIVFSPSQL2Aicpu::searchImplL1(AscendTensor<float16_t, DIMS_2> &queries,
                                            AscendTensor<int64_t, DIMS_2> &l1TopNprobeIndicesHost,
                                            AscendTensor<float16_t, DIMS_2> &projection)
{
    auto &mem = resources.getMemoryManager();
    auto stream = resources.getDefaultStream();
    APPERR_RETURN_IF_NOT_LOG(compactKernelSupported_ != -2, APP_ERR_INNER_ERROR,
                             "IVFSP stream failed to drain; recreate the index");
    StreamFailureGuard failureGuard(stream, compactKernelSupported_, resources.getAlternateStreams()[0]);
    auto streamAicpu = resources.getAlternateStreams()[0];
    const int n = queries.getSize(0);
    const bool useHostL1Topk = (numLists <= 16384 && n <= 256);
    if (faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC() && useHostL1Topk)
    {
        const size_t hostDistsElems = static_cast<size_t>(n) * static_cast<size_t>(numLists);
        const size_t hostDistsBytes = hostDistsElems * sizeof(uint16_t);
        APPERR_RETURN_IF_NOT_OK(EnsurePinnedHostBuffer(l1HostDistsPinned_, l1HostDistsPinnedBytes_, hostDistsBytes));
        uint16_t *hostDistsPtr = static_cast<uint16_t *>(l1HostDistsPinned_);

        for (int queryOffset = 0; queryOffset < n;)
        {
            const int chunkSize = GetCidQueryBatch(n - queryOffset);
            AscendTensor<float16_t, DIMS_2> queryChunk(queries[queryOffset].data(), {chunkSize, dims});
            AscendTensor<float16_t, DIMS_2> projectionChunk(projection[queryOffset].data(),
                                                            {chunkSize, codebookNum * dim2});

            AscendTensor<float16_t, DIMS_2> dists(mem, {chunkSize, numLists}, stream);
            AscendTensor<uint16_t, DIMS_2> flag(mem, {SocUtils::GetIVFSPCoreNum(), FLAG_SIZE}, stream);
            runL1DistOp(queryChunk, *coarseCentroidsIVFSPSQ, *normCoarseCentroids, dists, projectionChunk, flag,
                        stream);
            auto ret = aclrtMemcpyAsync(hostDistsPtr + static_cast<size_t>(queryOffset) * static_cast<size_t>(numLists),
                                        dists.getSizeInBytes(), dists.data(), dists.getSizeInBytes(),
                                        ACL_MEMCPY_DEVICE_TO_HOST, stream);
            APPERR_RETURN_IF_NOT_LOG(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Failed to copy L1 distances");
            queryOffset += chunkSize;
        }
        auto ret = aclrtSynchronizeStream(stream);
        APPERR_RETURN_IF_NOT_LOG(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Failed to synchronize L1 distances");

        // Match the AICPU L1 min-heap, including its right-child tie handling
        // and unsorted output. The projection and distance arithmetic stay on NPU.
        constexpr int16_t kMinFp16Key = -31743;  // -65504.0 in ordered fp16 key space
        auto selectOneL1 = [&](int query)
        {
            std::array<int16_t, 128> stackHeap;
            std::vector<int16_t> dynHeap;
            int16_t *heap = stackHeap.data();
            if (nprobe > static_cast<int>(stackHeap.size()))
            {
                dynHeap.resize(nprobe);
                heap = dynHeap.data();
            }
            std::fill_n(heap, nprobe, kMinFp16Key);
            int64_t *labels = l1TopNprobeIndicesHost[query].data();
            std::fill_n(labels, nprobe, -1);
            const uint16_t *qDists = hostDistsPtr + static_cast<size_t>(query) * static_cast<size_t>(numLists);
            for (int list = 0; list < numLists; ++list)
            {
                const int16_t value = Fp16ToOrderedKey(qDists[list]);
                if (!(heap[0] < value))
                {
                    continue;
                }
                int pos = 0;
                while (2 * pos + 1 < nprobe)
                {
                    int child = 2 * pos + 1;
                    if (child + 1 < nprobe && !(heap[child] < heap[child + 1]))
                    {
                        ++child;
                    }
                    if (value < heap[child])
                    {
                        break;
                    }
                    heap[pos] = heap[child];
                    labels[pos] = labels[child];
                    pos = child;
                }
                heap[pos] = value;
                labels[pos] = list;
            }
        };
        for (int query = 0; query < n; ++query)
        {
            selectOneL1(query);
        }
        failureGuard.Complete();
        return APP_ERR_OK;
    }
    const size_t opSizeBytes = static_cast<size_t>(SocUtils::GetIVFSPCoreNum()) * SIZE_ALIGN * sizeof(uint32_t);
    const size_t opFlagBytes = static_cast<size_t>(SocUtils::GetIVFSPCoreNum()) * FLAG_SIZE * sizeof(uint16_t);
    const int controlBytes = static_cast<int>(opSizeBytes + opFlagBytes);
    std::vector<uint8_t> controlHost(controlBytes, 0);
    *reinterpret_cast<uint32_t *>(controlHost.data()) = static_cast<uint32_t>(numLists);

    for (int queryOffset = 0; queryOffset < n;)
    {
        const int chunkSize = faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC()
                                  ? GetCidQueryBatch(n - queryOffset)
                                  : n;
        AscendTensor<float16_t, DIMS_2> queryChunk(queries[queryOffset].data(), {chunkSize, dims});
        AscendTensor<float16_t, DIMS_2> projectionChunk(projection[queryOffset].data(),
                                                        {chunkSize, codebookNum * dim2});
        AscendTensor<float16_t, DIMS_2> dists(mem, {chunkSize, numLists}, stream);
        AscendTensor<uint8_t, DIMS_1> control(mem, {controlBytes}, stream);
        AscendTensor<uint32_t, DIMS_2> opSize(reinterpret_cast<uint32_t *>(control.data()),
                                              {SocUtils::GetIVFSPCoreNum(), SIZE_ALIGN});
        AscendTensor<uint16_t, DIMS_2> opFlag(reinterpret_cast<uint16_t *>(control.data() + opSizeBytes),
                                              {SocUtils::GetIVFSPCoreNum(), FLAG_SIZE});
        auto ret = aclrtMemcpy(control.data(), control.getSizeInBytes(), controlHost.data(), controlHost.size(),
                               ACL_MEMCPY_HOST_TO_DEVICE);
        APPERR_RETURN_IF_NOT_LOG(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Failed to copy attr to device");

        AscendTensor<float16_t, DIMS_2> l1TopNprobeDists(mem, {chunkSize, nprobe}, stream);
        AscendTensor<int64_t, DIMS_2> l1TopNprobeIndices(mem, {chunkSize, nprobe}, stream);
        runL1TopkOp1(dists, opSize, opFlag, l1Attrs, l1TopNprobeDists, l1TopNprobeIndices, streamAicpu);
        if (faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC())
        {
            runL1DistOp(queryChunk, *coarseCentroidsIVFSPSQ, *normCoarseCentroids, dists, projectionChunk, opFlag,
                        stream);
        }
        else
        {
            runL1DistOp(queryChunk, *coarseCentroidsShaped, *normCoarseCentroids, dists, opFlag, stream);
        }

        const size_t copySize = static_cast<size_t>(chunkSize) * nprobe * sizeof(int64_t);
        ret = aclrtMemcpyAsync(l1TopNprobeIndicesHost[queryOffset].data(), copySize, l1TopNprobeIndices.data(),
                               copySize, ACL_MEMCPY_DEVICE_TO_HOST, streamAicpu);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Mem operator error %d", ret);

        ret = aclrtSynchronizeStream(streamAicpu);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                                 "aclrtSynchronizeStream aicpu stream failed: %i\n", ret);
        queryOffset += chunkSize;
    }

    failureGuard.Complete();
    return APP_ERR_OK;
}

APP_ERROR IndexIVFSPSQL2Aicpu::searchImplL2(AscendTensor<float16_t, DIMS_2> &queries,
                                            AscendTensor<int64_t, DIMS_2> &l1TopNprobeIndices,
                                            AscendTensor<float16_t, DIMS_2> &projection,
                                            AscendTensor<float16_t, DIMS_2> &outDists,
                                            AscendTensor<int64_t, DIMS_2> &outIndices)
{
    auto stream = resources.getDefaultStream();
    auto streamAicpu = resources.getAlternateStreams()[0];
    auto &mem = resources.getMemoryManager();
    int n = queries.getSize(0);
    int maxScanSeg = utils::divUp(maxListLength, searchListSize);
    int tiles = utils::divUp(nprobe, handleBatch);

    // inputs of dist op
    int mallocSize = n * tiles * maxScanSeg * handleBatch;
    int segHandleBatch = maxScanSeg * handleBatch;
    std::vector<int> listIdVec(mallocSize);
    AscendTensor<int, DIMS_3> listIdHost(listIdVec.data(), {n, tiles, segHandleBatch});

    // outputs of dist op, also inputs of aicpu topk op
    AscendTensor<float16_t, DIMS_3> distResult(mem, {n, tiles, (segHandleBatch * distsLen)}, stream);
    AscendTensor<float16_t, DIMS_3> minDistResult(mem, {n, tiles, (segHandleBatch * maxesLen)}, stream);

    uint32_t opFlagSize =
        static_cast<uint32_t>(n * tiles * maxScanSeg * SocUtils::GetIVFSPCoreNum() * FLAG_SIZE) * sizeof(uint16_t);
    uint32_t attrsSize = aicpu::TOPK_IVF_SP_ATTR_IDX_COUNT * sizeof(int64_t);
    uint32_t opSizeLen = static_cast<uint32_t>(mallocSize) * sizeof(uint32_t);
    uint32_t normOffsetSize = static_cast<uint32_t>(mallocSize) * sizeof(uint64_t);
    uint32_t codeBookOffsetSize = static_cast<uint32_t>(mallocSize) * sizeof(uint64_t);
    uint32_t listOffsetSize = static_cast<uint32_t>(mallocSize) * sizeof(uint64_t);
    uint32_t idsSize = static_cast<uint32_t>(mallocSize) * sizeof(idx_t);
    uint32_t continuousMemSize =
        opFlagSize + opSizeLen + attrsSize + normOffsetSize + codeBookOffsetSize + listOffsetSize + idsSize;

    AscendTensor<uint8_t, DIMS_1, uint32_t> continuousMem(mem, {continuousMemSize}, streamAicpu);
    thread_local std::vector<uint8_t> continuousValue;
    continuousValue.resize(continuousMemSize);
    uint8_t *data = continuousValue.data();
    std::memset(data, 0, opFlagSize + opSizeLen);
    int64_t *attrs = reinterpret_cast<int64_t *>(data + opFlagSize + opSizeLen);
    attrs[aicpu::TOPK_IVF_SP_ATTR_ASC_IDX] = 1;
    attrs[aicpu::TOPK_IVF_SP_ATTR_K_IDX] = outDists.getSize(1);
    attrs[aicpu::TOPK_IVF_SP_ATTR_BURST_LEN_IDX] = burstLen;
    attrs[aicpu::TOPK_IVF_SP_ATTR_BLOCK_NUM_IDX] = tiles * maxScanSeg;
    attrs[aicpu::TOPK_IVF_SP_ATTR_FLAG_NUM_IDX] = SocUtils::GetIVFSPCoreNum();

    uint32_t *opSizeData = reinterpret_cast<uint32_t *>(data + opFlagSize);
    uint64_t *normOffsetData = reinterpret_cast<uint64_t *>(data + opFlagSize + opSizeLen + attrsSize);
    uint64_t *codeBookOffsetData =
        reinterpret_cast<uint64_t *>(data + opFlagSize + opSizeLen + attrsSize + normOffsetSize);
    uint64_t *listOffsetData =
        reinterpret_cast<uint64_t *>(data + opFlagSize + opSizeLen + attrsSize + normOffsetSize + codeBookOffsetSize);
    idx_t *idsData = reinterpret_cast<idx_t *>(data + opFlagSize + opSizeLen + attrsSize + normOffsetSize +
                                               codeBookOffsetSize + listOffsetSize);

    auto nprobeAlign = utils::roundUp(nprobe, handleBatch);
    std::vector<int> segsVec(n * utils::divUp(nprobeAlign, handleBatch));
    AscendTensor<int, DIMS_2> segsHost(segsVec.data(), {n, utils::divUp(nprobeAlign, handleBatch)});

    for (int nIdx = 0; nIdx < n; ++nIdx)
    {
        for (int probeIdx = 0; probeIdx < nprobeAlign; probeIdx += handleBatch)
        {
            int tIdx = probeIdx / handleBatch;
            AscendTensor<int, DIMS_1> listId(listIdHost[nIdx][tIdx].data(), {handleBatch});

            int *listId_ptr = listId.data();
            int64_t *l1KIndices_ptr = l1TopNprobeIndices[nIdx].data();
            for (int i = 0; i < handleBatch; ++i)
            {
                *(listId_ptr + i) = *(l1KIndices_ptr + std::min(probeIdx + i, nprobe - 1));
            }
            auto maxSize = isEmptyList[listId[0].value()] ? 0 : bucketSize[listId[0].value()];
            for (int i = 1; i < handleBatch; ++i)
            {
                maxSize = std::max(maxSize, isEmptyList[listId[i].value()] ? 0 : bucketSize[listId[i].value()]);
            }
            int segs = (int)(utils::divUp(maxSize, (size_t)distsLen));
            segsHost[nIdx][tIdx].value(segs);
            for (int m = 0; m < segs; ++m)
            {
                int nOffset = nIdx * tiles * segHandleBatch + tIdx * segHandleBatch + m * handleBatch;
                AscendTensor<float, DIMS_1> preNorms(reinterpret_cast<float *>(pListBase), {searchListSize});

                int segOffset = m * distsLen;
                for (int i = 0; i < handleBatch; ++i)
                {
                    int bucketIdx = listId[i].value();
                    bool empty = isEmptyList[bucketIdx];
                    int listSize = empty ? 0 : static_cast<int>(bucketSize[bucketIdx]);
                    int tmpLen = utils::roundUp(listSize, static_cast<size_t>(CUBE_ALIGN));
                    uint32_t size = static_cast<uint32_t>(std::max(std::min(distsLen, listSize - segOffset), 0));
                    *(opSizeData + nOffset + i) = (probeIdx + i) >= nprobe ? 0 : size;
                    *(codeBookOffsetData + nOffset + i) = bucketIdx;
                    if (empty)
                    {
                        *(listOffsetData + nOffset + i) = 0;
                        *(normOffsetData + nOffset + i) = 0;
                        *(idsData + nOffset + i) = reinterpret_cast<int64_t>(pListBase);
                    }
                    else
                    {
                        uint8_t *bucketData = deviceAllData[bucketIdx]->data();
                        *(listOffsetData + nOffset + i) = bucketData - pListBase + segOffset * dim2;
                        *(normOffsetData + nOffset + i) =
                            reinterpret_cast<float *>(bucketData + tmpLen * dim2) - preNorms.data() + segOffset;
                        *(idsData + nOffset + i) = reinterpret_cast<int64_t>(
                            reinterpret_cast<idx_t *>(bucketData + tmpLen * (dim2 + sizeof(float))) + segOffset);
                    }
                }
            }
        }
    }

    auto ret = aclrtMemcpy(continuousMem.data(), continuousMem.getSizeInBytes(), continuousValue.data(),
                           continuousValue.size() * sizeof(uint8_t), ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT((ret == ACL_SUCCESS), APP_ERR_INNER_ERROR, "Mem operator error %d", static_cast<int>(ret));

    uint16_t *opFlagMem = reinterpret_cast<uint16_t *>(continuousMem.data());
    AscendTensor<uint16_t, DIMS_3> opFlag(opFlagMem,
                                          {n, tiles, (maxScanSeg * SocUtils::GetIVFSPCoreNum() * FLAG_SIZE)});
    uint32_t *opSizeMem = reinterpret_cast<uint32_t *>(continuousMem.data() + opFlagSize);
    AscendTensor<uint32_t, DIMS_3> opSize(opSizeMem, {n, tiles, segHandleBatch});
    int64_t *attrMem = reinterpret_cast<int64_t *>(continuousMem.data() + opFlagSize + opSizeLen);
    AscendTensor<int64_t, DIMS_1> attrsInput(attrMem, {aicpu::TOPK_IVF_SP_ATTR_IDX_COUNT});
    uint64_t *normOffsetMem = reinterpret_cast<uint64_t *>(continuousMem.data() + opFlagSize + opSizeLen + attrsSize);
    AscendTensor<uint64_t, DIMS_3> normOffset(normOffsetMem, {n, tiles, segHandleBatch});
    uint64_t *codeBookOffsetMem =
        reinterpret_cast<uint64_t *>(continuousMem.data() + opFlagSize + opSizeLen + attrsSize + normOffsetSize);
    AscendTensor<uint64_t, DIMS_3> codeBookOffset(codeBookOffsetMem, {n, tiles, segHandleBatch});
    uint64_t *listOffsetMem = reinterpret_cast<uint64_t *>(continuousMem.data() + opFlagSize + opSizeLen + attrsSize +
                                                           normOffsetSize + codeBookOffsetSize);
    AscendTensor<uint64_t, DIMS_3> listOffset(listOffsetMem, {n, tiles, segHandleBatch});
    idx_t *idsMem = reinterpret_cast<idx_t *>(continuousMem.data() + opFlagSize + opSizeLen + attrsSize +
                                              normOffsetSize + codeBookOffsetSize + listOffsetSize);
    AscendTensor<idx_t, DIMS_3> ids(idsMem, {n, tiles, segHandleBatch});

    runL2TopkOp(distResult, minDistResult, ids, opSize, opFlag, attrsInput, outDists, outIndices, streamAicpu);

    int distQueryBatch = GetL2QueryBatch(n);
    if (faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC() && tiles == 1 && maxScanSeg == 1 &&
        distQueryBatch > 1)
    {
        AscendTensor<uint8_t, DIMS_1> base(pListBase, {searchListSize * dim2});
        AscendTensor<float, DIMS_1> preNorms(reinterpret_cast<float *>(pListBase), {searchListSize});
        AscendTensor<float16_t, DIMS_1> diff(vDiff.data(), {dim2});
        AscendTensor<float16_t, DIMS_1> min(vMin.data(), {dim2});
        int queryOffset = 0;
        while (queryOffset + distQueryBatch <= n)
        {
            AscendTensor<float16_t, DIMS_2> queryBatch(queries[queryOffset].data(), {distQueryBatch, dims});
            AscendTensor<float16_t, DIMS_4> book(projection[queryOffset].data(),
                                                 {distQueryBatch, codebookNum, dim2, 1});
            AscendTensor<uint64_t, DIMS_2> baseOffset(listOffset[queryOffset][0].data(), {distQueryBatch, handleBatch});
            AscendTensor<uint64_t, DIMS_2> codebookOffset(codeBookOffset[queryOffset][0].data(),
                                                          {distQueryBatch, handleBatch});
            AscendTensor<uint64_t, DIMS_2> preNormsOffset(normOffset[queryOffset][0].data(),
                                                          {distQueryBatch, handleBatch});
            AscendTensor<uint32_t, DIMS_2> actualSize(opSize[queryOffset][0].data(), {distQueryBatch, handleBatch});
            AscendTensor<float16_t, DIMS_3> result(distResult[queryOffset][0].data(),
                                                   {distQueryBatch, handleBatch, distsLen});
            AscendTensor<float16_t, DIMS_3> minResult(minDistResult[queryOffset][0].data(),
                                                      {distQueryBatch, handleBatch, maxesLen});
            AscendTensor<uint16_t, DIMS_3> flag(opFlag[queryOffset][0].data(),
                                                {distQueryBatch, SocUtils::GetIVFSPCoreNum(), FLAG_SIZE});
            runSqDistOperator(queryBatch, book, base, preNorms, diff, min, baseOffset, codebookOffset, preNormsOffset,
                              actualSize, result, minResult, flag);
            queryOffset += distQueryBatch;
        }
        for (int nIdx = queryOffset; nIdx < n; ++nIdx)
        {
            AscendTensor<float16_t, DIMS_2> query(queries[nIdx].data(), {1, dims});
            AscendTensor<float16_t, DIMS_4> book(projection[nIdx].data(), {1, codebookNum, dim2, 1});
            AscendTensor<uint64_t, DIMS_1> baseOffset(listOffset[nIdx][0].data(), {handleBatch});
            AscendTensor<uint64_t, DIMS_1> codebookOffset(codeBookOffset[nIdx][0].data(), {handleBatch});
            AscendTensor<uint64_t, DIMS_1> preNormsOffset(normOffset[nIdx][0].data(), {handleBatch});
            AscendTensor<uint32_t, DIMS_1> actualSize(opSize[nIdx][0].data(), {handleBatch});
            AscendTensor<float16_t, DIMS_2> result(distResult[nIdx][0].data(), {handleBatch, distsLen});
            AscendTensor<float16_t, DIMS_2> minResult(minDistResult[nIdx][0].data(), {handleBatch, maxesLen});
            AscendTensor<uint16_t, DIMS_2> flag(opFlag[nIdx][0].data(), {SocUtils::GetIVFSPCoreNum(), FLAG_SIZE});
            runSqDistOperator(query, book, base, preNorms, diff, min, baseOffset, codebookOffset, preNormsOffset,
                              actualSize, result, minResult, flag);
        }
    }
    else
    {
        for (int nIdx = 0; nIdx < n; ++nIdx)
        {
            for (int probeIdx = 0; probeIdx < nprobeAlign; probeIdx += handleBatch)
            {
                int tIdx = probeIdx / handleBatch;
                int segs = segsHost[nIdx][tIdx].value();
                for (int m = 0; m < segs; ++m)
                {
                    int segHandleBatch = m * handleBatch;
                    AscendTensor<float16_t, DIMS_2> query(queries[nIdx].data(), {1, dims});
                    float16_t *bookData = faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC()
                                              ? projection[nIdx].data()
                                              : coarseCentroidsShaped->data();
                    std::array<int, DIMS_4> bookShape =
                        faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC()
                            ? std::array<int, DIMS_4>{1, codebookNum, dim2, 1}
                            : std::array<int, DIMS_4>{utils::divUp(dim2 * codebookNum, CUBE_ALIGN),
                                                      utils::divUp(dims, CUBE_ALIGN), CUBE_ALIGN, CUBE_ALIGN};
                    AscendTensor<float16_t, DIMS_4> book(bookData, bookShape.data());
                    AscendTensor<uint8_t, DIMS_1> base(pListBase, {searchListSize * dim2});
                    AscendTensor<float, DIMS_1> preNorms(reinterpret_cast<float *>(pListBase), {searchListSize});
                    AscendTensor<float16_t, DIMS_1> diff(vDiff.data(), {dim2});
                    AscendTensor<float16_t, DIMS_1> min(vMin.data(), {dim2});
                    AscendTensor<uint64_t, DIMS_1> baseOffset(listOffset[nIdx][tIdx][segHandleBatch].data(),
                                                              {handleBatch});
                    AscendTensor<uint64_t, DIMS_1> codebookOffset(codeBookOffset[nIdx][tIdx][segHandleBatch].data(),
                                                                  {handleBatch});
                    AscendTensor<uint64_t, DIMS_1> preNormsOffset(normOffset[nIdx][tIdx][segHandleBatch].data(),
                                                                  {handleBatch});
                    AscendTensor<uint32_t, DIMS_1> actualSize(opSize[nIdx][tIdx][segHandleBatch].data(), {handleBatch});
                    AscendTensor<float16_t, DIMS_2> result(distResult[nIdx][tIdx][segHandleBatch * distsLen].data(),
                                                           {handleBatch, distsLen});
                    AscendTensor<float16_t, DIMS_2> minResult(
                        minDistResult[nIdx][tIdx][segHandleBatch * maxesLen].data(), {handleBatch, maxesLen});
                    AscendTensor<uint16_t, DIMS_2> flag(
                        opFlag[nIdx][tIdx][m * SocUtils::GetIVFSPCoreNum() * FLAG_SIZE].data(),
                        {SocUtils::GetIVFSPCoreNum(), FLAG_SIZE});
                    runSqDistOperator(query, book, base, preNorms, diff, min, baseOffset, codebookOffset,
                                      preNormsOffset, actualSize, result, minResult, flag);
                }
            }
        }
    }

    // Both streams must finish before the local temporary allocations are released.
    ret = aclrtSynchronizeStream(stream);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                             "aclrtSynchronizeStream default stream failed: %i\n", ret);
    ret = aclrtSynchronizeStream(streamAicpu);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                             "aclrtSynchronizeStream aicpu stream failed: %i\n", ret);
    return APP_ERR_OK;
}
APP_ERROR IndexIVFSPSQL2Aicpu::searchImpl(std::vector<Index *> indexes, int n, int batchSize, const float16_t *x, int k,
                                          float16_t *distances, idx_t *labels)
{
    APP_LOG_INFO("IndexIVFSPSQL2Aicpu::searchImpl start\n");
    APP_ERROR ret = APP_ERR_OK;
    auto stream = resources.getDefaultStream();
    auto &mem = resources.getMemoryManager();

    int indexSize = static_cast<int>(indexes.size());

    AscendTensor<float16_t, DIMS_2> queries(const_cast<float16_t *>(x), {batchSize, dims});

    // L1 search, to find nprobe IVF list
    // L1 topk op output: top nprobe dist and top nprobe label
    std::vector<int64_t> l1TopNprobeIndicesVec(batchSize * nprobe, 0);
    AscendTensor<int64_t, DIMS_2> l1TopNprobeIndicesHost(l1TopNprobeIndicesVec.data(), {batchSize, nprobe});
    AscendTensor<float16_t, DIMS_2> projection(mem, {batchSize, codebookNum * dim2}, stream);
    ret = searchImplL1(queries, l1TopNprobeIndicesHost, projection);
    APPERR_RETURN_IF(ret, ret);

    for (int chunkBegin = 0; chunkBegin < indexSize; chunkBegin += MAX_MULTI_INDEX_BATCH)
    {
        int chunkSize = std::min(MAX_MULTI_INDEX_BATCH, indexSize - chunkBegin);
        std::vector<Index *> chunkIndexes(indexes.begin() + chunkBegin, indexes.begin() + chunkBegin + chunkSize);

        AscendTensor<float16_t, DIMS_3> outDists(mem, {chunkSize, batchSize, k}, stream);
        AscendTensor<int64_t, DIMS_3> outIndices(mem, {chunkSize, batchSize, k}, stream);

        if (faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC() && batchSize > 4)
        {
            for (int localIndex = 0; localIndex < chunkSize; ++localIndex)
            {
                auto index = dynamic_cast<IndexIVFSPSQL2Aicpu *>(chunkIndexes[localIndex]);
                APPERR_RETURN_IF_NOT_LOG(index != nullptr, APP_ERR_INVALID_PARAM,
                                         "multi-index search requires IVFSP SQ L2 indexes");
                AscendTensor<float16_t, DIMS_2> indexOutDists(outDists[localIndex].data(), {batchSize, k});
                AscendTensor<int64_t, DIMS_2> indexOutIndices(outIndices[localIndex].data(), {batchSize, k});
                ret = index->searchImplL2(queries, l1TopNprobeIndicesHost, projection, indexOutDists, indexOutIndices);
                APPERR_RETURN_IF(ret, ret);
            }
        }
        else
        {
            ret = searchImplL2(chunkIndexes, queries, l1TopNprobeIndicesHost, projection, outDists, outIndices);
            APPERR_RETURN_IF(ret, ret);
        }
        ret = CopyMultiSearchChunkResults(chunkBegin, chunkSize, n, batchSize, k, outDists, outIndices, distances,
                                          labels);
        APPERR_RETURN_IF(ret, ret);
    }

    return APP_ERR_OK;
}

APP_ERROR IndexIVFSPSQL2Aicpu::searchImplL2(std::vector<Index *> indexes, AscendTensor<float16_t, DIMS_2> &queries,
                                            AscendTensor<int64_t, DIMS_2> &l1TopNprobeIndices,
                                            AscendTensor<float16_t, DIMS_2> &projection,
                                            AscendTensor<float16_t, DIMS_3> &outDists,
                                            AscendTensor<int64_t, DIMS_3> &outIndices)
{
    int indexSize = static_cast<int>(indexes.size());
    auto stream = resources.getDefaultStream();
    auto streamAicpu = resources.getAlternateStreams()[0];
    auto &mem = resources.getMemoryManager();
    int n = queries.getSize(0);
    int allMaxListLength = maxListLength;
    uint8_t *commonListBase = nullptr;

    // Device allocations share one VA; kernels reconstruct only real allocation addresses from this lowest origin.
    for (int indexId = 0; indexId < indexSize; ++indexId)
    {
        auto index = dynamic_cast<IndexIVFSPSQL2 *>(indexes[indexId]);
        APPERR_RETURN_IF_NOT_LOG(index != nullptr, APP_ERR_INVALID_PARAM,
                                 "multi-index search requires IVFSP SQ L2 indexes");
        if (allMaxListLength < index->maxListLength)
        {
            allMaxListLength = index->maxListLength;
        }
        if (commonListBase == nullptr ||
            reinterpret_cast<uintptr_t>(index->pListBase) < reinterpret_cast<uintptr_t>(commonListBase))
        {
            commonListBase = index->pListBase;
        }
    }

    int maxScanSeg = utils::divUp(allMaxListLength, searchListSize);
    int tiles = utils::divUp(nprobe, handleBatch);

    // inputs of dist op
    MultiSearchBufferSizes bufferSizes{};
    APPERR_RETURN_IF_NOT_LOG(CalculateMultiSearchBufferSizes(n, indexSize, tiles, maxScanSeg, handleBatch, bufferSizes),
                             APP_ERR_INVALID_PARAM, "multi-index search metadata is too large");
    int segHandleBatch = maxScanSeg * handleBatch;
    std::vector<int> listIdVec(n * tiles * maxScanSeg * handleBatch);
    AscendTensor<int, DIMS_3> listIdHost(listIdVec.data(), {n, tiles, segHandleBatch});

    bool combineIndexes = faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC() && n <= 4 &&
                          tiles == 1 && maxScanSeg == 1 && indexSize >= 2;
    for (int indexIdx = 1; combineIndexes && indexIdx < indexSize; ++indexIdx)
    {
        auto first = dynamic_cast<IndexIVFSPSQL2 *>(indexes[0]);
        auto current = dynamic_cast<IndexIVFSPSQL2 *>(indexes[indexIdx]);
        combineIndexes = first != nullptr && current != nullptr && first->hasSameTrainedValues(*current);
    }

    // outputs of dist op, also inputs of aicpu topk op
    int MAX_INDEX_NUM = std::min(MAX_MULTI_INDEX_BATCH, indexSize);
    int querySlots = (n <= 2 || combineIndexes) ? n : 1;
    AscendTensor<float16_t, DIMS_3> distResult(
        mem, {querySlots * std::min(MAX_INDEX_NUM, indexSize), tiles, (segHandleBatch * distsLen)}, stream);
    AscendTensor<float16_t, DIMS_3> minDistResult(
        mem, {querySlots * std::min(MAX_INDEX_NUM, indexSize), tiles, (segHandleBatch * maxesLen)}, stream);

    uint32_t opFlagSize = bufferSizes.opFlagBytes;
    uint32_t attrsSize = bufferSizes.attrsBytes;
    uint32_t opSizeLen = bufferSizes.opSizeBytes;
    uint32_t normOffsetSize = bufferSizes.normOffsetBytes;
    uint32_t codeBookOffsetSize = bufferSizes.codeBookOffsetBytes;
    uint32_t listOffsetSize = bufferSizes.listOffsetBytes;
    uint32_t continuousMemSize = bufferSizes.totalBytes;
    int OutDistTopkDim = 2;
    AscendTensor<uint8_t, DIMS_1, uint32_t> continuousMem(mem, {continuousMemSize}, streamAicpu);
    thread_local std::vector<uint8_t> continuousValue;
    continuousValue.resize(continuousMemSize);
    uint8_t *data = continuousValue.data();
    std::memset(data, 0, opFlagSize + opSizeLen);
    int64_t *attrs = reinterpret_cast<int64_t *>(data + opFlagSize + opSizeLen);
    int attrOffset = 0;
    for (int nIdx = 0; nIdx < n; nIdx++)
    {
        attrs[attrOffset + aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_ASC_IDX] = 1;
        attrs[attrOffset + aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_K_IDX] = outDists.getSize(OutDistTopkDim);
        attrs[attrOffset + aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_BURST_LEN_IDX] = burstLen;
        attrs[attrOffset + aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_BLOCK_NUM_IDX] = tiles * maxScanSeg;
        attrs[attrOffset + aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_FLAG_NUM_IDX] = SocUtils::GetIVFSPCoreNum();
        attrs[attrOffset + aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_MAX_INDEX_NUM_IDX] = MAX_INDEX_NUM;
        attrs[attrOffset + aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_INDEX_NUM_IDX] = indexSize;
        attrs[attrOffset + aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_Q_IDX] = nIdx;
        attrOffset += aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_IDX_COUNT;
    }

    uint32_t *opSizeData = reinterpret_cast<uint32_t *>(data + opFlagSize);
    uint64_t *normOffsetData = reinterpret_cast<uint64_t *>(data + opFlagSize + opSizeLen + attrsSize);
    uint64_t *codeBookOffsetData =
        reinterpret_cast<uint64_t *>(data + opFlagSize + opSizeLen + attrsSize + normOffsetSize);
    uint64_t *listOffsetData =
        reinterpret_cast<uint64_t *>(data + opFlagSize + opSizeLen + attrsSize + normOffsetSize + codeBookOffsetSize);
    idx_t *idsData = reinterpret_cast<idx_t *>(data + opFlagSize + opSizeLen + attrsSize + normOffsetSize +
                                               codeBookOffsetSize + listOffsetSize);

    auto nprobeAlign = utils::roundUp(nprobe, handleBatch);
    std::vector<int> segsVec(n * indexSize * utils::divUp(nprobeAlign, handleBatch));
    AscendTensor<int, DIMS_3> segsHost(segsVec.data(), {n, indexSize, utils::divUp(nprobeAlign, handleBatch)});

    for (int nIdx = 0; nIdx < n; ++nIdx)
    {
        for (int indexId = 0; indexId < indexSize; ++indexId)
        {
            auto index = dynamic_cast<IndexIVFSPSQL2 *>(indexes[indexId]);

            for (int probeIdx = 0; probeIdx < nprobeAlign; probeIdx += handleBatch)
            {
                int tIdx = probeIdx / handleBatch;

                AscendTensor<int, DIMS_1> listId(listIdHost[nIdx][tIdx].data(), {handleBatch});
                int *listId_ptr = listId.data();
                int64_t *l1KIndices_ptr = l1TopNprobeIndices[nIdx].data();
                for (int i = 0; i < handleBatch; ++i)
                {
                    *(listId_ptr + i) = *(l1KIndices_ptr + std::min(probeIdx + i, nprobe - 1));
                }

                auto maxSize = index->isEmptyList[listId[0].value()] ? 0 : index->bucketSize[listId[0].value()];
                for (int i = 1; i < handleBatch; ++i)
                {
                    maxSize = std::max(
                        maxSize, index->isEmptyList[listId[i].value()] ? 0 : index->bucketSize[listId[i].value()]);
                }
                int segs = (int)(utils::divUp(maxSize, (size_t)distsLen));
                segsHost[nIdx][indexId][tIdx].value(segs);
                for (int m = 0; m < segs; ++m)
                {
                    int nOffset = nIdx * indexSize * tiles * segHandleBatch + indexId * tiles * segHandleBatch +
                                  tIdx * segHandleBatch + m * handleBatch;

                    int segOffset = m * distsLen;
                    for (int i = 0; i < handleBatch; ++i)
                    {
                        int bucketIdx = listId[i].value();
                        bool empty = index->isEmptyList[bucketIdx];
                        int listSize = empty ? 0 : static_cast<int>(index->bucketSize[bucketIdx]);
                        int tmpLen = utils::roundUp(listSize, static_cast<size_t>(CUBE_ALIGN));
                        uint32_t size = static_cast<uint32_t>(std::max(std::min(distsLen, listSize - segOffset), 0));
                        *(opSizeData + nOffset + i) = (probeIdx + i) >= nprobe ? 0 : size;
                        *(codeBookOffsetData + nOffset + i) = bucketIdx;
                        if (empty)
                        {
                            *(listOffsetData + nOffset + i) = 0;
                            *(normOffsetData + nOffset + i) = 0;
                            *(idsData + nOffset + i) = reinterpret_cast<int64_t>(commonListBase);
                        }
                        else
                        {
                            uint8_t *bucketData = index->deviceAllData[bucketIdx]->data();
                            uintptr_t bucketAddress = reinterpret_cast<uintptr_t>(bucketData);
                            uintptr_t commonAddress = reinterpret_cast<uintptr_t>(commonListBase);
                            *(listOffsetData + nOffset + i) =
                                static_cast<uint64_t>(bucketAddress - commonAddress) + segOffset * dim2;
                            *(normOffsetData + nOffset + i) =
                                static_cast<uint64_t>(bucketAddress + tmpLen * dim2 - commonAddress) / sizeof(float) +
                                segOffset;
                            *(idsData + nOffset + i) = reinterpret_cast<int64_t>(
                                reinterpret_cast<idx_t *>(bucketData + tmpLen * (dim2 + sizeof(float))) + segOffset);
                        }
                    }
                }
            }
        }
    }

    auto ret = aclrtMemcpy(continuousMem.data(), continuousMem.getSizeInBytes(), continuousValue.data(),
                           continuousValue.size() * sizeof(uint8_t), ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT((ret == ACL_SUCCESS), APP_ERR_INNER_ERROR, "Mem operator error %d", static_cast<int>(ret));

    uint16_t *opFlagMem = reinterpret_cast<uint16_t *>(continuousMem.data());
    AscendTensor<uint16_t, DIMS_4> opFlag(
        opFlagMem, {n, indexSize, tiles, (maxScanSeg * SocUtils::GetIVFSPCoreNum() * FLAG_SIZE)});
    uint32_t *opSizeMem = reinterpret_cast<uint32_t *>(continuousMem.data() + opFlagSize);
    AscendTensor<uint32_t, DIMS_4> opSize(opSizeMem, {n, indexSize, tiles, segHandleBatch});
    int64_t *attrMem = reinterpret_cast<int64_t *>(continuousMem.data() + opFlagSize + opSizeLen);
    AscendTensor<int64_t, DIMS_2> attrsInputAll(attrMem, {n, aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_IDX_COUNT});
    uint64_t *normOffsetMem = reinterpret_cast<uint64_t *>(continuousMem.data() + opFlagSize + opSizeLen + attrsSize);
    AscendTensor<uint64_t, DIMS_4> normOffset(normOffsetMem, {n, indexSize, tiles, segHandleBatch});
    uint64_t *codeBookOffsetMem =
        reinterpret_cast<uint64_t *>(continuousMem.data() + opFlagSize + opSizeLen + attrsSize + normOffsetSize);
    AscendTensor<uint64_t, DIMS_4> codeBookOffset(codeBookOffsetMem, {n, indexSize, tiles, segHandleBatch});
    uint64_t *listOffsetMem = reinterpret_cast<uint64_t *>(continuousMem.data() + opFlagSize + opSizeLen + attrsSize +
                                                           normOffsetSize + codeBookOffsetSize);
    AscendTensor<uint64_t, DIMS_4> listOffset(listOffsetMem, {n, indexSize, tiles, segHandleBatch});
    idx_t *idsMem = reinterpret_cast<idx_t *>(continuousMem.data() + opFlagSize + opSizeLen + attrsSize +
                                              normOffsetSize + codeBookOffsetSize + listOffsetSize);
    AscendTensor<idx_t, DIMS_4> ids(idsMem, {n, indexSize, tiles, segHandleBatch});

    AscendTensor<float16_t, DIMS_2> combinedQueries;
    AscendTensor<float16_t, DIMS_2> combinedProjection;
    if (combineIndexes)
    {
        int pairCount = n * indexSize;
        combinedQueries = AscendTensor<float16_t, DIMS_2>(mem, {pairCount, dims}, stream);
        combinedProjection = AscendTensor<float16_t, DIMS_2>(mem, {pairCount, codebookNum * dim2}, stream);
        size_t queryBytes = static_cast<size_t>(dims) * sizeof(float16_t);
        size_t projectionBytes = static_cast<size_t>(codebookNum) * dim2 * sizeof(float16_t);
        for (int nIdx = 0; nIdx < n; ++nIdx)
        {
            for (int indexSlot = 0; indexSlot < indexSize; ++indexSlot)
            {
                int pairIdx = nIdx * indexSize + indexSlot;
                ret = aclrtMemcpyAsync(combinedQueries[pairIdx].data(), queryBytes, queries[nIdx].data(), queryBytes,
                                       ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
                APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                                         "Failed to replicate multi-index query: %i", ret);
                ret = aclrtMemcpyAsync(combinedProjection[pairIdx].data(), projectionBytes, projection[nIdx].data(),
                                       projectionBytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
                APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                                         "Failed to replicate multi-index projection: %i", ret);
            }
        }
    }

    for (int nIdx = 0; nIdx < n; ++nIdx)
    {
        AscendTensor<int64_t, DIMS_1> attrsInput(attrsInputAll[nIdx].data(),
                                                 {aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_IDX_COUNT});

        int querySlot = querySlots == 1 ? 0 : nIdx;
        if (querySlots == 1)
        {
            runL2TopkMultiSearchV2Op(distResult, minDistResult, ids, opSize, opFlag, attrsInput, outDists, outIndices,
                                     streamAicpu);
        }
        else
        {
            AscendTensor<float16_t, DIMS_3> queryDistResult(distResult[querySlot * MAX_INDEX_NUM].data(),
                                                            {MAX_INDEX_NUM, tiles, segHandleBatch * distsLen});
            AscendTensor<float16_t, DIMS_3> queryMinDistResult(minDistResult[querySlot * MAX_INDEX_NUM].data(),
                                                               {MAX_INDEX_NUM, tiles, segHandleBatch * maxesLen});
            runL2TopkMultiSearchV2Op(queryDistResult, queryMinDistResult, ids, opSize, opFlag, attrsInput, outDists,
                                     outIndices, streamAicpu);
        }

        if (combineIndexes)
        {
            if (nIdx + 1 != n)
            {
                continue;
            }
            int pairCount = n * indexSize;
            for (int pairBegin = 0; pairBegin < pairCount;)
            {
                int pairBatch = GetCombinedPairBatch(pairCount - pairBegin);
                int pairQuery = pairBegin / indexSize;
                int pairIndex = pairBegin % indexSize;
                auto index = dynamic_cast<IndexIVFSPSQL2 *>(indexes[pairIndex]);
                AscendTensor<float16_t, DIMS_2> query(combinedQueries[pairBegin].data(), {pairBatch, dims});
                AscendTensor<float16_t, DIMS_4> book(combinedProjection[pairBegin].data(),
                                                     {pairBatch, codebookNum, dim2, 1});
                AscendTensor<uint8_t, DIMS_1> base(commonListBase, {searchListSize * dim2});
                AscendTensor<float, DIMS_1> preNorms(reinterpret_cast<float *>(commonListBase), {searchListSize});
                AscendTensor<float16_t, DIMS_1> diff(index->vDiff.data(), {dim2});
                AscendTensor<float16_t, DIMS_1> min(index->vMin.data(), {dim2});
                AscendTensor<uint64_t, DIMS_2> baseOffset(listOffset[pairQuery][pairIndex][0][0].data(),
                                                          {pairBatch, handleBatch});
                AscendTensor<uint64_t, DIMS_2> codebookOffset(codeBookOffset[pairQuery][pairIndex][0][0].data(),
                                                              {pairBatch, handleBatch});
                AscendTensor<uint64_t, DIMS_2> preNormsOffset(normOffset[pairQuery][pairIndex][0][0].data(),
                                                              {pairBatch, handleBatch});
                AscendTensor<uint32_t, DIMS_2> actualSize(opSize[pairQuery][pairIndex][0][0].data(),
                                                          {pairBatch, handleBatch});
                if (pairBatch > 1)
                {
                    AscendTensor<float16_t, DIMS_3> result(distResult[pairBegin][0][0].data(),
                                                           {pairBatch, handleBatch, distsLen});
                    AscendTensor<float16_t, DIMS_3> minResult(minDistResult[pairBegin][0][0].data(),
                                                              {pairBatch, handleBatch, maxesLen});
                    AscendTensor<uint16_t, DIMS_3> flag(opFlag[pairQuery][pairIndex][0][0].data(),
                                                        {pairBatch, SocUtils::GetIVFSPCoreNum(), FLAG_SIZE});
                    runSqDistOperator(query, book, base, preNorms, diff, min, baseOffset, codebookOffset,
                                      preNormsOffset, actualSize, result, minResult, flag);
                }
                else
                {
                    AscendTensor<uint64_t, DIMS_1> baseOffset1(baseOffset.data(), {handleBatch});
                    AscendTensor<uint64_t, DIMS_1> codebookOffset1(codebookOffset.data(), {handleBatch});
                    AscendTensor<uint64_t, DIMS_1> preNormsOffset1(preNormsOffset.data(), {handleBatch});
                    AscendTensor<uint32_t, DIMS_1> actualSize1(actualSize.data(), {handleBatch});
                    AscendTensor<float16_t, DIMS_2> result(distResult[pairBegin][0][0].data(), {handleBatch, distsLen});
                    AscendTensor<float16_t, DIMS_2> minResult(minDistResult[pairBegin][0][0].data(),
                                                              {handleBatch, maxesLen});
                    AscendTensor<uint16_t, DIMS_2> flag(opFlag[pairQuery][pairIndex][0][0].data(),
                                                        {SocUtils::GetIVFSPCoreNum(), FLAG_SIZE});
                    runSqDistOperator(query, book, base, preNorms, diff, min, baseOffset1, codebookOffset1,
                                      preNormsOffset1, actualSize1, result, minResult, flag);
                }
                pairBegin += pairBatch;
            }
        }
        else
        {
            for (int indexIdx = 0; indexIdx < indexSize; indexIdx++)
            {
                auto index = dynamic_cast<IndexIVFSPSQL2 *>(indexes[indexIdx]);
                for (int probeIdx = 0; probeIdx < nprobeAlign; probeIdx += handleBatch)
                {
                    int tIdx = probeIdx / handleBatch;
                    int segs = segsHost[nIdx][indexIdx][tIdx].value();
                    for (int m = 0; m < segs; ++m)
                    {
                        int segHandleBatch = m * handleBatch;
                        AscendTensor<float16_t, DIMS_2> query(queries[nIdx].data(), {1, dims});
                        float16_t *bookData = faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC()
                                                  ? projection[nIdx].data()
                                                  : index->coarseCentroidsShaped->data();
                        std::array<int, DIMS_4> bookShape =
                            faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC()
                                ? std::array<int, DIMS_4>{1, codebookNum, dim2, 1}
                                : std::array<int, DIMS_4>{utils::divUp(dim2 * codebookNum, CUBE_ALIGN),
                                                          utils::divUp(dims, CUBE_ALIGN), CUBE_ALIGN, CUBE_ALIGN};
                        AscendTensor<float16_t, DIMS_4> book(bookData, bookShape.data());
                        AscendTensor<uint8_t, DIMS_1> base(commonListBase, {searchListSize * dim2});
                        AscendTensor<float, DIMS_1> preNorms(reinterpret_cast<float *>(commonListBase),
                                                             {searchListSize});
                        AscendTensor<float16_t, DIMS_1> diff(index->vDiff.data(), {dim2});
                        AscendTensor<float16_t, DIMS_1> min(index->vMin.data(), {dim2});
                        AscendTensor<uint64_t, DIMS_1> baseOffset(
                            listOffset[nIdx][indexIdx][tIdx][segHandleBatch].data(), {handleBatch});
                        AscendTensor<uint64_t, DIMS_1> codebookOffset(
                            codeBookOffset[nIdx][indexIdx][tIdx][segHandleBatch].data(), {handleBatch});
                        AscendTensor<uint64_t, DIMS_1> preNormsOffset(
                            normOffset[nIdx][indexIdx][tIdx][segHandleBatch].data(), {handleBatch});
                        AscendTensor<uint32_t, DIMS_1> actualSize(opSize[nIdx][indexIdx][tIdx][segHandleBatch].data(),
                                                                  {handleBatch});
                        int resultIndex = querySlot * MAX_INDEX_NUM + indexIdx % MAX_INDEX_NUM;
                        AscendTensor<float16_t, DIMS_2> result(
                            distResult[resultIndex][tIdx][segHandleBatch * distsLen].data(), {handleBatch, distsLen});
                        AscendTensor<float16_t, DIMS_2> minResult(
                            minDistResult[resultIndex][tIdx][segHandleBatch * maxesLen].data(),
                            {handleBatch, maxesLen});
                        AscendTensor<uint16_t, DIMS_2> flag(
                            opFlag[nIdx][indexIdx][tIdx][m * SocUtils::GetIVFSPCoreNum() * FLAG_SIZE].data(),
                            {SocUtils::GetIVFSPCoreNum(), FLAG_SIZE});
                        runSqDistOperator(query, book, base, preNorms, diff, min, baseOffset, codebookOffset,
                                          preNormsOffset, actualSize, result, minResult, flag);
                    }
                }
            }
        }
        if (querySlots == 1)
        {
            ret = aclrtSynchronizeStream(stream);
            APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                                     "aclrtSynchronizeStream default stream: %i\n", ret);
            ret = aclrtSynchronizeStream(streamAicpu);
            APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                                     "aclrtSynchronizeStream aicpu stream failed: %i\n", ret);
        }
    }
    if (querySlots > 1)
    {
        ret = aclrtSynchronizeStream(stream);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "aclrtSynchronizeStream default stream: %i\n",
                                 ret);
        ret = aclrtSynchronizeStream(streamAicpu);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                                 "aclrtSynchronizeStream aicpu stream failed: %i\n", ret);
    }
    return APP_ERR_OK;
}

APP_ERROR IndexIVFSPSQL2Aicpu::searchFilterImpl(int n, const float16_t *x, int k, float16_t *distances, idx_t *labels,
                                                uint32_t filterSize, uint32_t *filters)
{
    APP_LOG_INFO("IndexIVFSPSQL2Aicpu::searchFilterImpl start\n");
    if (faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC() &&
        filterSize >= static_cast<uint32_t>(n * FILTER_SIZE))
    {
        bool passthrough = true;
        for (int queryIdx = 0; queryIdx < n; ++queryIdx)
        {
            passthrough = passthrough && isFilterPassthrough(filters + queryIdx * FILTER_SIZE, FILTER_SIZE);
        }
        if (passthrough)
        {
            return searchImpl(n, x, k, distances, labels);
        }
    }
    APP_ERROR ret = APP_ERR_OK;
    auto stream = resources.getDefaultStream();
    auto &mem = resources.getMemoryManager();

    AscendTensor<float16_t, DIMS_2> queries(const_cast<float16_t *>(x), {n, dims});

    std::vector<int64_t> l1TopNprobeIndicesVec(n * nprobe, 0);
    AscendTensor<int64_t, DIMS_2> l1TopNprobeIndicesHost(l1TopNprobeIndicesVec.data(), {n, nprobe});
    AscendTensor<float16_t, DIMS_2> projection(mem, {n, codebookNum * dim2}, stream);
    APP_LOG_INFO("IndexIVFSPSQL2Aicpu::searchFilterImpl start\n");
    ret = searchImplL1(queries, l1TopNprobeIndicesHost, projection);
    APPERR_RETURN_IF(ret, ret);

    constexpr int COMPACT_TOPK_MAX_K = 128;
    if (faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC() &&
        compactFilterKernelSupported_ != 0 && k > 0 && k <= COMPACT_TOPK_MAX_K && distsLen >= COMPACT_TOPK_MAX_K &&
        maxesLen >= COMPACT_TOPK_MAX_K * 2 && maxListLength <= searchListSize && (nprobe <= handleBatch || n <= 64))
    {
        ret = searchFilterImplL2Compact(queries, projection, filterSize, filters, l1TopNprobeIndicesHost, k, distances,
                                        labels);
        if (ret == APP_ERR_OK && compactFilterKernelSupported_ == 1)
        {
            return APP_ERR_OK;
        }
        if (ret != APP_ERR_OK)
        {
            return ret;
        }
        // Fallback to legacy masked L2 path when loaded OM models predate compact TopK.
    }

    AscendTensor<float16_t, DIMS_2> outDists(mem, {n, k}, stream);
    AscendTensor<int64_t, DIMS_2> outIndices(mem, {n, k}, stream);
    APP_LOG_INFO("IndexIVFSPSQL2Aicpu::searchFilterImpl start\n");
    // L2 search, search codes in nprobe IVF list to find topk results

    ret = searchFilterImplL2(queries, projection, filterSize, filters, l1TopNprobeIndicesHost, outDists, outIndices);
    APPERR_RETURN_IF(ret, ret);

    auto retAcl = aclrtMemcpy(distances, outDists.getSizeInBytes(), outDists.data(), outDists.getSizeInBytes(),
                              ACL_MEMCPY_DEVICE_TO_HOST);
    APPERR_RETURN_IF_NOT_LOG(retAcl == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Failed to copy dists back to host");

    retAcl = aclrtMemcpy(labels, outIndices.getSizeInBytes(), outIndices.data(), outIndices.getSizeInBytes(),
                         ACL_MEMCPY_DEVICE_TO_HOST);
    APPERR_RETURN_IF_NOT_LOG(retAcl == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Failed to copy labels back to host");

    return APP_ERR_OK;
}

APP_ERROR IndexIVFSPSQL2Aicpu::searchFilterImplL2(AscendTensor<float16_t, DIMS_2> &queries,
                                                  AscendTensor<float16_t, DIMS_2> &projection, uint32_t,
                                                  uint32_t *filters, AscendTensor<int64_t, DIMS_2> &l1TopNprobeIndices,
                                                  AscendTensor<float16_t, DIMS_2> &outDists,
                                                  AscendTensor<int64_t, DIMS_2> &outIndices)
{
    auto stream = resources.getDefaultStream();
    auto streamAicpu = resources.getAlternateStreams()[0];
    auto &mem = resources.getMemoryManager();
    int n = queries.getSize(0);
    int maxScanSeg = utils::divUp(maxListLength, searchListSize);
    int tiles = utils::divUp(nprobe, handleBatch);

    // inputs of dist op
    int mallocSize = n * tiles * maxScanSeg * handleBatch;
    int segHandleBatch = maxScanSeg * handleBatch;
    std::vector<int> listIdVec(mallocSize);
    AscendTensor<int, DIMS_3> listIdHost(listIdVec.data(), {n, tiles, segHandleBatch});

    uint32_t opFlagSize =
        static_cast<uint32_t>(n * tiles * maxScanSeg * SocUtils::GetIVFSPCoreNum() * FLAG_SIZE) * sizeof(uint16_t);
    uint32_t attrsSize = aicpu::TOPK_IVF_SP_ATTR_IDX_COUNT * sizeof(int64_t);
    uint32_t opSizeLen = static_cast<uint32_t>(mallocSize) * sizeof(uint32_t);
    uint32_t normOffsetSize = static_cast<uint32_t>(mallocSize) * sizeof(uint64_t);
    uint32_t codeBookOffsetSize = static_cast<uint32_t>(mallocSize) * sizeof(uint64_t);
    uint32_t listOffsetSize = static_cast<uint32_t>(mallocSize) * sizeof(uint64_t);
    uint32_t idsSize = static_cast<uint32_t>(mallocSize) * sizeof(idx_t);
    uint32_t continuousMemSize =
        opFlagSize + opSizeLen + attrsSize + normOffsetSize + codeBookOffsetSize + listOffsetSize + idsSize;
    bool useBatchedFilter =
        faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC() && tiles == 1 && maxScanSeg == 1;

    // outputs of dist op, also inputs of aicpu topk op
    AscendTensor<float16_t, DIMS_3> distResult(mem, {n, tiles, (segHandleBatch * distsLen)}, stream);
    AscendTensor<float16_t, DIMS_3> minDistResult(mem, {n, tiles, (segHandleBatch * maxesLen)}, stream);

    AscendTensor<uint8_t, DIMS_1, uint32_t> continuousMem(mem, {continuousMemSize}, streamAicpu);
    thread_local std::vector<uint8_t> continuousValue;
    continuousValue.resize(continuousMemSize);
    uint8_t *data = continuousValue.data();
    std::memset(data, 0, opFlagSize + opSizeLen);
    int64_t *attrs = reinterpret_cast<int64_t *>(data + opFlagSize + opSizeLen);
    attrs[aicpu::TOPK_IVF_SP_ATTR_ASC_IDX] = 1;
    attrs[aicpu::TOPK_IVF_SP_ATTR_K_IDX] = outDists.getSize(1);
    attrs[aicpu::TOPK_IVF_SP_ATTR_BURST_LEN_IDX] = burstLen;
    attrs[aicpu::TOPK_IVF_SP_ATTR_BLOCK_NUM_IDX] = tiles * maxScanSeg;
    attrs[aicpu::TOPK_IVF_SP_ATTR_FLAG_NUM_IDX] = SocUtils::GetIVFSPCoreNum();

    uint32_t *opSizeData = reinterpret_cast<uint32_t *>(data + opFlagSize);
    uint64_t *normOffsetData = reinterpret_cast<uint64_t *>(data + opFlagSize + opSizeLen + attrsSize);
    uint64_t *codeBookOffsetData =
        reinterpret_cast<uint64_t *>(data + opFlagSize + opSizeLen + attrsSize + normOffsetSize);
    uint64_t *listOffsetData =
        reinterpret_cast<uint64_t *>(data + opFlagSize + opSizeLen + attrsSize + normOffsetSize + codeBookOffsetSize);
    idx_t *idsData = reinterpret_cast<idx_t *>(data + opFlagSize + opSizeLen + attrsSize + normOffsetSize +
                                               codeBookOffsetSize + listOffsetSize);

    auto nprobeAlign = utils::roundUp(nprobe, handleBatch);
    std::vector<int> segsVec(n * utils::divUp(nprobeAlign, handleBatch));
    AscendTensor<int, DIMS_2> segsHost(segsVec.data(), {n, utils::divUp(nprobeAlign, handleBatch)});
    AscendTensor<uint8_t, DIMS_4> maskData(mem, {n, tiles, handleBatch * maxScanSeg, searchListSize / BIT_OF_UINT8},
                                           stream);
    // The A2/A3 batched CID kernel writes the full 128-aligned physical list.
    // Masked L2 reads only the 16-aligned logical list, so every consumed bit
    // is overwritten before use on the same stream, including logical tails.
    if (!useBatchedFilter)
    {
        maskData.zero();
    }
    for (int nIdx = 0; nIdx < n; ++nIdx)
    {
        for (int probeIdx = 0; probeIdx < nprobeAlign; probeIdx += handleBatch)
        {
            int tIdx = probeIdx / handleBatch;
            AscendTensor<int, DIMS_1> listId(listIdHost[nIdx][tIdx].data(), {handleBatch});
            int *listId_ptr = listId.data();
            int64_t *l1KIndices_ptr = l1TopNprobeIndices[nIdx].data();
            for (int i = 0; i < handleBatch; ++i)
            {
                *(listId_ptr + i) = *(l1KIndices_ptr + std::min(probeIdx + i, nprobe - 1));
            }
            auto maxSize = isEmptyList[listId[0].value()] ? 0 : bucketSize[listId[0].value()];
            for (int i = 1; i < handleBatch; ++i)
            {
                maxSize = std::max(maxSize, isEmptyList[listId[i].value()] ? 0 : bucketSize[listId[i].value()]);
            }
            int segs = (int)(utils::divUp(maxSize, (size_t)distsLen));
            segsHost[nIdx][tIdx].value(segs);
            for (int m = 0; m < segs; ++m)
            {
                int nOffset = nIdx * tiles * segHandleBatch + tIdx * segHandleBatch + m * handleBatch;
                AscendTensor<float, DIMS_1> preNorms(reinterpret_cast<float *>(pListBase), {searchListSize});
                int segOffset = m * distsLen;
                for (int i = 0; i < handleBatch; ++i)
                {
                    int bucketIdx = listId[i].value();
                    bool empty = isEmptyList[bucketIdx];
                    int listSize = empty ? 0 : static_cast<int>(bucketSize[bucketIdx]);
                    int tmpLen = utils::roundUp(listSize, static_cast<size_t>(CUBE_ALIGN));
                    uint32_t size = static_cast<uint32_t>(std::max(std::min(distsLen, listSize - segOffset), 0));
                    *(opSizeData + nOffset + i) = (probeIdx + i) >= nprobe ? 0 : size;
                    *(codeBookOffsetData + nOffset + i) = bucketIdx;
                    if (empty)
                    {
                        *(listOffsetData + nOffset + i) = 0;
                        *(normOffsetData + nOffset + i) = 0;
                        *(idsData + nOffset + i) = reinterpret_cast<int64_t>(pListBase);
                    }
                    else
                    {
                        uint8_t *bucketData = deviceAllData[bucketIdx]->data();
                        *(listOffsetData + nOffset + i) = bucketData - pListBase + segOffset * dim2;
                        *(normOffsetData + nOffset + i) =
                            reinterpret_cast<float *>(bucketData + tmpLen * dim2) - preNorms.data() + segOffset;
                        *(idsData + nOffset + i) = reinterpret_cast<int64_t>(
                            reinterpret_cast<idx_t *>(bucketData + tmpLen * (dim2 + sizeof(float))) + segOffset);
                    }
                }
            }
        }
    }

    auto ret = aclrtMemcpy(continuousMem.data(), continuousMem.getSizeInBytes(), continuousValue.data(),
                           continuousValue.size() * sizeof(uint8_t), ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT((ret == ACL_SUCCESS), APP_ERR_INNER_ERROR, "Mem operator error %d", static_cast<int>(ret));

    uint16_t *opFlagMem = reinterpret_cast<uint16_t *>(continuousMem.data());
    AscendTensor<uint16_t, DIMS_3> opFlag(opFlagMem,
                                          {n, tiles, (maxScanSeg * SocUtils::GetIVFSPCoreNum() * FLAG_SIZE)});
    uint32_t *opSizeMem = reinterpret_cast<uint32_t *>(continuousMem.data() + opFlagSize);
    AscendTensor<uint32_t, DIMS_3> opSize(opSizeMem, {n, tiles, segHandleBatch});
    int64_t *attrMem = reinterpret_cast<int64_t *>(continuousMem.data() + opFlagSize + opSizeLen);
    AscendTensor<int64_t, DIMS_1> attrsInput(attrMem, {aicpu::TOPK_IVF_SP_ATTR_IDX_COUNT});
    uint64_t *normOffsetMem = reinterpret_cast<uint64_t *>(continuousMem.data() + opFlagSize + opSizeLen + attrsSize);
    AscendTensor<uint64_t, DIMS_3> normOffset(normOffsetMem, {n, tiles, segHandleBatch});
    uint64_t *codeBookOffsetMem =
        reinterpret_cast<uint64_t *>(continuousMem.data() + opFlagSize + opSizeLen + attrsSize + normOffsetSize);
    AscendTensor<uint64_t, DIMS_3> codeBookOffset(codeBookOffsetMem, {n, tiles, segHandleBatch});
    uint64_t *listOffsetMem = reinterpret_cast<uint64_t *>(continuousMem.data() + opFlagSize + opSizeLen + attrsSize +
                                                           normOffsetSize + codeBookOffsetSize);
    AscendTensor<uint64_t, DIMS_3> listOffset(listOffsetMem, {n, tiles, segHandleBatch});
    idx_t *idsMem = reinterpret_cast<idx_t *>(continuousMem.data() + opFlagSize + opSizeLen + attrsSize +
                                              normOffsetSize + codeBookOffsetSize + listOffsetSize);
    AscendTensor<idx_t, DIMS_3> ids(idsMem, {n, tiles, segHandleBatch});
    runL2TopkOp(distResult, minDistResult, ids, opSize, opFlag, attrsInput, outDists, outIndices, streamAicpu);

    if (useBatchedFilter)
    {
        int masked = 0;
        while (masked < n)
        {
            int queryBatch = GetCidQueryBatch(n - masked);
            AscendTensor<uint8_t, DIMS_1> mask(maskData[masked][0][0].data(),
                                               {queryBatch * handleBatch * utils::divUp(searchListSize, 8)});
            AscendTensor<int, DIMS_2> listIds(listIdHost[masked][0].data(), {queryBatch, handleBatch});
            APPERR_RETURN_IF_NOT_OK(computeMaskBatch(queryBatch, filters + masked * FILTER_SIZE, mask, listIds));
            masked += queryBatch;
        }

        int searched = 0;
        while (searched < n)
        {
            int queryBatch = GetFilterQueryBatch(n - searched);
            AscendTensor<float16_t, DIMS_2> query(queries[searched].data(), {queryBatch, dims});
            float16_t *bookData = projection[searched].data();
            AscendTensor<float16_t, DIMS_4> book(bookData, {queryBatch, codebookNum, dim2, 1});
            AscendTensor<uint8_t, DIMS_1> base(pListBase, {searchListSize * dim2});
            AscendTensor<float, DIMS_1> preNorms(reinterpret_cast<float *>(pListBase), {searchListSize});
            AscendTensor<float16_t, DIMS_2> dm(vDM.data(), {2, dim2});
            AscendTensor<uint8_t, DIMS_2> mask(maskData[searched][0][0].data(),
                                               {queryBatch * handleBatch, utils::divUp(searchListSize, 8)});
            AscendTensor<uint64_t, DIMS_1> baseOffset(listOffset[searched][0][0].data(), {queryBatch * handleBatch});
            AscendTensor<uint64_t, DIMS_1> codebookOffset(codeBookOffset[searched][0][0].data(),
                                                          {queryBatch * handleBatch});
            AscendTensor<uint64_t, DIMS_1> preNormsOffset(normOffset[searched][0][0].data(),
                                                          {queryBatch * handleBatch});
            AscendTensor<uint32_t, DIMS_1> actualSize(opSize[searched][0][0].data(), {queryBatch * handleBatch});
            AscendTensor<float16_t, DIMS_2> result(distResult[searched][0][0].data(),
                                                   {queryBatch * handleBatch, distsLen});
            AscendTensor<float16_t, DIMS_2> minResult(minDistResult[searched][0][0].data(),
                                                      {queryBatch * handleBatch, maxesLen});
            AscendTensor<uint16_t, DIMS_2> flag(opFlag[searched][0][0].data(),
                                                {queryBatch * SocUtils::GetIVFSPCoreNum(), FLAG_SIZE});
            runSqDistOperator(query, book, base, mask, preNorms, dm, baseOffset, codebookOffset, preNormsOffset,
                              actualSize, result, minResult, flag);
            searched += queryBatch;
        }
    }
    else
    {
        for (int nIdx = 0; nIdx < n; ++nIdx)
        {
            for (int probeIdx = 0; probeIdx < nprobeAlign; probeIdx += handleBatch)
            {
                int tIdx = probeIdx / handleBatch;
                int segs = segsHost[nIdx][tIdx].value();
                AscendTensor<int, DIMS_1> listId(listIdHost[nIdx][tIdx].data(), {handleBatch});
                for (int m = 0; m < segs; ++m)
                {
                    AscendTensor<uint8_t, DIMS_1> mask1(maskData[nIdx][tIdx][m * handleBatch].data(),
                                                        {handleBatch * utils::divUp(searchListSize, 8)});
                    computeMask(1, m, filters + nIdx * FILTER_SIZE, mask1, listId);
                    int segHandleBatch = m * handleBatch;
                    AscendTensor<float16_t, DIMS_2> query(queries[nIdx].data(), {1, dims});
                    float16_t *bookData = faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC()
                                              ? projection[nIdx].data()
                                              : coarseCentroidsShaped->data();
                    std::array<int, DIMS_4> bookShape =
                        faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC()
                            ? std::array<int, DIMS_4>{1, codebookNum, dim2, 1}
                            : std::array<int, DIMS_4>{utils::divUp(dim2 * codebookNum, CUBE_ALIGN),
                                                      utils::divUp(dims, CUBE_ALIGN), CUBE_ALIGN, CUBE_ALIGN};
                    AscendTensor<float16_t, DIMS_4> book(bookData, bookShape.data());
                    AscendTensor<uint8_t, DIMS_1> base(pListBase, {searchListSize * dim2});
                    AscendTensor<float, DIMS_1> preNorms(reinterpret_cast<float *>(pListBase), {searchListSize});
                    AscendTensor<float16_t, DIMS_1> diff(vDiff.data(), {dim2});
                    AscendTensor<float16_t, DIMS_1> min(vMin.data(), {dim2});
                    AscendTensor<uint64_t, DIMS_1> baseOffset(listOffset[nIdx][tIdx][segHandleBatch].data(),
                                                              {handleBatch});
                    AscendTensor<uint64_t, DIMS_1> codebookOffset(codeBookOffset[nIdx][tIdx][segHandleBatch].data(),
                                                                  {handleBatch});
                    AscendTensor<uint64_t, DIMS_1> preNormsOffset(normOffset[nIdx][tIdx][segHandleBatch].data(),
                                                                  {handleBatch});
                    AscendTensor<uint32_t, DIMS_1> actualSize(opSize[nIdx][tIdx][segHandleBatch].data(), {handleBatch});
                    AscendTensor<float16_t, DIMS_2> result(distResult[nIdx][tIdx][segHandleBatch * distsLen].data(),
                                                           {handleBatch, distsLen});
                    AscendTensor<float16_t, DIMS_2> minResult(
                        minDistResult[nIdx][tIdx][segHandleBatch * maxesLen].data(), {handleBatch, maxesLen});
                    AscendTensor<uint8_t, DIMS_2> mask(mask1.data(), {handleBatch, utils::divUp(searchListSize, 8)});
                    AscendTensor<uint16_t, DIMS_2> flag(
                        opFlag[nIdx][tIdx][m * SocUtils::GetIVFSPCoreNum() * FLAG_SIZE].data(),
                        {SocUtils::GetIVFSPCoreNum(), FLAG_SIZE});
                    AscendTensor<float16_t, DIMS_2> dm(vDM.data(), {2, dim2});
                    runSqDistOperator(query, book, base, mask, preNorms, dm, baseOffset, codebookOffset, preNormsOffset,
                                      actualSize, result, minResult, flag);
                }
            }
        }
    }
    ret = aclrtSynchronizeStream(stream);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "aclrtSynchronizeStream default stream: %i\n",
                             ret);
    ret = aclrtSynchronizeStream(streamAicpu);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                             "aclrtSynchronizeStream aicpu stream failed: %i\n", ret);
    return APP_ERR_OK;
}

APP_ERROR IndexIVFSPSQL2Aicpu::searchFilterImpl(std::vector<Index *> indexes, int n, int batchSize, const float16_t *x,
                                                int k, float16_t *distances, idx_t *labels, uint32_t filterSize,
                                                uint32_t *filters)
{
    APP_LOG_INFO("IndexIVFSPSQL2Aicpu::searchImpl start\n");
    if (faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC() &&
        filterSize >= static_cast<uint32_t>(batchSize * FILTER_SIZE))
    {
        bool passthrough = true;
        for (auto *baseIndex : indexes)
        {
            auto *index = dynamic_cast<IndexIVFSPSQL2Aicpu *>(baseIndex);
            passthrough = passthrough && index != nullptr;
            for (int queryIdx = 0; passthrough && queryIdx < batchSize; ++queryIdx)
            {
                passthrough = index->isFilterPassthrough(filters + queryIdx * FILTER_SIZE, FILTER_SIZE);
            }
        }
        if (passthrough)
        {
            return searchImpl(indexes, n, batchSize, x, k, distances, labels);
        }
    }
    APP_ERROR ret = APP_ERR_OK;
    auto stream = resources.getDefaultStream();
    auto &mem = resources.getMemoryManager();

    int indexSize = static_cast<int>(indexes.size());

    AscendTensor<float16_t, DIMS_2> queries(const_cast<float16_t *>(x), {batchSize, dims});

    // L1 search, to find nprobe IVF list
    // L1 topk op output: top nprobe dist and top nprobe label
    std::vector<int64_t> l1TopNprobeIndicesVec(batchSize * nprobe, 0);
    AscendTensor<int64_t, DIMS_2> l1TopNprobeIndicesHost(l1TopNprobeIndicesVec.data(), {batchSize, nprobe});
    AscendTensor<float16_t, DIMS_2> projection(mem, {batchSize, codebookNum * dim2}, stream);
    ret = searchImplL1(queries, l1TopNprobeIndicesHost, projection);
    APPERR_RETURN_IF(ret, ret);

    for (int chunkBegin = 0; chunkBegin < indexSize; chunkBegin += MAX_MULTI_INDEX_BATCH)
    {
        int chunkSize = std::min(MAX_MULTI_INDEX_BATCH, indexSize - chunkBegin);
        std::vector<Index *> chunkIndexes(indexes.begin() + chunkBegin, indexes.begin() + chunkBegin + chunkSize);
        AscendTensor<float16_t, DIMS_3> outDists(mem, {chunkSize, batchSize, k}, stream);
        AscendTensor<int64_t, DIMS_3> outIndices(mem, {chunkSize, batchSize, k}, stream);
        ret = searchFilterImplL2(chunkIndexes, queries, l1TopNprobeIndicesHost, projection, outDists, outIndices,
                                 filterSize, filters);
        APPERR_RETURN_IF(ret, ret);
        ret = CopyMultiSearchChunkResults(chunkBegin, chunkSize, n, batchSize, k, outDists, outIndices, distances,
                                          labels);
        APPERR_RETURN_IF(ret, ret);
    }
    return APP_ERR_OK;
}

APP_ERROR IndexIVFSPSQL2Aicpu::searchFilterImpl(std::vector<Index *> indexes, int n, int batchSize, const float16_t *x,
                                                int k, float16_t *distances, idx_t *labels, uint32_t filterSize,
                                                uint32_t **filters)
{
    APP_LOG_INFO("IndexIVFSPSQL2Aicpu::searchImpl start\n");
    if (faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC() &&
        filterSize >= static_cast<uint32_t>(batchSize * FILTER_SIZE))
    {
        bool passthrough = true;
        for (size_t indexIdx = 0; passthrough && indexIdx < indexes.size(); ++indexIdx)
        {
            auto *index = dynamic_cast<IndexIVFSPSQL2Aicpu *>(indexes[indexIdx]);
            passthrough = index != nullptr;
            for (int queryIdx = 0; passthrough && queryIdx < batchSize; ++queryIdx)
            {
                passthrough = filters[queryIdx] != nullptr &&
                              index->isFilterPassthrough(filters[queryIdx] + indexIdx * FILTER_SIZE, FILTER_SIZE);
            }
        }
        if (passthrough)
        {
            return searchImpl(indexes, n, batchSize, x, k, distances, labels);
        }
    }
    APP_ERROR ret = APP_ERR_OK;
    auto stream = resources.getDefaultStream();
    auto &mem = resources.getMemoryManager();

    int indexSize = static_cast<int>(indexes.size());

    AscendTensor<float16_t, DIMS_2> queries(const_cast<float16_t *>(x), {batchSize, dims});

    // L1 search, to find nprobe IVF list
    // L1 topk op output: top nprobe dist and top nprobe label
    std::vector<int64_t> l1TopNprobeIndicesVec(batchSize * nprobe, 0);
    AscendTensor<int64_t, DIMS_2> l1TopNprobeIndicesHost(l1TopNprobeIndicesVec.data(), {batchSize, nprobe});
    AscendTensor<float16_t, DIMS_2> projection(mem, {batchSize, codebookNum * dim2}, stream);
    ret = searchImplL1(queries, l1TopNprobeIndicesHost, projection);
    APPERR_RETURN_IF(ret, ret);

    for (int chunkBegin = 0; chunkBegin < indexSize; chunkBegin += MAX_MULTI_INDEX_BATCH)
    {
        int chunkSize = std::min(MAX_MULTI_INDEX_BATCH, indexSize - chunkBegin);
        std::vector<Index *> chunkIndexes(indexes.begin() + chunkBegin, indexes.begin() + chunkBegin + chunkSize);
        std::vector<uint32_t *> chunkFilters(batchSize);
        for (int queryId = 0; queryId < batchSize; ++queryId)
        {
            chunkFilters[queryId] = filters[queryId] + static_cast<size_t>(chunkBegin) * FILTER_SIZE;
        }
        AscendTensor<float16_t, DIMS_3> outDists(mem, {chunkSize, batchSize, k}, stream);
        AscendTensor<int64_t, DIMS_3> outIndices(mem, {chunkSize, batchSize, k}, stream);

        ret = searchFilterImplL2(chunkIndexes, queries, l1TopNprobeIndicesHost, projection, outDists, outIndices,
                                 filterSize, chunkFilters.data());
        APPERR_RETURN_IF(ret, ret);
        ret = CopyMultiSearchChunkResults(chunkBegin, chunkSize, n, batchSize, k, outDists, outIndices, distances,
                                          labels);
        APPERR_RETURN_IF(ret, ret);
    }
    return APP_ERR_OK;
}

APP_ERROR IndexIVFSPSQL2Aicpu::searchFilterImplL2(std::vector<Index *> indexes,
                                                  AscendTensor<float16_t, DIMS_2> &queries,
                                                  AscendTensor<int64_t, DIMS_2> &l1TopNprobeIndices,
                                                  AscendTensor<float16_t, DIMS_2> &projection,
                                                  AscendTensor<float16_t, DIMS_3> &outDists,
                                                  AscendTensor<int64_t, DIMS_3> &outIndices, uint32_t filterSize,
                                                  uint32_t *filters)
{
    return searchFilterImplL2Common(indexes, queries, l1TopNprobeIndices, projection, outDists, outIndices, filters,
                                    nullptr, filterSize);
}

APP_ERROR IndexIVFSPSQL2Aicpu::searchFilterImplL2(
    std::vector<Index *> indexes, AscendTensor<float16_t, DIMS_2> &queries,
    AscendTensor<int64_t, DIMS_2> &l1TopNprobeIndices, AscendTensor<float16_t, DIMS_2> &projection,
    AscendTensor<float16_t, DIMS_3> &outDists, AscendTensor<int64_t, DIMS_3> &outIndices, uint32_t, uint32_t **filters)
{
    return searchFilterImplL2Common(indexes, queries, l1TopNprobeIndices, projection, outDists, outIndices, nullptr,
                                    filters);
}

APP_ERROR IndexIVFSPSQL2Aicpu::searchFilterImplL2Common(
    std::vector<Index *> &indexes, AscendTensor<float16_t, DIMS_2> &queries,
    AscendTensor<int64_t, DIMS_2> &l1TopNprobeIndices, AscendTensor<float16_t, DIMS_2> &projection,
    AscendTensor<float16_t, DIMS_3> &outDists, AscendTensor<int64_t, DIMS_3> &outIndices, uint32_t *sharedFilters,
    uint32_t **perQueryFilters, uint32_t filterSize)
{
    int indexSize = static_cast<int>(indexes.size());
    int allMaxListLength = maxListLength;
    bool allMembersCompatible = sharedFilters != nullptr;
    for (auto *baseIndex : indexes)
    {
        auto *index = dynamic_cast<IndexIVFSPSQL2 *>(baseIndex);
        APPERR_RETURN_IF_NOT_LOG(index != nullptr, APP_ERR_INVALID_PARAM,
                                 "multi-index filter search requires IVFSP SQ L2 indexes");
        if (allMembersCompatible)
        {
            auto *member = dynamic_cast<IndexIVFSPSQL2Aicpu *>(index);
            allMembersCompatible = member && index->maxListLength > 0 && index->nprobe == nprobe &&
                                   member->handleBatch == handleBatch && index->searchListSize == searchListSize;
        }
        if (allMaxListLength < index->maxListLength)
        {
            allMaxListLength = index->maxListLength;
        }
    }

    int maxScanSeg = utils::divUp(allMaxListLength, searchListSize);
    int tiles = utils::divUp(nprobe, handleBatch);
    const int batchSize = queries.getSize(0);

    // The original multi-index filter path invokes the masked distance kernel
    // once per query and index.  On 910B the single-index implementation
    // already has the q=4/q=9 masked kernels and batches the CID masks and
    // distance calls.  Reuse that path for the common one-tile, one-segment
    // case, compacting the per-index filter rows first.  Each index writes to
    // a disjoint output slice, so processing indexes serially preserves the
    // existing result layout and avoids changing the merge/top-k contract.
    const size_t sharedFilterWords = static_cast<size_t>(batchSize) * FILTER_SIZE;
    const bool perIndexFilters = filterSize >= sharedFilterWords * static_cast<size_t>(indexSize);
    if (faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC() && allMembersCompatible &&
        indexSize > 1 && batchSize >= 8 && tiles == 1 && maxScanSeg == 1 && filterSize >= sharedFilterWords)
    {
        std::vector<uint32_t> indexFilters(static_cast<size_t>(batchSize) * FILTER_SIZE);
        for (int indexIdx = 0; indexIdx < indexSize; ++indexIdx)
        {
            auto *index = dynamic_cast<IndexIVFSPSQL2Aicpu *>(indexes[indexIdx]);
            APPERR_RETURN_IF_NOT_LOG(index != nullptr, APP_ERR_INVALID_PARAM,
                                     "multi-index filter requires IVFSP SQ L2 AICPU indexes");
            for (int queryIdx = 0; queryIdx < batchSize; ++queryIdx)
            {
                size_t sourceOffset = static_cast<size_t>(queryIdx) * FILTER_SIZE;
                if (perIndexFilters)
                {
                    sourceOffset = (static_cast<size_t>(queryIdx) * indexSize + indexIdx) * FILTER_SIZE;
                }
                std::copy_n(sharedFilters + sourceOffset, FILTER_SIZE,
                            indexFilters.data() + static_cast<size_t>(queryIdx) * FILTER_SIZE);
            }
            AscendTensor<float16_t, DIMS_2> indexOutDists(outDists[indexIdx].data(), {batchSize, outDists.getSize(2)});
            AscendTensor<int64_t, DIMS_2> indexOutIndices(outIndices[indexIdx].data(),
                                                          {batchSize, outIndices.getSize(2)});
            APPERR_RETURN_IF(
                index->searchFilterImplL2(queries, projection, static_cast<uint32_t>(batchSize * FILTER_SIZE),
                                          indexFilters.data(), l1TopNprobeIndices, indexOutDists, indexOutIndices),
                APP_ERR_INNER_ERROR);
        }
        return APP_ERR_OK;
    }

    auto stream = resources.getDefaultStream();
    auto streamAicpu = resources.getAlternateStreams()[0];
    auto &mem = resources.getMemoryManager();
    int n = queries.getSize(0);

    // inputs of dist op
    MultiSearchBufferSizes bufferSizes{};
    APPERR_RETURN_IF_NOT_LOG(CalculateMultiSearchBufferSizes(n, indexSize, tiles, maxScanSeg, handleBatch, bufferSizes),
                             APP_ERR_INVALID_PARAM, "multi-index filter metadata is too large");
    int segHandleBatch = maxScanSeg * handleBatch;
    std::vector<int> listIdVec(n * tiles * segHandleBatch);
    AscendTensor<int, DIMS_3> listIdHost(listIdVec.data(), {n, tiles, segHandleBatch});

    // outputs of dist op, also inputs of aicpu topk op
    int MAX_INDEX_NUM = std::min(MAX_MULTI_INDEX_BATCH, indexSize);
    AscendTensor<float16_t, DIMS_3> distResult(
        mem, {std::min(MAX_INDEX_NUM, indexSize), tiles, (segHandleBatch * distsLen)}, stream);
    AscendTensor<float16_t, DIMS_3> minDistResult(
        mem, {std::min(MAX_INDEX_NUM, indexSize), tiles, (segHandleBatch * maxesLen)}, stream);

    // mask
    AscendTensor<uint8_t, DIMS_4> maskData(
        mem, {indexSize, tiles, maxScanSeg * handleBatch, searchListSize / BIT_OF_UINT8}, stream);
    maskData.zero();

    uint32_t opFlagSize = bufferSizes.opFlagBytes;
    uint32_t attrsSize = bufferSizes.attrsBytes;
    uint32_t opSizeLen = bufferSizes.opSizeBytes;
    uint32_t normOffsetSize = bufferSizes.normOffsetBytes;
    uint32_t codeBookOffsetSize = bufferSizes.codeBookOffsetBytes;
    uint32_t listOffsetSize = bufferSizes.listOffsetBytes;
    uint32_t continuousMemSize = bufferSizes.totalBytes;
    int OutDistTopkDim = 2;
    AscendTensor<uint8_t, DIMS_1, uint32_t> continuousMem(mem, {continuousMemSize}, streamAicpu);
    thread_local std::vector<uint8_t> continuousValue;
    continuousValue.resize(continuousMemSize);
    uint8_t *data = continuousValue.data();
    std::memset(data, 0, opFlagSize + opSizeLen);
    int64_t *attrs = reinterpret_cast<int64_t *>(data + opFlagSize + opSizeLen);
    int attrOffset = 0;
    for (int nIdx = 0; nIdx < n; nIdx++)
    {
        attrs[attrOffset + aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_ASC_IDX] = 1;
        attrs[attrOffset + aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_K_IDX] = outDists.getSize(OutDistTopkDim);
        attrs[attrOffset + aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_BURST_LEN_IDX] = burstLen;
        attrs[attrOffset + aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_BLOCK_NUM_IDX] = tiles * maxScanSeg;
        attrs[attrOffset + aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_FLAG_NUM_IDX] = SocUtils::GetIVFSPCoreNum();
        attrs[attrOffset + aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_MAX_INDEX_NUM_IDX] = MAX_INDEX_NUM;
        attrs[attrOffset + aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_INDEX_NUM_IDX] = indexSize;
        attrs[attrOffset + aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_Q_IDX] = nIdx;
        attrOffset += aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_IDX_COUNT;
    }

    uint32_t *opSizeData = reinterpret_cast<uint32_t *>(data + opFlagSize);
    uint64_t *normOffsetData = reinterpret_cast<uint64_t *>(data + opFlagSize + opSizeLen + attrsSize);
    uint64_t *codeBookOffsetData =
        reinterpret_cast<uint64_t *>(data + opFlagSize + opSizeLen + attrsSize + normOffsetSize);
    uint64_t *listOffsetData =
        reinterpret_cast<uint64_t *>(data + opFlagSize + opSizeLen + attrsSize + normOffsetSize + codeBookOffsetSize);
    idx_t *idsData = reinterpret_cast<idx_t *>(data + opFlagSize + opSizeLen + attrsSize + normOffsetSize +
                                               codeBookOffsetSize + listOffsetSize);

    auto nprobeAlign = utils::roundUp(nprobe, handleBatch);
    std::vector<int> segsVec(n * indexSize * utils::divUp(nprobeAlign, handleBatch));
    AscendTensor<int, DIMS_3> segsHost(segsVec.data(), {n, indexSize, utils::divUp(nprobeAlign, handleBatch)});

    for (int nIdx = 0; nIdx < n; ++nIdx)
    {
        for (int indexId = 0; indexId < indexSize; ++indexId)
        {
            auto index = dynamic_cast<IndexIVFSPSQL2 *>(indexes[indexId]);

            AscendTensor<float, DIMS_1> preNorms(reinterpret_cast<float *>(index->pListBase), {searchListSize});
            for (int probeIdx = 0; probeIdx < nprobeAlign; probeIdx += handleBatch)
            {
                int tIdx = probeIdx / handleBatch;

                AscendTensor<int, DIMS_1> listId(listIdHost[nIdx][tIdx].data(), {handleBatch});
                int *listId_ptr = listId.data();
                int64_t *l1KIndices_ptr = l1TopNprobeIndices[nIdx].data();
                for (int i = 0; i < handleBatch; ++i)
                {
                    *(listId_ptr + i) = *(l1KIndices_ptr + std::min(probeIdx + i, nprobe - 1));
                }

                auto maxSize = index->isEmptyList[listId[0].value()] ? 0 : index->bucketSize[listId[0].value()];
                for (int i = 1; i < handleBatch; ++i)
                {
                    maxSize = std::max(
                        maxSize, index->isEmptyList[listId[i].value()] ? 0 : index->bucketSize[listId[i].value()]);
                }
                int segs = (int)(utils::divUp(maxSize, (size_t)distsLen));
                segsHost[nIdx][indexId][tIdx].value(segs);
                for (int m = 0; m < segs; ++m)
                {
                    int nOffset = nIdx * indexSize * tiles * segHandleBatch + indexId * tiles * segHandleBatch +
                                  tIdx * segHandleBatch + m * handleBatch;

                    int segOffset = m * distsLen;
                    for (int i = 0; i < handleBatch; ++i)
                    {
                        int bucketIdx = listId[i].value();
                        bool empty = index->isEmptyList[bucketIdx];
                        int listSize = empty ? 0 : static_cast<int>(index->bucketSize[bucketIdx]);
                        int tmpLen = utils::roundUp(listSize, static_cast<size_t>(CUBE_ALIGN));
                        uint32_t size = static_cast<uint32_t>(std::max(std::min(distsLen, listSize - segOffset), 0));
                        *(opSizeData + nOffset + i) = (probeIdx + i) >= nprobe ? 0 : size;
                        *(codeBookOffsetData + nOffset + i) = bucketIdx;
                        if (empty)
                        {
                            *(listOffsetData + nOffset + i) = 0;
                            *(normOffsetData + nOffset + i) = 0;
                            *(idsData + nOffset + i) = reinterpret_cast<int64_t>(index->pListBase);
                        }
                        else
                        {
                            uint8_t *bucketData = index->deviceAllData[bucketIdx]->data();
                            *(listOffsetData + nOffset + i) = bucketData - index->pListBase + segOffset * dim2;
                            *(normOffsetData + nOffset + i) =
                                reinterpret_cast<float *>(bucketData + tmpLen * dim2) - preNorms.data() + segOffset;
                            *(idsData + nOffset + i) = reinterpret_cast<int64_t>(
                                reinterpret_cast<idx_t *>(bucketData + tmpLen * (dim2 + sizeof(float))) + segOffset);
                        }
                    }
                }
            }
        }
    }

    auto ret = aclrtMemcpy(continuousMem.data(), continuousMem.getSizeInBytes(), continuousValue.data(),
                           continuousValue.size() * sizeof(uint8_t), ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT((ret == ACL_SUCCESS), APP_ERR_INNER_ERROR, "Mem operator error %d", static_cast<int>(ret));

    uint16_t *opFlagMem = reinterpret_cast<uint16_t *>(continuousMem.data());
    AscendTensor<uint16_t, DIMS_4> opFlag(
        opFlagMem, {n, indexSize, tiles, (maxScanSeg * SocUtils::GetIVFSPCoreNum() * FLAG_SIZE)});
    uint32_t *opSizeMem = reinterpret_cast<uint32_t *>(continuousMem.data() + opFlagSize);
    AscendTensor<uint32_t, DIMS_4> opSize(opSizeMem, {n, indexSize, tiles, segHandleBatch});
    int64_t *attrMem = reinterpret_cast<int64_t *>(continuousMem.data() + opFlagSize + opSizeLen);
    AscendTensor<int64_t, DIMS_2> attrsInputAll(attrMem, {n, aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_IDX_COUNT});
    uint64_t *normOffsetMem = reinterpret_cast<uint64_t *>(continuousMem.data() + opFlagSize + opSizeLen + attrsSize);
    AscendTensor<uint64_t, DIMS_4> normOffset(normOffsetMem, {n, indexSize, tiles, segHandleBatch});
    uint64_t *codeBookOffsetMem =
        reinterpret_cast<uint64_t *>(continuousMem.data() + opFlagSize + opSizeLen + attrsSize + normOffsetSize);
    AscendTensor<uint64_t, DIMS_4> codeBookOffset(codeBookOffsetMem, {n, indexSize, tiles, segHandleBatch});
    uint64_t *listOffsetMem = reinterpret_cast<uint64_t *>(continuousMem.data() + opFlagSize + opSizeLen + attrsSize +
                                                           normOffsetSize + codeBookOffsetSize);
    AscendTensor<uint64_t, DIMS_4> listOffset(listOffsetMem, {n, indexSize, tiles, segHandleBatch});
    idx_t *idsMem = reinterpret_cast<idx_t *>(continuousMem.data() + opFlagSize + opSizeLen + attrsSize +
                                              normOffsetSize + codeBookOffsetSize + listOffsetSize);
    AscendTensor<idx_t, DIMS_4> ids(idsMem, {n, indexSize, tiles, segHandleBatch});

    for (int nIdx = 0; nIdx < n; ++nIdx)
    {
        AscendTensor<int64_t, DIMS_1> attrsInput(attrsInputAll[nIdx].data(),
                                                 {aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_IDX_COUNT});

        runL2TopkMultiSearchV2Op(distResult, minDistResult, ids, opSize, opFlag, attrsInput, outDists, outIndices,
                                 streamAicpu);

        for (int indexIdx = 0; indexIdx < indexSize; indexIdx++)
        {
            auto index = dynamic_cast<IndexIVFSPSQL2Aicpu *>(indexes[indexIdx]);
            APPERR_RETURN_IF_NOT_LOG(index != nullptr, APP_ERR_INVALID_PARAM,
                                     "multi-index filter requires IVFSP SQ L2 AICPU indexes");
            for (int probeIdx = 0; probeIdx < nprobeAlign; probeIdx += handleBatch)
            {
                int tIdx = probeIdx / handleBatch;
                int segs = segsHost[nIdx][indexIdx][tIdx].value();
                AscendTensor<int, DIMS_1> listId(listIdHost[nIdx][tIdx].data(), {handleBatch});
                for (int m = 0; m < segs; ++m)
                {
                    AscendTensor<uint8_t, DIMS_1> mask1(maskData[indexIdx][tIdx][m * handleBatch].data(),
                                                        {handleBatch * searchListSize / BIT_OF_UINT8});
                    uint32_t *queryFilters = (sharedFilters != nullptr)
                                                 ? (sharedFilters + nIdx * FILTER_SIZE)
                                                 : (*(perQueryFilters + nIdx) + indexIdx * FILTER_SIZE);
                    index->computeMask(1, m, queryFilters, mask1, listId);
                    int segHandleBatch = m * handleBatch;
                    AscendTensor<float16_t, DIMS_2> query(queries[nIdx].data(), {1, dims});
                    float16_t *bookData = faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC()
                                              ? projection[nIdx].data()
                                              : index->coarseCentroidsShaped->data();
                    std::array<int, DIMS_4> bookShape =
                        faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC()
                            ? std::array<int, DIMS_4>{1, codebookNum, dim2, 1}
                            : std::array<int, DIMS_4>{utils::divUp(dim2 * codebookNum, CUBE_ALIGN),
                                                      utils::divUp(dims, CUBE_ALIGN), CUBE_ALIGN, CUBE_ALIGN};
                    AscendTensor<float16_t, DIMS_4> book(bookData, bookShape.data());
                    AscendTensor<uint8_t, DIMS_1> base(index->pListBase, {searchListSize * dim2});
                    AscendTensor<uint8_t, DIMS_2> mask(mask1.data(), {handleBatch, utils::divUp(searchListSize, 8)});
                    AscendTensor<float, DIMS_1> preNorms(reinterpret_cast<float *>(index->pListBase), {searchListSize});
                    AscendTensor<float16_t, DIMS_2> dm(index->vDM.data(), {2, dim2});
                    AscendTensor<uint64_t, DIMS_1> baseOffset(listOffset[nIdx][indexIdx][tIdx][segHandleBatch].data(),
                                                              {handleBatch});
                    AscendTensor<uint64_t, DIMS_1> codebookOffset(
                        codeBookOffset[nIdx][indexIdx][tIdx][segHandleBatch].data(), {handleBatch});
                    AscendTensor<uint64_t, DIMS_1> preNormsOffset(
                        normOffset[nIdx][indexIdx][tIdx][segHandleBatch].data(), {handleBatch});
                    AscendTensor<uint32_t, DIMS_1> actualSize(opSize[nIdx][indexIdx][tIdx][segHandleBatch].data(),
                                                              {handleBatch});
                    AscendTensor<float16_t, DIMS_2> result(
                        distResult[indexIdx % MAX_INDEX_NUM][tIdx][segHandleBatch * distsLen].data(),
                        {handleBatch, distsLen});
                    AscendTensor<float16_t, DIMS_2> minResult(
                        minDistResult[indexIdx % MAX_INDEX_NUM][tIdx][segHandleBatch * maxesLen].data(),
                        {handleBatch, maxesLen});
                    AscendTensor<uint16_t, DIMS_2> flag(
                        opFlag[nIdx][indexIdx][tIdx][m * SocUtils::GetIVFSPCoreNum() * FLAG_SIZE].data(),
                        {SocUtils::GetIVFSPCoreNum(), FLAG_SIZE});
                    runSqDistOperator(query, book, base, mask, preNorms, dm, baseOffset, codebookOffset, preNormsOffset,
                                      actualSize, result, minResult, flag);
                }
            }
        }
        ret = aclrtSynchronizeStream(stream);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "aclrtSynchronizeStream default stream: %i\n",
                                 ret);

        ret = aclrtSynchronizeStream(streamAicpu);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                                 "aclrtSynchronizeStream aicpu stream failed: %i\n", ret);
    }
    return APP_ERR_OK;
}

APP_ERROR IndexIVFSPSQL2Aicpu::computeMask(int n, int seg, uint32_t *filters, AscendTensor<uint8_t, DIMS_1> &masks,
                                           AscendTensor<int, DIMS_1> &listId)
{
    APP_ERROR ret = APP_ERR_OK;
    APP_LOG_INFO("IndexIVFSPSQL2Aicpu computeMask start\n");
    auto stream = resources.getDefaultStream();
    auto &mem = resources.getMemoryManager();
    AscendTensor<uint32_t, DIMS_2> filterData(filters, {n, FILTER_SIZE});
    AscendTensor<uint16_t, DIMS_3> opResult(reinterpret_cast<uint16_t *>(masks.data()),
                                            {n, handleBatch, searchListSize / BIT_OF_UINT16});

    AscendTensor<int32_t, DIMS_2> opTsFilter(mem, {n, TS_SIZE}, stream);
    std::vector<int32_t> vOpTsFilter(n * TS_SIZE);
    AscendTensor<int32_t, DIMS_2> opTsFilterHost(vOpTsFilter.data(), {n, TS_SIZE});

    AscendTensor<uint16_t, DIMS_4> opFlag(mem, {n, handleBatch, SocUtils::GetIVFSPCoreNum(), FLAG_SIZE}, stream);

    AscendTensor<int32_t, DIMS_3> opMaskFilter(mem, {n, ID_BLOCKS, MASK_SIZE}, stream);
    std::vector<int32_t> vOpMaskFilter(n * ID_BLOCKS * MASK_SIZE);
    AscendTensor<int32_t, DIMS_3> opMaskFilterHost(vOpMaskFilter.data(), {n, ID_BLOCKS, MASK_SIZE});

    AscendTensor<uint8_t, DIMS_1> idx(reinterpret_cast<uint8_t *>(pListBase), {searchListSize});
    AscendTensor<int32_t, DIMS_1> val(reinterpret_cast<int32_t *>(pListBase), {searchListSize});
    AscendTensor<int32_t, DIMS_1> ts(reinterpret_cast<int32_t *>(pListBase), {searchListSize});
    int offsetDim0 = 3;
    AscendTensor<uint64_t, DIMS_2> offset(mem, {offsetDim0, handleBatch}, stream);
    AscendTensor<uint32_t, DIMS_1> bucketSizes(mem, {handleBatch}, stream);
    std::vector<uint64_t> offsetHost(offsetDim0 * handleBatch, 0);
    std::vector<uint32_t> bucketSizesHost(handleBatch, 0);

    for (int i = 0; i < handleBatch; ++i)
    {
        int bucketId = listId[i].value();
        uint8_t *idxData =
            reinterpret_cast<uint8_t *>(*(idxOffset.data() + bucketId) + reinterpret_cast<uint8_t *>(pListBase));

        *(offsetHost.data() + i) = (idxData + seg * searchListSize - reinterpret_cast<uint8_t *>(pListBase));

        int32_t *valData =
            reinterpret_cast<int32_t *>(*(valOffset.data() + bucketId) + reinterpret_cast<int32_t *>(pListBase));

        *(offsetHost.data() + handleBatch + i) =
            valData + seg * searchListSize - reinterpret_cast<int32_t *>(pListBase);

        int32_t *timestampsData =
            reinterpret_cast<int32_t *>(*(tsOffset.data() + bucketId) + reinterpret_cast<int32_t *>(pListBase));

        *(offsetHost.data() + handleBatch + handleBatch + i) =
            timestampsData + seg * searchListSize - reinterpret_cast<int32_t *>(pListBase);

        size_t listSize = *(bucketSize.data() + bucketId) > uint32_t(seg * searchListSize)
                              ? *(bucketSize.data() + bucketId) - seg * searchListSize
                              : 0;

        *(bucketSizesHost.data() + i) =
            (isEmptyList[bucketId]) ? 0 : utils::roundUp(listSize, static_cast<size_t>(FILTER_ALIGN));
    }

    ret = aclrtMemcpy(offset.data(), offset.getSizeInBytes(), offsetHost.data(), offsetHost.size() * sizeof(uint64_t),
                      ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_LOG(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Failed to copy op size to device");

    ret = aclrtMemcpy(bucketSizes.data(), bucketSizes.getSizeInBytes(), bucketSizesHost.data(),
                      bucketSizesHost.size() * sizeof(uint32_t), ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_LOG(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Failed to copy op size to device");
    for (int nIdx = 0; nIdx < n; ++nIdx)
    {
        AscendTensor<int32_t, DIMS_2> maskFilterHost(reinterpret_cast<int32_t *>(opMaskFilterHost[nIdx].data()),
                                                     {ID_BLOCKS, MASK_SIZE});
        if (faiss::ascendSearch::SocUtils::GetInstance().SupportsIVFSPBatchedAscendC())
        {
            BuildCidMaskLut(filters + nIdx * FILTER_SIZE, maskFilterHost.data());
        }
        else
        {
            for (int bIdx = 0; bIdx < ID_BLOCKS; ++bIdx)
            {
                std::fill_n(maskFilterHost[bIdx].data(), MASK_SIZE, filterData[nIdx][bIdx].value());
            }
        }

        AscendTensor<int32_t, DIMS_1> timeFilterHost(reinterpret_cast<int32_t *>(opTsFilterHost[nIdx].data()),
                                                     {TS_SIZE});
        vOpTsFilter[nIdx * TS_SIZE + 0] = -filterData[nIdx][ID_BLOCKS].value();
        vOpTsFilter[nIdx * TS_SIZE + 1] = -filterData[nIdx][ID_BLOCKS + 1].value();
        AscendTensor<int32_t, DIMS_2> maskFilter(opMaskFilter[nIdx].data(), {ID_BLOCKS, MASK_SIZE});
        AscendTensor<int32_t, DIMS_1> timeFilter(opTsFilter[nIdx].data(), {TS_SIZE});
        ret = aclrtMemcpy(maskFilter.data(), maskFilter.getSizeInBytes(), maskFilterHost.data(),
                          maskFilter.getSizeInBytes(), ACL_MEMCPY_HOST_TO_DEVICE);
        APPERR_RETURN_IF_NOT_LOG(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Failed to copy op size to device");

        ret = aclrtMemcpy(timeFilter.data(), timeFilter.getSizeInBytes(), vOpTsFilter.data() + nIdx * TS_SIZE,
                          timeFilter.getSizeInBytes(), ACL_MEMCPY_HOST_TO_DEVICE);

        APPERR_RETURN_IF_NOT_LOG(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Failed to copy op size to device");

        AscendTensor<uint16_t, DIMS_2> result = opResult[nIdx].view();
        AscendTensor<uint16_t, DIMS_2> flag = opFlag[nIdx][0].view();
        runCidFilterOperator(idx, val, ts, offset, bucketSizes, maskFilter, timeFilter, vand, vmul, result, flag,
                             stream);
    }
    aclrtSynchronizeStream(stream);
    APP_LOG_INFO("IndexIVFSPSQ computeMask end\n");
    return APP_ERR_OK;
}

APP_ERROR IndexIVFSPSQL2Aicpu::computeMaskBatch(int n, uint32_t *filters, AscendTensor<uint8_t, DIMS_1> &masks,
                                                AscendTensor<int, DIMS_2> &listIds)
{
    auto stream = resources.getDefaultStream();
    auto &mem = resources.getMemoryManager();
    APPERR_RETURN_IF_NOT_LOG(n > 0 && handleBatch > 0, APP_ERR_INVALID_PARAM, "Invalid CID filter batch dimensions");

    size_t totalListsSize = 0, offsetBytes = 0, bucketBytes = 0, maskBytes = 0, timeBytes = 0;
    APPERR_RETURN_IF_NOT_LOG(
        CheckedProduct({static_cast<size_t>(n), static_cast<size_t>(handleBatch)}, totalListsSize) &&
            CheckedProduct({static_cast<size_t>(3), totalListsSize, sizeof(uint64_t)}, offsetBytes) &&
            CheckedProduct({totalListsSize, sizeof(uint32_t)}, bucketBytes) &&
            CheckedProduct({static_cast<size_t>(n), static_cast<size_t>(ID_BLOCKS), static_cast<size_t>(MASK_SIZE),
                            sizeof(int32_t)},
                           maskBytes) &&
            CheckedProduct({static_cast<size_t>(n), static_cast<size_t>(TS_SIZE), sizeof(int32_t)}, timeBytes) &&
            totalListsSize <= static_cast<size_t>(std::numeric_limits<int>::max()),
        APP_ERR_INVALID_PARAM, "CID filter batch metadata size overflow");

    size_t totalBytes = 0;
    for (size_t bytes : {offsetBytes, bucketBytes, maskBytes, timeBytes})
    {
        APPERR_RETURN_IF_NOT_LOG(totalBytes <= std::numeric_limits<size_t>::max() - bytes, APP_ERR_INVALID_PARAM,
                                 "CID filter batch metadata size overflow");
        totalBytes += bytes;
    }
    APPERR_RETURN_IF_NOT_LOG(totalBytes <= std::numeric_limits<uint32_t>::max(), APP_ERR_INVALID_PARAM,
                             "CID filter batch metadata exceeds the tensor size limit");
    const int totalLists = static_cast<int>(totalListsSize);

    AscendTensor<uint8_t, DIMS_1, uint32_t> continuousMem(mem, {static_cast<uint32_t>(totalBytes)}, stream);
    std::vector<uint8_t> hostData(totalBytes, 0);
    uint64_t *offsetHost = reinterpret_cast<uint64_t *>(hostData.data());
    uint32_t *bucketHost = reinterpret_cast<uint32_t *>(hostData.data() + offsetBytes);
    int32_t *maskHost = reinterpret_cast<int32_t *>(hostData.data() + offsetBytes + bucketBytes);
    int32_t *timeHost = reinterpret_cast<int32_t *>(hostData.data() + offsetBytes + bucketBytes + maskBytes);

    for (int queryIdx = 0; queryIdx < n; ++queryIdx)
    {
        for (int listIdx = 0; listIdx < handleBatch; ++listIdx)
        {
            int flatIdx = queryIdx * handleBatch + listIdx;
            int bucketId = listIds[queryIdx][listIdx].value();
            uint8_t *idxData =
                reinterpret_cast<uint8_t *>(idxOffset[bucketId] + reinterpret_cast<uint8_t *>(pListBase));
            int32_t *valData =
                reinterpret_cast<int32_t *>(valOffset[bucketId] + reinterpret_cast<int32_t *>(pListBase));
            int32_t *timestampsData =
                reinterpret_cast<int32_t *>(tsOffset[bucketId] + reinterpret_cast<int32_t *>(pListBase));
            offsetHost[flatIdx] = idxData - reinterpret_cast<uint8_t *>(pListBase);
            offsetHost[totalLists + flatIdx] = valData - reinterpret_cast<int32_t *>(pListBase);
            offsetHost[2 * totalLists + flatIdx] = timestampsData - reinterpret_cast<int32_t *>(pListBase);
            size_t listSize = isEmptyList[bucketId] ? 0 : bucketSize[bucketId];
            bucketHost[flatIdx] = static_cast<uint32_t>(utils::roundUp(listSize, static_cast<size_t>(FILTER_ALIGN)));
        }
        BuildCidMaskLut(filters + queryIdx * FILTER_SIZE, maskHost + queryIdx * ID_BLOCKS * MASK_SIZE);
        timeHost[queryIdx * TS_SIZE] = static_cast<int32_t>(0U - filters[queryIdx * FILTER_SIZE + ID_BLOCKS]);
        timeHost[queryIdx * TS_SIZE + 1] = static_cast<int32_t>(0U - filters[queryIdx * FILTER_SIZE + ID_BLOCKS + 1]);
    }

    auto ret = aclrtMemcpy(continuousMem.data(), continuousMem.getSizeInBytes(), hostData.data(), totalBytes,
                           ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_LOG(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Failed to copy CID filter metadata");

    uint8_t *deviceData = continuousMem.data();
    AscendTensor<uint64_t, DIMS_2> offset(reinterpret_cast<uint64_t *>(deviceData), {3, totalLists});
    AscendTensor<uint32_t, DIMS_1> bucketSizes(reinterpret_cast<uint32_t *>(deviceData + offsetBytes), {totalLists});
    AscendTensor<int32_t, DIMS_3> maskFilter(reinterpret_cast<int32_t *>(deviceData + offsetBytes + bucketBytes),
                                             {n, ID_BLOCKS, MASK_SIZE});
    AscendTensor<int32_t, DIMS_2> timeFilter(
        reinterpret_cast<int32_t *>(deviceData + offsetBytes + bucketBytes + maskBytes), {n, TS_SIZE});
    AscendTensor<uint8_t, DIMS_1> idx(reinterpret_cast<uint8_t *>(pListBase), {searchListSize});
    AscendTensor<int32_t, DIMS_1> val(reinterpret_cast<int32_t *>(pListBase), {searchListSize});
    AscendTensor<int32_t, DIMS_1> ts(reinterpret_cast<int32_t *>(pListBase), {searchListSize});
    AscendTensor<uint16_t, DIMS_2> result(reinterpret_cast<uint16_t *>(masks.data()),
                                          {totalLists, searchListSize / BIT_OF_UINT16});
    AscendTensor<uint16_t, DIMS_2> flag(mem, {SocUtils::GetIVFSPCoreNum(), FLAG_SIZE}, stream);
    runCidFilterBatchOperator(idx, val, ts, offset, bucketSizes, maskFilter, timeFilter, result, flag, stream);

    // Metadata and ready flags are local allocations consumed by the filter kernel.
    ret = aclrtSynchronizeStream(stream);
    APPERR_RETURN_IF_NOT_LOG(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Failed to synchronize CID filter stream");
    return APP_ERR_OK;
}

void IndexIVFSPSQL2Aicpu::runCidFilterBatchOperator(
    AscendTensor<uint8_t, DIMS_1> &idx, AscendTensor<int32_t, DIMS_1> &val, AscendTensor<int32_t, DIMS_1> &ts,
    AscendTensor<uint64_t, DIMS_2> &offset, AscendTensor<uint32_t, DIMS_1> &bucketSizes,
    AscendTensor<int32_t, DIMS_3> &maskFilter, AscendTensor<int32_t, DIMS_2> &timeFilter,
    AscendTensor<uint16_t, DIMS_2> &result, AscendTensor<uint16_t, DIMS_2> &flag, aclrtStream stream)
{
    int batch = maskFilter.getSize(0);
    auto op = cidFilterBatchOps.find(batch);
    ASCEND_THROW_IF_NOT(op != cidFilterBatchOps.end() && op->second.get());
    std::shared_ptr<std::vector<const aclDataBuffer *>> inputs(new std::vector<const aclDataBuffer *>,
                                                               CommonUtils::AclInputBufferDelete);
    auto addInput = [&inputs](void *data, size_t size)
    {
        auto *buffer = aclCreateDataBuffer(data, size);
        ASCEND_THROW_IF_NOT(buffer != nullptr);
        inputs->emplace_back(buffer);
    };
    addInput(idx.data(), idx.getSizeInBytes());
    addInput(val.data(), val.getSizeInBytes());
    addInput(ts.data(), ts.getSizeInBytes());
    addInput(offset.data(), offset.getSizeInBytes());
    addInput(bucketSizes.data(), bucketSizes.getSizeInBytes());
    addInput(maskFilter.data(), maskFilter.getSizeInBytes());
    addInput(timeFilter.data(), timeFilter.getSizeInBytes());
    addInput(vand.data(), vand.getSizeInBytes());
    addInput(vmul.data(), vmul.getSizeInBytes());

    std::shared_ptr<std::vector<aclDataBuffer *>> outputs(new std::vector<aclDataBuffer *>,
                                                          CommonUtils::AclOutputBufferDelete);
    auto addOutput = [&outputs](void *data, size_t size)
    {
        auto *buffer = aclCreateDataBuffer(data, size);
        ASCEND_THROW_IF_NOT(buffer != nullptr);
        outputs->emplace_back(buffer);
    };
    addOutput(result.data(), result.getSizeInBytes());
    addOutput(flag.data(), flag.getSizeInBytes());
    op->second->exec(*inputs, *outputs, stream);
}

APP_ERROR IndexIVFSPSQL2Aicpu::resetCidFilterBatchOps()
{
    for (int batch : {1, 2, 4, 8, 9, 16, 32, 64, 128, 256})
    {
        AscendOpDesc desc("IvfCidFilter3");
        int totalLists = batch * handleBatch;
        std::vector<int64_t> dataShape({searchListSize});
        std::vector<int64_t> offsetShape({3, totalLists});
        std::vector<int64_t> bucketShape({totalLists});
        std::vector<int64_t> maskShape({batch, ID_BLOCKS, MASK_SIZE});
        std::vector<int64_t> timeShape({batch, TS_SIZE});
        std::vector<int64_t> helperShape({ID_BLOCKS, HELPER_SIZE});
        std::vector<int64_t> resultShape({totalLists, searchListSize / BIT_OF_UINT16});
        std::vector<int64_t> flagShape({SocUtils::GetIVFSPCoreNum(), FLAG_SIZE});
        desc.addInputTensorDesc(ACL_UINT8, dataShape.size(), dataShape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_INT32, dataShape.size(), dataShape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_INT32, dataShape.size(), dataShape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_UINT64, offsetShape.size(), offsetShape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_UINT32, bucketShape.size(), bucketShape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_INT32, maskShape.size(), maskShape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_INT32, timeShape.size(), timeShape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_UINT16, helperShape.size(), helperShape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_FLOAT16, helperShape.size(), helperShape.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_UINT16, resultShape.size(), resultShape.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_UINT16, flagShape.size(), flagShape.data(), ACL_FORMAT_ND);
        ACL_REQUIRE_OK(aclopSetAttrInt(desc.opAttr, "flag_core_num", SocUtils::GetIVFSPCoreNum()));
        cidFilterBatchOps[batch] = CREATE_UNIQUE_PTR(AscendOperator, desc);
        APPERR_RETURN_IF_NOT_LOG(cidFilterBatchOps[batch]->init(), APP_ERR_ACL_OP_LOAD_MODEL_FAILED,
                                 "batched CID filter op init failed");
    }
    return APP_ERR_OK;
}

template <int MetaDims, int ResultDims>
static void ExecL2Topk(AscendOperator *op, AscendTensor<float16_t, DIMS_3> &dists,
                       AscendTensor<float16_t, DIMS_3> &vmdists, AscendTensor<idx_t, MetaDims> &ids,
                       AscendTensor<uint32_t, MetaDims> &sizes, AscendTensor<uint16_t, MetaDims> &flags,
                       AscendTensor<int64_t, DIMS_1> &attrs, AscendTensor<float16_t, ResultDims> &outdists,
                       AscendTensor<int64_t, ResultDims> &outlabel, aclrtStream stream)
{
    ASCEND_THROW_IF_NOT(op);
    std::shared_ptr<std::vector<const aclDataBuffer *>> topkOpInput(new std::vector<const aclDataBuffer *>(),
                                                                    CommonUtils::AclInputBufferDelete);
    topkOpInput->emplace_back(aclCreateDataBuffer(dists.data(), dists.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(vmdists.data(), vmdists.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(ids.data(), ids.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(sizes.data(), sizes.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(flags.data(), flags.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(attrs.data(), attrs.getSizeInBytes()));

    std::shared_ptr<std::vector<aclDataBuffer *>> topkOpOutput(new std::vector<aclDataBuffer *>(),
                                                               CommonUtils::AclOutputBufferDelete);
    topkOpOutput->emplace_back(aclCreateDataBuffer(outdists.data(), outdists.getSizeInBytes()));
    topkOpOutput->emplace_back(aclCreateDataBuffer(outlabel.data(), outlabel.getSizeInBytes()));
    op->exec(*topkOpInput, *topkOpOutput, stream);
}

void IndexIVFSPSQL2Aicpu::runL2TopkOp(AscendTensor<float16_t, DIMS_3> &dists, AscendTensor<float16_t, DIMS_3> &vmdists,
                                      AscendTensor<idx_t, DIMS_3> &ids, AscendTensor<uint32_t, DIMS_3> &sizes,
                                      AscendTensor<uint16_t, DIMS_3> &flags, AscendTensor<int64_t, DIMS_1> &attrs,
                                      AscendTensor<float16_t, DIMS_2> &outdists,
                                      AscendTensor<int64_t, DIMS_2> &outlabel, aclrtStream stream)
{
    AscendOperator *op = nullptr;
    int batch = dists.getSize(0);
    if (l2TopkOps.find(batch) != l2TopkOps.end())
    {
        op = l2TopkOps[batch].get();
    }
    ExecL2Topk(op, dists, vmdists, ids, sizes, flags, attrs, outdists, outlabel, stream);
}

void IndexIVFSPSQL2Aicpu::runL2TopkMultiSearchV2Op(
    AscendTensor<float16_t, DIMS_3> &dists, AscendTensor<float16_t, DIMS_3> &vmdists, AscendTensor<idx_t, DIMS_4> &ids,
    AscendTensor<uint32_t, DIMS_4> &sizes, AscendTensor<uint16_t, DIMS_4> &flags, AscendTensor<int64_t, DIMS_1> &attrs,
    AscendTensor<float16_t, DIMS_3> &outdists, AscendTensor<int64_t, DIMS_3> &outlabel, aclrtStream stream)
{
    AscendOperator *op = nullptr;
    int batch = outdists.getSize(1);
    if (l2TopkMultiSearchOpsV2.find(batch) != l2TopkMultiSearchOpsV2.end())
    {
        op = l2TopkMultiSearchOpsV2[batch].get();
    }
    ExecL2Topk(op, dists, vmdists, ids, sizes, flags, attrs, outdists, outlabel, stream);
}

APP_ERROR IndexIVFSPSQL2Aicpu::resetL2TopkOp()
{
    auto topkCompOpReset = [&](std::unique_ptr<AscendOperator> &op, int64_t batch)
    {
        AscendOpDesc desc("TopkIvfSp");
        std::vector<int64_t> shape0{batch, 0, handleBatch, distsLen};
        std::vector<int64_t> shape1{batch, 0, handleBatch, maxesLen};
        std::vector<int64_t> shape2{batch, 0, handleBatch};
        std::vector<int64_t> shape3{batch, 0, handleBatch};
        std::vector<int64_t> shape4{batch, 0, SocUtils::GetIVFSPCoreNum(), FLAG_SIZE};
        std::vector<int64_t> shape5{aicpu::TOPK_IVF_SP_ATTR_IDX_COUNT};

        std::vector<int64_t> shape6{batch, 0};

        desc.addInputTensorDesc(ACL_FLOAT16, shape0.size(), shape0.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_FLOAT16, shape1.size(), shape1.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_INT64, shape2.size(), shape2.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_UINT32, shape3.size(), shape3.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_UINT16, shape4.size(), shape4.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_INT64, shape5.size(), shape5.data(), ACL_FORMAT_ND);

        desc.addOutputTensorDesc(ACL_FLOAT16, shape6.size(), shape6.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_INT64, shape6.size(), shape6.data(), ACL_FORMAT_ND);

        op.reset();
        op = CREATE_UNIQUE_PTR(AscendOperator, desc);
        return op->init();
    };

    for (auto batch : searchBatchSizes)
    {
        l2TopkOps[batch] = std::unique_ptr<AscendOperator>(nullptr);
        APPERR_RETURN_IF_NOT_LOG(topkCompOpReset(l2TopkOps[batch], batch), APP_ERR_ACL_OP_LOAD_MODEL_FAILED,
                                 "l2 topk op init failed");
    }

    return APP_ERR_OK;
}

APP_ERROR IndexIVFSPSQL2Aicpu::resetL2TopkMultiSearchOpV2()
{
    auto topkCompOpReset = [&](std::unique_ptr<AscendOperator> &op, int64_t batch)
    {
        AscendOpDesc desc("TopkMultisearchIvfV2");
        std::vector<int64_t> shape0{0, 0, handleBatch, distsLen};
        std::vector<int64_t> shape1{0, 0, handleBatch, maxesLen};
        std::vector<int64_t> shape2{batch, 0, 0, handleBatch};
        std::vector<int64_t> shape3{batch, 0, 0, handleBatch};
        std::vector<int64_t> shape4{batch, 0, 0, SocUtils::GetIVFSPCoreNum(), FLAG_SIZE};
        std::vector<int64_t> shape5{aicpu::TOPK_MULTISEARCH_IVF_V2_ATTR_IDX_COUNT};

        std::vector<int64_t> shape6{0, batch, 0};

        desc.addInputTensorDesc(ACL_FLOAT16, shape0.size(), shape0.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_FLOAT16, shape1.size(), shape1.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_INT64, shape2.size(), shape2.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_UINT32, shape3.size(), shape3.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_UINT16, shape4.size(), shape4.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_INT64, shape5.size(), shape5.data(), ACL_FORMAT_ND);

        desc.addOutputTensorDesc(ACL_FLOAT16, shape6.size(), shape6.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_INT64, shape6.size(), shape6.data(), ACL_FORMAT_ND);

        op.reset();
        op = CREATE_UNIQUE_PTR(AscendOperator, desc);
        return op->init();
    };

    for (auto batch : searchBatchSizes)
    {
        l2TopkMultiSearchOpsV2[batch] = std::unique_ptr<AscendOperator>(nullptr);
        APPERR_RETURN_IF_NOT_LOG(topkCompOpReset(l2TopkMultiSearchOpsV2[batch], batch),
                                 APP_ERR_ACL_OP_LOAD_MODEL_FAILED, "l2 topk op init failed");
    }

    return APP_ERR_OK;
}

APP_ERROR IndexIVFSPSQL2Aicpu::resetL1TopkOp()
{
    auto topkCompOpReset = [&](std::unique_ptr<AscendOperator> &op, int64_t batch)
    {
        AscendOpDesc desc("TopkIvfSpL1");
        std::vector<int64_t> shape0{batch, numLists};
        std::vector<int64_t> shape1{SocUtils::GetIVFSPCoreNum(), SIZE_ALIGN};
        std::vector<int64_t> shape2{SocUtils::GetIVFSPCoreNum(), FLAG_SIZE};
        std::vector<int64_t> shape3{aicpu::TOPK_IVFSP_L1_ATTR_IDX_COUNT};
        std::vector<int64_t> shape4{batch, 0};

        desc.addInputTensorDesc(ACL_FLOAT16, shape0.size(), shape0.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_UINT32, shape1.size(), shape1.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_UINT16, shape2.size(), shape2.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_INT64, shape3.size(), shape3.data(), ACL_FORMAT_ND);

        desc.addOutputTensorDesc(ACL_FLOAT16, shape4.size(), shape4.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_INT64, shape4.size(), shape4.data(), ACL_FORMAT_ND);

        op.reset();
        op = CREATE_UNIQUE_PTR(AscendOperator, desc);
        return op->init();
    };
    for (auto batch : searchBatchSizes)
    {
        l1TopkOps1[batch] = std::unique_ptr<AscendOperator>(nullptr);
        APPERR_RETURN_IF_NOT_LOG(topkCompOpReset(l1TopkOps1[batch], batch), APP_ERR_ACL_OP_LOAD_MODEL_FAILED,
                                 "l1 topk op init failed");
    }
    for (auto batch : addBatchSizes)
    {
        l1TopkOps1[batch] = std::unique_ptr<AscendOperator>(nullptr);
        APPERR_RETURN_IF_NOT_LOG(topkCompOpReset(l1TopkOps1[batch], batch), APP_ERR_ACL_OP_LOAD_MODEL_FAILED,
                                 "l1 topk op init failed");
    }

    return APP_ERR_OK;
}

void IndexIVFSPSQL2Aicpu::runL1TopkOp1(AscendTensor<float16_t, DIMS_2> &dists, AscendTensor<uint32_t, DIMS_2> &sizes,
                                       AscendTensor<uint16_t, DIMS_2> &flags, AscendTensor<int64_t, DIMS_1> &attrs,
                                       AscendTensor<float16_t, DIMS_2> &outdists,
                                       AscendTensor<int64_t, DIMS_2> &outlabel, aclrtStream stream)
{
    AscendOperator *op = nullptr;
    int batch = dists.getSize(0);
    if (l1TopkOps1.find(batch) != l1TopkOps1.end())
    {
        op = l1TopkOps1[batch].get();
    }
    ASCEND_THROW_IF_NOT(op);

    std::shared_ptr<std::vector<const aclDataBuffer *>> topkOpInput(new std::vector<const aclDataBuffer *>(),
                                                                    CommonUtils::AclInputBufferDelete);
    topkOpInput->emplace_back(aclCreateDataBuffer(dists.data(), dists.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(sizes.data(), sizes.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(flags.data(), flags.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(attrs.data(), attrs.getSizeInBytes()));

    std::shared_ptr<std::vector<aclDataBuffer *>> topkOpOutput(new std::vector<aclDataBuffer *>(),
                                                               CommonUtils::AclOutputBufferDelete);
    topkOpOutput->emplace_back(aclCreateDataBuffer(outdists.data(), outdists.getSizeInBytes()));
    topkOpOutput->emplace_back(aclCreateDataBuffer(outlabel.data(), outlabel.getSizeInBytes()));

    op->exec(*topkOpInput, *topkOpOutput, stream);
}

}  // namespace ascendSearch
