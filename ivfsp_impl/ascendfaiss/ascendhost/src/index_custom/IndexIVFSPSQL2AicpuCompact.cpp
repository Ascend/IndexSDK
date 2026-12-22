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

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "common/utils/SocUtils.h"
#include "index_custom/IndexIVFSPSQL2Aicpu.h"
#include "index_custom/IndexIVFSPSQL2AicpuInternal.h"

namespace ascendSearch
{
using namespace ivfsp_internal;
namespace
{
using faiss::ascendSearch::SocUtils;
constexpr int kCompactBucketK = 128;

// Byte offsets shared by the pinned staging buffer and the device tensors.
struct CompactLayout
{
    CompactLayout(int rows, uint32_t buckets)
    {
        const uint32_t offsetBytes = buckets * sizeof(uint64_t);
        sizes = static_cast<uint32_t>(rows * SocUtils::GetIVFSPCoreNum() * FLAG_SIZE) * sizeof(uint16_t);
        norms = sizes + buckets * sizeof(uint32_t);
        codeBooks = norms + offsetBytes;
        lists = codeBooks + offsetBytes;
        totalBytes = lists + offsetBytes;
    }

    uint32_t sizes;
    uint32_t norms;
    uint32_t codeBooks;
    uint32_t lists;
    uint32_t totalBytes;
};

struct CompactOutput
{
    uint16_t *distances;
    uint32_t *indices;
    const void *deviceDistances;
    const void *deviceIndices;
    aclrtStream stream;

    APP_ERROR CopyBuckets(size_t firstBucket, size_t count) const
    {
        const size_t offset = firstBucket * kCompactBucketK;
        const size_t distBytes = count * kCompactBucketK * sizeof(uint16_t);
        const size_t idxBytes = count * kCompactBucketK * sizeof(uint32_t);
        auto rc = aclrtMemcpyAsync(distances + offset, distBytes, deviceDistances, distBytes, ACL_MEMCPY_DEVICE_TO_HOST,
                                   stream);
        APPERR_RETURN_IF_NOT_FMT(rc == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Compact D2H dists failed %d",
                                 static_cast<int>(rc));
        rc = aclrtMemcpyAsync(indices + offset, idxBytes, deviceIndices, idxBytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
        APPERR_RETURN_IF_NOT_FMT(rc == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Compact D2H indices failed %d",
                                 static_cast<int>(rc));
        return APP_ERR_OK;
    }
};

APP_ERROR PackTiledQueriesAndProjection(int n, int tiles, int dims, int projectionWidth,
                                        AscendTensor<float16_t, DIMS_2> &queries,
                                        AscendTensor<float16_t, DIMS_2> &projection,
                                        AscendTensor<float16_t, DIMS_2> &tiledQueries,
                                        AscendTensor<float16_t, DIMS_2> &tiledProjection, aclrtStream stream)
{
    const size_t queryBytes = static_cast<size_t>(dims) * sizeof(float16_t);
    const size_t projectionBytes = static_cast<size_t>(projectionWidth) * sizeof(float16_t);
    for (int t = 0; t < tiles; ++t)
    {
        aclError ret = (n == 1) ? aclrtMemcpyAsync(tiledQueries[t].data(), queryBytes, queries.data(), queryBytes,
                                                   ACL_MEMCPY_DEVICE_TO_DEVICE, stream)
                                : aclrtMemcpy2dAsync(tiledQueries[t].data(), tiles * queryBytes, queries.data(),
                                                     queryBytes, queryBytes, n, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Compact tiled query copy failed %d",
                                 static_cast<int>(ret));
        ret = (n == 1) ? aclrtMemcpyAsync(tiledProjection[t].data(), projectionBytes, projection.data(),
                                          projectionBytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream)
                       : aclrtMemcpy2dAsync(tiledProjection[t].data(), tiles * projectionBytes, projection.data(),
                                            projectionBytes, projectionBytes, n, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Compact tiled projection copy failed %d",
                                 static_cast<int>(ret));
    }
    return APP_ERR_OK;
}

APP_ERROR ProbeCompactKernelAck(const uint16_t *opFlagDevice, int &supportedState)
{
    if (supportedState >= 0)
    {
        return APP_ERR_OK;
    }
    constexpr uint16_t kCompactTopkAck = 0xA5A5;
    uint16_t ack[2] = {0, 0};
    aclError ret = aclrtMemcpy(ack, sizeof(ack), opFlagDevice, sizeof(ack), ACL_MEMCPY_DEVICE_TO_HOST);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Compact ack read failed %d",
                             static_cast<int>(ret));
    supportedState = (ack[1] == kCompactTopkAck || ack[0] == kCompactTopkAck) ? 1 : 0;
    return APP_ERR_OK;
}

std::vector<uint32_t> ExpandFiltersForTiles(const uint32_t *filters, int n, int tiles)
{
    std::vector<uint32_t> expanded(static_cast<size_t>(n) * static_cast<size_t>(tiles) * FILTER_SIZE);
    for (int q = 0; q < n; ++q)
    {
        for (int t = 0; t < tiles; ++t)
        {
            std::copy_n(filters + q * FILTER_SIZE, FILTER_SIZE, expanded.data() + (q * tiles + t) * FILTER_SIZE);
        }
    }
    return expanded;
}

int GetCompactBatch(int remaining);

template <typename SubmitFn, typename MergeFn>
APP_ERROR RunCompactOverlapPipeline(int n, int firstChunkQ, aclrtEvent &chunkEvent, aclrtStream stream,
                                    SubmitFn &&submitChunk, MergeFn &&mergeQuery)
{
    aclError ret = ACL_SUCCESS;
    if (chunkEvent == nullptr)
    {
        ret = aclrtCreateEvent(&chunkEvent);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Compact event create failed %d",
                                 static_cast<int>(ret));
    }
    APP_ERROR submitErr = submitChunk(0, firstChunkQ);
    APPERR_RETURN_IF(submitErr, submitErr);
    ret = aclrtRecordEvent(chunkEvent, stream);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Compact record event failed %d",
                             static_cast<int>(ret));

    int prevStart = 0;
    int prevCount = firstChunkQ;
    int queryOffset = firstChunkQ;
    while (queryOffset < n)
    {
        const int chunkQ = GetCompactBatch(n - queryOffset);
        submitErr = submitChunk(queryOffset, chunkQ);
        APPERR_RETURN_IF(submitErr, submitErr);
        const bool hasMore = (queryOffset + chunkQ < n);
        ret = aclrtSynchronizeEvent(chunkEvent);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Compact sync event failed %d",
                                 static_cast<int>(ret));
        if (hasMore)
        {
            ret = aclrtRecordEvent(chunkEvent, stream);
            APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Compact record next event failed %d",
                                     static_cast<int>(ret));
        }
        for (int q = prevStart; q < prevStart + prevCount; ++q)
        {
            mergeQuery(q);
        }
        prevStart = queryOffset;
        prevCount = chunkQ;
        queryOffset += chunkQ;
    }
    ret = aclrtSynchronizeStream(stream);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                             "aclrtSynchronizeStream compact stream failed: %i\n", ret);
    for (int q = prevStart; q < prevStart + prevCount; ++q)
    {
        mergeQuery(q);
    }
    return APP_ERR_OK;
}

int GetCompactBatch(int remaining)
{
    for (int batch : {16, 9, 8, 4, 2})
    {
        if (remaining >= batch)
        {
            return batch;
        }
    }
    return 1;
}

}  // namespace

APP_ERROR IndexIVFSPSQL2Aicpu::prepareCompactMetadataAndIds(int n, AscendTensor<int64_t, DIMS_2> &l1TopNprobeIndices,
                                                            std::vector<int> &listIdHostVec,
                                                            AscendTensor<uint8_t, DIMS_1, uint32_t> &continuousMem,
                                                            aclrtStream stream)
{
    constexpr uint16_t kCompactTopkMagic = 0x5A5A;
    const int tiles = utils::divUp(nprobe, handleBatch);
    const int rows = n * tiles;
    const int totalBuckets = rows * handleBatch;
    if (hostBucketIds_.size() != static_cast<size_t>(numLists))
    {
        hostBucketIds_.assign(numLists, {});
        hostBucketIdsSrcPtr_.assign(numLists, nullptr);
        hostBucketIdsSize_.assign(numLists, 0);
        hostBucketIdsVersion_.assign(numLists, 0);
    }
    const CompactLayout layout(rows, totalBuckets);
    const uint32_t continuousMemSize = continuousMem.getSizeInBytes();
    APPERR_RETURN_IF_NOT_OK(EnsurePinnedHostBuffer(compactMetaPinned_, compactMetaPinnedBytes_, continuousMemSize));
    uint8_t *data = static_cast<uint8_t *>(compactMetaPinned_);
    std::memset(data, 0, layout.norms);
    uint16_t *opFlagHost = reinterpret_cast<uint16_t *>(data);
    for (int row = 0; row < rows; ++row)
    {
        opFlagHost[row * SocUtils::GetIVFSPCoreNum() * FLAG_SIZE] = kCompactTopkMagic;
    }
    uint32_t *opSizeData = reinterpret_cast<uint32_t *>(data + layout.sizes);
    uint64_t *normOffsetData = reinterpret_cast<uint64_t *>(data + layout.norms);
    uint64_t *codeBookOffsetData = reinterpret_cast<uint64_t *>(data + layout.codeBooks);
    uint64_t *listOffsetData = reinterpret_cast<uint64_t *>(data + layout.lists);
    listIdHostVec.resize(static_cast<size_t>(totalBuckets));
    AscendTensor<float, DIMS_1> preNormsBase(reinterpret_cast<float *>(pListBase), {searchListSize});

    auto fillRow = [&](int nIdx, int tIdx, int rowIdx) -> APP_ERROR
    {
        int64_t *l1KIndicesPtr = l1TopNprobeIndices[nIdx].data();
        const int rowOffset = rowIdx * handleBatch;
        const int probeBase = tIdx * handleBatch;
        for (int i = 0; i < handleBatch; ++i)
        {
            const int probeIdx = probeBase + i;
            const int bucketIdx = static_cast<int>(l1KIndicesPtr[std::min(probeIdx, nprobe - 1)]);
            listIdHostVec[rowOffset + i] = bucketIdx;
            const bool empty = isEmptyList[bucketIdx];
            const size_t listSize = empty ? 0 : bucketSize[bucketIdx];
            opSizeData[rowOffset + i] =
                (probeIdx >= nprobe) ? 0U : static_cast<uint32_t>(std::min<size_t>(distsLen, listSize));
            codeBookOffsetData[rowOffset + i] = static_cast<uint64_t>(bucketIdx);
            if (empty)
            {
                listOffsetData[rowOffset + i] = 0;
                normOffsetData[rowOffset + i] = 0;
            }
            else
            {
                uint8_t *bucketData = deviceAllData[bucketIdx]->data();
                const int tmpLen = utils::roundUp(static_cast<int>(listSize), static_cast<size_t>(CUBE_ALIGN));
                listOffsetData[rowOffset + i] = static_cast<uint64_t>(bucketData - pListBase);
                normOffsetData[rowOffset + i] =
                    static_cast<uint64_t>(reinterpret_cast<float *>(bucketData + tmpLen * dim2) - preNormsBase.data());
                if (probeIdx < nprobe &&
                    (hostBucketIdsVersion_[bucketIdx] != bucketIdsVersion_ ||
                     hostBucketIdsSrcPtr_[bucketIdx] != bucketData || hostBucketIdsSize_[bucketIdx] != listSize))
                {
                    hostBucketIds_[bucketIdx].resize(listSize);
                    if (listSize > 0)
                    {
                        const idx_t *devIds =
                            reinterpret_cast<const idx_t *>(bucketData + tmpLen * (dim2 + sizeof(float)));
                        auto rc = aclrtMemcpy(hostBucketIds_[bucketIdx].data(), listSize * sizeof(idx_t), devIds,
                                              listSize * sizeof(idx_t), ACL_MEMCPY_DEVICE_TO_HOST);
                        APPERR_RETURN_IF_NOT_FMT(rc == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Failed to sync bucket ids %d",
                                                 static_cast<int>(rc));
                    }
                    hostBucketIdsSrcPtr_[bucketIdx] = bucketData;
                    hostBucketIdsSize_[bucketIdx] = listSize;
                    hostBucketIdsVersion_[bucketIdx] = bucketIdsVersion_;
                }
            }
        }
        return APP_ERR_OK;
    };

    if (tiles == 1 || n <= 2)
    {
        for (int nIdx = 0; nIdx < n; ++nIdx)
        {
            for (int tIdx = 0; tIdx < tiles; ++tIdx)
            {
                APP_ERROR err = fillRow(nIdx, tIdx, nIdx * tiles + tIdx);
                APPERR_RETURN_IF(err, err);
            }
        }
    }
    else
    {
        for (int qStart = 0; qStart < n;)
        {
            const int chunkQ = GetCompactBatch(n - qStart);
            for (int tIdx = 0; tIdx < tiles; ++tIdx)
            {
                for (int dq = 0; dq < chunkQ; ++dq)
                {
                    const int rowIdx = qStart * tiles + tIdx * chunkQ + dq;
                    APP_ERROR err = fillRow(qStart + dq, tIdx, rowIdx);
                    APPERR_RETURN_IF(err, err);
                }
            }
            qStart += chunkQ;
        }
    }
    auto ret = aclrtMemcpyAsync(continuousMem.data(), continuousMemSize, data, continuousMemSize,
                                ACL_MEMCPY_HOST_TO_DEVICE, stream);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Compact H2D metadata failed %d",
                             static_cast<int>(ret));
    return APP_ERR_OK;
}

void IndexIVFSPSQL2Aicpu::mergeCompactTopkQuery(int q, int k, bool skipDefaultDist,
                                                const std::vector<int> &listIdHostVec, const uint16_t *hostDistances,
                                                const uint32_t *hostIndices, float16_t *distances, idx_t *labels) const
{
    constexpr uint16_t kDefaultFp16Dist = 0x7bff;
    struct MergeNode
    {
        int16_t key;
        uint16_t rawDist;
        uint16_t h;
        uint16_t pos;
    };

    struct BucketMeta
    {
        const idx_t *idsPtr;
        const uint16_t *distsPtr;
        const uint32_t *idxsPtr;
        uint32_t idsLen;
        uint16_t limit;
    };
    std::array<MergeNode, 128> heapBuf;
    std::array<BucketMeta, 128> metaBuf;
    std::vector<MergeNode> heapDyn;
    std::vector<BucketMeta> metaDyn;
    MergeNode *heap = heapBuf.data();
    BucketMeta *metas = metaBuf.data();
    if (nprobe > static_cast<int>(heapBuf.size()))
    {
        heapDyn.resize(nprobe);
        metaDyn.resize(nprobe);
        heap = heapDyn.data();
        metas = metaDyn.data();
    }

    const int tiles = utils::divUp(nprobe, handleBatch);
    const int n = static_cast<int>(listIdHostVec.size()) / (tiles * handleBatch);
    const bool chunkTileLayout = (tiles > 1 && n > 2);
    int chunkStart = 0;
    int chunkQ = n;
    if (chunkTileLayout)
    {
        while (chunkStart < n)
        {
            chunkQ = GetCompactBatch(n - chunkStart);
            if (q < chunkStart + chunkQ)
            {
                break;
            }
            chunkStart += chunkQ;
        }
    }

    int heapSize = 0;
    const size_t qBucketBase = static_cast<size_t>(q) * static_cast<size_t>(tiles * handleBatch);
    for (int h = 0; h < nprobe; ++h)
    {
        size_t slot = qBucketBase + static_cast<size_t>(h);
        if (chunkTileLayout)
        {
            const int tIdx = h / handleBatch;
            const int i = h - tIdx * handleBatch;
            const int rowIdx = chunkStart * tiles + tIdx * chunkQ + (q - chunkStart);
            slot = static_cast<size_t>(rowIdx) * static_cast<size_t>(handleBatch) + static_cast<size_t>(i);
        }
        const int bucketIdx = listIdHostVec[slot];
        const int lim =
            isEmptyList[bucketIdx] ? 0 : std::min<int>(static_cast<int>(bucketSize[bucketIdx]), kCompactBucketK);
        const uint16_t *bDists = hostDistances + slot * kCompactBucketK;
        const uint32_t *bIdxs = hostIndices + slot * kCompactBucketK;
        metas[h] = {nullptr, bDists, bIdxs, 0, static_cast<uint16_t>(lim)};
        if (lim <= 0)
        {
            continue;
        }
        const uint16_t rawDist = bDists[0];
        if (skipDefaultDist && rawDist == kDefaultFp16Dist)
        {
            continue;
        }
        const auto &idsVec = hostBucketIds_[bucketIdx];
        metas[h].idsPtr = idsVec.data();
        metas[h].idsLen = static_cast<uint32_t>(idsVec.size());
        MergeNode node{Fp16ToOrderedKey(rawDist), rawDist, static_cast<uint16_t>(h), 0};
        int cur = heapSize++;
        while (cur > 0)
        {
            int parent = (cur - 1) >> 1;
            if (heap[parent].key <= node.key)
            {
                break;
            }
            heap[cur] = heap[parent];
            cur = parent;
        }
        heap[cur] = node;
    }

    uint16_t *outDistPtr = reinterpret_cast<uint16_t *>(distances) + static_cast<size_t>(q) * k;
    idx_t *outLabelPtr = labels + static_cast<size_t>(q) * k;
    int outIdx = 0;
    while (outIdx < k && heapSize > 0)
    {
        MergeNode top = heap[0];
        const BucketMeta &bm = metas[top.h];
        outDistPtr[outIdx] = top.rawDist;
        const uint32_t localIdx = bm.idxsPtr[top.pos];
        outLabelPtr[outIdx] = (localIdx < bm.idsLen) ? bm.idsPtr[localIdx] : static_cast<idx_t>(-1);
        ++outIdx;

        MergeNode replacement;
        bool hasNext = false;
        const uint16_t nextPos = static_cast<uint16_t>(top.pos + 1);
        if (nextPos < bm.limit)
        {
            const uint16_t nextRaw = bm.distsPtr[nextPos];
            if (!skipDefaultDist || nextRaw != kDefaultFp16Dist)
            {
                replacement = {Fp16ToOrderedKey(nextRaw), nextRaw, top.h, nextPos};
                hasNext = true;
            }
        }
        if (!hasNext)
        {
            --heapSize;
            if (heapSize == 0)
            {
                break;
            }
            replacement = heap[heapSize];
        }
        int cur = 0;
        while (true)
        {
            int left = (cur << 1) + 1;
            if (left >= heapSize)
            {
                break;
            }
            int smallest = left;
            int right = left + 1;
            if (right < heapSize && heap[right].key < heap[left].key)
            {
                smallest = right;
            }
            if (replacement.key <= heap[smallest].key)
            {
                break;
            }
            heap[cur] = heap[smallest];
            cur = smallest;
        }
        heap[cur] = replacement;
    }
    while (outIdx < k)
    {
        outDistPtr[outIdx] = kDefaultFp16Dist;
        outLabelPtr[outIdx] = static_cast<idx_t>(-1);
        ++outIdx;
    }
}

APP_ERROR IndexIVFSPSQL2Aicpu::searchImplL2Compact(AscendTensor<float16_t, DIMS_2> &queries,
                                                   AscendTensor<int64_t, DIMS_2> &l1TopNprobeIndices,
                                                   AscendTensor<float16_t, DIMS_2> &projection, int k,
                                                   float16_t *distances, idx_t *labels)
{
    auto stream = resources.getDefaultStream();
    APPERR_RETURN_IF_NOT_LOG(compactKernelSupported_ != -2, APP_ERR_INNER_ERROR,
                             "IVFSP stream failed to drain; recreate the index");
    StreamFailureGuard failureGuard(stream, compactKernelSupported_, resources.getAlternateStreams()[0]);
    auto &mem = resources.getMemoryManager();
    const int n = queries.getSize(0);
    const int tiles = utils::divUp(nprobe, handleBatch);
    const int rows = n * tiles;
    const int totalBuckets = rows * handleBatch;
    const bool packRows = (tiles > 1 && n <= 2);
    const bool chunkTileLayout = (tiles > 1 && n > 2);

    const CompactLayout layout(rows, totalBuckets);
    AscendTensor<uint8_t, DIMS_1, uint32_t> continuousMem(mem, {layout.totalBytes}, stream);
    thread_local std::vector<int> listIdHostVec;
    APP_ERROR metaErr = prepareCompactMetadataAndIds(n, l1TopNprobeIndices, listIdHostVec, continuousMem, stream);
    APPERR_RETURN_IF(metaErr, metaErr);
    aclError ret = ACL_SUCCESS;

    auto *data = continuousMem.data();
    AscendTensor<uint16_t, DIMS_2> opFlag(reinterpret_cast<uint16_t *>(data),
                                          {rows, SocUtils::GetIVFSPCoreNum() * FLAG_SIZE});
    AscendTensor<uint32_t, DIMS_2> opSize(reinterpret_cast<uint32_t *>(data + layout.sizes), {rows, handleBatch});
    AscendTensor<uint64_t, DIMS_2> normOffset(reinterpret_cast<uint64_t *>(data + layout.norms), {rows, handleBatch});
    AscendTensor<uint64_t, DIMS_2> codeBookOffset(reinterpret_cast<uint64_t *>(data + layout.codeBooks),
                                                  {rows, handleBatch});
    AscendTensor<uint64_t, DIMS_2> listOffset(reinterpret_cast<uint64_t *>(data + layout.lists), {rows, handleBatch});

    const int maxChunkQ = std::min(rows, 16);
    AscendTensor<float16_t, DIMS_3> distResult(mem, {maxChunkQ, handleBatch, distsLen}, stream);
    AscendTensor<float16_t, DIMS_3> minDistResult(mem, {maxChunkQ, handleBatch, maxesLen}, stream);

    const int projectionWidth = codebookNum * dim2;
    AscendTensor<float16_t, DIMS_2> tiledQueries(mem, {packRows ? rows : 1, packRows ? dims : 1}, stream);
    AscendTensor<float16_t, DIMS_2> tiledProjection(mem, {packRows ? rows : 1, packRows ? projectionWidth : 1}, stream);
    if (packRows)
    {
        APPERR_RETURN_IF_NOT_OK(PackTiledQueriesAndProjection(n, tiles, dims, projectionWidth, queries, projection,
                                                              tiledQueries, tiledProjection, stream));
    }

    AscendTensor<uint8_t, DIMS_1> base(pListBase, {searchListSize * dim2});
    AscendTensor<float, DIMS_1> preNorms(reinterpret_cast<float *>(pListBase), {searchListSize});
    AscendTensor<float16_t, DIMS_1> diff(vDiff.data(), {dim2});
    AscendTensor<float16_t, DIMS_1> min(vMin.data(), {dim2});

    thread_local std::vector<uint16_t> compactDistsHost;
    thread_local std::vector<uint32_t> compactIdxHost;
    uint16_t *hostDistances = nullptr;
    uint32_t *hostIndices = nullptr;
    const size_t hostElements = static_cast<size_t>(totalBuckets) * kCompactBucketK;
    // Reuse pinned storage for larger batches to overlap transfers with host merging.
    const bool usePinnedOutput = (n >= 4);
    if (usePinnedOutput)
    {
        const size_t distanceBytes = hostElements * sizeof(uint16_t);
        const size_t bufferBytes = distanceBytes + hostElements * sizeof(uint32_t);
        APPERR_RETURN_IF_NOT_OK(EnsurePinnedHostBuffer(compactHostBuffer_, compactHostBufferBytes_, bufferBytes));
        hostDistances = static_cast<uint16_t *>(compactHostBuffer_);
        hostIndices = reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(compactHostBuffer_) + distanceBytes);
    }
    else
    {
        compactDistsHost.resize(hostElements);
        compactIdxHost.resize(hostElements);
        hostDistances = compactDistsHost.data();
        hostIndices = compactIdxHost.data();
    }
    const CompactOutput output{hostDistances, hostIndices, distResult.data(), minDistResult.data(), stream};

    auto submitRows = [&](float16_t *qPtr, float16_t *projPtr, int rowOffset, int chunkQ) -> APP_ERROR
    {
        if (chunkQ > 1)
        {
            AscendTensor<float16_t, DIMS_2> queryBatch(qPtr, {chunkQ, dims});
            AscendTensor<float16_t, DIMS_4> book(projPtr, {chunkQ, codebookNum, dim2, 1});
            AscendTensor<uint64_t, DIMS_2> baseOffset(listOffset[rowOffset].data(), {chunkQ, handleBatch});
            AscendTensor<uint64_t, DIMS_2> cbOffset(codeBookOffset[rowOffset].data(), {chunkQ, handleBatch});
            AscendTensor<uint64_t, DIMS_2> pnOffset(normOffset[rowOffset].data(), {chunkQ, handleBatch});
            AscendTensor<uint32_t, DIMS_2> actualSize(opSize[rowOffset].data(), {chunkQ, handleBatch});
            AscendTensor<float16_t, DIMS_3> result(distResult.data(), {chunkQ, handleBatch, distsLen});
            AscendTensor<float16_t, DIMS_3> minResult(minDistResult.data(), {chunkQ, handleBatch, maxesLen});
            AscendTensor<uint16_t, DIMS_3> flag(opFlag[rowOffset].data(),
                                                {chunkQ, SocUtils::GetIVFSPCoreNum(), FLAG_SIZE});
            runSqDistOperator(queryBatch, book, base, preNorms, diff, min, baseOffset, cbOffset, pnOffset, actualSize,
                              result, minResult, flag);
        }
        else
        {
            AscendTensor<float16_t, DIMS_2> query(qPtr, {1, dims});
            AscendTensor<float16_t, DIMS_4> book(projPtr, {1, codebookNum, dim2, 1});
            AscendTensor<uint64_t, DIMS_1> baseOffset(listOffset[rowOffset].data(), {handleBatch});
            AscendTensor<uint64_t, DIMS_1> cbOffset(codeBookOffset[rowOffset].data(), {handleBatch});
            AscendTensor<uint64_t, DIMS_1> pnOffset(normOffset[rowOffset].data(), {handleBatch});
            AscendTensor<uint32_t, DIMS_1> actualSize(opSize[rowOffset].data(), {handleBatch});
            AscendTensor<float16_t, DIMS_2> result(distResult.data(), {handleBatch, distsLen});
            AscendTensor<float16_t, DIMS_2> minResult(minDistResult.data(), {handleBatch, maxesLen});
            AscendTensor<uint16_t, DIMS_2> flag(opFlag[rowOffset].data(), {SocUtils::GetIVFSPCoreNum(), FLAG_SIZE});
            runSqDistOperator(query, book, base, preNorms, diff, min, baseOffset, cbOffset, pnOffset, actualSize,
                              result, minResult, flag);
        }
        const size_t chunkBuckets = (chunkQ == 1 && tiles == 1)
                                        ? static_cast<size_t>(nprobe)
                                        : (static_cast<size_t>(chunkQ) * static_cast<size_t>(handleBatch));
        return output.CopyBuckets(static_cast<size_t>(rowOffset) * handleBatch, chunkBuckets);
    };

    auto submitQueryChunk = [&](int queryOffset, int chunkQ) -> APP_ERROR
    {
        if (!chunkTileLayout)
        {
            return submitRows(queries[queryOffset].data(), projection[queryOffset].data(), queryOffset, chunkQ);
        }
        for (int t = 0; t < tiles; ++t)
        {
            const int rowOffset = queryOffset * tiles + t * chunkQ;
            APP_ERROR err = submitRows(queries[queryOffset].data(), projection[queryOffset].data(), rowOffset, chunkQ);
            APPERR_RETURN_IF(err, err);
        }
        return APP_ERR_OK;
    };

    auto mergeOneQuery = [&](int q)
    { mergeCompactTopkQuery(q, k, false, listIdHostVec, hostDistances, hostIndices, distances, labels); };

    if (packRows)
    {
        for (int rowOffset = 0; rowOffset < rows;)
        {
            const int chunkQ = GetCompactBatch(rows - rowOffset);
            APP_ERROR submitErr =
                submitRows(tiledQueries[rowOffset].data(), tiledProjection[rowOffset].data(), rowOffset, chunkQ);
            APPERR_RETURN_IF(submitErr, submitErr);
            rowOffset += chunkQ;
        }
    }
    else
    {
        const int firstChunkQ = GetCompactBatch(n);
        if (usePinnedOutput && compactKernelSupported_ == 1 && firstChunkQ < n)
        {
            APPERR_RETURN_IF_NOT_OK(
                RunCompactOverlapPipeline(n, firstChunkQ, compactChunkEvent_, stream, submitQueryChunk, mergeOneQuery));
            failureGuard.Complete();
            return APP_ERR_OK;
        }
        for (int queryOffset = 0; queryOffset < n;)
        {
            const int chunkQ = GetCompactBatch(n - queryOffset);
            APP_ERROR submitErr = submitQueryChunk(queryOffset, chunkQ);
            APPERR_RETURN_IF(submitErr, submitErr);
            queryOffset += chunkQ;
        }
    }

    ret = aclrtSynchronizeStream(stream);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                             "aclrtSynchronizeStream compact stream failed: %i\n", ret);
    APPERR_RETURN_IF_NOT_OK(ProbeCompactKernelAck(opFlag.data(), compactKernelSupported_));
    if (compactKernelSupported_ == 0)
    {
        failureGuard.Complete();
        return APP_ERR_OK;
    }

    for (int q = 0; q < n; ++q)
    {
        mergeOneQuery(q);
    }

    failureGuard.Complete();

    return APP_ERR_OK;
}

APP_ERROR IndexIVFSPSQL2Aicpu::searchFilterImplL2Compact(AscendTensor<float16_t, DIMS_2> &queries,
                                                         AscendTensor<float16_t, DIMS_2> &projection, uint32_t,
                                                         uint32_t *filters,
                                                         AscendTensor<int64_t, DIMS_2> &l1TopNprobeIndices, int k,
                                                         float16_t *distances, idx_t *labels)
{
    auto stream = resources.getDefaultStream();
    APPERR_RETURN_IF_NOT_LOG(compactKernelSupported_ != -2, APP_ERR_INNER_ERROR,
                             "IVFSP stream failed to drain; recreate the index");
    StreamFailureGuard failureGuard(stream, compactKernelSupported_, resources.getAlternateStreams()[0]);
    auto &mem = resources.getMemoryManager();
    const int n = queries.getSize(0);
    const int tiles = utils::divUp(nprobe, handleBatch);
    const int rows = n * tiles;
    const int totalBuckets = rows * handleBatch;

    const CompactLayout layout(rows, totalBuckets);
    AscendTensor<uint8_t, DIMS_1, uint32_t> continuousMem(mem, {layout.totalBytes}, stream);
    thread_local std::vector<int> listIdHostVec;
    APP_ERROR metaErr = prepareCompactMetadataAndIds(n, l1TopNprobeIndices, listIdHostVec, continuousMem, stream);
    APPERR_RETURN_IF(metaErr, metaErr);
    aclError ret = ACL_SUCCESS;

    auto *data = continuousMem.data();
    AscendTensor<uint16_t, DIMS_2> opFlag(reinterpret_cast<uint16_t *>(data),
                                          {rows, SocUtils::GetIVFSPCoreNum() * FLAG_SIZE});
    AscendTensor<uint32_t, DIMS_2> opSize(reinterpret_cast<uint32_t *>(data + layout.sizes), {rows, handleBatch});
    AscendTensor<uint64_t, DIMS_2> normOffset(reinterpret_cast<uint64_t *>(data + layout.norms), {rows, handleBatch});
    AscendTensor<uint64_t, DIMS_2> codeBookOffset(reinterpret_cast<uint64_t *>(data + layout.codeBooks),
                                                  {rows, handleBatch});
    AscendTensor<uint64_t, DIMS_2> listOffset(reinterpret_cast<uint64_t *>(data + layout.lists), {rows, handleBatch});

    AscendTensor<uint8_t, DIMS_3> maskData(mem, {rows, handleBatch, searchListSize / BIT_OF_UINT8}, stream);

    // Full 16-query spans use chunks of 4; a tail such as 13 can become 4 + 9.
    // Keep the usual four-row allocation while allowing that larger tail chunk.
    const int maxChunkQ = (tiles > 1 && n == 2 && rows == 4) ? 4 : ((n % 16 >= 9) ? 9 : std::min(n, 4));
    AscendTensor<float16_t, DIMS_3> distResult(mem, {maxChunkQ, handleBatch, distsLen}, stream);
    AscendTensor<float16_t, DIMS_3> minDistResult(mem, {maxChunkQ, handleBatch, maxesLen}, stream);

    const bool packFilterRows = (tiles > 1 && n == 2 && rows == 4);
    const int projectionWidth = codebookNum * dim2;
    AscendTensor<float16_t, DIMS_2> tiledQueries(mem, {packFilterRows ? rows : 1, packFilterRows ? dims : 1}, stream);
    AscendTensor<float16_t, DIMS_2> tiledProjection(
        mem, {packFilterRows ? rows : 1, packFilterRows ? projectionWidth : 1}, stream);
    if (packFilterRows)
    {
        APPERR_RETURN_IF_NOT_OK(PackTiledQueriesAndProjection(n, tiles, dims, projectionWidth, queries, projection,
                                                              tiledQueries, tiledProjection, stream));
    }

    AscendTensor<uint8_t, DIMS_1> base(pListBase, {searchListSize * dim2});
    AscendTensor<float, DIMS_1> preNorms(reinterpret_cast<float *>(pListBase), {searchListSize});
    AscendTensor<float16_t, DIMS_2> dm(vDM.data(), {2, dim2});

    const size_t hostElements = static_cast<size_t>(totalBuckets) * kCompactBucketK;
    const size_t distanceBytes = hostElements * sizeof(uint16_t);
    const size_t bufferBytes = distanceBytes + hostElements * sizeof(uint32_t);
    APPERR_RETURN_IF_NOT_OK(EnsurePinnedHostBuffer(compactHostBuffer_, compactHostBufferBytes_, bufferBytes));
    uint16_t *hostDistances = static_cast<uint16_t *>(compactHostBuffer_);
    uint32_t *hostIndices = reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(compactHostBuffer_) + distanceBytes);
    const CompactOutput output{hostDistances, hostIndices, distResult.data(), minDistResult.data(), stream};

    auto computeMasksForRows = [&](int rowBase, int rowCount, uint32_t *rowFilters) -> APP_ERROR
    {
        for (int masked = 0; masked < rowCount;)
        {
            const int queryBatch = GetCidQueryBatch(rowCount - masked);
            AscendTensor<uint8_t, DIMS_1> mask(maskData[rowBase + masked][0].data(),
                                               {queryBatch * handleBatch * utils::divUp(searchListSize, 8)});
            AscendTensor<int, DIMS_2> listIds(listIdHostVec.data() + (rowBase + masked) * handleBatch,
                                              {queryBatch, handleBatch});
            APPERR_RETURN_IF_NOT_OK(computeMaskBatch(queryBatch, rowFilters + masked * FILTER_SIZE, mask, listIds));
            masked += queryBatch;
        }
        return APP_ERR_OK;
    };

    auto submitMaskedRows = [&](float16_t *qPtr, float16_t *projPtr, int rOff, int chunkQ,
                                size_t chunkBuckets) -> APP_ERROR
    {
        AscendTensor<float16_t, DIMS_2> query(qPtr, {chunkQ, dims});
        AscendTensor<float16_t, DIMS_4> book(projPtr, {chunkQ, codebookNum, dim2, 1});
        AscendTensor<uint8_t, DIMS_2> mask(maskData[rOff][0].data(),
                                           {chunkQ * handleBatch, utils::divUp(searchListSize, 8)});
        AscendTensor<uint64_t, DIMS_1> baseOffset(listOffset[rOff].data(), {chunkQ * handleBatch});
        AscendTensor<uint64_t, DIMS_1> cbOffset(codeBookOffset[rOff].data(), {chunkQ * handleBatch});
        AscendTensor<uint64_t, DIMS_1> pnOffset(normOffset[rOff].data(), {chunkQ * handleBatch});
        AscendTensor<uint32_t, DIMS_1> actualSize(opSize[rOff].data(), {chunkQ * handleBatch});
        AscendTensor<float16_t, DIMS_2> result(distResult.data(), {chunkQ * handleBatch, distsLen});
        AscendTensor<float16_t, DIMS_2> minResult(minDistResult.data(), {chunkQ * handleBatch, maxesLen});
        AscendTensor<uint16_t, DIMS_2> flag(opFlag[rOff].data(), {chunkQ * SocUtils::GetIVFSPCoreNum(), FLAG_SIZE});
        runSqDistOperator(query, book, base, mask, preNorms, dm, baseOffset, cbOffset, pnOffset, actualSize, result,
                          minResult, flag);
        return output.CopyBuckets(static_cast<size_t>(rOff) * handleBatch, chunkBuckets);
    };

    auto processContiguousSpan = [&](int qBase, int rowBase, int spanQ) -> APP_ERROR
    {
        APPERR_RETURN_IF_NOT_OK(computeMasksForRows(rowBase, spanQ, filters + qBase * FILTER_SIZE));
        for (int sub = 0; sub < spanQ;)
        {
            const int chunkQ = GetFilterQueryBatch(spanQ - sub);
            ASCEND_THROW_IF_NOT(chunkQ <= distResult.getSize(0));
            const int qOff = qBase + sub;
            const int rOff = rowBase + sub;
            const size_t chunkBuckets = (chunkQ == 1 && tiles == 1)
                                            ? static_cast<size_t>(nprobe)
                                            : (static_cast<size_t>(chunkQ) * static_cast<size_t>(handleBatch));
            APPERR_RETURN_IF_NOT_OK(
                submitMaskedRows(queries[qOff].data(), projection[qOff].data(), rOff, chunkQ, chunkBuckets));
            sub += chunkQ;
        }
        return APP_ERR_OK;
    };

    auto submitFilterQueryChunk = [&](int qStart, int spanQ) -> APP_ERROR
    {
        if (tiles == 1)
        {
            return processContiguousSpan(qStart, qStart, spanQ);
        }
        for (int t = 0; t < tiles; ++t)
        {
            APP_ERROR err = processContiguousSpan(qStart, qStart * tiles + t * spanQ, spanQ);
            APPERR_RETURN_IF(err, err);
        }
        return APP_ERR_OK;
    };

    auto mergeOneQuery = [&](int q)
    { mergeCompactTopkQuery(q, k, true, listIdHostVec, hostDistances, hostIndices, distances, labels); };

    if (packFilterRows)
    {
        // n == 2, tiles == 2, rows == 4: run one q=4 CID filter + one q=4 masked L2 kernel.
        auto expandedFilters = ExpandFiltersForTiles(filters, n, tiles);
        APPERR_RETURN_IF_NOT_OK(computeMasksForRows(0, rows, expandedFilters.data()));
        APPERR_RETURN_IF_NOT_OK(submitMaskedRows(tiledQueries.data(), tiledProjection.data(), 0, rows, totalBuckets));
    }
    else if (tiles > 1 && n <= 2)
    {
        // Batch all rows for CID mask generation, then run masked L2 per row.
        auto expandedFilters = ExpandFiltersForTiles(filters, n, tiles);
        APPERR_RETURN_IF_NOT_OK(computeMasksForRows(0, rows, expandedFilters.data()));
        for (int q = 0; q < n; ++q)
        {
            for (int t = 0; t < tiles; ++t)
            {
                APPERR_RETURN_IF_NOT_OK(
                    submitMaskedRows(queries[q].data(), projection[q].data(), q * tiles + t, 1, handleBatch));
            }
        }
    }
    else
    {
        const int firstChunkQ = GetCompactBatch(n);
        if (compactFilterKernelSupported_ == 1 && firstChunkQ < n)
        {
            APPERR_RETURN_IF_NOT_OK(RunCompactOverlapPipeline(n, firstChunkQ, compactChunkEvent_, stream,
                                                              submitFilterQueryChunk, mergeOneQuery));
            failureGuard.Complete();
            return APP_ERR_OK;
        }
        for (int qStart = 0; qStart < n;)
        {
            const int spanQ = GetCompactBatch(n - qStart);
            APP_ERROR err = submitFilterQueryChunk(qStart, spanQ);
            APPERR_RETURN_IF(err, err);
            qStart += spanQ;
        }
    }

    ret = aclrtSynchronizeStream(stream);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                             "aclrtSynchronizeStream compact filter stream failed: %i\n", ret);
    APPERR_RETURN_IF_NOT_OK(ProbeCompactKernelAck(opFlag.data(), compactFilterKernelSupported_));
    if (compactFilterKernelSupported_ == 0)
    {
        failureGuard.Complete();
        return APP_ERR_OK;
    }

    for (int q = 0; q < n; ++q)
    {
        mergeOneQuery(q);
    }

    failureGuard.Complete();
    return APP_ERR_OK;
}

}  // namespace ascendSearch
