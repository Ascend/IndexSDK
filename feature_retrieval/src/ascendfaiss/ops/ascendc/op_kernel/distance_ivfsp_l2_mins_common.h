/*
 * -------------------------------------------------------------------------
 * This file is part of the IndexSDK project.
 * Copyright (c) 2026 Huawei Technologies Co.,Ltd.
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

#ifndef DISTANCE_IVFSP_L2_MINS_COMMON_H
#define DISTANCE_IVFSP_L2_MINS_COMMON_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

namespace IndexOps
{
namespace IVFSP
{
constexpr uint32_t BUFFER_NUM = 1;
constexpr uint32_t DATA_BUFFER_NUM = 2;
constexpr uint32_t FAST_CODE_TILE_ELEMS = 960;
constexpr uint32_t DEFAULT_CODE_TILE_ELEMS = 512;
constexpr uint32_t LOOKUP_CHUNK_DIM = 64;
constexpr uint32_t FLAG_SIZE = 16;
constexpr uint32_t BURST_LEN = 64;
constexpr uint32_t CODE_STORAGE_ALIGN = 16;
constexpr uint32_t MAX_LOW_DIM = 128;
constexpr uint32_t MASK_BITS_PER_BYTE = 8;
constexpr uint32_t HALF_VECTOR_ELEMS = 128;
constexpr uint32_t MASK_ALIGN_BYTES = 32;
constexpr float COEFF = -2.0f / 255.0f;
constexpr float DEFAULT_DISTANCE = 65504.0f;
constexpr uint16_t COMPACT_TOPK_MAGIC = 0x5A5A;
constexpr uint16_t COMPACT_TOPK_ACK = 0xA5A5;
constexpr uint32_t COMPACT_TOPK_K = 128;
constexpr uint32_t COMPACT_PROPOSAL_HALVES = 4;
constexpr uint32_t MAX_DIM_UB = 1024;

class L2MinsFillKernel
{
   public:
    __aicore__ inline L2MinsFillKernel() = default;

    __aicore__ inline void Init(GM_ADDR query, GM_ADDR codebook, GM_ADDR code, GM_ADDR mask, GM_ADDR precomputed,
                                GM_ADDR diff, GM_ADDR min, GM_ADDR actualNum, GM_ADDR codebookOffset,
                                GM_ADDR baseOffset, GM_ADDR precomputedOffset, GM_ADDR distance, GM_ADDR minDistance,
                                GM_ADDR flag, const DistanceIVFSPL2MinsTilingData *tiling, TPipe *pipe)
    {
        coreId_ = GetBlockIdx();
        queryNum_ = tiling->queryNum;
        handleBatch_ = tiling->handleBatch;
        minResultSize_ = tiling->minResultSize;
        dim_ = tiling->dim;
        lowDim_ = tiling->lowDim;
        codeNum_ = tiling->codeNum;
        useMask_ = tiling->useMask;
        useProjection_ = tiling->useProjection;
        projectionStride_ = tiling->projectionStride;
        blockNum_ = tiling->blockNum;
        flagCoreNum_ = tiling->flagCoreNum;
        dimBlocks_ = dim_ / 16;
        lowDimBlocks_ = lowDim_ / 16;

        queryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(query));
        codebookGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(codebook));
        codeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(code));
        maskGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(mask));
        precomputedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(precomputed));
        diffGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(diff));
        minGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(min));
        actualNumGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(actualNum));
        codebookOffsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(codebookOffset));
        baseOffsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(baseOffset));
        precomputedOffsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(precomputedOffset));
        distanceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(distance));
        minDistanceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(minDistance));
        flagGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(flag));

        compactTopk_ = (flagGm_.GetValue(0) == COMPACT_TOPK_MAGIC) ? 1 : 0;
        codeTile_ = DEFAULT_CODE_TILE_ELEMS;

        pipe->InitBuffer(outputQue_, BUFFER_NUM, codeTile_ * sizeof(half));
        pipe->InitBuffer(minQue_, BUFFER_NUM, (FAST_CODE_TILE_ELEMS / BURST_LEN + 1) * 2 * sizeof(half));
        pipe->InitBuffer(flagQue_, BUFFER_NUM, FLAG_SIZE * sizeof(uint16_t));
        if (useMask_ != 0)
        {
            pipe->InitBuffer(
                maskQue_, BUFFER_NUM,
                (codeTile_ / MASK_BITS_PER_BYTE + MASK_ALIGN_BYTES - 1) / MASK_ALIGN_BYTES * MASK_ALIGN_BYTES);
        }
        pipe->InitBuffer(lutQue_, BUFFER_NUM, lowDim_ * 8 * sizeof(half));
        uint32_t lookupDim = lowDim_ > LOOKUP_CHUNK_DIM ? LOOKUP_CHUNK_DIM : lowDim_;
        uint32_t codeBufNum = (codeTile_ <= DEFAULT_CODE_TILE_ELEMS) ? DATA_BUFFER_NUM : BUFFER_NUM;
        pipe->InitBuffer(codeQue_, codeBufNum, codeTile_ * lookupDim * sizeof(uint8_t));
        pipe->InitBuffer(codeHalfQue_, BUFFER_NUM, codeTile_ * lookupDim * sizeof(half));
        pipe->InitBuffer(accUb_, codeTile_ * CODE_STORAGE_ALIGN * sizeof(half));
        uint32_t sumChunks = lowDim_ > LOOKUP_CHUNK_DIM ? 2 : 1;
        pipe->InitBuffer(sumQue_, BUFFER_NUM, codeTile_ * sumChunks * sizeof(float));
        pipe->InitBuffer(precomputedQue_, DATA_BUFFER_NUM, codeTile_ * sizeof(float));
        pipe->InitBuffer(diffUb_, MAX_LOW_DIM * sizeof(half));
        pipe->InitBuffer(minUb_, MAX_LOW_DIM * sizeof(half));
        pipe->InitBuffer(projUb_, MAX_LOW_DIM * sizeof(half));
        if (dim_ <= MAX_DIM_UB)
        {
            pipe->InitBuffer(queryUb_, dim_ * sizeof(half));
        }
        if (compactTopk_ != 0)
        {
            pipe->InitBuffer(idxBaseUb_, DEFAULT_CODE_TILE_ELEMS * sizeof(uint32_t));
            pipe->InitBuffer(idxCurUb_, DEFAULT_CODE_TILE_ELEMS * sizeof(uint32_t));
            pipe->InitBuffer(sortBufAUb_, DEFAULT_CODE_TILE_ELEMS * COMPACT_PROPOSAL_HALVES * sizeof(half));
            pipe->InitBuffer(sortBufBUb_, DEFAULT_CODE_TILE_ELEMS * COMPACT_PROPOSAL_HALVES * sizeof(half));
            pipe->InitBuffer(bucketTopKUb_, COMPACT_TOPK_K * COMPACT_PROPOSAL_HALVES * sizeof(half));
            pipe->InitBuffer(topIdxOutQue_, BUFFER_NUM, COMPACT_TOPK_K * sizeof(uint32_t));
        }
        lastQueryIdx_ = 0xFFFFFFFFU;
        cachedQueryL2_ = 0.0f;
    }

    __aicore__ inline void Process()
    {
        if (coreId_ >= blockNum_)
        {
            return;
        }
        LoadStaticParams();
        if (compactTopk_ != 0)
        {
            auto idxBase = idxBaseUb_.Get<uint32_t>();
            for (uint32_t i = 0; i < DEFAULT_CODE_TILE_ELEMS; ++i)
            {
                idxBase.SetValue(i, i);
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        }
        const uint64_t totalTasks = static_cast<uint64_t>(queryNum_) * handleBatch_;
        const uint64_t baseTasks = totalTasks / blockNum_;
        const uint64_t remTasks = totalTasks % blockNum_;
        const uint64_t taskBegin =
            static_cast<uint64_t>(coreId_) * baseTasks + (coreId_ < remTasks ? coreId_ : remTasks);
        const uint64_t taskEnd = taskBegin + baseTasks + (coreId_ < remTasks ? 1 : 0);
        for (uint64_t taskIdx = taskBegin; taskIdx < taskEnd; ++taskIdx)
        {
            ComputeList(static_cast<uint32_t>(taskIdx / handleBatch_), static_cast<uint32_t>(taskIdx % handleBatch_));
        }
        if (compactTopk_ != 0)
        {
            if (coreId_ == 0)
            {
                auto flagLocal = flagQue_.AllocTensor<uint16_t>();
                Duplicate(flagLocal, static_cast<uint16_t>(0), FLAG_SIZE);
                flagLocal.SetValue(0, COMPACT_TOPK_MAGIC);
                flagLocal.SetValue(1, COMPACT_TOPK_ACK);
                flagQue_.EnQue(flagLocal);
                flagLocal = flagQue_.DeQue<uint16_t>();
                DataCopy(flagGm_[0], flagLocal, FLAG_SIZE);
                flagQue_.FreeTensor(flagLocal);
            }
            return;
        }
        for (uint32_t queryIdx = 0; queryIdx < queryNum_; ++queryIdx)
        {
            SetReadyFlag(queryIdx, coreId_);
        }
        if (coreId_ == 0)
        {
            for (uint32_t flagIdx = blockNum_; flagIdx < flagCoreNum_; ++flagIdx)
            {
                for (uint32_t queryIdx = 0; queryIdx < queryNum_; ++queryIdx)
                {
                    SetReadyFlag(queryIdx, flagIdx);
                }
            }
        }
    }

   private:
    __aicore__ inline void ComputeList(uint32_t queryIdx, uint32_t listIdx)
    {
        uint64_t metaIdx = static_cast<uint64_t>(queryIdx) * handleBatch_ + listIdx;
        uint32_t actualNum = actualNumGm_.GetValue(metaIdx);
        if (actualNum > codeNum_)
        {
            actualNum = codeNum_;
        }
        uint32_t processNum = (actualNum + CODE_STORAGE_ALIGN - 1) / CODE_STORAGE_ALIGN * CODE_STORAGE_ALIGN;
        if (processNum > codeNum_)
        {
            processNum = codeNum_;
        }
        ComputeListByLookup(queryIdx, listIdx, actualNum, processNum);
    }

    __aicore__ inline void ComputeListByLookup(uint32_t queryIdx, uint32_t listIdx, uint32_t actualNum,
                                               uint32_t processNum)
    {
        if (compactTopk_ != 0 && actualNum == 0)
        {
            return;
        }
        float coeffs[MAX_LOW_DIM];
        float addScalar = PrecomputeQuery(queryIdx, listIdx, coeffs);
        auto coeffLocal = lutQue_.AllocTensor<half>();
        const uint32_t lowColBlocks = lowDim_ / CODE_STORAGE_ALIGN;
        for (uint32_t cb = 0; cb < lowColBlocks; ++cb)
        {
            const uint32_t base = cb * HALF_VECTOR_ELEMS;
            for (uint32_t inner = 0; inner < CODE_STORAGE_ALIGN; ++inner)
            {
                coeffLocal.SetValue(base + inner, static_cast<half>(coeffs[cb * CODE_STORAGE_ALIGN + inner]));
            }
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        for (uint32_t cb = 0; cb < lowColBlocks; ++cb)
        {
            const uint32_t base = cb * HALF_VECTOR_ELEMS;
            Copy(coeffLocal[base + CODE_STORAGE_ALIGN], coeffLocal[base], CODE_STORAGE_ALIGN, 7, {1, 1, 1, 0});
        }
        PipeBarrier<PIPE_V>();

        uint64_t metaIdx = static_cast<uint64_t>(queryIdx) * handleBatch_ + listIdx;
        uint64_t baseOffset = baseOffsetGm_.GetValue(metaIdx);
        uint64_t precomputedOffset = precomputedOffsetGm_.GetValue(metaIdx);
        if (lowDim_ <= LOOKUP_CHUNK_DIM && processNum > 0)
        {
            uint32_t firstCopy = processNum > codeTile_ ? codeTile_ : processNum;
            IssueSingleChunkLoads(baseOffset, precomputedOffset, 0, firstCopy);
            for (uint32_t tileStart = 0; tileStart < processNum; tileStart += codeTile_)
            {
                uint32_t copyCount = processNum - tileStart;
                if (copyCount > codeTile_)
                {
                    copyCount = codeTile_;
                }
                uint32_t nextStart = tileStart + codeTile_;
                if (nextStart < processNum)
                {
                    uint32_t nextCopy = processNum - nextStart;
                    if (nextCopy > codeTile_)
                    {
                        nextCopy = codeTile_;
                    }
                    IssueSingleChunkLoads(baseOffset, precomputedOffset, nextStart, nextCopy);
                }
                ComputePipelinedSingleChunkTile(queryIdx, listIdx, actualNum, tileStart, copyCount, addScalar,
                                                coeffLocal);
            }
        }
        else
        {
            for (uint32_t tileStart = 0; tileStart < processNum; tileStart += codeTile_)
            {
                uint32_t copyCount = processNum - tileStart;
                if (copyCount > codeTile_)
                {
                    copyCount = codeTile_;
                }
                ComputeLookupTile(queryIdx, listIdx, actualNum, baseOffset, precomputedOffset, tileStart, copyCount,
                                  addScalar, coeffLocal);
            }
        }
        if (compactTopk_ != 0)
        {
            EmitCompactBucket(queryIdx, listIdx, actualNum);
        }
        lutQue_.FreeTensor(coeffLocal);
    }

    __aicore__ inline void IssueSingleChunkLoads(uint64_t baseOffset, uint64_t precomputedOffset, uint32_t tileStart,
                                                 uint32_t copyCount)
    {
        uint32_t codeElemCount = copyCount * lowDim_;
        auto codeLocal = codeQue_.AllocTensor<uint8_t>();
        DataCopyPadExtParams<uint8_t> padParams{true, 0, static_cast<uint8_t>((32 - codeElemCount % 32) % 32), 0};
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(codeElemCount * sizeof(uint8_t)), 0, 0, 0};
        DataCopyPad(codeLocal, codeGm_[baseOffset + static_cast<uint64_t>(tileStart) * lowDim_], copyParams, padParams);
        codeQue_.EnQue(codeLocal);

        auto precomputedLocal = precomputedQue_.AllocTensor<float>();
        DataCopy(precomputedLocal, precomputedGm_[precomputedOffset + tileStart], copyCount);
        precomputedQue_.EnQue(precomputedLocal);
    }

    __aicore__ inline void ComputePipelinedSingleChunkTile(uint32_t queryIdx, uint32_t listIdx, uint32_t actualNum,
                                                           uint32_t tileStart, uint32_t copyCount, float addScalar,
                                                           LocalTensor<half> &coeffLocal)
    {
        auto sumLocal = sumQue_.AllocTensor<float>();
        auto codeLocal = codeQue_.DeQue<uint8_t>();
        auto codeHalfLocal = codeHalfQue_.AllocTensor<half>();
        Cast(codeHalfLocal, codeLocal, RoundMode::CAST_NONE, copyCount * lowDim_);
        codeQue_.FreeTensor(codeLocal);
        PipeBarrier<PIPE_V>();

        ComputeNoUnswizzleDot(codeHalfLocal, coeffLocal, copyCount, 0, lowDim_, sumLocal);
        codeHalfQue_.FreeTensor(codeHalfLocal);

        auto precomputedLocal = precomputedQue_.DeQue<float>();
        Add(sumLocal, sumLocal, precomputedLocal, copyCount);
        Adds(sumLocal, sumLocal, addScalar, copyCount);
        precomputedQue_.FreeTensor(precomputedLocal);
        PipeBarrier<PIPE_V>();

        WriteLookupDistanceAndMin(queryIdx, listIdx, actualNum, tileStart, copyCount, sumLocal);
        sumQue_.FreeTensor(sumLocal);
    }

    __aicore__ inline void ComputeNoUnswizzleDot(LocalTensor<half> &codeHalfLocal, LocalTensor<half> &coeffLocal,
                                                 uint32_t copyCount, uint32_t chunkStart, uint32_t chunkDim,
                                                 LocalTensor<float> &chunkSum)
    {
        auto accLocal = accUb_.Get<half>();
        const uint8_t numBlocks = static_cast<uint8_t>(copyCount / CODE_STORAGE_ALIGN);
        const uint8_t srcRepStride = static_cast<uint8_t>(chunkDim);
        const uint32_t colBlocks = chunkDim / CODE_STORAGE_ALIGN;
        const uint32_t cbBase = chunkStart / CODE_STORAGE_ALIGN;

        LocalTensor<half> cVec0 = coeffLocal[cbBase * HALF_VECTOR_ELEMS];
        Mul(accLocal[0], codeHalfLocal[0], cVec0, HALF_VECTOR_ELEMS, numBlocks, {1, 1, 1, 16, srcRepStride, 0});
        Mul(accLocal[HALF_VECTOR_ELEMS], codeHalfLocal[HALF_VECTOR_ELEMS], cVec0, HALF_VECTOR_ELEMS, numBlocks,
            {1, 1, 1, 16, srcRepStride, 0});
        for (uint32_t cb = 1; cb < colBlocks; ++cb)
        {
            const uint32_t cOff = cb * 256;
            LocalTensor<half> cVec = coeffLocal[(cbBase + cb) * HALF_VECTOR_ELEMS];
            Mul(codeHalfLocal[cOff], codeHalfLocal[cOff], cVec, HALF_VECTOR_ELEMS, numBlocks,
                {1, 1, 1, srcRepStride, srcRepStride, 0});
            Mul(codeHalfLocal[cOff + HALF_VECTOR_ELEMS], codeHalfLocal[cOff + HALF_VECTOR_ELEMS], cVec,
                HALF_VECTOR_ELEMS, numBlocks, {1, 1, 1, srcRepStride, srcRepStride, 0});
        }
        PipeBarrier<PIPE_V>();

        if (colBlocks == 4)
        {
            Add(accLocal[0], accLocal[0], codeHalfLocal[256], HALF_VECTOR_ELEMS, numBlocks,
                {1, 1, 1, 16, 16, srcRepStride});
            Add(accLocal[HALF_VECTOR_ELEMS], accLocal[HALF_VECTOR_ELEMS], codeHalfLocal[384], HALF_VECTOR_ELEMS,
                numBlocks, {1, 1, 1, 16, 16, srcRepStride});
            Add(codeHalfLocal[512], codeHalfLocal[512], codeHalfLocal[768], HALF_VECTOR_ELEMS, numBlocks,
                {1, 1, 1, srcRepStride, srcRepStride, srcRepStride});
            Add(codeHalfLocal[640], codeHalfLocal[640], codeHalfLocal[896], HALF_VECTOR_ELEMS, numBlocks,
                {1, 1, 1, srcRepStride, srcRepStride, srcRepStride});
            PipeBarrier<PIPE_V>();
            Add(accLocal[0], accLocal[0], codeHalfLocal[512], HALF_VECTOR_ELEMS, numBlocks,
                {1, 1, 1, 16, 16, srcRepStride});
            Add(accLocal[HALF_VECTOR_ELEMS], accLocal[HALF_VECTOR_ELEMS], codeHalfLocal[640], HALF_VECTOR_ELEMS,
                numBlocks, {1, 1, 1, 16, 16, srcRepStride});
            PipeBarrier<PIPE_V>();
        }
        else
        {
            for (uint32_t cb = 1; cb < colBlocks; ++cb)
            {
                const uint32_t cOff = cb * 256;
                Add(accLocal[0], accLocal[0], codeHalfLocal[cOff], HALF_VECTOR_ELEMS, numBlocks,
                    {1, 1, 1, 16, 16, srcRepStride});
                Add(accLocal[HALF_VECTOR_ELEMS], accLocal[HALF_VECTOR_ELEMS], codeHalfLocal[cOff + HALF_VECTOR_ELEMS],
                    HALF_VECTOR_ELEMS, numBlocks, {1, 1, 1, 16, 16, srcRepStride});
                PipeBarrier<PIPE_V>();
            }
        }

        auto sumHalfLocal = outputQue_.AllocTensor<half>();
        BlockReduceSum<half>(sumHalfLocal, accLocal, static_cast<int32_t>(copyCount / 8), HALF_VECTOR_ELEMS, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Cast(chunkSum, sumHalfLocal, RoundMode::CAST_NONE, copyCount);
        PipeBarrier<PIPE_V>();
        outputQue_.FreeTensor(sumHalfLocal);
    }

    __aicore__ inline void ComputeLookupTile(uint32_t queryIdx, uint32_t listIdx, uint32_t actualNum,
                                             uint64_t baseOffset, uint64_t precomputedOffset, uint32_t tileStart,
                                             uint32_t copyCount, float addScalar, LocalTensor<half> &coeffLocal)
    {
        auto sumLocal = sumQue_.AllocTensor<float>();
        uint32_t chunkCount = (lowDim_ + LOOKUP_CHUNK_DIM - 1) / LOOKUP_CHUNK_DIM;
        for (uint32_t chunk = 0; chunk < chunkCount; ++chunk)
        {
            uint32_t chunkStart = chunk * LOOKUP_CHUNK_DIM;
            uint32_t chunkDim = lowDim_ - chunkStart;
            if (chunkDim > LOOKUP_CHUNK_DIM)
            {
                chunkDim = LOOKUP_CHUNK_DIM;
            }
            LocalTensor<float> chunkSum = chunk == 0 ? sumLocal : sumLocal[codeTile_];
            ComputeLookupChunk(baseOffset, tileStart, copyCount, chunkStart, chunkDim, coeffLocal, chunkSum);
            if (chunk != 0)
            {
                Add(sumLocal, sumLocal, chunkSum, copyCount);
                PipeBarrier<PIPE_V>();
            }
        }

        auto precomputedLocal = precomputedQue_.AllocTensor<float>();
        DataCopy(precomputedLocal, precomputedGm_[precomputedOffset + tileStart], copyCount);
        precomputedQue_.EnQue(precomputedLocal);
        precomputedLocal = precomputedQue_.DeQue<float>();
        Add(sumLocal, sumLocal, precomputedLocal, copyCount);
        Adds(sumLocal, sumLocal, addScalar, copyCount);
        PipeBarrier<PIPE_V>();

        WriteLookupDistanceAndMin(queryIdx, listIdx, actualNum, tileStart, copyCount, sumLocal);

        precomputedQue_.FreeTensor(precomputedLocal);
        sumQue_.FreeTensor(sumLocal);
    }

    __aicore__ inline void ComputeLookupChunk(uint64_t baseOffset, uint32_t tileStart, uint32_t copyCount,
                                              uint32_t chunkStart, uint32_t chunkDim, LocalTensor<half> &coeffLocal,
                                              LocalTensor<float> &chunkSum)
    {
        uint32_t codeElemCount = copyCount * chunkDim;
        auto codeLocal = codeQue_.AllocTensor<uint8_t>();
        DataCopyPadExtParams<uint8_t> padParams{true, 0, static_cast<uint8_t>((32 - codeElemCount % 32) % 32), 0};
        if (lowDim_ <= LOOKUP_CHUNK_DIM)
        {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(codeElemCount * sizeof(uint8_t)), 0, 0, 0};
            DataCopyPad(codeLocal, codeGm_[baseOffset + static_cast<uint64_t>(tileStart) * lowDim_], copyParams,
                        padParams);
        }
        else
        {
            uint64_t sourceOffset =
                baseOffset + static_cast<uint64_t>(tileStart) * lowDim_ + chunkStart * CODE_STORAGE_ALIGN;
            DataCopyExtParams copyParams{static_cast<uint16_t>(copyCount / CODE_STORAGE_ALIGN),
                                         chunkDim * CODE_STORAGE_ALIGN, (lowDim_ - chunkDim) * CODE_STORAGE_ALIGN, 0,
                                         0};
            DataCopyPadExtParams<uint8_t> chunkPadParams{false, 0, 0, 0};
            DataCopyPad(codeLocal, codeGm_[sourceOffset], copyParams, chunkPadParams);
        }
        codeQue_.EnQue(codeLocal);

        codeLocal = codeQue_.DeQue<uint8_t>();
        auto codeHalfLocal = codeHalfQue_.AllocTensor<half>();
        Cast(codeHalfLocal, codeLocal, RoundMode::CAST_NONE, codeElemCount);
        codeQue_.FreeTensor(codeLocal);
        PipeBarrier<PIPE_V>();

        ComputeNoUnswizzleDot(codeHalfLocal, coeffLocal, copyCount, chunkStart, chunkDim, chunkSum);
        codeHalfQue_.FreeTensor(codeHalfLocal);
    }

    __aicore__ inline void WriteLookupDistanceAndMin(uint32_t queryIdx, uint32_t listIdx, uint32_t actualNum,
                                                     uint32_t tileStart, uint32_t copyCount,
                                                     LocalTensor<float> &sumLocal)
    {
        auto outputLocal = outputQue_.AllocTensor<half>();
        uint32_t validCount = 0;
        if (actualNum > tileStart)
        {
            validCount = actualNum - tileStart;
            if (validCount > copyCount)
            {
                validCount = copyCount;
            }
        }
        Cast(outputLocal, sumLocal, RoundMode::CAST_NONE, copyCount);
        PipeBarrier<PIPE_V>();
        if (useMask_ != 0)
        {
            ApplyMask(queryIdx, listIdx, tileStart, copyCount, outputLocal);
        }
        if (compactTopk_ != 0)
        {
            if (validCount < DEFAULT_CODE_TILE_ELEMS)
            {
                if (copyCount < DEFAULT_CODE_TILE_ELEMS)
                {
                    Duplicate(outputLocal[copyCount], static_cast<half>(DEFAULT_DISTANCE),
                              DEFAULT_CODE_TILE_ELEMS - copyCount);
                    PipeBarrier<PIPE_V>();
                }
                if (validCount < copyCount)
                {
                    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    for (uint32_t i = validCount; i < copyCount; ++i)
                    {
                        outputLocal.SetValue(i, static_cast<half>(DEFAULT_DISTANCE));
                    }
                    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                }
            }
            AccumulateCompactTile(tileStart, outputLocal);
            outputQue_.FreeTensor(outputLocal);
            return;
        }
        if (validCount < copyCount)
        {
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            for (uint32_t i = validCount; i < copyCount; ++i)
            {
                outputLocal.SetValue(i, static_cast<half>(DEFAULT_DISTANCE));
            }
        }
        outputQue_.EnQue(outputLocal);

        outputLocal = outputQue_.DeQue<half>();
        DataCopy(distanceGm_[(static_cast<uint64_t>(queryIdx) * handleBatch_ + listIdx) * codeNum_ + tileStart],
                 outputLocal, copyCount);
        WriteLookupMin(queryIdx, listIdx, tileStart, copyCount, outputLocal);
        outputQue_.FreeTensor(outputLocal);
    }

    __aicore__ inline void AccumulateCompactTile(uint32_t tileStart, LocalTensor<half> &outputLocal)
    {
        auto idxBase = idxBaseUb_.Get<uint32_t>();
        auto idxCur = idxCurUb_.Get<uint32_t>();
        auto sortA = sortBufAUb_.Get<half>();
        auto sortB = sortBufBUb_.Get<half>();
        auto bucketTopK = bucketTopKUb_.Get<half>();

        Adds(idxCur.ReinterpretCast<int32_t>(), idxBase.ReinterpretCast<int32_t>(), static_cast<int32_t>(tileStart),
             DEFAULT_CODE_TILE_ELEMS);
        Muls(outputLocal, outputLocal, static_cast<half>(-1.0f), DEFAULT_CODE_TILE_ELEMS);
        PipeBarrier<PIPE_V>();

        Sort32<half>(sortA, outputLocal, idxCur, DEFAULT_CODE_TILE_ELEMS / 32);
        PipeBarrier<PIPE_V>();

        uint16_t cnt32[4] = {32, 32, 32, 32};
        uint32_t out32[4] = {0, 0, 0, 0};
        for (uint32_t g = 0; g < 4; ++g)
        {
            MrgSortSrcList<half> list4(sortA[(g * 4 + 0) * 128], sortA[(g * 4 + 1) * 128], sortA[(g * 4 + 2) * 128],
                                       sortA[(g * 4 + 3) * 128]);
            MrgSort<half, false>(sortB[g * 512], list4, cnt32, out32, 0xF, 1);
        }
        PipeBarrier<PIPE_V>();

        MrgSortSrcList<half> list128(sortB[0], sortB[512], sortB[1024], sortB[1536]);
        uint16_t cnt128[4] = {COMPACT_TOPK_K, COMPACT_TOPK_K, COMPACT_TOPK_K, COMPACT_TOPK_K};
        uint32_t out128[4] = {0, 0, 0, 0};
        MrgSort<half, false>(sortA, list128, cnt128, out128, 0xF, 1);
        PipeBarrier<PIPE_V>();

        constexpr uint32_t topKHalves = COMPACT_TOPK_K * COMPACT_PROPOSAL_HALVES;
        if (tileStart == 0)
        {
            DataCopy(bucketTopK, sortA, topKHalves);
            PipeBarrier<PIPE_V>();
        }
        else
        {
            MrgSortSrcList<half> list2(bucketTopK, sortA, bucketTopK, sortA);
            uint16_t cnt2[4] = {COMPACT_TOPK_K, COMPACT_TOPK_K, 0, 0};
            uint32_t out2[4] = {0, 0, 0, 0};
            MrgSort<half, false>(sortB, list2, cnt2, out2, 0x3, 1);
            PipeBarrier<PIPE_V>();
            DataCopy(bucketTopK, sortB, topKHalves);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void EmitCompactBucket(uint32_t queryIdx, uint32_t listIdx, uint32_t actualNum)
    {
        auto topDistLocal = outputQue_.AllocTensor<half>();
        auto topIdxLocal = topIdxOutQue_.AllocTensor<uint32_t>();
        if (actualNum == 0)
        {
            Duplicate(topDistLocal, static_cast<half>(DEFAULT_DISTANCE), COMPACT_TOPK_K);
            Duplicate(topIdxLocal, static_cast<uint32_t>(0), COMPACT_TOPK_K);
            PipeBarrier<PIPE_V>();
        }
        else
        {
            auto bucketTopK = bucketTopKUb_.Get<half>();
            Extract<half>(topDistLocal, topIdxLocal, bucketTopK, COMPACT_TOPK_K / 32);
            PipeBarrier<PIPE_V>();
            Muls(topDistLocal, topDistLocal, static_cast<half>(-1.0f), COMPACT_TOPK_K);
            PipeBarrier<PIPE_V>();
        }
        outputQue_.EnQue(topDistLocal);
        topIdxOutQue_.EnQue(topIdxLocal);
        topDistLocal = outputQue_.DeQue<half>();
        topIdxLocal = topIdxOutQue_.DeQue<uint32_t>();
        const uint64_t metaIdx = static_cast<uint64_t>(queryIdx) * handleBatch_ + listIdx;
        DataCopy(distanceGm_[metaIdx * COMPACT_TOPK_K], topDistLocal, COMPACT_TOPK_K);
        DataCopy(minDistanceGm_[metaIdx * (COMPACT_TOPK_K * 2)], topIdxLocal.ReinterpretCast<half>(),
                 COMPACT_TOPK_K * 2);
        outputQue_.FreeTensor(topDistLocal);
        topIdxOutQue_.FreeTensor(topIdxLocal);
    }

    __aicore__ inline void ApplyMask(uint32_t queryIdx, uint32_t listIdx, uint32_t tileStart, uint32_t copyCount,
                                     LocalTensor<half> &outputLocal)
    {
        auto maskLocal = maskQue_.AllocTensor<uint8_t>();
        uint64_t metaIdx = static_cast<uint64_t>(queryIdx) * handleBatch_ + listIdx;
        uint64_t maskOffset = metaIdx * (codeNum_ / MASK_BITS_PER_BYTE) + tileStart / MASK_BITS_PER_BYTE;
        // Select consumes consecutive mask bits, including across vector repeats.
        uint32_t maskBytes = copyCount / MASK_BITS_PER_BYTE;
        DataCopyExtParams copyParams{1, maskBytes, 0, 0, 0};
        DataCopyPadExtParams<uint8_t> padParams{
            true, 0, static_cast<uint8_t>((MASK_ALIGN_BYTES - maskBytes % MASK_ALIGN_BYTES) % MASK_ALIGN_BYTES), 0};
        DataCopyPad(maskLocal, maskGm_[maskOffset], copyParams, padParams);
        maskQue_.EnQue(maskLocal);
        maskLocal = maskQue_.DeQue<uint8_t>();

        Select(outputLocal, maskLocal, outputLocal, static_cast<half>(DEFAULT_DISTANCE),
               SELMODE::VSEL_TENSOR_SCALAR_MODE, copyCount);
        PipeBarrier<PIPE_V>();
        maskQue_.FreeTensor(maskLocal);
    }

    __aicore__ inline void WriteLookupMin(uint32_t queryIdx, uint32_t listIdx, uint32_t tileStart, uint32_t copyCount,
                                          LocalTensor<half> &outputLocal)
    {
        auto minLocal = minQue_.AllocTensor<half>();
        Duplicate(minLocal, static_cast<half>(0.0f), (FAST_CODE_TILE_ELEMS / BURST_LEN + 1) * 2);
        constexpr uint32_t srcRepStride = BURST_LEN * sizeof(half) / 32;
        uint32_t fullSegs = copyCount / BURST_LEN;
        if (fullSegs != 0)
        {
            WholeReduceMin(minLocal, outputLocal, BURST_LEN, fullSegs, 1, 1, srcRepStride);
        }
        if (copyCount % BURST_LEN != 0)
        {
            uint32_t tailOffset = fullSegs * BURST_LEN;
            WholeReduceMin(minLocal[fullSegs * 2], outputLocal[tailOffset], copyCount % BURST_LEN, 1, 1, 1,
                           srcRepStride);
            ++fullSegs;
        }
        minQue_.EnQue(minLocal);

        minLocal = minQue_.DeQue<half>();
        uint64_t minOffset =
            (static_cast<uint64_t>(queryIdx) * handleBatch_ + listIdx) * minResultSize_ + (tileStart / BURST_LEN) * 2;
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(fullSegs * 2 * sizeof(half)), 0, 0, 0};
        DataCopyPad(minDistanceGm_[minOffset], minLocal, copyParams);
        minQue_.FreeTensor(minLocal);
    }

    __aicore__ inline void LoadStaticParams()
    {
        auto diffLocal = diffUb_.Get<half>();
        auto minLocal = minUb_.Get<half>();
        DataCopy(diffLocal, diffGm_, lowDim_);
        if (useMask_ != 0)
        {
            DataCopy(minLocal, minGm_[lowDim_], lowDim_);
        }
        else
        {
            DataCopy(minLocal, minGm_, lowDim_);
        }
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (uint32_t lowIdx = 0; lowIdx < lowDim_; ++lowIdx)
        {
            float diff = static_cast<float>(diffLocal.GetValue(lowIdx));
            float minVal = static_cast<float>(minLocal.GetValue(lowIdx));
            cachedTermF_[lowIdx] = 0.5f * diff + 255.0f * minVal;
            cachedCoeffDiffF_[lowIdx] = diff;
        }
    }

    __aicore__ inline float PrecomputeQuery(uint32_t queryIdx, uint32_t listIdx, float *coeffs)
    {
        if (queryIdx != lastQueryIdx_)
        {
            float queryL2 = 0.0f;
            if (dim_ <= MAX_DIM_UB)
            {
                auto queryLocal = queryUb_.Get<half>();
                DataCopy(queryLocal, queryGm_[static_cast<uint64_t>(queryIdx) * dim_], dim_);
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
                for (uint32_t dimIdx = 0; dimIdx < dim_; ++dimIdx)
                {
                    float q = static_cast<float>(queryLocal.GetValue(dimIdx));
                    queryL2 += q * q;
                }
            }
            else
            {
                for (uint32_t dimIdx = 0; dimIdx < dim_; ++dimIdx)
                {
                    float q = static_cast<float>(queryGm_.GetValue(static_cast<uint64_t>(queryIdx) * dim_ + dimIdx));
                    queryL2 += q * q;
                }
            }
            cachedQueryL2_ = queryL2;
            lastQueryIdx_ = queryIdx;
        }
        uint64_t metaIdx = static_cast<uint64_t>(queryIdx) * handleBatch_ + listIdx;
        uint64_t codebookOffset = codebookOffsetGm_.GetValue(metaIdx);
        auto projLocal = projUb_.Get<half>();
        if (useProjection_ != 0)
        {
            DataCopy(projLocal,
                     codebookGm_[static_cast<uint64_t>(queryIdx) * projectionStride_ + codebookOffset * lowDim_],
                     lowDim_);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        }
        float addScalar = cachedQueryL2_;
        for (uint32_t lowIdx = 0; lowIdx < lowDim_; ++lowIdx)
        {
            float queryLow = useProjection_ != 0 ? static_cast<float>(projLocal.GetValue(lowIdx))
                                                 : ProjectQuery(queryIdx, codebookOffset, lowIdx);
            float cq = COEFF * queryLow;
            addScalar += cq * cachedTermF_[lowIdx];
            coeffs[lowIdx] = cq * cachedCoeffDiffF_[lowIdx];
        }
        return addScalar;
    }

    // Compatibility fallback for the 310P shaped codebook. A2/A3 supplies the
    // precomputed 2D projection and does not execute this scalar path.
    __aicore__ inline float ProjectQuery(uint32_t queryIdx, uint64_t codebookOffset, uint32_t lowIdx)
    {
        float value = 0.0f;
        uint32_t lowBlock = lowIdx / 16;
        uint32_t lowInner = lowIdx % 16;
        for (uint32_t dimIdx = 0; dimIdx < dim_; ++dimIdx)
        {
            uint32_t dimBlock = dimIdx / 16;
            uint32_t dimInner = dimIdx % 16;
            uint64_t codebookIndex =
                (((codebookOffset * lowDimBlocks_ + lowBlock) * dimBlocks_ + dimBlock) * 16 + lowInner) * 16 + dimInner;
            value += static_cast<float>(queryGm_.GetValue(static_cast<uint64_t>(queryIdx) * dim_ + dimIdx)) *
                     static_cast<float>(codebookGm_.GetValue(codebookIndex));
        }
        return value;
    }

    __aicore__ inline void SetReadyFlag(uint32_t queryIdx, uint32_t flagIdx)
    {
        auto flagLocal = flagQue_.AllocTensor<uint16_t>();
        Duplicate(flagLocal, static_cast<uint16_t>(0), FLAG_SIZE);
        flagLocal.SetValue(0, static_cast<uint16_t>(1));
        flagQue_.EnQue(flagLocal);

        flagLocal = flagQue_.DeQue<uint16_t>();
        const uint64_t flagOffset = (static_cast<uint64_t>(queryIdx) * flagCoreNum_ + flagIdx) * FLAG_SIZE;
        DataCopy(flagGm_[flagOffset], flagLocal, FLAG_SIZE);
        flagQue_.FreeTensor(flagLocal);
    }

   private:
    GlobalTensor<half> queryGm_;
    GlobalTensor<half> codebookGm_;
    GlobalTensor<uint8_t> codeGm_;
    GlobalTensor<uint8_t> maskGm_;
    GlobalTensor<float> precomputedGm_;
    GlobalTensor<half> diffGm_;
    GlobalTensor<half> minGm_;
    GlobalTensor<uint32_t> actualNumGm_;
    GlobalTensor<uint64_t> codebookOffsetGm_;
    GlobalTensor<uint64_t> baseOffsetGm_;
    GlobalTensor<uint64_t> precomputedOffsetGm_;
    GlobalTensor<half> distanceGm_;
    GlobalTensor<half> minDistanceGm_;
    GlobalTensor<uint16_t> flagGm_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> maskQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> lutQue_;
    TQue<QuePosition::VECIN, DATA_BUFFER_NUM> codeQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> codeHalfQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> sumQue_;
    TQue<QuePosition::VECIN, DATA_BUFFER_NUM> precomputedQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> minQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> flagQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> topIdxOutQue_;
    TBuf<TPosition::VECCALC> diffUb_;
    TBuf<TPosition::VECCALC> minUb_;
    TBuf<TPosition::VECCALC> projUb_;
    TBuf<TPosition::VECCALC> queryUb_;
    TBuf<TPosition::VECCALC> idxBaseUb_;
    TBuf<TPosition::VECCALC> idxCurUb_;
    TBuf<TPosition::VECCALC> sortBufAUb_;
    TBuf<TPosition::VECCALC> sortBufBUb_;
    TBuf<TPosition::VECCALC> bucketTopKUb_;
    TBuf<TPosition::VECCALC> accUb_;

    uint32_t coreId_ = 0;
    uint32_t queryNum_ = 0;
    uint32_t handleBatch_ = 0;
    uint32_t minResultSize_ = 0;
    uint32_t dim_ = 0;
    uint32_t lowDim_ = 0;
    uint32_t codeNum_ = 0;
    uint32_t useMask_ = 0;
    uint32_t useProjection_ = 0;
    uint32_t projectionStride_ = 0;
    uint32_t dimBlocks_ = 0;
    uint32_t lowDimBlocks_ = 0;
    uint32_t blockNum_ = 0;
    uint32_t flagCoreNum_ = 0;
    uint32_t codeTile_ = DEFAULT_CODE_TILE_ELEMS;
    uint32_t lastQueryIdx_ = 0xFFFFFFFFU;
    float cachedQueryL2_ = 0.0f;
    float cachedTermF_[MAX_LOW_DIM];
    float cachedCoeffDiffF_[MAX_LOW_DIM];
    uint32_t compactTopk_ = 0;
};
}  // namespace IVFSP
}  // namespace IndexOps

#endif  // DISTANCE_IVFSP_L2_MINS_COMMON_H
