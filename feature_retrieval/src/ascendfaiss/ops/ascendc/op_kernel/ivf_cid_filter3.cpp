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

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

namespace
{
constexpr uint32_t MAX_TILE_ELEMS = 4096;
constexpr uint32_t ID_BLOCKS = 4;
constexpr uint32_t MASK_SIZE = 64;
constexpr uint32_t BITS_PER_UINT16 = 16;
constexpr uint32_t CID_MASK_COMBINATIONS = 1U << ID_BLOCKS;
constexpr uint32_t VECTOR_ALIGN_ELEMS = 128;
constexpr uint32_t TS_FILTER_SLOTS = 8;
}  // namespace

namespace IndexOps
{
class IvfCidFilter3
{
   public:
    __aicore__ inline IvfCidFilter3() = default;

    __aicore__ inline void Init(GM_ADDR cidIdx, GM_ADDR cidVal, GM_ADDR ts, GM_ADDR offset, GM_ADDR actualNum,
                                GM_ADDR cidMask, GM_ADDR tsFilter, GM_ADDR andData, GM_ADDR mulData, GM_ADDR result,
                                GM_ADDR flag, const IvfCidFilter3TilingData *tiling, TPipe *pipe)
    {
        coreId_ = GetBlockIdx();
        handleBatch_ = tiling->handleBatch;
        resultStride_ = tiling->resultStride;
        codeNum_ = tiling->codeNum;
        queryNum_ = tiling->queryNum;
        listsPerQuery_ = tiling->listsPerQuery;
        blockNum_ = tiling->blockNum;
        cidIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(cidIdx));
        cidValGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(cidVal));
        tsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ts));
        offsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(offset));
        actualNumGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(actualNum));
        cidMaskGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(cidMask));
        tsFilterGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(tsFilter));
        resultGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(result));
        // The A2/A3 host launches CID filtering and masked L2 on the same stream. Masked L2 is
        // therefore ordered after this write and the host intentionally does not consume the
        // legacy 310P flag output.
        (void)flag;
        // Retain the 310P operator ABI. The A2/A3 LUT implementation derives
        // the combined CID mask directly and does not consume these helper tensors.
        (void)andData;
        (void)mulData;
        pipe->InitBuffer(idxBuf_, MAX_TILE_ELEMS * sizeof(uint8_t));
        pipe->InitBuffer(valBuf_, MAX_TILE_ELEMS * sizeof(int32_t));
        pipe->InitBuffer(selectedMaskBuf_, MAX_TILE_ELEMS * sizeof(int32_t));
        pipe->InitBuffer(tsBuf_, MAX_TILE_ELEMS * sizeof(int32_t));
        pipe->InitBuffer(cidMaskLutBuf_, CID_MASK_COMBINATIONS * sizeof(int32_t));
        pipe->InitBuffer(idxHalfBuf_, MAX_TILE_ELEMS * sizeof(half));
        pipe->InitBuffer(idxIntBuf_, MAX_TILE_ELEMS * sizeof(int32_t));
        pipe->InitBuffer(predicateBuf_, 3 * MAX_TILE_ELEMS / 8 * sizeof(uint8_t));
    }

    __aicore__ inline void Process()
    {
        if (coreId_ >= blockNum_)
        {
            return;
        }
        auto cidMaskLutLocal = cidMaskLutBuf_.Get<int32_t>();
        SetFlag<HardEvent::MTE3_V>(0);
        SetFlag<HardEvent::V_MTE2>(0);
        if (queryNum_ == 1)
        {
            ProcessSingleQuery(cidMaskLutLocal);
        }
        else
        {
            ProcessBatch(cidMaskLutLocal);
        }
        WaitFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
    }

   private:
    __aicore__ inline void ProcessSingleQuery(LocalTensor<int32_t> &cidMaskLutLocal)
    {
        BuildCidMaskLut(0, cidMaskLutLocal);
        for (uint32_t listIdx = coreId_; listIdx < handleBatch_; listIdx += blockNum_)
        {
            ProcessList(listIdx, 0, cidMaskLutLocal);
        }
    }

    __aicore__ inline void ProcessBatch(LocalTensor<int32_t> &cidMaskLutLocal)
    {
        if (queryNum_ < 16)
        {
            uint32_t cachedQueryIdx = queryNum_;
            for (uint32_t listIdx = coreId_; listIdx < handleBatch_; listIdx += blockNum_)
            {
                uint32_t queryIdx = listIdx / listsPerQuery_;
                if (queryIdx != cachedQueryIdx)
                {
                    BuildCidMaskLut(queryIdx, cidMaskLutLocal);
                    cachedQueryIdx = queryIdx;
                }
                ProcessList(listIdx, queryIdx, cidMaskLutLocal);
            }
            return;
        }
        uint32_t coresPerQuery = blockNum_ < 16 ? blockNum_ : 16;
        uint32_t queryGroups = blockNum_ / coresPerQuery;
        uint32_t queryGroup = coreId_ / coresPerQuery;
        if (queryGroup >= queryGroups)
        {
            return;
        }
        uint32_t lane = coreId_ % coresPerQuery;
        for (uint32_t queryIdx = queryGroup; queryIdx < queryNum_; queryIdx += queryGroups)
        {
            BuildCidMaskLut(queryIdx, cidMaskLutLocal);
            for (uint32_t listIdx = lane; listIdx < listsPerQuery_; listIdx += coresPerQuery)
            {
                uint32_t flatListIdx = queryIdx * listsPerQuery_ + listIdx;
                ProcessList(flatListIdx, queryIdx, cidMaskLutLocal);
            }
        }
    }

    __aicore__ inline uint32_t GetAlignedPhysicalCount(uint32_t listIdx)
    {
        // The host stores roundUp(logical list size, 128), matching the padded
        // CID/timestamp storage. This is a physical count, not the logical tail.
        uint32_t alignedCount = actualNumGm_.GetValue(listIdx);
        if (alignedCount > codeNum_)
        {
            alignedCount = codeNum_;
        }
        return alignedCount / VECTOR_ALIGN_ELEMS * VECTOR_ALIGN_ELEMS;
    }

    __aicore__ inline void BuildCidMaskLut(uint32_t queryIdx, LocalTensor<int32_t> &cidMaskLutLocal)
    {
        uint64_t maskBase = static_cast<uint64_t>(queryIdx) * ID_BLOCKS * MASK_SIZE;
        DataCopy(cidMaskLutLocal, cidMaskGm_[maskBase], CID_MASK_COMBINATIONS);
        SetFlag<HardEvent::MTE2_V>(1);
        WaitFlag<HardEvent::MTE2_V>(1);
    }

    __aicore__ inline void ProcessList(uint32_t listIdx, uint32_t queryIdx, LocalTensor<int32_t> &cidMaskLutLocal)
    {
        uint32_t actualNum = GetAlignedPhysicalCount(listIdx);
        for (uint32_t tileStart = 0; tileStart < actualNum; tileStart += MAX_TILE_ELEMS)
        {
            uint32_t validCount = actualNum - tileStart;
            if (validCount > MAX_TILE_ELEMS)
            {
                validCount = MAX_TILE_ELEMS;
            }
            ProcessTile(listIdx, queryIdx, tileStart, validCount, cidMaskLutLocal);
        }
    }

    __aicore__ inline void ProcessTile(uint32_t listIdx, uint32_t queryIdx, uint32_t tileStart, uint32_t validCount,
                                       LocalTensor<int32_t> &cidMaskLutLocal)
    {
        auto predicateLocal = predicateBuf_.Get<uint8_t>();
        LocalTensor<uint16_t> outputLocal = predicateLocal.ReinterpretCast<uint16_t>();
        WaitFlag<HardEvent::MTE3_V>(0);
        ComputePredicates(listIdx, queryIdx, tileStart, validCount, cidMaskLutLocal, predicateLocal);

        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        uint64_t outputOffset = static_cast<uint64_t>(listIdx) * resultStride_ + tileStart / BITS_PER_UINT16;
        const uint32_t resultBytes = validCount / 8;
        if (resultBytes % 32 == 0)
        {
            DataCopy(resultGm_[outputOffset], outputLocal, validCount / BITS_PER_UINT16);
        }
        else
        {
            // Ordinary DataCopy rounds down non-aligned lengths and loses tail bits.
            DataCopyExtParams copyParams{1, resultBytes, 0, 0, 0};
            DataCopyPad(resultGm_[outputOffset], outputLocal, copyParams);
        }
        SetFlag<HardEvent::MTE3_V>(0);
    }

    __aicore__ inline void ComputePredicates(uint32_t listIdx, uint32_t queryIdx, uint32_t tileStart,
                                             uint32_t validCount, LocalTensor<int32_t> &cidMaskLutLocal,
                                             LocalTensor<uint8_t> &predicateLocal)
    {
        auto idxLocal = idxBuf_.Get<uint8_t>();
        auto valLocal = valBuf_.Get<int32_t>();
        auto tsLocal = tsBuf_.Get<int32_t>();
        uint64_t cidIdxBase = offsetGm_.GetValue(listIdx) + tileStart;
        uint64_t cidValBase = offsetGm_.GetValue(handleBatch_ + listIdx) + tileStart;
        uint64_t tsBase = offsetGm_.GetValue(handleBatch_ * 2 + listIdx) + tileStart;
        WaitFlag<HardEvent::V_MTE2>(0);
        DataCopy(idxLocal, cidIdxGm_[cidIdxBase], validCount);
        DataCopy(valLocal, cidValGm_[cidValBase], validCount);
        DataCopy(tsLocal, tsGm_[tsBase], validCount);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);

        auto idxHalfLocal = idxHalfBuf_.Get<half>();
        auto idxIntLocal = idxIntBuf_.Get<int32_t>();
        Cast(idxHalfLocal, idxLocal, RoundMode::CAST_NONE, validCount);
        PipeBarrier<PIPE_V>();
        Cast(idxIntLocal, idxHalfLocal, RoundMode::CAST_ROUND, validCount);
        PipeBarrier<PIPE_V>();
        // idx is a CID-block bit mask in [0, 15]. Gather takes byte offsets:
        // 16 int32 LUT entries occupy 64 bytes; offsets 0..60 remain in bounds.
        ShiftLeft(idxIntLocal, idxIntLocal, 2, validCount);
        PipeBarrier<PIPE_V>();
        auto selectedMaskLocal = selectedMaskBuf_.Get<int32_t>();
        Gather(selectedMaskLocal, cidMaskLutLocal, idxIntLocal.ReinterpretCast<uint32_t>(), static_cast<uint32_t>(0),
               validCount);
        PipeBarrier<PIPE_V>();

        LocalTensor<int16_t> valInt16 = valLocal.ReinterpretCast<int16_t>();
        LocalTensor<int16_t> selectedInt16 = selectedMaskLocal.ReinterpretCast<int16_t>();
        And(valInt16, valInt16, selectedInt16, validCount * 2);
        PipeBarrier<PIPE_V>();
        const uint64_t tsFilterOffset = static_cast<uint64_t>(queryIdx) * TS_FILTER_SLOTS;
        int32_t startTsFilter = tsFilterGm_.GetValue(tsFilterOffset);
        int32_t endTsFilter = tsFilterGm_.GetValue(tsFilterOffset + 1);
        LocalTensor<uint8_t> cidPredicate = predicateLocal;
        LocalTensor<uint8_t> startPredicate = predicateLocal[MAX_TILE_ELEMS / 8];
        LocalTensor<uint8_t> endPredicate = predicateLocal[MAX_TILE_ELEMS / 4];
        CompareScalar(cidPredicate, valLocal, static_cast<int32_t>(0), CMPMODE::EQ, validCount);
        Adds(tsLocal, tsLocal, startTsFilter, validCount);
        PipeBarrier<PIPE_V>();
        ShiftRight(idxIntLocal.ReinterpretCast<uint32_t>(), tsLocal.ReinterpretCast<uint32_t>(),
                   static_cast<uint32_t>(31), validCount);
        PipeBarrier<PIPE_V>();
        CompareScalar(startPredicate, idxIntLocal, static_cast<int32_t>(0), CMPMODE::EQ, validCount);
        Adds(tsLocal, tsLocal, endTsFilter - startTsFilter, validCount);
        PipeBarrier<PIPE_V>();
        ShiftRight(idxIntLocal.ReinterpretCast<uint32_t>(), tsLocal.ReinterpretCast<uint32_t>(),
                   static_cast<uint32_t>(31), validCount);
        PipeBarrier<PIPE_V>();
        CompareScalar(endPredicate, idxIntLocal, static_cast<int32_t>(1), CMPMODE::EQ, validCount);
        PipeBarrier<PIPE_V>();

        LocalTensor<int16_t> outputInt16 = cidPredicate.ReinterpretCast<int16_t>();
        LocalTensor<int16_t> startInt16 = startPredicate.ReinterpretCast<int16_t>();
        LocalTensor<int16_t> endInt16 = endPredicate.ReinterpretCast<int16_t>();
        Not(outputInt16, outputInt16, validCount / BITS_PER_UINT16);
        PipeBarrier<PIPE_V>();
        And(outputInt16, outputInt16, startInt16, validCount / 16);
        PipeBarrier<PIPE_V>();
        And(outputInt16, outputInt16, endInt16, validCount / 16);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(0);
    }

   private:
    GlobalTensor<uint8_t> cidIdxGm_;
    GlobalTensor<int32_t> cidValGm_;
    GlobalTensor<int32_t> tsGm_;
    GlobalTensor<uint64_t> offsetGm_;
    GlobalTensor<uint32_t> actualNumGm_;
    GlobalTensor<int32_t> cidMaskGm_;
    GlobalTensor<int32_t> tsFilterGm_;
    GlobalTensor<uint16_t> resultGm_;
    TBuf<TPosition::VECCALC> idxBuf_;
    TBuf<TPosition::VECCALC> valBuf_;
    TBuf<TPosition::VECCALC> selectedMaskBuf_;
    TBuf<TPosition::VECCALC> tsBuf_;
    TBuf<TPosition::VECCALC> cidMaskLutBuf_;
    TBuf<TPosition::VECCALC> idxHalfBuf_;
    TBuf<TPosition::VECCALC> idxIntBuf_;
    TBuf<TPosition::VECCALC> predicateBuf_;
    uint32_t coreId_ = 0;
    uint32_t handleBatch_ = 0;
    uint32_t resultStride_ = 0;
    uint32_t codeNum_ = 0;
    uint32_t queryNum_ = 0;
    uint32_t listsPerQuery_ = 0;
    uint32_t blockNum_ = 0;
};
}  // namespace IndexOps

extern "C" __global__ __aicore__ void ivf_cid_filter3(GM_ADDR cidIdx, GM_ADDR cidVal, GM_ADDR ts, GM_ADDR offset,
                                                      GM_ADDR actualNum, GM_ADDR cidMask, GM_ADDR tsFilter,
                                                      GM_ADDR andData, GM_ADDR mulData, GM_ADDR result, GM_ADDR flag,
                                                      GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    IndexOps::IvfCidFilter3 op;
    op.Init(cidIdx, cidVal, ts, offset, actualNum, cidMask, tsFilter, andData, mulData, result, flag, &tilingData,
            &pipe);
    op.Process();
}
