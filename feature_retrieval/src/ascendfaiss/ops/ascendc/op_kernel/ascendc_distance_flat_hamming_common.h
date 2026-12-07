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

#ifndef ASCENDC_DISTANCE_FLAT_HAMMING_COMMON_H
#define ASCENDC_DISTANCE_FLAT_HAMMING_COMMON_H

#include <type_traits>

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "op_kernel_common.h"

namespace IndexOps
{
using namespace AscendC;
using namespace matmul;

namespace Hamming
{
constexpr uint32_t BITS_PER_BYTE = 8;
constexpr uint32_t BURST_LEN = 128;
constexpr uint32_t BURST_RESULT_SIZE = 2;
constexpr uint32_t BURST_RESULT_ALIGN = 16;
constexpr uint32_t BURSTS_PER_RESULT_BLOCK = BURST_RESULT_ALIGN / BURST_RESULT_SIZE;
constexpr uint32_t CODES_PER_RESULT_BLOCK = BURST_LEN * BURSTS_PER_RESULT_BLOCK;
// AscendC data-copy alignment, shared with other IndexOps kernels.
constexpr uint32_t DATA_BLOCK_BYTES = DEFAULT_C0_SIZE;
constexpr uint32_t ACTUAL_CODE_NUM_INDEX = 0;
constexpr uint32_t SKIP_MASK_INDEX = 1;
constexpr uint32_t MASK_LOCAL_BYTES_PER_REPEAT = DATA_BLOCK_BYTES;
constexpr uint32_t MASK_LOCAL_BYTES_PER_RESULT_BLOCK = CODES_PER_RESULT_BLOCK / BURST_LEN * MASK_LOCAL_BYTES_PER_REPEAT;
constexpr uint32_t FLAG_SIZE = 16;
constexpr uint32_t PACKED_CODE_STAGE_ELEMENTS = 131072;
constexpr uint32_t MAX_PACKED_CODE_STAGE_ROWS = 256;
constexpr uint32_t UNPACK_TILE_ROWS = 64;
constexpr uint32_t UNPACK_TILE_ELEMENTS = 16384;
constexpr uint32_t VECTOR_ELEMENTS = 128;
}  // namespace Hamming

// maxDist contains summaries only for complete 128-code bursts. TopK must
// reduce a partial final burst from dist instead of reading its unwritten summary.
template <typename TilingData, bool PackedQuery, bool HasMask>
class AscendcDistanceFlatHammingKernel
{
   public:
    __aicore__ inline explicit AscendcDistanceFlatHammingKernel(const TilingData &tilingData)
        : queryNum(tilingData.queryNum),
          codeNum(tilingData.codeNum),
          dim(tilingData.dim),
          codeBytes(tilingData.codeBytes),
          shapedGroupRows(tilingData.shapedGroupRows),
          shapedChunkBytes(tilingData.shapedChunkBytes),
          maskRows(tilingData.maskRows),
          coreNum(tilingData.vecCoreNum),
          queryTile(tilingData.queryTile),
          codeTile(tilingData.codeTile),
          blockIdx(GetBlockIdx()),
          cubeTiling(tilingData.cubeTilingData)
    {
    }

    __aicore__ inline void Init(GM_ADDR queries, GM_ADDR shaped, GM_ADDR actualSize, GM_ADDR mask, GM_ADDR baseMask,
                                GM_ADDR dist, GM_ADDR maxDist, GM_ADDR flag)
    {
        if constexpr (PackedQuery)
        {
            queryPackedGM.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(queries), queryNum * codeBytes);
        }
        else
        {
            queryFloatGM.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(queries), queryNum * dim);
        }
        shapedGM.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(shaped), codeNum * codeBytes);
        distGM.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(dist), queryNum * codeNum);
        maxDistGM.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(maxDist),
                                  queryNum * (codeNum / Hamming::BURST_LEN) * Hamming::BURST_RESULT_SIZE);
        flagGM.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(flag), coreNum * Hamming::FLAG_SIZE);
        GM_ADDR userWorkspace = GetUserWorkspace(GetSysWorkSpacePtr());
        if (userWorkspace != nullptr)
        {
            uint32_t codeWorkspaceSize = codeTile * dim;
            uint32_t queryWorkspaceSize = queryNum * dim;
            // INT4 stores two elements per byte; FP16 uses one sizeof(MatmulInput) per element.
            uint32_t packing = PackedQuery ? 2U : 1U;
            uint32_t codeWorkspaceBytes = codeWorkspaceSize * sizeof(MatmulInput) / packing;
            uint32_t queryWorkspaceBytes = queryWorkspaceSize * sizeof(MatmulInput) / packing;
            uint32_t perCoreWorkspaceSize =
                codeWorkspaceBytes + queryWorkspaceBytes + queryTile * codeTile * sizeof(MatmulOutput);
            auto coreWorkspace = userWorkspace + blockIdx * perCoreWorkspaceSize;
            codeExpandedGM.SetGlobalBuffer(reinterpret_cast<__gm__ MatmulInput *>(coreWorkspace), codeWorkspaceSize);
            queryExpandedGM.SetGlobalBuffer(reinterpret_cast<__gm__ MatmulInput *>(coreWorkspace + codeWorkspaceBytes),
                                            queryWorkspaceSize);
            cubeOutGM.SetGlobalBuffer(
                reinterpret_cast<__gm__ MatmulOutput *>(coreWorkspace + codeWorkspaceBytes + queryWorkspaceBytes),
                queryTile * codeTile);
        }
        if constexpr (HasMask)
        {
            maskGM.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(mask));
            baseMaskGM.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(baseMask));
        }

        // Host actualSize[cores, 8]: word 0 is the valid code count; word 1 skips masks.
        actualCodeNum =
            Utils::Min(reinterpret_cast<__gm__ uint32_t *>(actualSize)[Hamming::ACTUAL_CODE_NUM_INDEX], codeNum);
        if constexpr (HasMask)
        {
            // The caller may omit both masks only when every database entry is eligible.
            skipMask = reinterpret_cast<__gm__ uint32_t *>(actualSize)[Hamming::SKIP_MASK_INDEX] != 0;
        }
        ComputeCoreRange();
        InitBuffers();
    }

    __aicore__ inline void Process()
    {
        REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), matmulObj);
        // vecCoreNum sizes the per-AIV workspace and flag output. Never alias another core
        // by clamping an invalid block index into its flag slot.
        if (blockIdx >= coreNum)
        {
            return;
        }
        if (codeCount == 0)
        {
            SetFlag();
            return;
        }

        matmulObj.Init(&cubeTiling);
        if constexpr (PackedQuery)
        {
            SetDeqScale(static_cast<half>(1.0));
        }
        auto ones = packedOnesBuf.Get<half>();
        Duplicate(ones, static_cast<half>(1), Hamming::VECTOR_ELEMENTS);
        Duplicate(ones[Hamming::VECTOR_ELEMENTS], static_cast<half>(-1), Hamming::VECTOR_ELEMENTS);
        PipeBarrier<PIPE_V>();
        if constexpr (PackedQuery)
        {
            PrepareQueries();
        }
        LocalTensor<uint8_t> packed = packedBuf.Get<uint8_t>();
        uint32_t codeLoopCount = Utils::DivUp(codeCount, codeTile);
        for (uint32_t codeLoop = 0; codeLoop < codeLoopCount; ++codeLoop)
        {
            uint32_t currentCodeOffset = codeOffset + codeLoop * codeTile;
            uint32_t currentCodeCount = Utils::Min(codeTile, codeOffset + codeCount - currentCodeOffset);
            if constexpr (PackedQuery)
            {
                ComputePackedCodeTile(currentCodeOffset, currentCodeCount, packed);
            }
            else
            {
                LocalTensor<half> expanded = expandedBuf.Get<half>();
                ComputeCodeTile(currentCodeOffset, currentCodeCount, packed, expanded);
            }
        }
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);

        // Unmasked tiles containing complete bursts produce summaries during ComputeBurstMax.
        // Masked scores and float tiles smaller than a burst need a separate reduction.
        if (HasMask || (!PackedQuery && codeTile < Hamming::BURST_LEN))
        {
            uint32_t queryLoopCount = Utils::DivUp(queryNum, queryTile);
            for (uint32_t queryLoop = 0; queryLoop < queryLoopCount; ++queryLoop)
            {
                uint32_t queryOffset = queryLoop * queryTile;
                uint32_t queryCount = Utils::Min(queryTile, queryNum - queryOffset);
                FinalizeBursts(queryOffset, queryCount);
            }
        }
        matmulObj.End();
        SetFlag();
    }

   private:
    using MatmulInput = std::conditional_t<PackedQuery, int4b_t, half>;
    using MatmulOutput = std::conditional_t<PackedQuery, int32_t, half>;
    using MatmulTypeA = MatmulType<TPosition::GM, CubeFormat::ND, MatmulInput>;
    using MatmulTypeB = MatmulType<TPosition::GM, CubeFormat::ND, MatmulInput, true>;
    using MatmulTypeC = MatmulType<TPosition::GM, CubeFormat::ND, MatmulOutput>;

    __aicore__ inline void ComputeCoreRange()
    {
        uint32_t rangeCodeNum = actualCodeNum;
        uint32_t taskCount = Utils::DivUp(rangeCodeNum, Hamming::CODES_PER_RESULT_BLOCK);
        uint32_t usedCoreCount = Utils::Min(taskCount, coreNum);
        if (usedCoreCount == 0 || blockIdx >= usedCoreCount)
        {
            codeOffset = 0;
            codeCount = 0;
            return;
        }

        uint32_t tasksPerCore = taskCount / usedCoreCount;
        uint32_t taskRemainder = taskCount % usedCoreCount;
        uint32_t firstTask = blockIdx * tasksPerCore + Utils::Min(blockIdx, taskRemainder);
        uint32_t currentTasks = tasksPerCore + (blockIdx < taskRemainder ? 1U : 0U);
        codeOffset = firstTask * Hamming::CODES_PER_RESULT_BLOCK;
        codeCount = Utils::Min(currentTasks * Hamming::CODES_PER_RESULT_BLOCK, rangeCodeNum - codeOffset);
    }

    __aicore__ inline void InitBuffers()
    {
        uint32_t maxTile = codeTile > queryTile ? codeTile : queryTile;
        uint32_t packedCodeStageRows =
            Utils::Min(Hamming::PACKED_CODE_STAGE_ELEMENTS / dim, Hamming::MAX_PACKED_CODE_STAGE_ROWS);
        uint32_t localTile = PackedQuery ? Utils::Min(codeTile, packedCodeStageRows) : maxTile;
        localTile = Utils::Max(localTile, queryTile);
        uint32_t packedCount = localTile * codeBytes;
        pipe.InitBuffer(packedBuf, packedCount * sizeof(uint8_t));
        if constexpr (PackedQuery)
        {
            uint32_t unpackRows = Hamming::UNPACK_TILE_ELEMENTS / dim;
            unpackRows = Utils::Min(unpackRows, Hamming::UNPACK_TILE_ROWS);
            unpackRows = Utils::Min(unpackRows, localTile);
            // Select expands one packed byte to all bits in the row, so its
            // destination has one element per vector dimension.
            pipe.InitBuffer(packedHalfBuf, unpackRows * dim * sizeof(half));
        }
        pipe.InitBuffer(packedOnesBuf, 2 * Hamming::VECTOR_ELEMENTS * sizeof(half));
        pipe.InitBuffer(expandedBuf, localTile * dim * sizeof(MatmulInput));
        uint32_t summaryElements =
            PackedQuery ? Hamming::CODES_PER_RESULT_BLOCK
                        : Utils::Max(Hamming::CODES_PER_RESULT_BLOCK, queryTile * Hamming::BURST_RESULT_ALIGN);
        pipe.InitBuffer(burstBuf, summaryElements * sizeof(half));
        pipe.InitBuffer(burstMaxBuf, Hamming::BURST_RESULT_ALIGN * sizeof(half));
        pipe.InitBuffer(flagBuf, Hamming::FLAG_SIZE * sizeof(uint16_t));
        if constexpr (HasMask)
        {
            pipe.InitBuffer(maskBuf, Hamming::MASK_LOCAL_BYTES_PER_RESULT_BLOCK * sizeof(uint8_t));
            pipe.InitBuffer(baseMaskBuf, Hamming::MASK_LOCAL_BYTES_PER_RESULT_BLOCK * sizeof(uint8_t));
        }
    }

    __aicore__ inline void LoadQueryPacked(LocalTensor<uint8_t> &packed, uint32_t queryOffset, uint32_t queryCount)
    {
        DataCopy(packed, queryPackedGM[queryOffset * codeBytes], queryCount * codeBytes);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    __aicore__ inline void UnpackToBipolar(const LocalTensor<uint8_t> &packed, uint32_t packedCount,
                                           LocalTensor<MatmulInput> &expanded)
    {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        auto ones = packedOnesBuf.Get<half>();
        const BinaryRepeatParams selectParams{1, 1, 1, 8, 0, 0};
        uint32_t rowCount = packedCount / codeBytes;
        uint32_t unpackRows = Utils::Min(Hamming::UNPACK_TILE_ELEMENTS / dim, Hamming::UNPACK_TILE_ROWS);
        for (uint32_t rowOffset = 0; rowOffset < rowCount; rowOffset += unpackRows)
        {
            uint32_t currentRows = Utils::Min(unpackRows, rowCount - rowOffset);
            uint32_t elementCount = currentRows * dim;
            LocalTensor<half> expandedHalf;
            if constexpr (PackedQuery)
            {
                expandedHalf = packedHalfBuf.Get<half>();
            }
            else
            {
                expandedHalf = expanded[rowOffset * dim];
            }
            Select(expandedHalf, packed[rowOffset * codeBytes], ones, ones[Hamming::VECTOR_ELEMENTS],
                   SELMODE::VSEL_TENSOR_TENSOR_MODE, static_cast<uint64_t>(Hamming::VECTOR_ELEMENTS),
                   static_cast<uint8_t>(elementCount / Hamming::VECTOR_ELEMENTS), selectParams);
            PipeBarrier<PIPE_V>();
            if constexpr (PackedQuery)
            {
                Cast(expanded[rowOffset * dim], expandedHalf, RoundMode::CAST_ROUND, elementCount);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void LoadCodePacked(LocalTensor<uint8_t> &packed, uint32_t currentCodeOffset,
                                          uint32_t currentCodeCount)
    {
        uint32_t chunkCount = codeBytes / shapedChunkBytes;
        for (uint32_t row = 0; row < currentCodeCount; ++row)
        {
            uint32_t codeIndex = currentCodeOffset + row;
            uint32_t group = codeIndex / shapedGroupRows;
            uint32_t lane = codeIndex % shapedGroupRows;
            for (uint32_t chunk = 0; chunk < chunkCount; ++chunk)
            {
                uint32_t srcOffset = ((group * chunkCount + chunk) * shapedGroupRows + lane) * shapedChunkBytes;
                DataCopy(packed[row * codeBytes + chunk * shapedChunkBytes], shapedGM[srcOffset], shapedChunkBytes);
            }
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    __aicore__ inline bool LoadFullCodeGroups(LocalTensor<uint8_t> &packed, uint32_t currentCodeOffset,
                                              uint32_t currentCodeCount, uint32_t workspaceCodeOffset,
                                              uint32_t codeStageTile)
    {
        if (currentCodeCount != codeStageTile || shapedGroupRows == 0 || codeStageTile % shapedGroupRows != 0 ||
            currentCodeOffset % shapedGroupRows != 0)
        {
            return false;
        }

        uint32_t chunkCount = codeBytes / shapedChunkBytes;
        uint64_t sourceOffset = static_cast<uint64_t>(currentCodeOffset / shapedGroupRows) * chunkCount *
                                shapedGroupRows * shapedChunkBytes;
        DataCopy(packed, shapedGM[sourceOffset], codeStageTile * codeBytes);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        LocalTensor<MatmulInput> expanded = expandedBuf.Get<MatmulInput>();
        UnpackToBipolar(packed, codeStageTile * codeBytes, expanded);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        uint32_t groupCount = codeStageTile / shapedGroupRows;
        uint32_t expandedChunkElements = shapedChunkBytes * Hamming::BITS_PER_BYTE;
        constexpr uint32_t packing = PackedQuery ? 2U : 1U;
        DataCopyParams copyParams{
            static_cast<uint16_t>(shapedGroupRows),
            static_cast<uint16_t>(expandedChunkElements * sizeof(MatmulInput) / packing / Hamming::DATA_BLOCK_BYTES), 0,
            static_cast<uint16_t>((dim - expandedChunkElements) * sizeof(MatmulInput) / packing /
                                  Hamming::DATA_BLOCK_BYTES)};
        for (uint32_t group = 0; group < groupCount; ++group)
        {
            for (uint32_t chunk = 0; chunk < chunkCount; ++chunk)
            {
                uint32_t localOffset = (group * chunkCount + chunk) * shapedGroupRows * expandedChunkElements;
                uint64_t workspaceOffset = static_cast<uint64_t>(workspaceCodeOffset + group * shapedGroupRows) * dim +
                                           chunk * expandedChunkElements;
                DataCopy(codeExpandedGM[workspaceOffset], expanded[localOffset], copyParams);
            }
        }
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        return true;
    }

    __aicore__ inline void PrepareQueries()
    {
        LocalTensor<uint8_t> packed = packedBuf.Get<uint8_t>();
        LocalTensor<MatmulInput> expanded = expandedBuf.Get<MatmulInput>();
        uint32_t prepareTile = queryTile;
        uint32_t queryLoopCount = Utils::DivUp(queryNum, prepareTile);
        for (uint32_t queryLoop = 0; queryLoop < queryLoopCount; ++queryLoop)
        {
            uint32_t queryOffset = queryLoop * prepareTile;
            uint32_t queryCount = Utils::Min(prepareTile, queryNum - queryOffset);
            if constexpr (PackedQuery)
            {
                LoadQueryPacked(packed, queryOffset, queryCount);
                LocalTensor<int4b_t> expandedInt4 = expanded.template ReinterpretCast<int4b_t>();
                UnpackToBipolar(packed, queryCount * codeBytes, expandedInt4);
            }

            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            // 2201 DataCopy(count) uses sizeof(int4b_t), unlike logical tensor indices.
            DataCopy(queryExpandedGM[queryOffset * dim], expanded, queryCount * dim / (PackedQuery ? 2U : 1U));
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
    }

    __aicore__ inline void ComputeBurstMax(LocalTensor<half> &dist, uint32_t queryOffset, uint32_t queryCount,
                                           uint32_t currentCodeOffset, uint32_t currentCodeCount)
    {
        uint32_t fullBurstCount = currentCodeCount / Hamming::BURST_LEN;
        if (fullBurstCount == 0)
        {
            return;
        }

        LocalTensor<half> summaries = burstBuf.Get<half>();
        uint32_t srcRepStride = codeTile * sizeof(half) / Hamming::DATA_BLOCK_BYTES;
        for (uint32_t burst = 0; burst < fullBurstCount; ++burst)
        {
            WholeReduceMax(summaries[burst * Hamming::BURST_RESULT_SIZE], dist[burst * Hamming::BURST_LEN],
                           Hamming::BURST_LEN, queryCount, Hamming::BURSTS_PER_RESULT_BLOCK, 1, srcRepStride);
        }
        PipeBarrier<PIPE_V>();
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        uint32_t summaryElements = fullBurstCount * Hamming::BURST_RESULT_SIZE;
        uint32_t maxStride = codeNum / Hamming::BURST_LEN * Hamming::BURST_RESULT_SIZE;
        uint64_t maxOffset = static_cast<uint64_t>(queryOffset) * maxStride +
                             currentCodeOffset / Hamming::BURST_LEN * Hamming::BURST_RESULT_SIZE;
        DataCopyExtParams copyParams{static_cast<uint16_t>(queryCount),
                                     summaryElements * static_cast<uint32_t>(sizeof(half)), 0,
                                     (maxStride - summaryElements) * static_cast<uint32_t>(sizeof(half)), 0};
        DataCopyPad(maxDistGM[maxOffset], summaries, copyParams);
    }

    __aicore__ inline void ComputePackedCodeTile(uint32_t currentCodeOffset, uint32_t currentCodeCount,
                                                 LocalTensor<uint8_t> &packed)
    {
        LocalTensor<int4b_t> expanded = expandedBuf.Get<int4b_t>();
        uint32_t codeStageRows =
            Utils::Min(Hamming::PACKED_CODE_STAGE_ELEMENTS / dim, Hamming::MAX_PACKED_CODE_STAGE_ROWS);
        if (codeTile <= codeStageRows)
        {
            bool loadedByGroup = LoadFullCodeGroups(packed, currentCodeOffset, currentCodeCount, 0, codeTile);
            if (!loadedByGroup)
            {
                if (currentCodeCount < codeTile)
                {
                    LocalTensor<uint16_t> packedU16 = packed.ReinterpretCast<uint16_t>();
                    Duplicate(packedU16, static_cast<uint16_t>(0), codeTile * codeBytes / sizeof(uint16_t));
                    PipeBarrier<PIPE_V>();
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                }
                LoadCodePacked(packed, currentCodeOffset, currentCodeCount);
                UnpackToBipolar(packed, codeTile * codeBytes, expanded);

                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                DataCopy(codeExpandedGM, expanded, codeTile * dim / 2U);
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            }
        }
        else
        {
            for (uint32_t stageOffset = 0; stageOffset < codeTile; stageOffset += codeStageRows)
            {
                uint32_t stageCapacity = Utils::Min(codeStageRows, codeTile - stageOffset);
                uint32_t stageCodeCount =
                    currentCodeCount > stageOffset ? Utils::Min(stageCapacity, currentCodeCount - stageOffset) : 0U;
                bool loadedByGroup = LoadFullCodeGroups(packed, currentCodeOffset + stageOffset, stageCodeCount,
                                                        stageOffset, stageCapacity);
                if (loadedByGroup)
                {
                    continue;
                }

                LocalTensor<uint16_t> packedU16 = packed.ReinterpretCast<uint16_t>();
                if (stageCodeCount < stageCapacity)
                {
                    Duplicate(packedU16, static_cast<uint16_t>(0), stageCapacity * codeBytes / sizeof(uint16_t));
                    PipeBarrier<PIPE_V>();
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                }
                if (stageCodeCount > 0)
                {
                    LoadCodePacked(packed, currentCodeOffset + stageOffset, stageCodeCount);
                }
                UnpackToBipolar(packed, stageCapacity * codeBytes, expanded);

                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                DataCopy(codeExpandedGM[stageOffset * dim], expanded, stageCapacity * dim / 2U);
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            }
        }
        matmulObj.SetTensorB(codeExpandedGM, true);

        uint32_t queryLoopCount = Utils::DivUp(queryNum, queryTile);
        for (uint32_t queryLoop = 0; queryLoop < queryLoopCount; ++queryLoop)
        {
            uint32_t queryOffset = queryLoop * queryTile;
            uint32_t queryCount = Utils::Min(queryTile, queryNum - queryOffset);
            matmulObj.SetTensorA(queryExpandedGM[queryOffset * dim]);
            matmulObj.SetTail(queryCount, codeTile, dim);

            matmulObj.template IterateAll<false>(cubeOutGM, 0, false, true);
            matmulObj.WaitIterateAll();
            uint32_t scratchTile = Utils::Min(codeTile, codeStageRows);
            scratchTile = Utils::Max(scratchTile, queryTile);
            uint32_t scratchBytes = scratchTile * dim;
            uint32_t scratchElements = scratchBytes / static_cast<uint32_t>(sizeof(int32_t));
            uint32_t convertRows = Utils::Max(1U, scratchElements / (2U * codeTile));
            convertRows = Utils::Min(convertRows, Hamming::CODES_PER_RESULT_BLOCK / Hamming::BURST_RESULT_ALIGN);
            convertRows = Utils::Min(convertRows, queryCount);
            LocalTensor<int32_t> distLocal = expandedBuf.Get<int32_t>();
            LocalTensor<half> distHalf = packedHalfBuf.Get<half>();
            for (uint32_t rowOffset = 0; rowOffset < queryCount; rowOffset += convertRows)
            {
                uint32_t currentRows = Utils::Min(convertRows, queryCount - rowOffset);
                uint32_t elementCount = currentRows * codeTile;
                DataCopy(distLocal, cubeOutGM[rowOffset * codeTile], elementCount);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                Cast(distHalf, distLocal, RoundMode::CAST_ROUND, elementCount);
                PipeBarrier<PIPE_V>();
                // The next input DMA must not overwrite this Cast's INT32 source.
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);

                if constexpr (!HasMask)
                {
                    ComputeBurstMax(distHalf, queryOffset + rowOffset, currentRows, currentCodeOffset,
                                    currentCodeCount);
                }
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

                for (uint32_t row = 0; row < currentRows; ++row)
                {
                    uint64_t dstOffset =
                        static_cast<uint64_t>(queryOffset + rowOffset + row) * codeNum + currentCodeOffset;
                    DataCopyPad(distGM[dstOffset], distHalf[row * codeTile],
                                {1, static_cast<uint32_t>(currentCodeCount * sizeof(half)), 0, 0, 0});
                }
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            }
        }
    }

    __aicore__ inline void ComputeCodeTile(uint32_t currentCodeOffset, uint32_t currentCodeCount,
                                           LocalTensor<uint8_t> &packed, LocalTensor<half> &expanded)
    {
        uint32_t matmulCodeCount = currentCodeCount;
        bool loadedByGroup = LoadFullCodeGroups(packed, currentCodeOffset, currentCodeCount, 0, codeTile);
        if (!loadedByGroup)
        {
            if (currentCodeCount < codeTile)
            {
                LocalTensor<uint16_t> packedU16 = packed.ReinterpretCast<uint16_t>();
                Duplicate(packedU16, static_cast<uint16_t>(0), codeTile * codeBytes / sizeof(uint16_t));
                PipeBarrier<PIPE_V>();
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                matmulCodeCount = codeTile;
            }
            LoadCodePacked(packed, currentCodeOffset, currentCodeCount);
            UnpackToBipolar(packed, matmulCodeCount * codeBytes, expanded);

            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            DataCopy(codeExpandedGM, expanded, codeTile * dim);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
        matmulObj.SetTensorB(codeExpandedGM, true);

        uint32_t queryLoopCount = Utils::DivUp(queryNum, queryTile);
        for (uint32_t queryLoop = 0; queryLoop < queryLoopCount; ++queryLoop)
        {
            uint32_t queryOffset = queryLoop * queryTile;
            uint32_t queryCount = Utils::Min(queryTile, queryNum - queryOffset);
            matmulObj.SetTensorA(queryFloatGM[queryOffset * dim]);
            matmulObj.SetTail(queryCount, matmulCodeCount, dim);

            // Expanded codes have already been copied to GM. Reuse their UB buffer
            // for scores so a larger code tile does not require another allocation.
            // Host tiling checks queryTile * codeTile <= max(codeTile, queryTile) * dim.
            // Each adjacent set/wait below protects a producer/consumer dependency on
            // this single buffer; delaying waits requires separate UB buffers first.
            LocalTensor<half> distLocal = expandedBuf.Get<half>();
            matmulObj.template IterateAll<false>(cubeOutGM, 0, false, true);
            matmulObj.WaitIterateAll();
            DataCopy(distLocal, cubeOutGM, queryCount * codeTile);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            PipeBarrier<PIPE_ALL>();
            // Complete bursts can be summarized before writing the distances to GM.
            if constexpr (!HasMask)
            {
                if (codeTile >= Hamming::BURST_LEN)
                {
                    ComputeBurstMax(distLocal, queryOffset, queryCount, currentCodeOffset, currentCodeCount);
                }
            }

            // UB source strides are in 32-byte blocks; GM destination strides are bytes.
            // Account for DataCopyPad rounding each source row up to a block at the tail.
            constexpr uint32_t halfPerBlock = Hamming::DATA_BLOCK_BYTES / sizeof(half);
            uint32_t paddedCount = Utils::DivUp(currentCodeCount, halfPerBlock) * halfPerBlock;
            uint64_t dstOffset = static_cast<uint64_t>(queryOffset) * codeNum + currentCodeOffset;
            DataCopyExtParams copyParams{static_cast<uint16_t>(queryCount),
                                         currentCodeCount * static_cast<uint32_t>(sizeof(half)),
                                         (codeTile - paddedCount) / halfPerBlock,
                                         (codeNum - currentCodeCount) * static_cast<uint32_t>(sizeof(half)), 0};
            DataCopyPad(distGM[dstOffset], distLocal, copyParams);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void ApplyMask(LocalTensor<half> &burst, uint32_t queryOffset, uint32_t queryCount,
                                     uint32_t currentCodeOffset, uint32_t currentCodeCount)
    {
        if constexpr (!HasMask)
        {
            return;
        }

        if (skipMask)
        {
            return;
        }
        LocalTensor<uint8_t> masks = maskBuf.Get<uint8_t>();
        LocalTensor<uint8_t> baseMasks = baseMaskBuf.Get<uint8_t>();
        uint32_t maskLen = codeNum / Hamming::BITS_PER_BYTE;
        constexpr uint32_t elementsPerRepeat = Hamming::VECTOR_ELEMENTS;
        constexpr uint32_t maskBytesPerRepeat = elementsPerRepeat / Hamming::BITS_PER_BYTE;
        uint32_t maskRepeatCount = Utils::DivUp(currentCodeCount, elementsPerRepeat);
        uint64_t baseMaskOffset = currentCodeOffset / Hamming::BITS_PER_BYTE;
        for (uint32_t repeat = 0; repeat < maskRepeatCount; ++repeat)
        {
            uint32_t processed = repeat * elementsPerRepeat;
            uint32_t maskBytes =
                Utils::DivUp(Utils::Min(elementsPerRepeat, currentCodeCount - processed), Hamming::BITS_PER_BYTE);
            uint32_t localOffset = repeat * Hamming::MASK_LOCAL_BYTES_PER_REPEAT;
            DataCopyPad(baseMasks[localOffset], baseMaskGM[baseMaskOffset + repeat * maskBytesPerRepeat],
                        {1, maskBytes, 0, 0, 0}, {false, 0, 0, 0});
        }
        for (uint32_t query = 0; query < queryCount; ++query)
        {
            uint32_t maskRow = maskRows == 1 ? 0 : queryOffset + query;
            uint64_t maskRowOffset =
                static_cast<uint64_t>(maskRow) * maskLen + currentCodeOffset / Hamming::BITS_PER_BYTE;
            for (uint32_t repeat = 0; repeat < maskRepeatCount; ++repeat)
            {
                uint32_t processed = repeat * elementsPerRepeat;
                uint32_t maskBytes =
                    Utils::DivUp(Utils::Min(elementsPerRepeat, currentCodeCount - processed), Hamming::BITS_PER_BYTE);
                uint32_t localOffset =
                    query * Hamming::MASK_LOCAL_BYTES_PER_RESULT_BLOCK + repeat * Hamming::MASK_LOCAL_BYTES_PER_REPEAT;
                DataCopyPad(masks[localOffset], maskGM[maskRowOffset + repeat * maskBytesPerRepeat],
                            {1, maskBytes, 0, 0, 0}, {false, 0, 0, 0});
            }
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        LocalTensor<int16_t> masksI16 = masks.ReinterpretCast<int16_t>();
        LocalTensor<int16_t> baseMasksI16 = baseMasks.ReinterpretCast<int16_t>();
        constexpr uint32_t maskI16PerRepeat = Hamming::MASK_LOCAL_BYTES_PER_REPEAT / sizeof(int16_t);
        for (uint32_t query = 0; query < queryCount; ++query)
        {
            uint32_t maskOffset = query * Hamming::MASK_LOCAL_BYTES_PER_RESULT_BLOCK;
            for (uint32_t repeat = 0; repeat < maskRepeatCount; ++repeat)
            {
                uint32_t localOffset = repeat * Hamming::MASK_LOCAL_BYTES_PER_REPEAT;
                And(masksI16[(maskOffset + localOffset) / sizeof(int16_t)],
                    masksI16[(maskOffset + localOffset) / sizeof(int16_t)], baseMasksI16[localOffset / sizeof(int16_t)],
                    maskI16PerRepeat);
            }
        }
        PipeBarrier<PIPE_V>();

        BinaryRepeatParams params{1, 1, 1, 8, 8, 8};
        for (uint32_t query = 0; query < queryCount; ++query)
        {
            uint32_t burstOffset = query * Hamming::CODES_PER_RESULT_BLOCK;
            uint32_t maskOffset = query * Hamming::MASK_LOCAL_BYTES_PER_RESULT_BLOCK;
            uint32_t repeatTimes = currentCodeCount / elementsPerRepeat;
            for (uint32_t repeat = 0; repeat < repeatTimes; ++repeat)
            {
                uint32_t processed = repeat * elementsPerRepeat;
                Select(burst[burstOffset + processed],
                       masks[maskOffset + repeat * Hamming::MASK_LOCAL_BYTES_PER_REPEAT],
                       burst[burstOffset + processed], Utils::HALF_MIN, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                       elementsPerRepeat, 1, params);
            }
            uint32_t remainder = currentCodeCount % elementsPerRepeat;
            if (remainder > 0)
            {
                uint32_t processed = repeatTimes * elementsPerRepeat;
                Select(burst[burstOffset + processed],
                       masks[maskOffset + repeatTimes * Hamming::MASK_LOCAL_BYTES_PER_REPEAT],
                       burst[burstOffset + processed], Utils::HALF_MIN, SELMODE::VSEL_TENSOR_SCALAR_MODE, remainder, 1,
                       params);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void FinalizeBursts(uint32_t queryOffset, uint32_t queryCount)
    {
        LocalTensor<half> burst = burstBuf.Get<half>();
        LocalTensor<half> burstMax = burstMaxBuf.Get<half>();
        uint32_t maxStride = codeNum / Hamming::BURST_LEN * Hamming::BURST_RESULT_SIZE;
        uint32_t resultBlockCount = Utils::DivUp(codeCount, Hamming::CODES_PER_RESULT_BLOCK);

        for (uint32_t resultBlock = 0; resultBlock < resultBlockCount; ++resultBlock)
        {
            uint32_t resultBlockCodeOffset = codeOffset + resultBlock * Hamming::CODES_PER_RESULT_BLOCK;
            uint32_t resultBlockCodeCount =
                Utils::Min(Hamming::CODES_PER_RESULT_BLOCK, codeOffset + codeCount - resultBlockCodeOffset);
            for (uint32_t query = 0; query < queryCount; ++query)
            {
                Duplicate(burst, Utils::HALF_MIN, Hamming::CODES_PER_RESULT_BLOCK);
                Duplicate(burstMax, Utils::HALF_MIN, Hamming::BURST_RESULT_ALIGN);
                uint64_t srcOffset = static_cast<uint64_t>(queryOffset + query) * codeNum + resultBlockCodeOffset;
                DataCopyPad(burst, distGM[srcOffset],
                            {1, static_cast<uint32_t>(resultBlockCodeCount * sizeof(half)), 0, 0, 0}, {false, 0, 0, 0});
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

                ApplyMask(burst, queryOffset + query, 1, resultBlockCodeOffset, resultBlockCodeCount);
                // TopK reads maxima for complete bursts and reduces any partial tail from distGM.
                uint32_t fullBurstCount = resultBlockCodeCount / Hamming::BURST_LEN;
                if (fullBurstCount > 0)
                {
                    WholeReduceMax(burstMax, burst, Hamming::BURST_LEN, fullBurstCount, 1, 1,
                                   Hamming::BURST_LEN * sizeof(half) / Hamming::DATA_BLOCK_BYTES);
                }
                PipeBarrier<PIPE_V>();
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

                if constexpr (HasMask)
                {
                    uint64_t distOffset = static_cast<uint64_t>(queryOffset + query) * codeNum + resultBlockCodeOffset;
                    DataCopyPad(distGM[distOffset], burst,
                                {1, static_cast<uint32_t>(resultBlockCodeCount * sizeof(half)), 0, 0, 0});
                }
                uint64_t maxOffset = static_cast<uint64_t>(queryOffset + query) * maxStride +
                                     resultBlockCodeOffset / Hamming::BURST_LEN * Hamming::BURST_RESULT_SIZE;
                DataCopy(maxDistGM[maxOffset], burstMax, Hamming::BURST_RESULT_ALIGN);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            }
        }
    }

    __aicore__ inline void SetFlag()
    {
        if ASCEND_IS_AIV
        {
            pipe_barrier(PIPE_MTE3);
            LocalTensor<uint16_t> flag = flagBuf.Get<uint16_t>();
            Duplicate(flag, static_cast<uint16_t>(1), Hamming::FLAG_SIZE);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            DataCopy(flagGM[blockIdx * Hamming::FLAG_SIZE], flag, Hamming::FLAG_SIZE);
        }
    }

   private:
    uint32_t queryNum;
    uint32_t codeNum;
    uint32_t dim;
    uint32_t codeBytes;
    uint32_t shapedGroupRows;
    uint32_t shapedChunkBytes;
    uint32_t maskRows;
    bool skipMask{false};
    uint32_t coreNum;
    uint32_t queryTile;
    uint32_t codeTile;
    uint32_t blockIdx;
    TCubeTiling cubeTiling;

    uint32_t actualCodeNum{0};
    uint32_t codeOffset{0};
    uint32_t codeCount{0};

    Matmul<MatmulTypeA, MatmulTypeB, MatmulTypeC> matmulObj;
    TPipe pipe;

    GlobalTensor<uint8_t> queryPackedGM;
    GlobalTensor<half> queryFloatGM;
    GlobalTensor<uint8_t> shapedGM;
    GlobalTensor<uint8_t> maskGM;
    GlobalTensor<uint8_t> baseMaskGM;
    GlobalTensor<half> distGM;
    GlobalTensor<half> maxDistGM;
    GlobalTensor<MatmulInput> codeExpandedGM;
    GlobalTensor<MatmulInput> queryExpandedGM;
    GlobalTensor<MatmulOutput> cubeOutGM;
    GlobalTensor<uint16_t> flagGM;
    TBuf<TPosition::VECCALC> packedBuf;
    TBuf<TPosition::VECCALC> packedHalfBuf;
    TBuf<TPosition::VECCALC> packedOnesBuf;
    TBuf<TPosition::VECCALC> expandedBuf;
    TBuf<TPosition::VECCALC> burstBuf;
    TBuf<TPosition::VECCALC> burstMaxBuf;
    TBuf<TPosition::VECCALC> flagBuf;
    TBuf<TPosition::VECCALC> maskBuf;
    TBuf<TPosition::VECCALC> baseMaskBuf;
};
}  // namespace IndexOps

#endif
