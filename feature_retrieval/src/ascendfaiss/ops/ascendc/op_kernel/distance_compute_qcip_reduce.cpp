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
 * MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 * -------------------------------------------------------------------------
 */

#include "kernel_operator.h"

using namespace AscendC;

namespace
{
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t GROUPS_PER_TILE = 128;
constexpr uint32_t FLAG_SIZE = 16;
}  // namespace

namespace IndexOps
{
class DistanceComputeQCIPReduce
{
   public:
    __aicore__ inline void Init(GM_ADDR partial, GM_ADDR distance, GM_ADDR flag,
                                const DistanceComputeQCIPReduceTilingData *tiling, TPipe *pipe)
    {
        coreId_ = GetBlockIdx();
        queryNum_ = tiling->queryNum;
        centroidNum_ = tiling->centroidNum;
        dim2_ = tiling->dim2;
        blockNum_ = tiling->blockNum;
        flagCoreNum_ = tiling->flagCoreNum;
        partialGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(partial));
        distanceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(distance));
        flagGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(flag));

        uint32_t partialTileBytes = GROUPS_PER_TILE * dim2_ * sizeof(half);
        pipe->InitBuffer(partialQue_, BUFFER_NUM, partialTileBytes);
        pipe->InitBuffer(squaredQue_, BUFFER_NUM, partialTileBytes);
        pipe->InitBuffer(distanceQue_, BUFFER_NUM, GROUPS_PER_TILE * sizeof(half));
        pipe->InitBuffer(flagQue_, BUFFER_NUM, FLAG_SIZE * sizeof(uint16_t));
    }

    __aicore__ inline void Process()
    {
        const uint64_t totalGroups = static_cast<uint64_t>(queryNum_) * centroidNum_;
        const uint64_t tileNum = (totalGroups + GROUPS_PER_TILE - 1) / GROUPS_PER_TILE;
        for (uint64_t tileIdx = coreId_; tileIdx < tileNum; tileIdx += blockNum_)
        {
            const uint64_t groupStart = tileIdx * GROUPS_PER_TILE;
            const uint64_t remaining = totalGroups - groupStart;
            const uint32_t groupCount =
                static_cast<uint32_t>(remaining > GROUPS_PER_TILE ? GROUPS_PER_TILE : remaining);
            ComputeTile(groupStart, groupCount);
        }

        SetReadyFlag(coreId_);
        if (coreId_ == 0)
        {
            for (uint32_t flagIdx = blockNum_; flagIdx < flagCoreNum_; ++flagIdx)
            {
                SetReadyFlag(flagIdx);
            }
        }
    }

   private:
    __aicore__ inline void ComputeTile(uint64_t groupStart, uint32_t groupCount)
    {
        uint32_t elementCount = groupCount * dim2_;
        auto partialLocal = partialQue_.AllocTensor<half>();
        DataCopy(partialLocal, partialGm_[groupStart * dim2_], elementCount);
        partialQue_.EnQue(partialLocal);

        partialLocal = partialQue_.DeQue<half>();
        auto squaredLocal = squaredQue_.AllocTensor<half>();
        Mul(squaredLocal, partialLocal, partialLocal, elementCount);
        squaredQue_.EnQue(squaredLocal);

        squaredLocal = squaredQue_.DeQue<half>();
        auto distanceLocal = distanceQue_.AllocTensor<half>();
        if (dim2_ <= 128 && groupCount <= 255)
        {
            WholeReduceSum<half>(distanceLocal, squaredLocal, dim2_, static_cast<uint8_t>(groupCount), 1, 1,
                                 static_cast<uint16_t>(dim2_ / 16));
        }
        else
        {
            for (uint32_t groupIdx = 0; groupIdx < groupCount; ++groupIdx)
            {
                WholeReduceSum<half>(distanceLocal[groupIdx], squaredLocal[groupIdx * dim2_], dim2_, 1, 1, 1, 8);
            }
        }
        distanceQue_.EnQue(distanceLocal);

        distanceLocal = distanceQue_.DeQue<half>();
        DataCopy(distanceGm_[groupStart], distanceLocal, groupCount);
        distanceQue_.FreeTensor(distanceLocal);
        squaredQue_.FreeTensor(squaredLocal);
        partialQue_.FreeTensor(partialLocal);
    }

    __aicore__ inline void SetReadyFlag(uint32_t flagIdx)
    {
        auto flagLocal = flagQue_.AllocTensor<uint16_t>();
        Duplicate(flagLocal, static_cast<uint16_t>(0), FLAG_SIZE);
        flagLocal.SetValue(0, static_cast<uint16_t>(1));
        flagQue_.EnQue(flagLocal);
        flagLocal = flagQue_.DeQue<uint16_t>();
        DataCopy(flagGm_[flagIdx * FLAG_SIZE], flagLocal, FLAG_SIZE);
        flagQue_.FreeTensor(flagLocal);
    }

    GlobalTensor<half> partialGm_;
    GlobalTensor<half> distanceGm_;
    GlobalTensor<uint16_t> flagGm_;
    TQue<QuePosition::VECIN, BUFFER_NUM> partialQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> squaredQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> distanceQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> flagQue_;
    uint32_t coreId_ = 0;
    uint32_t queryNum_ = 0;
    uint32_t centroidNum_ = 0;
    uint32_t dim2_ = 0;
    uint32_t blockNum_ = 0;
    uint32_t flagCoreNum_ = 0;
};
}  // namespace IndexOps

extern "C" __global__ __aicore__ void distance_compute_qcip_reduce(GM_ADDR partial, GM_ADDR precomputed,
                                                                   GM_ADDR distance, GM_ADDR flag, GM_ADDR workspace,
                                                                   GM_ADDR tiling)
{
    // Required by the legacy model ABI. The reduction matches the 310P
    // sum(inner_product^2) formula and does not add this input's values.
    (void)precomputed;
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    IndexOps::DistanceComputeQCIPReduce op;
    op.Init(partial, distance, flag, &tilingData, &pipe);
    op.Process();
}
