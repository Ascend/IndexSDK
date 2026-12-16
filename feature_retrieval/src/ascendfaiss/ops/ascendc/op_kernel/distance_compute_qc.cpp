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
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/matmul.h"

using namespace AscendC;
using namespace matmul;

namespace
{
constexpr uint32_t FLAG_SIZE = 16;
constexpr uint32_t ALIGN_16 = 16;
constexpr uint32_t GROUPS_PER_TILE = 16;
constexpr uint32_t COARSE_LAYOUT_SHAPED = 0;
}  // namespace

namespace IndexOps
{
class DistanceComputeQC
{
   public:
    __aicore__ inline explicit DistanceComputeQC(const DistanceComputeQCTilingData &tiling)
        : tiling_(tiling), coreId_(GetBlockIdx())
    {
    }

    __aicore__ inline void Init(GM_ADDR query, GM_ADDR coarse, GM_ADDR distance, GM_ADDR flag, GM_ADDR workspace)
    {
        queryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(query));
        coarseGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(coarse));
        distanceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(distance));
        flagGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(flag));
        tileElements_ = GROUPS_PER_TILE * tiling_.dim2 * tiling_.dim;
        if (tiling_.coarseLayout == COARSE_LAYOUT_SHAPED)
        {
            packedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(workspace) +
                                      static_cast<uint64_t>(coreId_) * tileElements_);
            pipe_.InitBuffer(centroidQue_, 1, tiling_.dim * sizeof(half));
        }
        pipe_.InitBuffer(partialQue_, 1, tiling_.cubeTilingData.M * tiling_.cubeTilingData.N * sizeof(half));
        pipe_.InitBuffer(distanceQue_, 1, tiling_.cubeTilingData.M * GROUPS_PER_TILE * sizeof(half));
        pipe_.InitBuffer(flagQue_, 1, FLAG_SIZE * sizeof(uint16_t));
    }

    __aicore__ inline void Process(GM_ADDR query, GM_ADDR coarse, GM_ADDR distance, GM_ADDR flag, GM_ADDR workspace)
    {
        // In split MIX mode the AIC server returns from this method inside
        // registration. Only AIV proceeds to allocate vector buffers.
        REGIST_MATMUL_OBJ(&pipe_, GetSysWorkSpacePtr(), matmul_);
        Init(query, coarse, distance, flag, workspace);
        matmul_.Init(&tiling_.cubeTilingData);
        uint32_t centroidTiles = tiling_.coarseCentroidNum / GROUPS_PER_TILE;
        for (uint32_t tile = coreId_; tile < centroidTiles; tile += tiling_.blockNum)
        {
            if (tiling_.coarseLayout == COARSE_LAYOUT_SHAPED)
            {
                PackCentroids(tile);
            }
            for (uint32_t query = 0; query < tiling_.queryNum; query += tiling_.cubeTilingData.M)
            {
                ComputeTile(tile, query);
            }
        }
        matmul_.End();
        for (uint32_t core = coreId_; core < tiling_.flagCoreNum; core += tiling_.blockNum)
        {
            SetReadyFlag(core);
        }
    }

   private:
    __aicore__ inline void PackCentroids(uint32_t tile)
    {
        // Each core owns a bounded scratch tile. Reuse its unpacked codebook for all query tiles.
        uint32_t rows = GROUPS_PER_TILE * tiling_.dim2;
        uint32_t dimBlocks = tiling_.dim / ALIGN_16;
        for (uint32_t row = 0; row < rows; ++row)
        {
            uint64_t globalRow = static_cast<uint64_t>(tile) * rows + row;
            uint64_t offset = (globalRow / ALIGN_16 * dimBlocks * ALIGN_16 + globalRow % ALIGN_16) * ALIGN_16;
            auto local = centroidQue_.AllocTensor<half>();
            DataCopyParams params{static_cast<uint16_t>(dimBlocks), 1, ALIGN_16 - 1, 0};
            DataCopy(local, coarseGm_[offset], params);
            centroidQue_.EnQue(local);
            local = centroidQue_.DeQue<half>();
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            DataCopy(packedGm_[static_cast<uint64_t>(row) * tiling_.dim], local, tiling_.dim);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            centroidQue_.FreeTensor(local);
        }
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }

    __aicore__ inline void ComputeTile(uint32_t tile, uint32_t query)
    {
        uint32_t count = tiling_.queryNum - query;
        if (count > tiling_.cubeTilingData.M)
        {
            count = tiling_.cubeTilingData.M;
        }
        matmul_.SetTensorA(queryGm_[static_cast<uint64_t>(query) * tiling_.dim]);
        if (tiling_.coarseLayout == COARSE_LAYOUT_SHAPED)
        {
            matmul_.SetTensorB(packedGm_, true);
        }
        else
        {
            matmul_.SetTensorB(coarseGm_[static_cast<uint64_t>(tile) * tileElements_], true);
        }
        matmul_.SetTail(count, GROUPS_PER_TILE * tiling_.dim2, tiling_.dim);
        auto partial = partialQue_.AllocTensor<half>();
        matmul_.IterateAll(partial);
        partialQue_.EnQue(partial);
        partial = partialQue_.DeQue<half>();
        uint32_t elements = count * GROUPS_PER_TILE * tiling_.dim2;
        Mul(partial, partial, partial, elements);
        PipeBarrier<PIPE_V>();
        auto distance = distanceQue_.AllocTensor<half>();
        for (uint32_t group = 0; group < count * GROUPS_PER_TILE; ++group)
        {
            WholeReduceSum<half>(distance[group], partial[group * tiling_.dim2], tiling_.dim2, 1, 1, 1, 8);
        }
        distanceQue_.EnQue(distance);
        distance = distanceQue_.DeQue<half>();
        DataCopyParams params{static_cast<uint16_t>(count), 1, 0,
                              static_cast<uint16_t>(tiling_.coarseCentroidNum / GROUPS_PER_TILE - 1)};
        DataCopy(distanceGm_[static_cast<uint64_t>(query) * tiling_.coarseCentroidNum + tile * GROUPS_PER_TILE],
                 distance, params);
        distanceQue_.FreeTensor(distance);
        partialQue_.FreeTensor(partial);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }

    __aicore__ inline void SetReadyFlag(uint32_t core)
    {
        auto local = flagQue_.AllocTensor<uint16_t>();
        Duplicate(local, static_cast<uint16_t>(0), FLAG_SIZE);
        local.SetValue(0, static_cast<uint16_t>(1));
        flagQue_.EnQue(local);
        local = flagQue_.DeQue<uint16_t>();
        DataCopy(flagGm_[core * FLAG_SIZE], local, FLAG_SIZE);
        flagQue_.FreeTensor(local);
    }

    using TypeA = MatmulType<TPosition::GM, CubeFormat::ND, half>;
    using TypeB = MatmulType<TPosition::GM, CubeFormat::ND, half, true>;
    using TypeC = MatmulType<TPosition::VECCALC, CubeFormat::ND, half>;
    Matmul<TypeA, TypeB, TypeC> matmul_;
    TPipe pipe_;
    TQue<QuePosition::VECOUT, 1> partialQue_;
    TQue<QuePosition::VECOUT, 1> distanceQue_;
    TQue<QuePosition::VECIN, 1> centroidQue_;
    TQue<QuePosition::VECOUT, 1> flagQue_;
    GlobalTensor<half> queryGm_, coarseGm_, packedGm_, distanceGm_;
    GlobalTensor<uint16_t> flagGm_;
    DistanceComputeQCTilingData tiling_;
    uint32_t coreId_;
    uint32_t tileElements_ = 0;
};
}  // namespace IndexOps

extern "C" __global__ __aicore__ void distance_compute_qc(GM_ADDR query, GM_ADDR coarse, GM_ADDR precomputed,
                                                          GM_ADDR distance, GM_ADDR flag, GM_ADDR workspace,
                                                          GM_ADDR tiling)
{
    // Preserve the 310P ABI: precomputed does not participate in sum(inner_product^2).
    (void)precomputed;
    GET_TILING_DATA(tilingData, tiling);
    IndexOps::DistanceComputeQC op(tilingData);
    op.Process(query, coarse, distance, flag, GetUserWorkspace(workspace));
}
