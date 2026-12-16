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

namespace IndexOps
{
class DistanceComputeQCIP
{
   public:
    __aicore__ inline explicit DistanceComputeQCIP(const DistanceComputeQCIPTilingData &tilingData)
        : queryNum_(tilingData.queryNum),
          centroidNum_(tilingData.centroidNum),
          dim_(tilingData.dim),
          coreNum_(tilingData.coreNum),
          coreId_(GetBlockIdx()),
          cubeTiling_(tilingData.cubeTilingData)
    {
    }

    __aicore__ inline void Init(GM_ADDR query, GM_ADDR centroid, GM_ADDR innerProduct)
    {
        queryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(query), static_cast<uint64_t>(queryNum_) * dim_);
        centroidGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(centroid),
                                    static_cast<uint64_t>(centroidNum_) * dim_);
        innerProductGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(innerProduct),
                                        static_cast<uint64_t>(queryNum_) * centroidNum_);
        pipe_.InitBuffer(innerProductQue_, 1, cubeTiling_.M * cubeTiling_.N * sizeof(half));
    }

    __aicore__ inline void Process(GM_ADDR query, GM_ADDR centroid, GM_ADDR innerProduct)
    {
        // In split MIX mode the AIC server returns from this method inside
        // registration. Only AIV proceeds to allocate vector buffers.
        REGIST_MATMUL_OBJ(&pipe_, GetSysWorkSpacePtr(), matmul_);
        Init(query, centroid, innerProduct);
        matmul_.Init(&cubeTiling_);
        uint32_t centroidTiles = (centroidNum_ + cubeTiling_.N - 1) / cubeTiling_.N;
        uint32_t queryTiles = (queryNum_ + cubeTiling_.M - 1) / cubeTiling_.M;
        for (uint32_t centroidTile = coreId_; centroidTile < centroidTiles; centroidTile += coreNum_)
        {
            uint32_t centroidOffset = centroidTile * cubeTiling_.N;
            uint32_t centroidCount = Min(cubeTiling_.N, centroidNum_ - centroidOffset);
            for (uint32_t queryTile = 0; queryTile < queryTiles; ++queryTile)
            {
                uint32_t queryOffset = queryTile * cubeTiling_.M;
                uint32_t queryCount = Min(cubeTiling_.M, queryNum_ - queryOffset);
                matmul_.SetTensorA(queryGm_[static_cast<uint64_t>(queryOffset) * dim_]);
                matmul_.SetTensorB(centroidGm_[static_cast<uint64_t>(centroidOffset) * dim_], true);
                if (queryCount != cubeTiling_.M || centroidCount != cubeTiling_.N)
                {
                    matmul_.SetTail(queryCount, centroidCount, dim_);
                }
                auto innerProductLocal = innerProductQue_.AllocTensor<half>();
                matmul_.IterateAll(innerProductLocal);
                innerProductQue_.EnQue(innerProductLocal);
                innerProductLocal = innerProductQue_.DeQue<half>();
                CopyOut(innerProductLocal, queryOffset, queryCount, centroidOffset, centroidCount);
                innerProductQue_.FreeTensor(innerProductLocal);
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            }
        }
        matmul_.End();
    }

   private:
    __aicore__ inline uint32_t Min(uint32_t lhs, uint32_t rhs) const { return lhs < rhs ? lhs : rhs; }

    __aicore__ inline void CopyOut(const LocalTensor<half> &innerProductLocal, uint32_t queryOffset,
                                   uint32_t queryCount, uint32_t centroidOffset, uint32_t centroidCount)
    {
        uint16_t blockCount = static_cast<uint16_t>(queryCount);
        uint16_t blockLen = static_cast<uint16_t>((centroidCount * sizeof(half) + 31) / 32);
        uint16_t sourceStride = static_cast<uint16_t>(cubeTiling_.N * sizeof(half) / 32 - blockLen);
        uint16_t destinationStride = static_cast<uint16_t>(centroidNum_ * sizeof(half) / 32 - blockLen);
        DataCopyParams copyParams{blockCount, blockLen, sourceStride, destinationStride};
        uint64_t outputOffset = static_cast<uint64_t>(queryOffset) * centroidNum_ + centroidOffset;
        DataCopy(innerProductGm_[outputOffset], innerProductLocal, copyParams);
    }

    using MatmulTypeA = MatmulType<TPosition::GM, CubeFormat::ND, half>;
    using MatmulTypeB = MatmulType<TPosition::GM, CubeFormat::ND, half, true>;
    using MatmulTypeC = MatmulType<TPosition::VECCALC, CubeFormat::ND, half>;
    Matmul<MatmulTypeA, MatmulTypeB, MatmulTypeC> matmul_;
    GlobalTensor<half> queryGm_;
    GlobalTensor<half> centroidGm_;
    GlobalTensor<half> innerProductGm_;
    TPipe pipe_;
    TQue<QuePosition::VECOUT, 1> innerProductQue_;
    uint32_t queryNum_ = 0;
    uint32_t centroidNum_ = 0;
    uint32_t dim_ = 0;
    uint32_t coreNum_ = 0;
    uint32_t coreId_ = 0;
    TCubeTiling cubeTiling_;
};
}  // namespace IndexOps

extern "C" __global__ __aicore__ void distance_compute_qcip(GM_ADDR query, GM_ADDR centroid, GM_ADDR innerProduct,
                                                            GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    if (GetSysWorkSpacePtr() == nullptr)
    {
        ASSERT(GetSysWorkSpacePtr() != nullptr);
        return;
    }
    GET_TILING_DATA(tilingData, tiling);
    IndexOps::DistanceComputeQCIP op(tilingData);
    op.Process(query, centroid, innerProduct);
}
