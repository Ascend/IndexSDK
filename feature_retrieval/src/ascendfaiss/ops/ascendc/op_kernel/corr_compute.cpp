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

using namespace AscendC;
using namespace matmul;

namespace IndexOps
{
constexpr uint32_t FLAG_SIZE = 16;

class CorrCompute
{
   public:
    __aicore__ inline CorrCompute() = default;

    __aicore__ inline void Init(GM_ADDR code, GM_ADDR actual, GM_ADDR corr, GM_ADDR flag,
                                const CorrComputeTilingData *tiling, TPipe *pipe)
    {
        dim_ = tiling->dim;
        maxCodeNum_ = tiling->maxCodeNum;
        blockNum_ = tiling->blockNum;
        flagCoreNum_ = tiling->flagCoreNum;
        actualNum_ = *reinterpret_cast<__gm__ uint64_t *>(actual);
        if (actualNum_ > maxCodeNum_)
        {
            actualNum_ = maxCodeNum_;
        }
        codeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(code), static_cast<uint64_t>(dim_) * maxCodeNum_);
        corrGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(corr), static_cast<uint64_t>(dim_) * dim_);
        flagGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(flag));
        pipe->InitBuffer(flagQue_, 1, FLAG_SIZE * sizeof(uint16_t));
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() >= blockNum_)
        {
            return;
        }
        if (actualNum_ != 0)
        {
            // The trainer rejects zero or non-16-aligned codeNum, pads each bucket to maxCodeNum,
            // and passes that same value as actualNum. The full-K matmul therefore includes only
            // valid samples and explicit zero padding without a separate tail path.
            matmul_.SetOrgShape(dim_, dim_, maxCodeNum_);
            matmul_.SetSingleShape(dim_, dim_, maxCodeNum_);
            matmul_.SetTensorA(codeGm_);
            matmul_.SetTensorB(codeGm_, true);
            matmul_.IterateAll(corrGm_);
            matmul_.End();
        }
        for (uint32_t flagIdx = GetBlockIdx(); flagIdx < flagCoreNum_; flagIdx += blockNum_)
        {
            SetReadyFlag(flagIdx);
        }
    }

    // The trainer packs [K/16, dim, 16], equivalent to NZ [K/16, dim/16, 16, 16].
    Matmul<MatmulType<TPosition::GM, CubeFormat::NZ, half>, MatmulType<TPosition::GM, CubeFormat::NZ, half, true>,
           MatmulType<TPosition::GM, CubeFormat::ND, half>>
        matmul_;

   private:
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

    GlobalTensor<half> codeGm_;
    GlobalTensor<half> corrGm_;
    GlobalTensor<uint16_t> flagGm_;
    TQue<QuePosition::VECOUT, 1> flagQue_;
    uint64_t actualNum_ = 0;
    uint32_t dim_ = 0;
    uint32_t maxCodeNum_ = 0;
    uint32_t blockNum_ = 0;
    uint32_t flagCoreNum_ = 0;
};
}  // namespace IndexOps

extern "C" __global__ __aicore__ void corr_compute(GM_ADDR code, GM_ADDR actualNum, GM_ADDR corr, GM_ADDR flag,
                                                   GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    IndexOps::CorrCompute op;
    REGIST_MATMUL_OBJ(&pipe, workspace, op.matmul_, &tilingData.cubeTilingData);
    op.Init(code, actualNum, corr, flag, &tilingData, &pipe);
    op.Process();
}
