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
constexpr uint32_t BUFFER_NUM = 1;
constexpr uint32_t ELEMENTS_PER_TILE = 8192;
constexpr uint32_t FLAG_SIZE = 16;
}  // namespace

namespace IndexOps
{
class FpToFp16
{
   public:
    __aicore__ inline FpToFp16() = default;

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR output, GM_ADDR flag, const FpToFp16TilingData *tilingData,
                                TPipe *pipe)
    {
        coreId_ = GetBlockIdx();
        queryNum_ = tilingData->queryNum;
        dim_ = tilingData->dim;
        blockNum_ = tilingData->blockNum;
        flagCoreNum_ = tilingData->flagCoreNum;

        inputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(input));
        outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(output));
        flagGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(flag));

        pipe->InitBuffer(inputQue_, BUFFER_NUM, ELEMENTS_PER_TILE * sizeof(float));
        pipe->InitBuffer(outputQue_, BUFFER_NUM, ELEMENTS_PER_TILE * sizeof(half));
        pipe->InitBuffer(flagQue_, BUFFER_NUM, FLAG_SIZE * sizeof(uint16_t));
    }

    __aicore__ inline void Process()
    {
        if (coreId_ >= blockNum_)
        {
            return;
        }

        uint32_t rowsEachCore = queryNum_ / blockNum_;
        uint32_t rowTail = queryNum_ % blockNum_;
        uint32_t rowCount = rowsEachCore + (coreId_ < rowTail ? 1 : 0);
        uint32_t rowOffset = coreId_ * rowsEachCore + (coreId_ < rowTail ? coreId_ : rowTail);
        uint64_t elemOffset = static_cast<uint64_t>(rowOffset) * dim_;
        uint64_t elemCount = static_cast<uint64_t>(rowCount) * dim_;

        uint64_t processed = 0;
        while (processed < elemCount)
        {
            uint32_t copyCount = static_cast<uint32_t>(
                (elemCount - processed) > ELEMENTS_PER_TILE ? ELEMENTS_PER_TILE : (elemCount - processed));
            auto inputLocal = inputQue_.AllocTensor<float>();
            auto outputLocal = outputQue_.AllocTensor<half>();
            DataCopy(inputLocal, inputGm_[elemOffset + processed], copyCount);
            inputQue_.EnQue(inputLocal);

            inputLocal = inputQue_.DeQue<float>();
            Cast(outputLocal, inputLocal, RoundMode::CAST_NONE, copyCount);
            outputQue_.EnQue(outputLocal);
            inputQue_.FreeTensor(inputLocal);

            outputLocal = outputQue_.DeQue<half>();
            DataCopy(outputGm_[elemOffset + processed], outputLocal, copyCount);
            outputQue_.FreeTensor(outputLocal);
            processed += copyCount;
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

   private:
    GlobalTensor<float> inputGm_;
    GlobalTensor<half> outputGm_;
    GlobalTensor<uint16_t> flagGm_;

    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> flagQue_;

    uint32_t coreId_ = 0;
    uint32_t queryNum_ = 0;
    uint32_t dim_ = 0;
    uint32_t blockNum_ = 0;
    uint32_t flagCoreNum_ = 0;
};
}  // namespace IndexOps

extern "C" __global__ __aicore__ void fp_to_fp16(GM_ADDR input, GM_ADDR output, GM_ADDR flag, GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    IndexOps::FpToFp16 op;
    op.Init(input, output, flag, &tilingData, &pipe);
    op.Process();
}
