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
using namespace AscendC;

// Bipolar Hamming scores lie in [-dim, dim], with dim <= 1024, so -65504
// (FP16 bits 0xfbff) is below every valid score. No NaNs enter this comparison.
// Invert negative encodings and flip the sign bit of nonnegative encodings
// to make unsigned bit ordering agree with numerical ordering.
__aicore__ inline uint16_t Ordered(uint16_t value)
{
    return (value & 0x8000U) ? static_cast<uint16_t>(~value) : value ^ 0x8000U;
}

extern "C" __global__ __aicore__ void binary_flat_topk_merge(GM_ADDR currentScores, GM_ADDR currentLabels,
                                                             GM_ADDR bestScores, GM_ADDR bestLabels, uint32_t batch,
                                                             uint32_t k)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<uint16_t> aGM, bGM;
    GlobalTensor<int64_t> aiGM, biGM;
    aGM.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(bestScores));
    bGM.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(currentScores));
    aiGM.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(bestLabels));
    biGM.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(currentLabels));
    TPipe pipe;
    TBuf<TPosition::VECCALC> av, bv, ov, ai, bi, oi;
    pipe.InitBuffer(av, 512);
    pipe.InitBuffer(bv, 512);
    pipe.InitBuffer(ov, 512);
    pipe.InitBuffer(ai, 2048);
    pipe.InitBuffer(bi, 2048);
    pipe.InitBuffer(oi, 2048);
    auto a = av.Get<uint16_t>();
    auto b = bv.Get<uint16_t>();
    auto output = ov.Get<uint16_t>();
    auto aIds = ai.Get<int64_t>();
    auto bIds = bi.Get<int64_t>();
    auto ids = oi.Get<int64_t>();
    for (uint32_t q = GetBlockIdx(); q < batch; q += GetBlockNum())
    {
        uint64_t base = static_cast<uint64_t>(q) * k;
        DataCopyPad(a, aGM[base], {1, k * 2, 0, 0, 0}, {false, 0, 0, 0});
        DataCopyPad(b, bGM[base], {1, k * 2, 0, 0, 0}, {false, 0, 0, 0});
        DataCopyPad(aIds, aiGM[base], {1, k * 8, 0, 0, 0}, {false, 0, 0, 0});
        DataCopyPad(bIds, biGM[base], {1, k * 8, 0, 0, 0}, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        uint32_t left = 0, right = 0;
        for (uint32_t i = 0; i < k; ++i)
        {
            bool takeLeft = right == k || (left < k && Ordered(a.GetValue(left)) >= Ordered(b.GetValue(right)));
            output.SetValue(i, takeLeft ? a.GetValue(left) : b.GetValue(right));
            ids.SetValue(i, takeLeft ? aIds.GetValue(left) : bIds.GetValue(right));
            if (takeLeft)
            {
                ++left;
            }
            else
            {
                ++right;
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(aGM[base], output, {1, k * 2, 0, 0, 0});
        DataCopyPad(aiGM[base], ids, {1, k * 8, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
    }
}
