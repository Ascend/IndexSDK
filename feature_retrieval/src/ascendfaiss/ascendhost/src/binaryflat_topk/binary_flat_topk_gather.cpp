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

constexpr uint32_t BLOCK = 262144;
constexpr uint32_t BURST = 128;

extern "C" __global__ __aicore__ void binary_flat_topk_gather(GM_ADDR dist, GM_ADDR groups, GM_ADDR candidates,
                                                              uint32_t batch, uint32_t total, uint32_t selected,
                                                              uint32_t candidateWidth)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<half> input, output;
    GlobalTensor<int64_t> indices;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(dist));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(candidates));
    indices.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(groups));
    TPipe pipe;
    TBuf<TPosition::VECCALC> indexBuf, valueBuf;
    pipe.InitBuffer(indexBuf, 256 * sizeof(int64_t));
    pipe.InitBuffer(valueBuf, 256 * BURST * sizeof(half));
    auto ids = indexBuf.Get<int64_t>();
    auto values = valueBuf.Get<half>();
    for (uint32_t q = GetBlockIdx(); q < batch; q += GetBlockNum())
    {
        Duplicate(values, static_cast<half>(-65504.0), candidateWidth);
        DataCopyPad(ids, indices[static_cast<uint64_t>(q) * selected], {1, selected * 8, 0, 0, 0}, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0; i < selected; ++i)
        {
            uint32_t first = static_cast<uint32_t>(ids.GetValue(i)) * BURST;
            if (first >= total)
            {
                continue;
            }
            uint32_t count = total - first < BURST ? total - first : BURST;
            uint64_t base = (static_cast<uint64_t>(first / BLOCK) * batch + q) * BLOCK + first % BLOCK;
            DataCopyPad(values[i * BURST], input[base], {1, count * 2, 0, 0, 0},
                        {true, 0, static_cast<uint8_t>((16 - count % 16) % 16), static_cast<half>(-65504.0)});
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(output[static_cast<uint64_t>(q) * candidateWidth], values, candidateWidth);
        PipeBarrier<PIPE_ALL>();
    }
}
