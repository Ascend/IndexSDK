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
constexpr uint32_t BURSTS = BLOCK / BURST;

extern "C" __global__ __aicore__ void binary_flat_topk_prepare(GM_ADDR dist, GM_ADDR pairs, GM_ADDR summaries,
                                                               uint32_t batch, uint32_t total, uint32_t width)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<half> distances, input, output;
    distances.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(dist));
    input.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(pairs));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(summaries));
    TPipe pipe;
    TBuf<TPosition::VECCALC> pairBuf, rowBuf, tailBuf, reduceBuf;
    pipe.InitBuffer(pairBuf, BURSTS * 2 * sizeof(half));
    pipe.InitBuffer(rowBuf, width * sizeof(half));
    pipe.InitBuffer(tailBuf, BURST * sizeof(half));
    pipe.InitBuffer(reduceBuf, BURST * sizeof(half));
    auto source = pairBuf.Get<half>();
    auto row = rowBuf.Get<half>();
    auto tail = tailBuf.Get<half>();
    auto reduced = reduceBuf.Get<half>();
    for (uint32_t q = GetBlockIdx(); q < batch; q += GetBlockNum())
    {
        Duplicate(row, static_cast<half>(-65504.0), width);
        PipeBarrier<PIPE_ALL>();
        uint32_t fullBursts = total / BURST;
        for (uint32_t offset = 0; offset < fullBursts; offset += BURSTS)
        {
            uint32_t count = fullBursts - offset < BURSTS ? fullBursts - offset : BURSTS;
            uint64_t base = (static_cast<uint64_t>(offset / BURSTS) * batch + q) * BURSTS * 2;
            DataCopyPad(source, input[base], {1, count * 4, 0, 0, 0}, {false, 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
            uint64_t reserved = 0;
            GatherMask(row[offset], source, 1, true, count * 2, {1, 1, 8, 0}, reserved);
            PipeBarrier<PIPE_ALL>();
        }
        if (total % BURST != 0)
        {
            uint32_t first = fullBursts * BURST;
            uint32_t count = total % BURST;
            uint64_t base = (static_cast<uint64_t>(first / BLOCK) * batch + q) * BLOCK + first % BLOCK;
            Duplicate(tail, static_cast<half>(-65504.0), BURST);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(tail, distances[base], {1, count * 2, 0, 0, 0},
                        {true, 0, static_cast<uint8_t>((16 - count % 16) % 16), static_cast<half>(-65504.0)});
            PipeBarrier<PIPE_ALL>();
            WholeReduceMax(reduced, tail, BURST, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_ALL>();
            row.SetValue(fullBursts, reduced.GetValue(0));
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(output[static_cast<uint64_t>(q) * width], row, width);
        PipeBarrier<PIPE_ALL>();
    }
}
