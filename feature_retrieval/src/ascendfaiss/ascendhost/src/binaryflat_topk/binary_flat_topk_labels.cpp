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

extern "C" __global__ __aicore__ void binary_flat_topk_labels(GM_ADDR groups, GM_ADDR ranks, GM_ADDR scores,
                                                              GM_ADDR labels, uint32_t batch, uint32_t total,
                                                              uint32_t selected, uint32_t k, uint64_t pageOffset)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<int64_t> groupGM, rankGM, labelGM;
    GlobalTensor<half> scoreGM;
    groupGM.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(groups));
    rankGM.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(ranks));
    labelGM.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(labels));
    scoreGM.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(scores));
    TPipe pipe;
    TBuf<TPosition::VECCALC> groupBuf, rankBuf, scoreBuf;
    pipe.InitBuffer(groupBuf, 256 * sizeof(int64_t));
    pipe.InitBuffer(rankBuf, 256 * sizeof(int64_t));
    pipe.InitBuffer(scoreBuf, 256 * sizeof(half));
    auto groupsLocal = groupBuf.Get<int64_t>();
    auto ranksLocal = rankBuf.Get<int64_t>();
    auto scoresLocal = scoreBuf.Get<half>();
    for (uint32_t q = GetBlockIdx(); q < batch; q += GetBlockNum())
    {
        DataCopyPad(groupsLocal, groupGM[static_cast<uint64_t>(q) * selected], {1, selected * 8, 0, 0, 0},
                    {false, 0, 0, 0});
        DataCopyPad(ranksLocal, rankGM[static_cast<uint64_t>(q) * k], {1, k * 8, 0, 0, 0}, {false, 0, 0, 0});
        DataCopyPad(scoresLocal, scoreGM[static_cast<uint64_t>(q) * k], {1, k * 2, 0, 0, 0}, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0; i < k; ++i)
        {
            int64_t rank = ranksLocal.GetValue(i);
            int64_t label = -1;
            if (rank >= 0 && rank / BURST < selected && scoreBuf.Get<uint16_t>().GetValue(i) != 0xfbffU)
            {
                int64_t local = groupsLocal.GetValue(rank / BURST) * BURST + rank % BURST;
                if (local >= 0 && local < total)
                {
                    label = pageOffset + local;
                }
            }
            ranksLocal.SetValue(i, label);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(labelGM[static_cast<uint64_t>(q) * k], ranksLocal, {1, k * 8, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
    }
}
