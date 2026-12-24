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

#include "bm25_top_k.h"
#include "kernel_tiling/kernel_tiling.h"

extern "C" __global__ __aicore__ void bm25_top_k_merge(GM_ADDR partial_scores, GM_ADDR partial_ids, GM_ADDR top_scores,
                                                       GM_ADDR top_ids, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(data, tiling);
    (void)workspace;
    AscendC::TPipe pipe;
    bm25a2a3::TopK top;
    bm25a2a3::MergeInput input;
    top.Init(pipe, top_scores, top_ids, data.k);
    input.Init(pipe);
    constexpr uint32_t fan = bm25a2a3::FAN_IN;
    const uint32_t groups = (data.shardCount + fan - 1) / fan;
    const uint64_t tasks = static_cast<uint64_t>(data.queryCount) * groups;
    for (uint64_t task = AscendC::GetBlockIdx(); task < tasks; task += data.blockNum)
    {
        const uint32_t first = static_cast<uint32_t>(task % groups) * fan;
        const uint32_t left = data.shardCount - first;
        const uint64_t start = ((task / groups) * data.shardCount + first) * data.k;
        // IDs already refer to the entire section, even on the first merge level.
        const bool valid =
            input.Merge(top, partial_scores, partial_ids, start, left < fan ? left : fan, data.k, data.docsPerShard);
        top.Finish(task, valid);
    }
}
