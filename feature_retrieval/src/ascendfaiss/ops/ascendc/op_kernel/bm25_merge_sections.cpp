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

extern "C" __global__ __aicore__ void bm25_merge_sections(GM_ADDR left_scores, GM_ADDR left_ids, GM_ADDR right_scores,
                                                          GM_ADDR right_ids, GM_ADDR right_range, GM_ADDR top_scores,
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
    const auto *range = reinterpret_cast<__gm__ const int32_t *>(right_range);
    const int32_t offset = range[0], count = range[1];
    const bool validRange = offset >= static_cast<int32_t>(data.k) && count > 0 && count <= 2147483647 - offset;
    for (uint32_t q = AscendC::GetBlockIdx(); q < data.queryCount; q += data.blockNum)
    {
        const uint64_t start = static_cast<uint64_t>(q) * data.k;
        const bool valid = validRange && input.Merge(top, left_scores, left_ids, start, 1, data.k, offset) &&
                           input.Merge(top, right_scores, right_ids, start, 1, data.k, count, offset);
        top.Finish(q, valid);
    }
}
