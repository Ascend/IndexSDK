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

#include "distance_ivfsp_l2_mins_common.h"

extern "C" __global__ __aicore__ void distance_ivf_sp_int_l2_mins(GM_ADDR query, GM_ADDR codebook, GM_ADDR base,
                                                                  GM_ADDR preNorm, GM_ADDR vdiff, GM_ADDR vmin,
                                                                  GM_ADDR size, GM_ADDR codebookOffset,
                                                                  GM_ADDR baseOffset, GM_ADDR normOffset,
                                                                  GM_ADDR distance, GM_ADDR minDistance, GM_ADDR flag,
                                                                  GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    IndexOps::IVFSP::L2MinsFillKernel op;
    op.Init(query, codebook, base, nullptr, preNorm, vdiff, vmin, size, codebookOffset, baseOffset, normOffset,
            distance, minDistance, flag, &tilingData, &pipe);
    op.Process();
}
