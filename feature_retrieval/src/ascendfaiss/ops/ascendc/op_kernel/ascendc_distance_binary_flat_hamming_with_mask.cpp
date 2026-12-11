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

#include "ascendc_distance_flat_hamming_common.h"

extern "C" __global__ __aicore__ void ascendc_distance_binary_flat_hamming_with_mask(GM_ADDR queries, GM_ADDR shaped,
                                                                                     GM_ADDR actualSize, GM_ADDR mask,
                                                                                     GM_ADDR baseMask, GM_ADDR dist,
                                                                                     GM_ADDR maxDist, GM_ADDR flag,
                                                                                     GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (GetSysWorkSpacePtr() == nullptr)
    {
        return;
    }
    GET_TILING_DATA(tilingData, tiling);
    IndexOps::AscendcDistanceFlatHammingKernel<AscendcDistanceBinaryFlatHammingWithMaskTilingData, true, true> op(
        tilingData);
    if ASCEND_IS_AIV
    {
        op.Init(queries, shaped, actualSize, mask, baseMask, dist, maxDist, flag);
    }
    op.Process();
}
