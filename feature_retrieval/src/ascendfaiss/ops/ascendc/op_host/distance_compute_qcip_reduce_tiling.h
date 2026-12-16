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

#ifndef DISTANCE_COMPUTE_QCIP_REDUCE_TILING_H
#define DISTANCE_COMPUTE_QCIP_REDUCE_TILING_H

#include "register/tilingdata_base.h"

namespace optiling
{
BEGIN_TILING_DATA_DEF(DistanceComputeQCIPReduceTilingData)
TILING_DATA_FIELD_DEF(uint32_t, queryNum);
TILING_DATA_FIELD_DEF(uint32_t, centroidNum);
TILING_DATA_FIELD_DEF(uint32_t, dim2);
TILING_DATA_FIELD_DEF(uint32_t, blockNum);
TILING_DATA_FIELD_DEF(uint32_t, flagCoreNum);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(DistanceComputeQCIPReduce, DistanceComputeQCIPReduceTilingData)
}  // namespace optiling

#endif  // DISTANCE_COMPUTE_QCIP_REDUCE_TILING_H
