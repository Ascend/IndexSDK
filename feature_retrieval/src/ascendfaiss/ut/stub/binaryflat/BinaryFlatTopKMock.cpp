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

#include <algorithm>

#include "BinaryFlatTopK.h"

namespace BinaryFlatTopK
{
bool IsAvailable() { return true; }
void Select(void *, void *, void *outScores, void *outLabels, void *, uint32_t batch, uint32_t, uint32_t k, uint64_t,
            aclrtStream, uint32_t)
{
    std::fill_n(static_cast<uint16_t *>(outScores), static_cast<size_t>(batch) * k, 0xfbffU);
    std::fill_n(static_cast<int64_t *>(outLabels), static_cast<size_t>(batch) * k, -1);
}
}  // namespace BinaryFlatTopK
