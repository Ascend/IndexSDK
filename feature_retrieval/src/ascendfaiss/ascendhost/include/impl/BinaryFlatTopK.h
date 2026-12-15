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

#pragma once
#include <acl/acl.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace BinaryFlatTopK
{
// Build-time capability only. Runtime ACLNN/launch errors are reported by Select.
bool IsAvailable();
// Fast-path reserve for the supported shapes; Select queries ACLNN and grows on demand.
constexpr size_t WORKSPACE = 16 * 1024 * 1024;
// prepare uses a half summary per 128 codes: 28 * 262144 / 128 * 2 = 112 KiB.
// Together with its 8 KiB pair buffer and two 256-byte tail buffers, this bounds UB use.
constexpr uint32_t MAX_PAGE = 28U * 262144U;
constexpr uint32_t MAX_BATCH = 256;
constexpr uint32_t MAX_K = 256;
inline size_t Align(size_t bytes) { return (bytes + 511) / 512 * 512; }
inline uint32_t Width(uint32_t total) { return ((total + 127) / 128 + 15) / 16 * 16; }
inline uint32_t Selected(uint32_t total, uint32_t k) { return std::min(k, (total + 127) / 128); }
inline uint32_t CandidateWidth(uint32_t total, uint32_t k)
{
    return std::max(Selected(total, k) * 128, (k + 127) / 128 * 128);
}
inline size_t ScratchSize(uint32_t batch, uint32_t total, uint32_t k)
{
    const uint32_t selected = Selected(total, k);
    return Align(batch * Width(total) * sizeof(uint16_t)) + Align(batch * selected * sizeof(uint16_t)) +
           Align(batch * selected * sizeof(int64_t)) + Align(batch * CandidateWidth(total, k) * sizeof(uint16_t)) +
           Align(batch * k * sizeof(int64_t)) + Align(batch * k * sizeof(uint16_t)) +
           Align(batch * k * sizeof(int64_t)) + WORKSPACE;
}
// Requires batch in [1, MAX_BATCH], total in [1, MAX_PAGE], k in [1, MAX_K],
// and a nonzero coreCount from the current device. ScratchSize bytes must be supplied.
// Select synchronizes stream before successful return; callers may then release scratch.
// WORKSPACE is a reserve, not a hard limit: ACLNN's queried requirement grows it on demand.
void Select(void *dist, void *pairs, void *outScores, void *outLabels, void *scratch, uint32_t batch, uint32_t total,
            uint32_t k, uint64_t pageOffset, aclrtStream stream, uint32_t coreCount);
}  // namespace BinaryFlatTopK
