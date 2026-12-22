/*
 * -------------------------------------------------------------------------
 * This file is part of the IndexSDK project.
 * Copyright (c) 2025 Huawei Technologies Co.,Ltd.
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

#ifndef ASCENDHOST_INDEXIVFSPSQ_L2_AICPU_INTERNAL_INCLUDED
#define ASCENDHOST_INDEXIVFSPSQ_L2_AICPU_INTERNAL_INCLUDED

#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#include "common/ErrorCode.h"
#include "common/utils/LogUtils.h"

namespace ascendSearch
{
namespace ivfsp_internal
{

constexpr int FILTER_SIZE = 6;

inline int16_t Fp16ToOrderedKey(uint16_t bits)
{
    return (bits & 0x8000U) ? static_cast<int16_t>(-static_cast<int32_t>(bits & 0x7fffU)) : static_cast<int16_t>(bits);
}

// Successful requests already synchronize at their existing dependency boundaries.
// Drain queued work only when a request exits early or throws.
class StreamFailureGuard
{
   public:
    explicit StreamFailureGuard(aclrtStream stream, int &state, aclrtStream alternate = nullptr)
        : stream_(stream), alternate_(alternate), state_(state)
    {
    }
    StreamFailureGuard(const StreamFailureGuard &) = delete;
    StreamFailureGuard &operator=(const StreamFailureGuard &) = delete;
    ~StreamFailureGuard()
    {
        if (!complete_)
        {
            if (aclrtSynchronizeStream(stream_) != ACL_SUCCESS)
            {
                state_ = -2;
                APP_LOG_ERROR("Failed to drain IVFSP stream after an error; destroy the index before reuse");
            }
            if (alternate_ != nullptr && aclrtSynchronizeStream(alternate_) != ACL_SUCCESS)
            {
                state_ = -2;
                APP_LOG_ERROR("Failed to drain IVFSP alternate stream after an error");
            }
        }
    }
    void Complete() { complete_ = true; }

   private:
    aclrtStream stream_;
    aclrtStream alternate_;
    int &state_;
    bool complete_ = false;
};

inline APP_ERROR EnsurePinnedHostBuffer(void *&buf, size_t &capacity, size_t requiredBytes)
{
    if (capacity >= requiredBytes)
    {
        return APP_ERR_OK;
    }
    void *next = nullptr;
    auto ret = aclrtMallocHost(&next, requiredBytes);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Pinned host allocation failed %d",
                             static_cast<int>(ret));
    if (buf != nullptr)
    {
        (void)aclrtFreeHost(buf);
    }
    buf = next;
    capacity = requiredBytes;
    return APP_ERR_OK;
}

// The masked operator models are only shipped for q=4 and q=9 in the
// generic 910B package.  Keep its dispatcher separate from the unmasked
// path, which has a q=2 model for small requests.
inline int GetFilterQueryBatch(int queryNum)
{
    if (queryNum == 9)
    {
        return 9;
    }
    if (queryNum >= 4)
    {
        return 4;
    }
    return 1;
}

inline int GetCidQueryBatch(int queryNum)
{
    for (int batch : {256, 128, 64, 32, 16, 9, 8, 4, 2})
    {
        if (queryNum >= batch)
        {
            return batch;
        }
    }
    return 1;
}

}  // namespace ivfsp_internal
}  // namespace ascendSearch

#endif  // ASCENDHOST_INDEXIVFSPSQ_L2_AICPU_INTERNAL_INCLUDED
