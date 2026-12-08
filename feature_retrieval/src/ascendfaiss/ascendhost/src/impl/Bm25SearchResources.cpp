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

#include "ascendhost/include/impl/Bm25SearchResources.h"

#include <algorithm>
#include <array>
#include <cstddef>

#include "acl/acl_rt.h"
#include "common/utils/LogUtils.h"
namespace bm25search
{
void PlanResources::CheckGuards() const
{
    GetRuntime().RequireCurrentContext();
    std::array<unsigned char, 64> actualGuardBytes{};
    for (const auto& memoryGuard : memoryGuards)
        for (size_t offset : {size_t(0), size_t(64) + memoryGuard.dataBytes})
        {
            Require(aclrtMemcpy(actualGuardBytes.data(), 64, memoryGuard.baseAddress + offset, 64,
                                ACL_MEMCPY_DEVICE_TO_HOST),
                    "read BM25 plan arena guard");
            Check(std::all_of(actualGuardBytes.begin(), actualGuardBytes.end(),
                              [](unsigned char value) { return value == 0xa7; }),
                  "Plan arena guard overwritten");
        }
}

void PlanResources::CloseChecked()
{
    if (closed) return;
    const auto& execution = GetRuntime();
    execution.RequireCurrentContext();
    // Even a failed asynchronous submission can have queued earlier tree levels.
    if (execution.executionStream)
        Require(aclrtSynchronizeStream(execution.executionStream), "synchronize BM25 before cleanup");
    offlineOperators.clear();  // aclopDestroyHandle is a void API; descriptors are owned by AscendOperator.
    while (!executors.empty())
    {
        Require(aclnnApi->destroyExecutor(executors.back()), "destroy BM25 ACLNN executor");
        executors.pop_back();
    }
    while (!tensors.empty())
    {
        Require(aclnnApi->destroyTensor(tensors.back()), "destroy BM25 ACLNN tensor");
        tensors.pop_back();
    }
    while (!dataBuffers.empty())
    {
        Require(aclDestroyDataBuffer(dataBuffers.back()), "destroy BM25 aclDataBuffer");
        dataBuffers.pop_back();
    }
    while (!pinnedHostAllocations.empty())
    {
        Require(aclrtFreeHost(pinnedHostAllocations.back()), "free BM25 pinned arena");
        pinnedHostAllocations.pop_back();
    }
    while (!deviceAllocations.allocations.empty())
    {
        Require(aclrtFree(deviceAllocations.allocations.back()), "free BM25 device arena");
        deviceAllocations.allocations.pop_back();
    }
    deviceAllocations.executionStream = nullptr;
    runtime.CloseChecked();
    sharedRuntimeLease_.reset();
    closed = true;
}

bool PlanResources::Close() noexcept
{
    ascend::bm25::ErrorInfo error;
    if (ascend::bm25::InvokeSdkOperation([this] { CloseChecked(); }, &error) == ascend::APP_ERR_OK)
    {
        return true;
    }
    APP_LOG_ERROR("BM25 plan cleanup failed (ACL code=%lld): %s", static_cast<long long>(error.aclCode),
                  error.message.data());
    return false;
}

PlanResources::~PlanResources()
{
    if (!Close())
    {
        // If synchronization fails, no referenced address/handle or owner may be released.
        APP_LOG_ERROR("%s", "BM25 cleanup: OM plan resources retained until process exit");
        for (auto& offlineOperator : offlineOperators) (void)offlineOperator.release();
        executors.clear();
        tensors.clear();
        dataBuffers.clear();
        deviceAllocations.allocations.clear();
        pinnedHostAllocations.clear();
        deviceAllocations.executionStream = nullptr;
        runtime.RetainResourcesUntilProcessExit();
        (void)sharedRuntimeLease_.release();
    }
}
}  // namespace bm25search
