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

#include "ascendhost/include/impl/Bm25Runtime.h"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

#include "acl/acl_rt.h"
#include "ascendhost/include/impl/Bm25Error.h"
#include "common/utils/LogUtils.h"

namespace ascend
{
namespace bm25
{
void RequireAcl(aclError aclStatusCode, const char* operation)
{
    if (aclStatusCode == ACL_ERROR_NONE)
    {
        return;
    }
    const char* aclErrorDetail = aclGetRecentErrMsg();
    throw DeviceError(aclStatusCode, std::string(operation) + " failed, code=" + std::to_string(aclStatusCode) +
                                         ", detail=" + (aclErrorDetail ? aclErrorDetail : "<none>"));
}

void Runtime::Initialize(int deviceId, const RuntimeBinding& runtimeBinding)
{
    CheckArgument(!boundContext && !executionStream && !resourceOwnerLease_, "Runtime already initialized");
    CheckArgument(deviceId >= 0 && runtimeBinding.callerContext, "A device and an active ACL context are required");
    aclrtContext currentContext = nullptr;
    int32_t currentDeviceId = -1;
    RequireAcl(aclrtGetCurrentContext(&currentContext), "get SDK context");
    RequireAcl(aclrtGetDevice(&currentDeviceId), "get SDK device");
    CheckArgument(currentContext == runtimeBinding.callerContext && currentDeviceId == deviceId,
                  "SDK context/device is not current");
    if (runtimeBinding.resourceOwner)
    {
        resourceOwnerLease_ = std::make_unique<std::shared_ptr<void>>(runtimeBinding.resourceOwner);
    }
    boundContext = currentContext;
    // A dedicated stream isolates BM25 work from the caller's shared stream.
    aclrtStream createdStream = nullptr;
    RequireAcl(aclrtCreateStream(&createdStream), "create BM25 stream");
    if (!createdStream)
    {
        throw std::runtime_error("ACL returned a null stream");
    }
    executionStream = createdStream;
}

void Runtime::RequireCurrentContext() const
{
    if (!boundContext) return;
    aclrtContext currentContext = nullptr;
    RequireAcl(aclrtGetCurrentContext(&currentContext), "get bound BM25 context");
    CheckArgument(currentContext == boundContext, "Activate the bound SDK context before calling BM25");
}

void Runtime::CloseChecked()
{
    RequireCurrentContext();
    if (executionStream)
    {
        RequireAcl(aclrtSynchronizeStream(executionStream), "synchronize BM25 stream");
        RequireAcl(aclrtDestroyStream(executionStream), "destroy BM25 stream");
        executionStream = nullptr;
    }
    boundContext = nullptr;
    resourceOwnerLease_.reset();
}

bool Runtime::Close() noexcept
{
    ErrorInfo error;
    if (InvokeSdkOperation([this] { CloseChecked(); }, &error) == APP_ERR_OK)
    {
        return true;
    }
    APP_LOG_ERROR("BM25 runtime cleanup failed (ACL code=%lld): %s", static_cast<long long>(error.aclCode),
                  error.message.data());
    return false;
}

void Runtime::RetainResourcesUntilProcessExit() noexcept
{
    // The SDK proxy may reset the device when its last reference is released.
    // Preserve that reference too when pending OM work cannot be safely destroyed.
    (void)resourceOwnerLease_.release();
    executionStream = nullptr;
    boundContext = nullptr;
}

Runtime::~Runtime()
{
    if (!Close())
    {
        APP_LOG_ERROR("%s", "BM25 cleanup: BM25 runtime retained until process exit");
        RetainResourcesUntilProcessExit();
    }
}
}  // namespace bm25
}  // namespace ascend
