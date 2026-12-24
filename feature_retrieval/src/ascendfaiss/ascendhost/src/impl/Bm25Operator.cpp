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

#include "ascendhost/include/impl/Bm25Operator.h"

#include <dlfcn.h>
#include <sys/stat.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <string>
#include <system_error>

#include "ascenddaemon/utils/AscendOperator.h"
#include "common/utils/LogUtils.h"

namespace ascend
{
namespace bm25
{
namespace
{
bool IsRegularFile(const std::string& path)
{
    struct stat info
    {
    };
    if (stat(path.c_str(), &info) == 0) return S_ISREG(info.st_mode);

    const int error = errno;
    if (error == ENOENT || error == ENOTDIR) return false;
    throw std::system_error(error, std::generic_category(), "Check BM25 operator API file " + path);
}

std::string JoinPath(const std::string& directory, const char* relativePath)
{
    if (directory.empty() || directory.back() == '/') return directory + relativePath;
    return directory + "/" + relativePath;
}

bool IsMxIndexVendor(const std::string& path)
{
    const auto last = path.find_last_not_of('/');
    if (last == std::string::npos) return false;

    const auto slash = path.rfind('/', last);
    const auto first = slash == std::string::npos ? 0 : slash + 1;
    return path.compare(first, last - first + 1, "mxIndex") == 0;
}

std::string FindBm25Api()
{
    constexpr auto relativeLibrary = "op_api/lib/libcust_opapi.so";
    if (const char* vendorPaths = std::getenv("ASCEND_CUSTOM_OPP_PATH"))
    {
        const std::string paths(vendorPaths);
        size_t begin = 0;
        while (begin < paths.size())
        {
            const size_t end = paths.find(':', begin);
            const auto vendor = paths.substr(begin, end - begin);
            if (IsMxIndexVendor(vendor))
            {
                const auto candidate = JoinPath(vendor, relativeLibrary);
                if (IsRegularFile(candidate)) return candidate;
            }
            if (end == std::string::npos) break;
            begin = end + 1;
        }
    }
    if (const char* oppPath = std::getenv("ASCEND_OPP_PATH"))
    {
        const auto candidate = JoinPath(JoinPath(oppPath, "vendors/mxIndex"), relativeLibrary);
        if (IsRegularFile(candidate)) return candidate;
    }
    throw InvalidState(
        "Install the SDK BM25 operator package for your NPU and set ASCEND_CUSTOM_OPP_PATH or ASCEND_OPP_PATH");
}

template <typename Symbol>
Symbol Resolve(void* library, const char* name)
{
    (void)dlerror();
    auto* address = dlsym(library, name);
    const char* error = dlerror();
    Check(address && !error,
          std::string("Missing BM25 ACLNN symbol ") + name + (error ? ": " + std::string(error) : ""));
    static_assert(sizeof(Symbol) == sizeof(address), "Unexpected BM25 operator symbol pointer size");
    Symbol symbol;
    std::memcpy(&symbol, &address, sizeof(symbol));
    return symbol;
}
}  // namespace

const AclnnApi& AclnnApi::Load()
{
    static const auto api = []
    {
        const auto path = FindBm25Api();
        auto* library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!library)
        {
            const char* error = dlerror();
            throw InvalidState("Cannot load BM25 operator API " + path + ": " + (error ? error : "unknown"));
        }
        try
        {
            // Successful loads stay mapped because the CANN registry retains callbacks.
            return AclnnApi{Resolve<decltype(createTensor)>(library, "aclCreateTensor"),
                            Resolve<decltype(destroyTensor)>(library, "aclDestroyTensor"),
                            Resolve<decltype(markRepeatable)>(library, "aclSetAclOpExecutorRepeatable"),
                            Resolve<decltype(destroyExecutor)>(library, "aclDestroyAclOpExecutor"),
                            Resolve<FusedPrepare>(library, "aclnnBm25FusedScoreTopKGetWorkspaceSize"),
                            Resolve<TreePrepare>(library, "aclnnBm25TopKMergeGetWorkspaceSize"),
                            Resolve<SectionPrepare>(library, "aclnnBm25MergeSectionsGetWorkspaceSize"),
                            Resolve<Execute>(library, "aclnnBm25FusedScoreTopK"),
                            Resolve<Execute>(library, "aclnnBm25TopKMerge"),
                            Resolve<Execute>(library, "aclnnBm25MergeSections")};
        }
        catch (...)
        {
            (void)dlclose(library);
            throw;
        }
    }();
    return api;
}

void CheckAclPointer(const void* aclPointer, const char* operation)
{
    if (aclPointer) return;
    const char* aclErrorDetail = aclGetRecentErrMsg();
    throw std::runtime_error(std::string(operation) +
                             " returned null, detail=" + (aclErrorDetail ? aclErrorDetail : "<none>"));
}

void InitializeModels()
{
    const char* onlineModeSetting = std::getenv("MX_INDEX_USE_ONLINEOP");
    CheckArgument(!onlineModeSetting || std::string(onlineModeSetting) != "1",
                  "BM25 requires offline OM models; unset MX_INDEX_USE_ONLINEOP");
    aclError status = ACL_ERROR_NONE;
    try
    {
        Check(AscendOperatorManager::Init("modelpath", &status), "BM25 requires offline OM model initialization");
    }
    catch (...)
    {
        if (status != ACL_ERROR_NONE && status != ACL_ERROR_REPEAT_INITIALIZE)
            Require(status, "aclopSetModelDir BM25 OM loading");
        throw;
    }
}

void* DeviceAllocations::Allocate(size_t bytes)
{
    if (!bytes) return nullptr;
    allocations.reserve(allocations.size() + 1);
    void* memory = nullptr;
    Require(aclrtMalloc(&memory, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "allocate BM25 device arena");
    CheckAclPointer(memory, "aclrtMalloc");
    allocations.push_back(memory);
    return memory;
}

bool DeviceAllocations::Close()
{
    if (allocations.empty()) return true;
    if (executionStream && aclrtSynchronizeStream(executionStream) != ACL_ERROR_NONE) return false;
    while (!allocations.empty())
    {
        if (aclrtFree(allocations.back()) != ACL_ERROR_NONE) return false;
        allocations.pop_back();
    }
    return true;
}
DeviceAllocations::~DeviceAllocations() { Close(); }
}  // namespace bm25
}  // namespace ascend
