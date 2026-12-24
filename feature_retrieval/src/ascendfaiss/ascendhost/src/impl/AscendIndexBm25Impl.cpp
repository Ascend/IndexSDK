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

#include "ascendhost/include/impl/AscendIndexBm25Impl.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include "acl/acl_rt.h"
#include "ascendhost/include/impl/Bm25Error.h"
#include "ascendhost/include/impl/Bm25SearchPlan.h"
#include "common/utils/LogUtils.h"
#include "common/utils/SocUtils.h"
#include "securec.h"
namespace bm25large
{
namespace
{
// Set MX_INDEX_BM25_CHECK_GUARDS=1 before creating the first BM25 index in the process.
bool GuardChecksEnabled()
{
    static const bool enabled = []
    {
        const char* value = std::getenv("MX_INDEX_BM25_CHECK_GUARDS");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

bool IsAscendA2()
{
    const auto& soc = faiss::ascend::SocUtils::GetInstance();
    return soc.IsAscend910B() && !soc.IsAscendA3();
}

std::string Bm25Option(const char* name, const char* fallback = "1")
{
    const char* value = std::getenv(name);
    return value ? value : fallback;
}

bool BoundedManagedLayout(const std::string& mode)
{
    return mode == "bounded" || mode == "compact" || mode == "striped";
}

uint64_t SmallIndexShards(const std::string& value)
{
    CheckPlanArgument(value.size() == 1 && value[0] >= '1' && value[0] <= '8', "Expected BM25 shard count 1..8");
    return static_cast<uint64_t>(value[0] - '0');
}

size_t CheckedPostingCount(const Index& index)
{
    ascend::bm25::CheckArgument(index.offsets.size() == index.idf.size() + 1,
                                "BM25 posting offsets and IDF counts differ");
    ascend::bm25::CheckArgument(index.docs.size() == index.tf.size(), "BM25 posting ID and TF counts differ");
    return index.docs.size();
}

void AppendTensorDescriptor(ascend::AscendOpDesc& operatorDescriptor, bool isInput, aclDataType dataType,
                            std::initializer_list<int64_t> dimensions)
{
    // Reserve before acquisition, so descriptor ownership cannot be lost to vector allocation.
    auto& tensorDescriptors = isInput ? operatorDescriptor.inputDesc : operatorDescriptor.outputDesc;
    tensorDescriptors.reserve(tensorDescriptors.size() + 1);
    auto* tensorDescriptor = aclCreateTensorDesc(dataType, dimensions.size(), dimensions.begin(), ACL_FORMAT_ND);
    ascend::bm25::CheckAclPointer(tensorDescriptor, "aclCreateTensorDesc");
    tensorDescriptors.push_back(tensorDescriptor);
}
void SetIntAttribute(ascend::AscendOpDesc& operatorDescriptor, const char* attributeName, int64_t value)
{
    ascend::bm25::CheckAclPointer(operatorDescriptor.opAttr, "aclopCreateAttr");
    Require(aclopSetAttrInt(operatorDescriptor.opAttr, attributeName, value), attributeName);
}

void AppendTreeCandidates(ascend::AscendOpDesc& desc, bool isInput, const Plan& plan, uint64_t listCount)
{
    for (const auto type : {ACL_FLOAT, ACL_INT32})
    {
        AppendTensorDescriptor(
            desc, isInput, type,
            {static_cast<int64_t>(plan.queryCount), static_cast<int64_t>(listCount), static_cast<int64_t>(plan.topK)});
    }
}

ascend::AscendOpDesc FusedDescriptor(const Plan& plan, size_t queryWordCapacity, uint64_t denseCapacity)
{
    ascend::AscendOpDesc desc("Bm25FusedScoreTopK");
    AppendTensorDescriptor(desc, true, ACL_INT64, {static_cast<int64_t>(plan.vocabSize * (plan.leafCount + 1))});
    AppendTensorDescriptor(desc, true, ACL_INT32, {static_cast<int64_t>(plan.postingCount)});
    AppendTensorDescriptor(desc, true, ACL_FLOAT, {static_cast<int64_t>(plan.postingCount + denseCapacity)});
    AppendTensorDescriptor(desc, true, ACL_FLOAT, {static_cast<int64_t>(plan.paddedDocumentCount)});
    AppendTensorDescriptor(desc, true, ACL_FLOAT, {static_cast<int64_t>(plan.vocabSize)});
    AppendTensorDescriptor(desc, true, ACL_INT64, {static_cast<int64_t>(plan.queryCount + 1)});
    AppendTensorDescriptor(desc, true, ACL_INT32, {static_cast<int64_t>(std::max<size_t>(1, queryWordCapacity))});
    AppendTreeCandidates(desc, false, plan, plan.leafCount);
    AppendTensorDescriptor(desc, false, ACL_FLOAT, {1});
    SetIntAttribute(desc, "k", plan.topK);
    SetIntAttribute(desc, "shards", plan.leafCount);
    SetIntAttribute(desc, "diagnostic_mode", 0);
    return desc;
}

ascend::AscendOpDesc TreeMergeDescriptor(const Plan& plan, size_t level)
{
    ascend::AscendOpDesc desc("Bm25TopKMerge");
    AppendTreeCandidates(desc, true, plan, plan.levelListCounts[level - 1]);
    AppendTreeCandidates(desc, false, plan, plan.levelListCounts[level]);
    SetIntAttribute(desc, "k", plan.topK);
    // Leaf Top-K lists can contain zero-score padding IDs, which lose ties to real IDs.
    SetIntAttribute(desc, "doc_count", plan.paddedDocumentCount);
    return desc;
}

PlannedResult ReadResults(const bm25plan::PacketLayout& layout, const void* resultHost, uint64_t documentCount)
{
    PlannedResult result;
    result.scores.resize(layout.queryCount * layout.topK);
    result.ids.resize(result.scores.size());
    std::memcpy(result.scores.data(), resultHost, CheckedByteSize(result.scores.size(), sizeof(float)));
    std::memcpy(result.ids.data(), static_cast<const unsigned char*>(resultHost) + layout.idOffsetBytes,
                CheckedByteSize(result.ids.size(), sizeof(int32_t)));
    for (size_t i = 0; i < result.ids.size(); ++i)
    {
        Check(result.ids[i] >= 0 && static_cast<uint64_t>(result.ids[i]) < documentCount &&
                  std::isfinite(result.scores[i]) && result.scores[i] >= 0,
              "Invalid real-document result");
        if (i % layout.topK)
            Check(result.scores[i - 1] > result.scores[i] ||
                      (result.scores[i - 1] == result.scores[i] && result.ids[i - 1] < result.ids[i]),
                  "Strict global ranking failure");
    }
    return result;
}

void CheckDeviceMemoryCapacity(uint64_t requiredDeviceBytes, const char* errorMessage)
{
    size_t freeDeviceBytes = 0;
    size_t totalDeviceBytes = 0;
    Require(aclrtGetMemInfo(ACL_HBM_MEM, &freeDeviceBytes, &totalDeviceBytes), "query actual free device memory");
    const auto limit = freeDeviceBytes / 5 * 4 + freeDeviceBytes % 5 * 4 / 5;
    Check(totalDeviceBytes > 0 && requiredDeviceBytes <= limit, errorMessage);
}
}  // namespace

void AscendIndexBm25Impl::PrepareOfflineOperators()
{
    operatorInvocations.reserve(levelBuffers.size());
    searchResources.offlineOperators.reserve(levelBuffers.size());
    for (size_t level = 0; level < levelBuffers.size(); ++level)
    {
        const char* operatorName = level == 0 ? "Bm25FusedScoreTopK" : "Bm25TopKMerge";
        auto operatorDescriptor = level == 0
                                      ? FusedDescriptor(searchPlan, queryPacketLayout.wordCapacity, denseCapacity)
                                      : TreeMergeDescriptor(searchPlan, level);
        OfflineOperatorInvocation invocation{};
        if (level == 0)
        {
            invocation.inputBuffers.assign(std::begin(indexDataBuffers), std::end(indexDataBuffers));
            invocation.inputBuffers.push_back(queryOffsetsBuffer);
            invocation.inputBuffers.push_back(queryWordsBuffer);
        }
        else
        {
            invocation.inputBuffers = {levelBuffers[level - 1].scoresBuffer, levelBuffers[level - 1].idsBuffer};
        }
        invocation.outputBuffers = {levelBuffers[level].scoresBuffer, levelBuffers[level].idsBuffer};
        if (level == 0)
        {
            invocation.outputBuffers.push_back(unusedDebugOutputBuffer);
        }
        searchResources.offlineOperators.push_back(std::make_unique<ascend::AscendOperator>(operatorDescriptor));
        invocation.offlineOperator = searchResources.offlineOperators.back().get();
        // CANN matches op type, all descriptors and attributes against the loaded OMs here.
        Require(
            invocation.offlineOperator->initWithStatus(),
            (std::string("aclopCreateHandle OM match ") + operatorName + " level=" + std::to_string(level)).c_str());
        APP_LOG_INFO("BM25 OM matched %s level=%zu Q=%lu lists=%lu K=%lu", operatorName, level, searchPlan.queryCount,
                     searchPlan.levelListCounts[level], searchPlan.topK);
        operatorInvocations.push_back(std::move(invocation));
    }
}

void AscendIndexBm25Impl::ExecuteOfflineOperators()
{
    for (size_t level = 0; level < operatorInvocations.size(); ++level)
    {
        auto& invocation = operatorInvocations[level];
        Require(invocation.offlineOperator->execWithStatus(invocation.inputBuffers, invocation.outputBuffers,
                                                           searchResources.runtime.executionStream),
                (std::string("aclopExecWithHandle BM25 OM level=") + std::to_string(level)).c_str());
    }
}

void AscendIndexBm25Impl::UploadQueries()
{
    Require(
        aclrtMemcpyAsync(queryInputDevice, queryPacketLayout.inputBytes, queryInputHost, queryPacketLayout.inputBytes,
                         ACL_MEMCPY_HOST_TO_DEVICE, searchResources.runtime.executionStream),
        "large query H2D");
}

void AscendIndexBm25Impl::DownloadResults()
{
    Require(aclrtMemcpyAsync(resultOutputHost, queryPacketLayout.outputBytes, resultOutputDevice,
                             queryPacketLayout.outputBytes, ACL_MEMCPY_DEVICE_TO_HOST,
                             searchResources.runtime.executionStream),
            "large topK D2H");
}

PlannedResult AscendIndexBm25Impl::ReadSearchResults()
{
    return ReadResults(queryPacketLayout, resultOutputHost, searchPlan.documentCount);
}

AscendIndexBm25Impl::AscendIndexBm25Impl(const Index& sourceIndex, int deviceId, uint64_t queryCount, uint64_t topK,
                                         uint64_t queryWordCapacity, const ascend::bm25::RuntimeBinding& runtimeBinding)
    : indexData(sourceIndex),
      searchPlan(sourceIndex.norm.size(), sourceIndex.idf.size(), CheckedPostingCount(sourceIndex), queryCount, topK,
                 queryWordCapacity, SmallIndexShards(Bm25Option("MX_INDEX_BM25_OM_SHARDS"))),
      queryPacketLayout(queryCount, queryWordCapacity, topK)
{
    auto& runtime = searchResources.runtime;
    runtime.Initialize(deviceId, runtimeBinding);
    searchResources.deviceAllocations.executionStream = runtime.executionStream;
    ascend::bm25::InitializeModels();
    const auto dense = Bm25Option("MX_INDEX_BM25_OM_DENSE", "0");
    CheckPlanArgument(dense == "0" || dense == "1" || dense == "2", "Expected MX_INDEX_BM25_OM_DENSE=0, 1 or 2");
    if (dense != "0") denseCapacity = DenseCapacity(searchPlan.postingCount);
    // Distinct tensor shape keeps score and TF models incompatible even in a shared OM directory.
    const bool precomputed = dense == "2" && denseCapacity > 1;
    if (precomputed) --denseCapacity;
    CheckDeviceMemoryCapacity(searchPlan.plannedDeviceBytes + denseCapacity * sizeof(float),
                              "Index/tree/arenas exceed 80% of actual free memory");
    paddedDocumentNorms = indexData.norm;
    paddedDocumentNorms.resize(searchPlan.paddedDocumentCount, 1.0F);
    postingDirectory =
        bm25plan::BuildPostingDirectory(indexData.offsets, indexData.docs, searchPlan.paddedDocumentCount,
                                        searchPlan.leafCount, searchPlan.documentCount);
    auto denseRows = DenseRows(indexData, postingDirectory, searchPlan.leafCount,
                               searchPlan.paddedDocumentCount / searchPlan.leafCount, denseCapacity);
    indexHostData[0] = postingDirectory.data();
    indexHostData[1] = indexData.docs.data();
    indexHostData[2] = indexData.tf.data();
    indexHostData[3] = paddedDocumentNorms.data();
    indexHostData[4] = indexData.idf.data();
    const uint64_t indexElementCounts[5] = {postingDirectory.size(), indexData.docs.size(),
                                            indexData.tf.size() + denseCapacity, paddedDocumentNorms.size(),
                                            indexData.idf.size()};
    for (size_t bufferIndex = 0; bufferIndex < 5; ++bufferIndex)
    {
        indexByteSizes[bufferIndex] = CheckedByteSize(indexElementCounts[bufferIndex], bufferIndex ? 4 : 8);
        auto* indexDeviceMemory = searchResources.AllocateDeviceMemory(indexByteSizes[bufferIndex]);
        indexDataBuffers[bufferIndex] =
            searchResources.CreateDataBuffer(indexDeviceMemory, indexByteSizes[bufferIndex]);
        const size_t bytes = bufferIndex == 2 ? indexData.tf.size() * sizeof(float) : indexByteSizes[bufferIndex];
        if (bufferIndex == 2 && precomputed)
        {
            UploadContributions(
                indexData,
                [&](size_t base, const float* values, size_t count)
                {
                    Require(aclrtMemcpy(static_cast<float*>(indexDeviceMemory) + base, bytes - base * sizeof(float),
                                        values, count * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE),
                            "upload immutable BM25 contributions");
                });
        }
        else
        {
            Require(aclrtMemcpy(indexDeviceMemory, indexByteSizes[bufferIndex], indexHostData[bufferIndex], bytes,
                                ACL_MEMCPY_HOST_TO_DEVICE),
                    "one-time large index upload");
        }
        if (bufferIndex == 2 && !denseRows.empty())
            Require(aclrtMemcpy(static_cast<unsigned char*>(indexDeviceMemory) + bytes, denseCapacity * sizeof(float),
                                denseRows.data(), denseRows.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE),
                    "upload dense BM25 rows");
    }
    queryInputHost = searchResources.AllocatePinnedHostMemory(queryPacketLayout.inputBytes);
    resultOutputHost = searchResources.AllocatePinnedHostMemory(queryPacketLayout.outputBytes);
    queryInputDevice = searchResources.AllocateDeviceMemory(queryPacketLayout.inputBytes);
    resultOutputDevice = searchResources.AllocateDeviceMemory(queryPacketLayout.outputBytes);
    unusedDebugOutputDevice = searchResources.AllocateDeviceMemory(4);
    queryOffsetsBuffer = searchResources.CreateDataBuffer(queryInputDevice, CheckedByteSize(queryCount + 1, 8));
    queryWordsBuffer = searchResources.CreateDataBuffer(
        static_cast<unsigned char*>(queryInputDevice) + queryPacketLayout.wordOffsetBytes,
        CheckedByteSize(queryWordCapacity ? queryWordCapacity : 1, 4));
    unusedDebugOutputBuffer = searchResources.CreateDataBuffer(unusedDebugOutputDevice, 4);
    for (size_t levelIndex = 0; levelIndex < searchPlan.levelListCounts.size(); ++levelIndex)
    {
        TopKLevelBuffers levelOutputBuffers;
        const auto candidateCount = searchPlan.queryCount * searchPlan.levelListCounts[levelIndex] * searchPlan.topK;
        if (levelIndex + 1 == searchPlan.levelListCounts.size())
        {
            levelOutputBuffers.scoresDevice = resultOutputDevice;
            levelOutputBuffers.idsDevice =
                static_cast<unsigned char*>(resultOutputDevice) + queryPacketLayout.idOffsetBytes;
        }
        else
        {
            levelOutputBuffers.scoresDevice = searchResources.AllocateDeviceMemory(CheckedByteSize(candidateCount, 4));
            levelOutputBuffers.idsDevice = searchResources.AllocateDeviceMemory(CheckedByteSize(candidateCount, 4));
        }
        levelOutputBuffers.scoresBuffer =
            searchResources.CreateDataBuffer(levelOutputBuffers.scoresDevice, CheckedByteSize(candidateCount, 4));
        levelOutputBuffers.idsBuffer =
            searchResources.CreateDataBuffer(levelOutputBuffers.idsDevice, CheckedByteSize(candidateCount, 4));
        levelBuffers.push_back(levelOutputBuffers);
    }
    const Queries emptyQueryBatch(queryCount);
    PrepareOfflineOperators();
    auto bootstrapResult = Search(emptyQueryBatch);
    for (size_t resultIndex = 0; resultIndex < bootstrapResult.ids.size(); ++resultIndex)
        Check(bootstrapResult.scores[resultIndex] == 0 &&
                  bootstrapResult.ids[resultIndex] == static_cast<int32_t>(resultIndex % topK),
              "Padded merge empty bootstrap failed");
    APP_LOG_INFO("BM25 OM bootstrap executed and synchronized: %zu offline operators", operatorInvocations.size());
}

PlannedResult AscendIndexBm25Impl::Search(const Queries& queries)
{
    if (searchFailed)
    {
        throw ascend::bm25::InvalidState("BM25 execution failed; create a new object");
    }
    searchResources.runtime.RequireCurrentContext();
    // Packing validates the complete request before writing the reusable input arena.
    // A rejected request has submitted no work and must not invalidate the session.
    queryPacketLayout.Pack(queries, queryInputHost);
    try
    {
        UploadQueries();
        ExecuteOfflineOperators();
        DownloadResults();
        Require(aclrtSynchronizeStream(searchResources.runtime.executionStream), "complete Search through result D2H");
        if (GuardChecksEnabled())
        {
            searchResources.CheckGuards();
        }
        return ReadSearchResults();
    }
    catch (...)
    {
        searchFailed = true;
        throw;
    }
}

namespace
{
using ascend::bm25::AclnnApi;
using ascend::bm25::CheckArgument;
using ascend::bm25::Runtime;
using bm25search::PlanResources;

void* UploadBuffer(PlanResources& resources, const void* source, size_t bytes,
                   const char* operation = "upload BM25 device buffer")
{
    auto* device = resources.AllocateDeviceMemory(bytes);
    // Complete the copy before the caller releases temporary vectors or stack buffers.
    Require(aclrtMemcpy(device, bytes, source, bytes, ACL_MEMCPY_HOST_TO_DEVICE), operation);
    return device;
}

struct CandidateTensors
{
    aclTensor* scores;
    aclTensor* ids;
};

struct CandidateArena
{
    void* scores;
    void* ids;

    CandidateTensors Describe(PlanResources& resources, std::initializer_list<int64_t> shape) const
    {
        return {resources.CreateTensor(scores, ACL_FLOAT, shape), resources.CreateTensor(ids, ACL_INT32, shape)};
    }
};

struct AclnnInvocation
{
    const char* name;
    AclnnApi::Execute execute;
    aclOpExecutor* executor;
    uint64_t workspaceBytes;

    void Submit(void* workspace, aclrtStream stream) const
    {
        Require(execute(workspaceBytes ? workspace : nullptr, workspaceBytes, executor, stream), name);
    }
};
}  // namespace

// Reuse one bounded packet for full candidate scores beyond the fused operator's Top-K limit.
class CandidateScorer
{
    // Byte offsets aligned to 32 bytes. The first two slots hold query boundaries.
    static constexpr size_t TERMS = MAX_QUERY_WORDS_PER_QUERY, DIRECTORY = 32;
    static constexpr size_t ORDINALS = DIRECTORY + TERMS * 2 * sizeof(int64_t);
    static constexpr size_t WEIGHTS = ORDINALS + TERMS * sizeof(int32_t);
    static constexpr size_t NORMS = WEIGHTS + TERMS * sizeof(float);

   public:
    explicit CandidateScorer(const std::shared_ptr<Runtime>& runtime, size_t count)
        : resources(runtime, &AclnnApi::Load())
    {
        while (static_cast<size_t>(width) < count) width *= 2;
        const int64_t capacity = width * TERMS;
        docOffset = NORMS + width * sizeof(float);
        tfOffset = docOffset + capacity * sizeof(int32_t);
        bytes = tfOffset + capacity * sizeof(float);
        input = static_cast<unsigned char*>(resources.AllocatePinnedHostMemory(bytes));
        device = static_cast<unsigned char*>(resources.AllocateDeviceMemory(bytes));
        output = resources.AllocateDeviceMemory(width * 4);
        host = static_cast<float*>(resources.AllocatePinnedHostMemory(width * 4));
        auto* offsets = resources.CreateTensor(device, ACL_INT64, {2});
        auto* directory = resources.CreateTensor(device + DIRECTORY, ACL_INT64, {2 * TERMS});
        auto* terms = resources.CreateTensor(device + ORDINALS, ACL_INT32, {TERMS});
        auto* idfs = resources.CreateTensor(device + WEIGHTS, ACL_FLOAT, {TERMS});
        auto* norms = resources.CreateTensor(device + NORMS, ACL_FLOAT, {width});
        auto* docs = resources.CreateTensor(device + docOffset, ACL_INT32, {capacity});
        auto* tf = resources.CreateTensor(device + tfOffset, ACL_FLOAT, {capacity});
        auto* scores = resources.CreateTensor(resources.AllocateDeviceMemory(4), ACL_FLOAT, {1, 1, 1});
        auto* ids = resources.CreateTensor(resources.AllocateDeviceMemory(4), ACL_INT32, {1, 1, 1});
        auto* raw = resources.CreateTensor(output, ACL_FLOAT, {1, width});
        const auto& api = *resources.aclnnApi;
        invocation = {"BM25 candidate scores", api.runFused, nullptr, 0};
        resources.executors.reserve(1);
        Require(api.prepareFused(directory, docs, tf, norms, idfs, offsets, terms, 1, 1, 1, scores, ids, raw,
                                 &invocation.workspaceBytes, &invocation.executor),
                "prepare BM25 candidate scores");
        Check(invocation.executor != nullptr, "Missing candidate executor");
        resources.executors.push_back(invocation.executor);
        Require(api.markRepeatable(invocation.executor), "reuse BM25 candidate executor");
        if (invocation.workspaceBytes) workspace = resources.AllocateDeviceMemory(invocation.workspaceBytes);
        Check(memset_s(input, bytes, 0, bytes) == EOK, "Clear BM25 candidate packet failed");
        for (size_t i = 0; i < TERMS; ++i) reinterpret_cast<int32_t*>(input + ORDINALS)[i] = static_cast<int32_t>(i);
    }

    std::vector<float> Run(const Index& batch)
    {
        const size_t n = batch.norm.size();
        const auto copy = [&](size_t begin, size_t end, const auto& values)
        {
            const auto size = CheckedByteSize(values.size(), sizeof(values[0]));
            Check(memcpy_s(input + begin, end - begin, values.data(), size) == EOK, "Copy BM25 candidate field failed");
        };
        copy(WEIGHTS, NORMS, batch.idf);
        copy(NORMS, docOffset, batch.norm);
        copy(docOffset, tfOffset, batch.docs);
        copy(tfOffset, bytes, batch.tf);
        reinterpret_cast<int64_t*>(input)[1] = batch.idf.size();
        auto* directory = reinterpret_cast<int64_t*>(input + DIRECTORY);
        for (size_t i = 0; i < batch.idf.size(); ++i)
        {
            directory[2 * i] = batch.offsets[i];
            directory[2 * i + 1] = batch.offsets[i + 1];
        }
        const auto stream = resources.deviceAllocations.executionStream;
        try
        {
            Require(aclrtMemcpyAsync(device, bytes, input, bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream),
                    "upload candidate packet");
            invocation.Submit(workspace, stream);
            Require(aclrtMemcpyAsync(host, width * 4, output, width * 4, ACL_MEMCPY_DEVICE_TO_HOST, stream),
                    "download candidate scores");
            Require(aclrtSynchronizeStream(stream), "synchronize candidate scores");
        }
        catch (...)
        {
            (void)aclrtSynchronizeStream(stream);
            throw;
        }
        if (GuardChecksEnabled()) resources.CheckGuards();
        for (size_t i = 0; i < n; ++i) Check(std::isfinite(host[i]) && host[i] >= 0.0F, "Invalid BM25 candidate score");
        return {host, host + n};
    }

    int64_t width = 32;

   private:
    PlanResources resources;
    size_t bytes, docOffset, tfOffset;
    unsigned char *input, *device;
    float* host;
    void *output, *workspace = nullptr;
    AclnnInvocation invocation{};
};

std::vector<float> ManagedSearch::ScoreCandidates(const Index& batch)
{
    runtime_->RequireCurrentContext();
    try
    {
        if (!scorer_ || static_cast<size_t>(scorer_->width) < batch.norm.size())
            scorer_ = std::make_shared<CandidateScorer>(runtime_, batch.norm.size());
        return scorer_->Run(batch);
    }
    catch (...)
    {
        scorer_.reset();
        throw;
    }
}

class ManagedSearchSection
{
   public:
    ManagedSearchSection(const std::shared_ptr<Runtime>& owner, const Index& index, size_t documentBegin,
                         const bm25plan::PacketLayout& layout, const std::string& mode,
                         bool dynamicTf = Bm25Option("MX_INDEX_BM25_MANAGED_PRECOMPUTE", "0") == "2")
        : owner(owner.get()),
          begin(documentBegin),
          documentCount(index.norm.size()),
          compactDelta(begin && documentCount <= 128 && layout.queryCount == 1 && dynamicTf && IsAscendA2()),
          plan(std::max(documentCount, layout.topK), index.idf.size(), std::max<size_t>(1, CheckedPostingCount(index)),
               layout.queryCount, layout.topK, layout.wordCapacity,
               compactDelta || layout.queryCount != 1 ? 1 : (BoundedManagedLayout(mode) ? 8 : SmallIndexShards(mode)),
               !compactDelta && BoundedManagedLayout(mode),
               compactDelta || (layout.queryCount > 1 && mode == "compact")),
          resources(owner)
    {
        CheckArgument(
            documentCount > 0 && begin <= INT32_DIMENSION_LIMIT && documentCount <= INT32_DIMENSION_LIMIT - begin,
            "Invalid managed BM25 section document range");
        CheckDeviceMemoryCapacity(CheckedAdd(plan.indexBytes, 4 * 128 + 2 * sizeof(int32_t)),
                                  "Managed BM25 section exceeds available device capacity");

        striped = layout.queryCount == 1 && mode == "striped" && plan.leafCount > 1 && plan.leafCount <= MERGE_FAN_IN &&
                  documentCount >= layout.topK;
        std::vector<int32_t> reorderedDocs;
        std::vector<float> reorderedTf, denseTf;
        if (striped) bm25plan::StripePostings(index.offsets, index.docs, index.tf, plan, reorderedDocs, reorderedTf);
        const auto& docs = striped ? reorderedDocs : index.docs;
        const auto& tf = striped ? reorderedTf : index.tf;
        auto directory = bm25plan::BuildPostingDirectory(index.offsets, docs, plan.paddedDocumentCount, plan.leafCount,
                                                         striped ? plan.paddedDocumentCount : documentCount);
        if (compactDelta) deltaTerms.Capture(index.offsets);
        if (!striped && (begin == 0 || documentCount > 128) && !tf.empty() && dynamicTf)
        {
            const auto width = plan.paddedDocumentCount / plan.leafCount;
            size_t available = 0, total = 0;
            constexpr size_t reserve = 64ULL << 20;
            if (IsAscendA2() && width % 8 == 0 && aclrtGetMemInfo(ACL_HBM_MEM, &available, &total) == ACL_SUCCESS &&
                available > plan.indexBytes + reserve)
            {
                // Bound cumulative cache growth across fragmented delta sections.
                const size_t budget = begin ? std::min<size_t>(4096, documentCount) * 1024 : reserve;
                const auto capacity =
                    std::min<uint64_t>(DenseCapacity(plan.postingCount),
                                       std::min<size_t>(budget, available - plan.indexBytes - reserve) / sizeof(float));
                denseTf = DenseRows(index, directory, plan.leafCount, width, capacity, true);
                denseTfCount = denseTf.size();
                std::fprintf(stderr, "BM25 A2 dynamic TF bytes=%zu dense_rows=%zu width=%zu\n",
                             denseTf.size() * sizeof(float), denseTf.size() / width, static_cast<size_t>(width));
            }
        }
        directoryDevice = UploadBuffer(resources, directory.data(), CheckedByteSize(directory.size(), sizeof(int64_t)));
        const int32_t unusedDoc = 0;
        const float unusedTf = 1.0F;
        postingIdsDevice = UploadBuffer(resources, docs.empty() ? &unusedDoc : docs.data(),
                                        CheckedByteSize(plan.postingCount, sizeof(int32_t)));
        const auto tfBytes = CheckedByteSize(plan.postingCount, sizeof(float));
        if (denseTf.empty())
            postingTfDevice = UploadBuffer(resources, tf.empty() ? &unusedTf : tf.data(), tfBytes);
        else
        {
            const auto suffix = CheckedByteSize(denseTfCount, sizeof(float));
            postingTfDevice = resources.AllocateDeviceMemory(CheckedAdd(tfBytes, suffix));
            Require(aclrtMemcpy(postingTfDevice, tfBytes, tf.data(), tfBytes, ACL_MEMCPY_HOST_TO_DEVICE),
                    "upload raw BM25 TF");
            Require(aclrtMemcpy(static_cast<float*>(postingTfDevice) + plan.postingCount, suffix, denseTf.data(),
                                suffix, ACL_MEMCPY_HOST_TO_DEVICE),
                    "upload dense BM25 TF");
        }
        const int32_t meta[] = {static_cast<int32_t>(begin), static_cast<int32_t>(documentCount)};
        metadataDevice = UploadBuffer(resources, meta, sizeof(meta));
        if (!index.docs.empty())
        {
            // The first strictly positive endpoint identifies a term with real postings.
            probeTerm = static_cast<int32_t>(std::upper_bound(index.offsets.begin(), index.offsets.end(), 0) -
                                             index.offsets.begin() - 1);
        }
    }

    const Runtime* owner;
    size_t begin, documentCount;
    bool compactDelta, striped = false;
    DeltaTerms deltaTerms;
    Plan plan;
    size_t denseTfCount = 0;
    PlanResources resources;
    void *directoryDevice{}, *postingIdsDevice{}, *postingTfDevice{}, *metadataDevice{};
    int32_t probeTerm = -1;
};

namespace
{
// Opt-in A2 experiment. The ACLNN tiler uses DenseCapacity(M)-1 extra floats
// to distinguish a precomputed prefix from ordinary TF. Never truncate that suffix.
void PrepareSnapshot(const Index& index, const std::vector<float>& norms, const std::vector<float>& idfs,
                     const Plan& plan, PlanResources& resources, void*& directoryData, void*& tfData, int64_t& tfCount)
{
    if (index.tf.empty() || Bm25Option("MX_INDEX_BM25_MANAGED_PRECOMPUTE", "0") != "1") return;
    if (!IsAscendA2() || index.norm != norms || index.idf != idfs) return;
    const auto capacity = DenseCapacity(plan.postingCount);
    const auto width = plan.paddedDocumentCount / plan.leafCount;
    if (capacity <= 1 || width % 8 != 0) return;
    const auto count = plan.postingCount + capacity - 1;
    const auto bytes = CheckedByteSize(count, sizeof(float));
    const auto directoryBytes = CheckedByteSize(plan.vocabSize * (plan.leafCount + 1), sizeof(int64_t));
    const auto extra = CheckedAdd(bytes, directoryBytes);
    constexpr uint64_t budget = 64ULL << 20;
    size_t available = 0, total = 0;
    if (extra > budget || aclrtGetMemInfo(ACL_HBM_MEM, &available, &total) != ACL_SUCCESS || available < extra + budget)
        return;

    auto directory = bm25plan::BuildPostingDirectory(index.offsets, index.docs, plan.paddedDocumentCount,
                                                     plan.leafCount, plan.documentCount);
    auto rows = DenseRows(index, directory, plan.leafCount, width, capacity - 1);
    if (!rows.empty()) directoryData = UploadBuffer(resources, directory.data(), directoryBytes);
    auto* scores = static_cast<float*>(resources.AllocateDeviceMemory(bytes));
    UploadContributions(index,
                        [&](size_t start, const float* values, size_t n)
                        {
                            Require(aclrtMemcpy(scores + start, bytes - start * sizeof(float), values,
                                                n * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE),
                                    "upload managed BM25 snapshot scores");
                        });
    if (!rows.empty())
        Require(aclrtMemcpy(scores + plan.postingCount, (capacity - 1) * sizeof(float), rows.data(),
                            rows.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE),
                "upload managed BM25 dense rows");
    tfData = scores;
    tfCount = static_cast<int64_t>(count);
    std::fprintf(stderr, "BM25 A2 snapshot cache bytes=%zu dense_rows=%zu width=%zu\n",
                 bytes + (rows.empty() ? 0 : directoryBytes), rows.size() / width, static_cast<size_t>(width));
}
}  // namespace

class ManagedSearchView
{
   public:
    ManagedSearchView(const std::shared_ptr<Runtime>& owner, const bm25plan::PacketLayout& layout,
                      std::vector<ManagedSearch::Section> sections, const std::vector<std::vector<float>>& norms,
                      const std::vector<float>& idfs, const Index* snapshot)
        : owner(owner.get()), sections(std::move(sections)), resources(owner, &AclnnApi::Load()), layout(layout)
    {
        CheckArgument(!this->sections.empty() && this->sections.size() == norms.size() && !idfs.empty(),
                      "Empty or inconsistent managed BM25 view");
        uint64_t maxLeaves = 1;
        uint64_t normBytes = 0;
        size_t operatorCount = this->sections.size() - 1;
        for (size_t i = 0; i < this->sections.size(); ++i)
        {
            const auto& section = this->sections[i];
            CheckArgument(section && section->owner == owner.get() && section->begin == documentCount &&
                              section->documentCount == norms[i].size() && section->plan.vocabSize <= idfs.size(),
                          "Invalid managed BM25 section sequence or statistics");
            documentCount += section->documentCount;
            maxLeaves = std::max(maxLeaves, section->plan.leafCount);
            normBytes = CheckedAdd(normBytes,
                                   CheckedAdd(CheckedMultiply(section->plan.paddedDocumentCount, sizeof(float)), 128));
            operatorCount += section->plan.levelListCounts.size();
            if (section->probeTerm >= 0 && idfs[section->probeTerm] > 0.0F) probeTerm = section->probeTerm;
        }
        // The base must supply topK real documents. Later sections can be smaller.
        // Bm25MergeSections uses their real document counts to discard zero-score padding.
        CheckArgument(this->sections.front()->documentCount >= layout.topK,
                      "Managed BM25 base has fewer than topK documents");
        const auto resultElements = layout.queryCount * layout.topK;
        const auto secondLeaves = (maxLeaves + MERGE_FAN_IN - 1) / MERGE_FAN_IN;
        const auto scratchBytes = CheckedMultiply(CheckedMultiply(maxLeaves + secondLeaves + 1, resultElements),
                                                  sizeof(float) + sizeof(int32_t));
        const auto buffersBytes = CheckedAdd(CheckedAdd(layout.inputBytes, 2 * layout.outputBytes), 11 * 128 + 4);
        const auto statsBytes = CheckedAdd(normBytes, CheckedMultiply(idfs.size(), sizeof(float)));
        CheckDeviceMemoryCapacity(CheckedAdd(CheckedAdd(scratchBytes, buffersBytes), statsBytes),
                                  "Managed BM25 statistics and queries exceed available device capacity");

        resources.tensors.reserve(3 + 2 * operatorCount + 10 * this->sections.size());
        queryHost = resources.AllocatePinnedHostMemory(layout.inputBytes);
        resultHost = resources.AllocatePinnedHostMemory(layout.outputBytes);
        queryDevice = resources.AllocateDeviceMemory(layout.inputBytes);
        auto* queryOffsets =
            resources.CreateTensor(queryDevice, ACL_INT64, {static_cast<int64_t>(layout.queryCount + 1)});
        auto* queryWords =
            resources.CreateTensor(static_cast<unsigned char*>(queryDevice) + layout.wordOffsetBytes, ACL_INT32,
                                   {static_cast<int64_t>(std::max<size_t>(layout.wordCapacity, 1))});
        auto* debug = resources.CreateTensor(resources.AllocateDeviceMemory(sizeof(float)), ACL_FLOAT, {1});

        const auto makeScratch = [&](size_t elements)
        {
            return CandidateArena{resources.AllocateDeviceMemory(CheckedByteSize(elements, sizeof(float))),
                                  resources.AllocateDeviceMemory(CheckedByteSize(elements, sizeof(int32_t)))};
        };
        const CandidateArena scratch[] = {makeScratch(resultElements * maxLeaves),
                                          makeScratch(resultElements * secondLeaves)};
        const auto sectionResult = makeScratch(resultElements);
        std::array<CandidateArena, 2> accumulated;
        for (auto& bank : accumulated)
        {
            auto* packet = static_cast<unsigned char*>(resources.AllocateDeviceMemory(layout.outputBytes));
            bank = CandidateArena{packet, packet + layout.idOffsetBytes};
        }

        const size_t idfBytes = CheckedByteSize(idfs.size(), sizeof(float));
        auto* idfDevice = UploadBuffer(resources, idfs.data(), idfBytes, "upload global BM25 IDF");

        resources.executors.reserve(operatorCount);
        invocations.reserve(operatorCount);
        const auto& api = *resources.aclnnApi;
        const auto q = static_cast<int64_t>(layout.queryCount);
        const auto k = static_cast<int64_t>(layout.topK);
        size_t currentBank = 0;
        for (size_t i = 0; i < this->sections.size(); ++i)
        {
            const auto& section = *this->sections[i];
            const auto& plan = section.plan;
            std::vector<float> paddedNorms(plan.paddedDocumentCount, 1.0F);
            if (section.striped)
            {
                const size_t width = plan.paddedDocumentCount / plan.leafCount;
                for (size_t j = 0; j < norms[i].size(); ++j)
                    paddedNorms[bm25plan::StripedPosition(j, plan.leafCount, width)] = norms[i][j];
            }
            else
                std::copy(norms[i].begin(), norms[i].end(), paddedNorms.begin());
            auto* normDevice =
                UploadBuffer(resources, paddedNorms.data(), CheckedByteSize(paddedNorms.size(), sizeof(float)));
            const auto docs = static_cast<int64_t>(plan.paddedDocumentCount);
            const auto vocab = static_cast<int64_t>(plan.vocabSize);
            const auto postingCount = static_cast<int64_t>(plan.postingCount);
            const auto leaves = static_cast<int64_t>(plan.leafCount);
            // Keep the raw section reusable by subsequent multi-section views.
            // The extra buffers live only as long as this exact statistics version.
            void* directoryData = section.directoryDevice;
            void* tfData = section.postingTfDevice;
            int64_t tfCount = postingCount + static_cast<int64_t>(section.denseTfCount);
            if (snapshot && this->sections.size() == 1 && !section.striped && !section.denseTfCount)
            {
                PrepareSnapshot(*snapshot, norms[i], idfs, plan, resources, directoryData, tfData, tfCount);
            }
            const auto* directory = resources.CreateTensor(directoryData, ACL_INT64, {vocab * (leaves + 1)});
            const auto* postingIds = resources.CreateTensor(section.postingIdsDevice, ACL_INT32, {postingCount});
            const auto* postingTf = resources.CreateTensor(tfData, ACL_FLOAT, {tfCount});
            const auto* docNorms = resources.CreateTensor(normDevice, ACL_FLOAT, {docs});
            const auto* termIdfs = resources.CreateTensor(idfDevice, ACL_FLOAT, {vocab});

            // A one-leaf delta is already a sorted TopK. MergeSections validates
            // padding using the real document count, so no identity tree is needed.
            const bool direct = i > 0 && section.compactDelta && leaves == 1;
            auto levelOutput = (direct ? sectionResult : scratch[0]).Describe(resources, {q, leaves, k});
            AddInvocation("aclnnBm25FusedScoreTopK", api.runFused,
                          [&](uint64_t* bytes, aclOpExecutor** executor)
                          {
                              return api.prepareFused(directory, postingIds, postingTf, docNorms, termIdfs,
                                                      queryOffsets, queryWords, k, leaves,
                                                      section.denseTfCount ? 4 : (section.striped ? 3 : 0),
                                                      levelOutput.scores, levelOutput.ids, debug, bytes, executor);
                          });
            for (size_t level = 1; !direct && level < plan.levelListCounts.size(); ++level)
            {
                auto previous = levelOutput;
                if (level + 1 == plan.levelListCounts.size())
                    levelOutput = (i == 0 ? accumulated[currentBank] : sectionResult).Describe(resources, {q, 1, k});
                else
                    levelOutput = scratch[level % 2].Describe(
                        resources, {q, static_cast<int64_t>(plan.levelListCounts[level]), k});
                AddInvocation("aclnnBm25TopKMerge", api.runTree,
                              [&](uint64_t* bytes, aclOpExecutor** executor)
                              {
                                  return api.prepareTree(previous.scores, previous.ids, k, docs, levelOutput.scores,
                                                         levelOutput.ids, bytes, executor);
                              });
            }
            if (i > 0)
            {
                const auto previous = accumulated[currentBank].Describe(resources, {q, k});
                currentBank = 1 - currentBank;
                const auto output = accumulated[currentBank].Describe(resources, {q, k});
                const auto right = sectionResult.Describe(resources, {q, k});
                const auto* range = resources.CreateTensor(section.metadataDevice, ACL_INT32, {2});
                AddInvocation("aclnnBm25MergeSections", api.runSection,
                              [&](uint64_t* bytes, aclOpExecutor** executor)
                              {
                                  return api.prepareSection(previous.scores, previous.ids, right.scores, right.ids,
                                                            range, output.scores, output.ids, bytes, executor);
                              });
            }
            prefixes.push_back({invocations.size(), accumulated[currentBank].scores});
        }
        if (workspaceBytes != 0)
        {
            CheckDeviceMemoryCapacity(workspaceBytes, "Managed BM25 ACLNN workspace exceeds available device capacity");
            workspace = resources.deviceAllocations.Allocate(CheckedByteSize(workspaceBytes, 1));
        }
    }

    void SelfCheck() const
    {
        Queries queries(layout.queryCount);
        const auto emptyResult = Run(queries);
        for (size_t i = 0; i < emptyResult.ids.size(); ++i)
            Check(emptyResult.scores[i] == 0.0F && emptyResult.ids[i] == static_cast<int32_t>(i % layout.topK),
                  "Managed BM25 empty-query bootstrap failed");
        if (probeTerm >= 0 && layout.wordCapacity > 0)
        {
            queries.front().push_back(probeTerm);
            Check(Run(queries).scores.front() > 0.0F, "Managed BM25 posting bootstrap failed");
        }
    }

    PlannedResult Run(const Queries& queries) const
    {
        if (searchFailed) throw ascend::bm25::InvalidState("Managed BM25 view execution failed");
        owner->RequireCurrentContext();
        layout.Pack(queries, queryHost);
        const auto stream = owner->executionStream;
        try
        {
            Require(aclrtMemcpyAsync(queryDevice, layout.inputBytes, queryHost, layout.inputBytes,
                                     ACL_MEMCPY_HOST_TO_DEVICE, stream),
                    "upload managed BM25 queries");
            size_t count = sections.size();
            while (count > 1 && !sections[count - 1]->deltaTerms.MayMatch(queries)) --count;
            const auto& prefix = prefixes[count - 1];
            for (size_t i = 0; i < prefix.first; ++i) invocations[i].Submit(workspace, stream);
            Require(aclrtMemcpyAsync(resultHost, layout.outputBytes, prefix.second, layout.outputBytes,
                                     ACL_MEMCPY_DEVICE_TO_HOST, stream),
                    "download managed BM25 Top-K");
            Require(aclrtSynchronizeStream(stream), "complete managed BM25 search");
            if (GuardChecksEnabled())
            {
                resources.CheckGuards();
                for (const auto& section : sections)
                {
                    section->resources.CheckGuards();
                }
            }
            return ReadResults(layout, resultHost, documentCount);
        }
        catch (...)
        {
            searchFailed = true;
            (void)aclrtSynchronizeStream(stream);
            throw;
        }
    }

    const Runtime* owner;

   private:
    template <typename Prepare>
    void AddInvocation(const char* name, AclnnApi::Execute run, Prepare&& prepare)
    {
        uint64_t bytes = 0;
        aclOpExecutor* executor = nullptr;
        Require(prepare(&bytes, &executor), name);
        Check(executor != nullptr, "BM25 ACLNN returned a null executor");
        const auto status = resources.aclnnApi->markRepeatable(executor);
        if (status != ACL_ERROR_NONE)
        {
            (void)resources.aclnnApi->destroyExecutor(executor);
            Require(status, "enable reuse of BM25 ACLNN executor");
        }
        resources.executors.push_back(executor);
        invocations.push_back({name, run, executor, bytes});
        workspaceBytes = std::max(workspaceBytes, bytes);
    }

    std::vector<ManagedSearch::Section> sections;
    PlanResources resources;
    bm25plan::PacketLayout layout;
    size_t documentCount = 0;
    int32_t probeTerm = -1;
    void *queryHost{}, *resultHost{}, *queryDevice{};
    std::vector<std::pair<size_t, void*>> prefixes;
    void* workspace = nullptr;
    uint64_t workspaceBytes = 0;
    std::vector<AclnnInvocation> invocations;
    mutable bool searchFailed = false;
};

ManagedSearch::ManagedSearch(int deviceId, uint64_t queryCount, uint64_t topK, uint64_t queryWordCapacity,
                             const ascend::bm25::RuntimeBinding& binding)
    : runtime_(std::make_shared<Runtime>()), layout_(queryCount, queryWordCapacity, topK)
{
    runtime_->Initialize(deviceId, binding);
    (void)AclnnApi::Load();
}

ManagedSearch::Section ManagedSearch::Upload(const Index& index, size_t documentBegin)
{
    runtime_->RequireCurrentContext();
    const auto mode = Bm25Option("MX_INDEX_BM25_MANAGED_SHARDS");
    return std::make_shared<ManagedSearchSection>(runtime_, index, documentBegin, layout_,
                                                  mode != "1" && IsAscendA2() ? mode : "1");
}

ManagedSearch::View ManagedSearch::Prepare(std::vector<Section> sections, const std::vector<std::vector<float>>& norms,
                                           const std::vector<float>& idfs, const Index* snapshot)
{
    runtime_->RequireCurrentContext();
    auto pending = std::make_shared<ManagedSearchView>(runtime_, layout_, std::move(sections), norms, idfs, snapshot);
    pending->SelfCheck();
    return pending;
}

PlannedResult ManagedSearch::Search(const View& view, const Queries& queries)
{
    CheckArgument(view && view->owner == runtime_.get(), "Invalid managed BM25 view");
    return view->Run(queries);
}

}  // namespace bm25large
