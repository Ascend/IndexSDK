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
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include "acl/acl_rt.h"
#include "ascendhost/include/impl/Bm25Error.h"
#include "ascendhost/include/impl/Bm25SearchPlan.h"
#include "common/utils/LogUtils.h"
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

ascend::AscendOpDesc FusedDescriptor(const Plan& plan, size_t queryWordCapacity)
{
    ascend::AscendOpDesc desc("Bm25FusedScoreTopK");
    AppendTensorDescriptor(desc, true, ACL_INT64, {static_cast<int64_t>(plan.vocabSize * (plan.leafCount + 1))});
    AppendTensorDescriptor(desc, true, ACL_INT32, {static_cast<int64_t>(plan.postingCount)});
    AppendTensorDescriptor(desc, true, ACL_FLOAT, {static_cast<int64_t>(plan.postingCount)});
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
        auto operatorDescriptor = level == 0 ? FusedDescriptor(searchPlan, queryPacketLayout.wordCapacity)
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
                 queryWordCapacity),
      queryPacketLayout(queryCount, queryWordCapacity, topK)
{
    auto& runtime = searchResources.runtime;
    runtime.Initialize(deviceId, runtimeBinding);
    searchResources.deviceAllocations.executionStream = runtime.executionStream;
    ascend::bm25::InitializeModels();
    CheckDeviceMemoryCapacity(searchPlan.plannedDeviceBytes, "Index/tree/arenas exceed80% of actual free memory");
    paddedDocumentNorms = indexData.norm;
    paddedDocumentNorms.resize(searchPlan.paddedDocumentCount, 1.0F);
    postingDirectory =
        bm25plan::BuildPostingDirectory(indexData.offsets, indexData.docs, searchPlan.paddedDocumentCount,
                                        searchPlan.leafCount, searchPlan.documentCount);
    indexHostData[0] = postingDirectory.data();
    indexHostData[1] = indexData.docs.data();
    indexHostData[2] = indexData.tf.data();
    indexHostData[3] = paddedDocumentNorms.data();
    indexHostData[4] = indexData.idf.data();
    const uint64_t indexElementCounts[5] = {postingDirectory.size(), indexData.docs.size(), indexData.tf.size(),
                                            paddedDocumentNorms.size(), indexData.idf.size()};
    for (size_t bufferIndex = 0; bufferIndex < 5; ++bufferIndex)
    {
        indexByteSizes[bufferIndex] = CheckedByteSize(indexElementCounts[bufferIndex], bufferIndex ? 4 : 8);
        auto* indexDeviceMemory = searchResources.AllocateDeviceMemory(indexByteSizes[bufferIndex]);
        indexDataBuffers[bufferIndex] =
            searchResources.CreateDataBuffer(indexDeviceMemory, indexByteSizes[bufferIndex]);
        Require(aclrtMemcpy(indexDeviceMemory, indexByteSizes[bufferIndex], indexHostData[bufferIndex],
                            indexByteSizes[bufferIndex], ACL_MEMCPY_HOST_TO_DEVICE),
                "one-time large index upload");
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

class ManagedSearchSection
{
   public:
    ManagedSearchSection(const std::shared_ptr<Runtime>& owner, const Index& index, size_t documentBegin,
                         const bm25plan::PacketLayout& layout)
        : owner(owner.get()),
          begin(documentBegin),
          documentCount(index.norm.size()),
          plan(std::max(documentCount, layout.topK), index.idf.size(), std::max<size_t>(1, CheckedPostingCount(index)),
               layout.queryCount, layout.topK, layout.wordCapacity),
          resources(owner)
    {
        CheckArgument(
            documentCount > 0 && begin <= INT32_DIMENSION_LIMIT && documentCount <= INT32_DIMENSION_LIMIT - begin,
            "Invalid managed BM25 section document range");
        CheckDeviceMemoryCapacity(CheckedAdd(plan.indexBytes, 4 * 128 + 2 * sizeof(int32_t)),
                                  "Managed BM25 section exceeds available device capacity");

        auto directory = bm25plan::BuildPostingDirectory(index.offsets, index.docs, plan.paddedDocumentCount,
                                                         plan.leafCount, documentCount);
        directoryDevice = UploadBuffer(resources, directory.data(), CheckedByteSize(directory.size(), sizeof(int64_t)));
        const int32_t unusedDoc = 0;
        const float unusedTf = 1.0F;
        postingIdsDevice = UploadBuffer(resources, index.docs.empty() ? &unusedDoc : index.docs.data(),
                                        CheckedByteSize(plan.postingCount, sizeof(int32_t)));
        postingTfDevice = UploadBuffer(resources, index.tf.empty() ? &unusedTf : index.tf.data(),
                                       CheckedByteSize(plan.postingCount, sizeof(float)));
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
    Plan plan;
    PlanResources resources;
    void *directoryDevice{}, *postingIdsDevice{}, *postingTfDevice{}, *metadataDevice{};
    int32_t probeTerm = -1;
};

class ManagedSearchView
{
   public:
    ManagedSearchView(const std::shared_ptr<Runtime>& owner, const bm25plan::PacketLayout& layout,
                      std::vector<ManagedSearch::Section> sections, const std::vector<std::vector<float>>& norms,
                      const std::vector<float>& idfs)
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
            auto paddedNorms = norms[i];
            paddedNorms.resize(plan.paddedDocumentCount, 1.0F);
            auto* normDevice =
                UploadBuffer(resources, paddedNorms.data(), CheckedByteSize(paddedNorms.size(), sizeof(float)));
            const auto docs = static_cast<int64_t>(plan.paddedDocumentCount);
            const auto vocab = static_cast<int64_t>(plan.vocabSize);
            const auto postingCount = static_cast<int64_t>(plan.postingCount);
            const auto leaves = static_cast<int64_t>(plan.leafCount);
            const auto* directory = resources.CreateTensor(section.directoryDevice, ACL_INT64, {vocab * (leaves + 1)});
            const auto* postingIds = resources.CreateTensor(section.postingIdsDevice, ACL_INT32, {postingCount});
            const auto* postingTf = resources.CreateTensor(section.postingTfDevice, ACL_FLOAT, {postingCount});
            const auto* docNorms = resources.CreateTensor(normDevice, ACL_FLOAT, {docs});
            const auto* termIdfs = resources.CreateTensor(idfDevice, ACL_FLOAT, {vocab});

            auto levelOutput = scratch[0].Describe(resources, {q, leaves, k});
            AddInvocation("aclnnBm25FusedScoreTopK", api.runFused,
                          [&](uint64_t* bytes, aclOpExecutor** executor)
                          {
                              return api.prepareFused(directory, postingIds, postingTf, docNorms, termIdfs,
                                                      queryOffsets, queryWords, k, leaves, 0, levelOutput.scores,
                                                      levelOutput.ids, debug, bytes, executor);
                          });
            for (size_t level = 1; level < plan.levelListCounts.size(); ++level)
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
        }
        resultDevice = accumulated[currentBank].scores;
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
            for (const auto& invocation : invocations) invocation.Submit(workspace, stream);
            Require(aclrtMemcpyAsync(resultHost, layout.outputBytes, resultDevice, layout.outputBytes,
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
    void *queryHost{}, *resultHost{}, *queryDevice{}, *resultDevice{};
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
    return std::make_shared<ManagedSearchSection>(runtime_, index, documentBegin, layout_);
}

ManagedSearch::View ManagedSearch::Prepare(std::vector<Section> sections, const std::vector<std::vector<float>>& norms,
                                           const std::vector<float>& idfs)
{
    runtime_->RequireCurrentContext();
    auto pending = std::make_shared<ManagedSearchView>(runtime_, layout_, std::move(sections), norms, idfs);
    pending->SelfCheck();
    return pending;
}

PlannedResult ManagedSearch::Search(const View& view, const Queries& queries)
{
    CheckArgument(view && view->owner == runtime_.get(), "Invalid managed BM25 view");
    return view->Run(queries);
}

}  // namespace bm25large
