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

#ifndef ASCEND_INDEX_BM25_IMPL_H
#define ASCEND_INDEX_BM25_IMPL_H
#include "ascendhost/include/impl/Bm25QueryPacket.h"
#include "ascendhost/include/impl/Bm25SearchPlan.h"
#include "ascendhost/include/impl/Bm25SearchResources.h"
namespace bm25large
{
using ascend::bm25::Check;
using ascend::bm25::CheckedByteSize;
using ascend::bm25::Index;
using ascend::bm25::Require;

using bm25search::PlannedResult;
using bm25search::Queries;
struct TopKLevelBuffers
{
    void *scoresDevice{}, *idsDevice{};
    aclDataBuffer *scoresBuffer{}, *idsBuffer{};
};
class AscendIndexBm25Impl
{
    const Index& indexData;
    Plan searchPlan;
    uint64_t denseCapacity = 0;
    bm25search::PlanResources searchResources;
    bm25plan::PacketLayout queryPacketLayout;
    std::vector<int64_t> postingDirectory;
    std::vector<float> paddedDocumentNorms;
    const void* indexHostData[5]{};
    size_t indexByteSizes[5]{};
    aclDataBuffer* indexDataBuffers[5]{};
    aclDataBuffer *queryOffsetsBuffer{}, *queryWordsBuffer{}, *unusedDebugOutputBuffer{};
    void *queryInputDevice{}, *resultOutputDevice{}, *queryInputHost{}, *resultOutputHost{}, *unusedDebugOutputDevice{};
    std::vector<TopKLevelBuffers> levelBuffers;
    struct OfflineOperatorInvocation
    {
        ascend::AscendOperator* offlineOperator{};
        std::vector<const aclDataBuffer*> inputBuffers;
        std::vector<aclDataBuffer*> outputBuffers;
    };
    std::vector<OfflineOperatorInvocation> operatorInvocations;
    bool searchFailed = false;
    void PrepareOfflineOperators();
    void ExecuteOfflineOperators();
    void UploadQueries();
    void DownloadResults();
    PlannedResult ReadSearchResults();

   public:
    ~AscendIndexBm25Impl() = default;
    AscendIndexBm25Impl(const AscendIndexBm25Impl&) = delete;
    AscendIndexBm25Impl& operator=(const AscendIndexBm25Impl&) = delete;
    AscendIndexBm25Impl(AscendIndexBm25Impl&&) = delete;
    AscendIndexBm25Impl& operator=(AscendIndexBm25Impl&&) = delete;
    AscendIndexBm25Impl(const Index& sourceIndex, int deviceId, uint64_t queryCount, uint64_t topK,
                        uint64_t queryWordCapacity, const ascend::bm25::RuntimeBinding& runtimeBinding);
    // Callers must serialize Search calls on the same instance because it reuses query and result buffers.
    PlannedResult Search(const Queries& queries);
};

class CandidateScorer;
class ManagedSearchSection;
class ManagedSearchView;

class ManagedSearch
{
   public:
    using Section = std::shared_ptr<const ManagedSearchSection>;
    using View = std::shared_ptr<const ManagedSearchView>;

    ManagedSearch(int deviceId, uint64_t queryCount, uint64_t topK, uint64_t queryWordCapacity,
                  const ascend::bm25::RuntimeBinding& binding);
    std::vector<float> ScoreCandidates(const Index& batch);
    Section Upload(const Index& index, size_t documentBegin);
    View Prepare(std::vector<Section> sections, const std::vector<std::vector<float>>& norms,
                 const std::vector<float>& idfs, const Index* snapshot = nullptr);
    // Callers must serialize Search calls on the same view because it reuses query and result buffers.
    PlannedResult Search(const View& view, const Queries& queries);

   private:
    std::shared_ptr<ascend::bm25::Runtime> runtime_;
    bm25plan::PacketLayout layout_;
    std::shared_ptr<CandidateScorer> scorer_;
};
}  // namespace bm25large

#endif  // ASCEND_INDEX_BM25_IMPL_H
