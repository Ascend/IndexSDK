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

#include "ascendhost/include/index/AscendIndexBm25.h"

#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <utility>

#include "acl/acl_rt.h"
#include "ascendhost/include/impl/AscendIndexBm25Impl.h"
#include "ascendhost/include/impl/Bm25Error.h"
#include "ascendhost/include/impl/Bm25ManagedIndex.h"
#include "common/ErrorCode.h"

namespace ascend
{
namespace bm25
{
Index::Index(std::vector<int64_t> termOffsets, std::vector<int32_t> postingIds, std::vector<float> termFrequencies,
             std::vector<float> documentNorms, std::vector<float> inverseFrequencies)
    : offsets(std::move(termOffsets)),
      docs(std::move(postingIds)),
      tf(std::move(termFrequencies)),
      norm(std::move(documentNorms)),
      idf(std::move(inverseFrequencies))
{
    CheckArgument(
        !norm.empty() && !idf.empty() && norm.size() <= INT32_MAX && idf.size() < INT32_MAX && docs.size() <= INT32_MAX,
        "Empty or oversized index");
    CheckArgument(offsets.size() == idf.size() + 1 && docs.size() == tf.size() && offsets.front() == 0 &&
                      offsets.back() == static_cast<int64_t>(docs.size()),
                  "Index dimensions/endpoints differ");
    for (float documentNorm : norm)
        CheckArgument(std::isfinite(documentNorm) && documentNorm > 0, "Invalid article norm");
    for (size_t termId = 0; termId < idf.size(); ++termId)
    {
        CheckArgument(std::isfinite(idf[termId]) && idf[termId] >= 0, "Invalid IDF");
        const int64_t postingBegin = offsets[termId];
        const int64_t postingEnd = offsets[termId + 1];
        CheckArgument(
            postingBegin >= 0 && postingBegin <= postingEnd && postingEnd <= static_cast<int64_t>(docs.size()),
            "Invalid posting bounds");
        for (int64_t postingPosition = postingBegin; postingPosition < postingEnd; ++postingPosition)
        {
            CheckArgument(docs[postingPosition] >= 0 && static_cast<size_t>(docs[postingPosition]) < norm.size() &&
                              (postingPosition == postingBegin || docs[postingPosition - 1] < docs[postingPosition]),
                          "Unsorted/duplicate/out-of-range posting ID");
            CheckArgument(std::isfinite(tf[postingPosition]) && tf[postingPosition] >= 1 &&
                              tf[postingPosition] <= 16777216.0F &&
                              std::floor(tf[postingPosition]) >= tf[postingPosition],
                          "Invalid posting TF");
        }
    }
}

void ErrorInfo::Set(const char* errorMessage, int64_t aclStatusCode) noexcept
{
    aclCode = aclStatusCode;
    message.fill('\0');
    if (errorMessage)
    {
        std::strncpy(message.data(), errorMessage, message.size() - 1);
    }
}
}  // namespace bm25
}  // namespace ascend

namespace faiss
{
namespace ascend
{
namespace
{
namespace bm25 = ::ascend::bm25;

Bm25Config ResolveConfig(const Bm25Config& config, bool managed)
{
    bm25::CheckArgument(config.deviceId >= 0, "Invalid device ID");
    bm25::CheckArgument(config.vendorDirectory.empty(),
                        "vendorDirectory is obsolete; leave empty and configure MX_INDEX_MODELPATH for BM25 OM");
    // The read-only constructor uses only the fields present before managed BM25.
    Bm25Config resolved;
    resolved.deviceId = config.deviceId;
    resolved.queryCount = config.queryCount;
    resolved.maxQueryWords = config.maxQueryWords;
    resolved.topK = config.topK;
    resolved.vendorDirectory = config.vendorDirectory;
    resolved.context = config.context;
    resolved.resources = config.resources;
    if (managed)
    {
        resolved.maxDocuments = config.maxDocuments;
        resolved.maxVocabulary = config.maxVocabulary;
        resolved.maxPostings = config.maxPostings;
        resolved.compactionThreshold = config.compactionThreshold;
    }
    if (!resolved.context) bm25::RequireAcl(aclrtGetCurrentContext(&resolved.context), "get current SDK context");
    bm25::CheckArgument(resolved.context != nullptr, "An active ACL context is required");
    return resolved;
}

template <typename Operation>
void ConstructBm25(Operation&& operation)
{
    bm25::ErrorInfo error;
    const auto status = bm25::InvokeSdkOperation(std::forward<Operation>(operation), &error);
    if (status != ::ascend::APP_ERR_OK)
    {
        throw Bm25Exception(status, error);
    }
}

}  // namespace

class AscendIndexBm25::Impl
{
   public:
    Impl() = default;
    Impl(const bm25::Index& sourceIndex, const Bm25Config& config)
        : indexSnapshot(std::make_unique<bm25::Index>(sourceIndex.offsets, sourceIndex.docs, sourceIndex.tf,
                                                      sourceIndex.norm, sourceIndex.idf)),
          searchSession(std::make_unique<::bm25large::AscendIndexBm25Impl>(
              *indexSnapshot, config.deviceId, config.queryCount, config.topK, config.maxQueryWords,
              bm25::RuntimeBinding{config.context, config.resources}))
    {
    }

    bm25::ManagedIndex& Managed() const
    {
        if (!managedIndex)
        {
            throw bm25::InvalidState("This operation requires a managed BM25 index");
        }
        return *managedIndex;
    }

    mutable std::mutex operationMutex;
    bm25::ErrorInfo lastError;
    std::unique_ptr<bm25::Index> indexSnapshot;
    std::unique_ptr<::bm25large::AscendIndexBm25Impl> searchSession;
    std::unique_ptr<bm25::ManagedIndex> managedIndex;
};

constexpr uint64_t AscendIndexBm25::MaxScoredCandidates;
AscendIndexBm25::~AscendIndexBm25() = default;

AscendIndexBm25::AscendIndexBm25(const ::ascend::bm25::Index& index, const Bm25Config& config)
{
    ConstructBm25([&] { impl_ = std::make_unique<Impl>(index, ResolveConfig(config, false)); });
}

AscendIndexBm25::AscendIndexBm25(const std::vector<Bm25Document>& documents, const std::string& indexDirectory,
                                 const Bm25Config& config)
{
    ConstructBm25(
        [&]
        {
            auto pending = std::make_unique<Impl>();
            pending->managedIndex = bm25::ManagedIndex::Create(indexDirectory, ResolveConfig(config, true),
                                                               [&] { return bm25::Corpus::Build(documents); });
            impl_ = std::move(pending);
        });
}

AscendIndexBm25::AscendIndexBm25(const Bm25FileCorpus& corpus, const std::string& indexDirectory,
                                 const Bm25Config& config)
{
    ConstructBm25(
        [&]
        {
            const auto resolved = ResolveConfig(config, true);
            auto pending = std::make_unique<Impl>();
            pending->managedIndex = bm25::ManagedIndex::Create(
                indexDirectory, resolved, [&] { return bm25::Corpus::BuildFiles(corpus, resolved); });
            impl_ = std::move(pending);
        });
}

AscendIndexBm25::AscendIndexBm25(const std::string& indexDirectory, const Bm25Config& config)
{
    ConstructBm25(
        [&]
        {
            const auto resolved = ResolveConfig(config, true);
            auto pending = std::make_unique<Impl>();
            pending->managedIndex = bm25::ManagedIndex::Open(indexDirectory, &resolved);
            impl_ = std::move(pending);
        });
}

AscendIndexBm25::AscendIndexBm25(const std::string& indexDirectory)
{
    ConstructBm25(
        [&]
        {
            auto pending = std::make_unique<Impl>();
            pending->managedIndex = bm25::ManagedIndex::Open(indexDirectory);
            impl_ = std::move(pending);
        });
}

::ascend::APP_ERROR AscendIndexBm25::Add(const std::vector<Bm25Document>& documents)
{
    std::lock_guard<std::mutex> lock(impl_->operationMutex);
    return bm25::InvokeSdkOperation([&] { impl_->Managed().Add(documents); }, &impl_->lastError);
}

::ascend::APP_ERROR AscendIndexBm25::EncodeQueries(const std::vector<std::string>& queries,
                                                   ::bm25search::Queries& encoded)
{
    std::lock_guard<std::mutex> lock(impl_->operationMutex);
    return bm25::InvokeSdkOperation([&] { encoded = impl_->Managed().Encode(queries); }, &impl_->lastError);
}

::ascend::APP_ERROR AscendIndexBm25::SearchText(const std::vector<std::string>& queries, Bm25SearchResult& result)
{
    std::lock_guard<std::mutex> lock(impl_->operationMutex);
    return bm25::InvokeSdkOperation([&] { result = impl_->Managed().SearchText(queries); }, &impl_->lastError);
}

::ascend::APP_ERROR AscendIndexBm25::ScoreTextByIds(const std::string& query, const std::vector<int64_t>& ids,
                                                    std::vector<float>& scores)
{
    std::lock_guard<std::mutex> lock(impl_->operationMutex);
    return bm25::InvokeSdkOperation([&] { scores = impl_->Managed().ScoreTextByIds(query, ids); }, &impl_->lastError);
}

::ascend::APP_ERROR AscendIndexBm25::Search(const ::bm25search::Queries& queries, Bm25SearchResult& result)
{
    std::lock_guard<std::mutex> operationLock(impl_->operationMutex);
    return ::ascend::bm25::InvokeSdkOperation(
        [&]
        {
            if (impl_->managedIndex)
            {
                result = impl_->managedIndex->Search(queries);
                return;
            }
            auto plannedResult = impl_->searchSession->Search(queries);
            Bm25SearchResult pendingResult;
            pendingResult.labels.assign(plannedResult.ids.begin(), plannedResult.ids.end());
            pendingResult.scores = std::move(plannedResult.scores);
            result = std::move(pendingResult);
        },
        &impl_->lastError);
}

::ascend::bm25::ErrorInfo AscendIndexBm25::GetLastError() const
{
    std::lock_guard<std::mutex> operationLock(impl_->operationMutex);
    return impl_->lastError;
}
}  // namespace ascend
}  // namespace faiss
