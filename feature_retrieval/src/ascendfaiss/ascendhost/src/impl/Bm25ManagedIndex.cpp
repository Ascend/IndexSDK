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

#include "ascendhost/include/impl/Bm25ManagedIndex.h"

#include <cstdlib>
#include <cstring>
#include <utility>

#include "acl/acl_rt.h"
#include "ascendhost/include/impl/AscendIndexBm25Impl.h"
#include "ascendhost/include/impl/Bm25Error.h"
#include "common/utils/LogUtils.h"

namespace ascend
{
namespace bm25
{
namespace
{
using faiss::ascend::Bm25Config;
using faiss::ascend::Bm25Document;
using faiss::ascend::Bm25SearchResult;

void RequireCurrentContext(const Bm25Config& config)
{
    aclrtContext current = nullptr;
    RequireAcl(aclrtGetCurrentContext(&current), "get current BM25 context");
    CheckArgument(current == config.context, "Activate the bound SDK context before calling BM25");
}
}  // namespace

struct ManagedIndex::View
{
    View(std::shared_ptr<const Corpus> corpus, std::shared_ptr<bm25large::ManagedSearch> search,
         size_t snapshotDocumentCount)
        : corpus(std::move(corpus)), search(std::move(search)), snapshotDocumentCount(snapshotDocumentCount)
    {
    }

    void Upload(const Index& index, size_t begin)
    {
        sections.push_back(search->Upload(index, begin));
        sectionEnds.push_back(begin + index.norm.size());
        sectionPostings.push_back(index.docs.size());
    }

    void UploadDelta(size_t begin)
    {
        if (begin < corpus->DocumentCount())
        {
            const auto delta = corpus->BuildIndex(begin, corpus->DocumentCount());
            Upload(delta, begin);
        }
    }

    void Prepare(const Index* snapshot = nullptr)
    {
        std::vector<std::vector<float>> norms;
        norms.reserve(sections.size());
        size_t begin = 0;
        for (const auto end : sectionEnds)
        {
            norms.push_back(corpus->BuildNorms(begin, end));
            begin = end;
        }
        deviceView = search->Prepare(sections, norms, corpus->BuildIdfs(corpus->VocabularySize()), snapshot);
    }

    std::shared_ptr<const Corpus> corpus;
    std::shared_ptr<bm25large::ManagedSearch> search;
    size_t snapshotDocumentCount;
    std::vector<bm25large::ManagedSearch::Section> sections;
    std::vector<size_t> sectionEnds, sectionPostings;
    bm25large::ManagedSearch::View deviceView;
};

ManagedIndex::ManagedIndex(const std::string& directory, bool create) : store_(directory, create) {}

void ManagedIndex::Configure(const Bm25Config& config)
{
    config_ = config;
    if (!config_.context)
    {
        RequireAcl(aclrtGetCurrentContext(&config_.context), "get current BM25 context");
    }
    CheckArgument(config_.context != nullptr, "An active ACL context is required");
    (void)bm25plan::PacketLayout(config_.queryCount, config_.maxQueryWords, config_.topK);
    CheckArgument(config_.maxDocuments >= config_.topK && config_.maxDocuments <= INT32_MAX &&
                      config_.maxVocabulary >= 1 && config_.maxVocabulary < INT32_MAX && config_.maxPostings >= 1 &&
                      config_.maxPostings <= INT32_MAX,
                  "Invalid managed BM25 corpus capacity");
    RequireCurrentContext(config_);
}

std::unique_ptr<ManagedIndex> ManagedIndex::Create(const std::string& directory, const Bm25Config& config,
                                                   const std::function<Corpus()>& loadCorpus)
{
    auto managed = std::unique_ptr<ManagedIndex>(new ManagedIndex(directory, true));
    managed->Configure(config);
    auto corpus = std::make_shared<const Corpus>(loadCorpus());
    ValidateCapacity(*corpus, managed->config_);
    const auto base = corpus->BuildIndex(0, corpus->DocumentCount());
    managed->view_ = managed->BuildView(corpus, corpus->DocumentCount(), base);
    managed->snapshotConfig_ = managed->config_;
    managed->StartCompaction();
    managed->store_.SaveSnapshot(*corpus, &base, managed->config_);
    return managed;
}

std::unique_ptr<ManagedIndex> ManagedIndex::Open(const std::string& directory, const Bm25Config* config)
{
    auto managed = std::unique_ptr<ManagedIndex>(new ManagedIndex(directory, false));
    Bm25Config saved;
    auto restoredState = managed->store_.Load(&saved);
    auto& restored = restoredState.first;
    const auto baseCount = restoredState.second;
    managed->Configure(config ? *config : saved);
    ValidateCapacity(restored, managed->config_);
    managed->snapshotConfig_ = saved;
    auto base = restored.TakeSnapshotIndex();
    if (baseCount < managed->config_.topK)
    {
        // The first device section must supply K candidates. Rebuild it from the committed corpus.
        base = restored.BuildIndex(0, restored.DocumentCount());
    }
    auto corpus = std::make_shared<const Corpus>(std::move(restored));
    managed->view_ = managed->BuildView(std::move(corpus), baseCount, base);
    managed->StartCompaction();
    return managed;
}

std::unique_ptr<ManagedIndex::View> ManagedIndex::BuildView(std::shared_ptr<const Corpus> corpus,
                                                            size_t snapshotDocumentCount, const Index& base)
{
    auto search = std::make_shared<bm25large::ManagedSearch>(config_.deviceId, config_.queryCount, config_.topK,
                                                             config_.maxQueryWords,
                                                             RuntimeBinding{config_.context, config_.resources});
    auto pending = std::make_unique<View>(std::move(corpus), std::move(search), snapshotDocumentCount);
    pending->Upload(base, 0);
    pending->UploadDelta(base.norm.size());
    // Never reuse snapshot contributions after journal replay or a concurrent Add.
    pending->Prepare(pending->sections.size() == 1 ? &base : nullptr);
    return pending;
}

ManagedIndex::~ManagedIndex()
{
    if (compactionThread_.joinable())
    {
        {
            std::lock_guard<std::mutex> lock(viewMutex_);
            stopping_ = true;
        }
        compactionEvent_.notify_one();
        compactionThread_.join();
    }
}

void ManagedIndex::ValidateCapacity(const Corpus& corpus, const Bm25Config& config)
{
    CheckArgument(corpus.DocumentCount() >= config.topK, "BM25 corpus must contain at least topK documents");
    CheckArgument(corpus.DocumentCount() <= config.maxDocuments && corpus.VocabularySize() <= config.maxVocabulary &&
                      corpus.PostingCount() <= config.maxPostings,
                  "Managed BM25 corpus capacity exceeded");
    // The committed corpus must fit the device shape contract after compaction too.
    (void)bm25large::Plan(corpus.DocumentCount(), corpus.VocabularySize(), corpus.PostingCount(), config.queryCount,
                          config.topK, config.maxQueryWords);
}

void ManagedIndex::StartCompaction()
{
    if (config_.compactionThreshold != 0)
    {
        compactionThread_ = std::thread(&ManagedIndex::Compact, this);
        std::lock_guard<std::mutex> lock(viewMutex_);
        RequestCompaction();
    }
}

void ManagedIndex::RequestCompaction()
{
    if (config_.compactionThreshold != 0 &&
        view_->corpus->DocumentCount() - view_->snapshotDocumentCount >= config_.compactionThreshold)
    {
        compactionRequested_ = true;
        compactionEvent_.notify_one();
    }
}

void ManagedIndex::Compact()
{
    for (;;)
    {
        std::shared_ptr<const Corpus> corpus;
        {
            std::unique_lock<std::mutex> lock(viewMutex_);
            compactionEvent_.wait(lock, [this] { return stopping_ || compactionRequested_; });
            if (stopping_)
            {
                return;
            }
            compactionRequested_ = false;
            corpus = view_->corpus;
        }

        ErrorInfo error;
        const auto status = InvokeSdkOperation(
            [&]
            {
                const auto base = corpus->BuildIndex(0, corpus->DocumentCount());
                RequireAcl(aclrtSetCurrentContext(config_.context), "activate BM25 compaction context");
                auto pending = BuildView(corpus, corpus->DocumentCount(), base);
                auto snapshot = store_.StageSnapshot(*corpus, &base, config_);
                auto pendingConfig = config_;
                {
                    std::lock_guard<std::mutex> lock(viewMutex_);
                    if (stopping_)
                    {
                        return;
                    }
                    if (view_->corpus != corpus)
                    {
                        // The snapshot covers the captured prefix. Later batches remain in the journal.
                        pending->deviceView.reset();
                        pending->corpus = view_->corpus;
                        pending->UploadDelta(corpus->DocumentCount());
                        pending->Prepare();
                    }
                    store_.PublishSnapshot(std::move(snapshot));
                    snapshotConfig_ = std::move(pendingConfig);
                    view_.swap(pending);
                    compactionRequested_ = false;
                    RequestCompaction();
                }
                // Retire the old view on this bound context after releasing the query lock.
            },
            &error);
        if (status != APP_ERR_OK)
        {
            APP_LOG_ERROR("BM25 compaction failed (ACL code=%lld): %s", static_cast<long long>(error.aclCode),
                          error.message.data());
        }
    }
}

void ManagedIndex::Add(const std::vector<Bm25Document>& documents)
{
    std::lock_guard<std::mutex> lock(viewMutex_);
    RequireCurrentContext(config_);
    if (documents.empty())
    {
        return;
    }

    const auto& current = *view_;
    const size_t begin = current.corpus->DocumentCount();
    auto corpus = std::make_shared<const Corpus>(current.corpus->Append(documents));
    if (corpus->DocumentCount() == begin)
    {
        return;
    }
    ValidateCapacity(*corpus, config_);
    // A directory-only reopen uses the published snapshot configuration.
    ValidateCapacity(*corpus, snapshotConfig_);

    auto pending = std::make_unique<View>(corpus, current.search, current.snapshotDocumentCount);
    pending->sections = current.sections;
    pending->sectionEnds = current.sectionEnds;
    pending->sectionPostings = current.sectionPostings;
    // Consolidate only in memory. Persist just the newly appended documents.
    const char* mode = std::getenv("MX_INDEX_BM25_MANAGED_PRECOMPUTE");
    if (mode && std::strcmp(mode, "2") == 0 && config_.queryCount == 1 && pending->sections.size() > 1)
    {
        const auto keep = bm25large::DeltaStart(current.sectionEnds, current.sectionPostings, corpus->DocumentCount(),
                                                corpus->PostingCount() - current.corpus->PostingCount());
        pending->sections.resize(keep);
        pending->sectionEnds.resize(keep);
        pending->sectionPostings.resize(keep);
    }
    pending->UploadDelta(pending->sectionEnds.empty() ? begin : pending->sectionEnds.back());
    pending->Prepare();
    store_.SaveBatch(*corpus, begin, current.corpus->VocabularySize());
    view_.swap(pending);
    RequestCompaction();
}

bm25search::Queries ManagedIndex::EncodeLocked(const std::vector<std::string>& queries) const
{
    CheckArgument(!queries.empty() && queries.size() <= config_.queryCount,
                  "Text query batch size must be in [1, queryCount]");
    auto encoded = view_->corpus->Encode(queries);
    size_t remaining = config_.maxQueryWords;
    for (const auto& terms : encoded)
    {
        CheckArgument(terms.size() <= remaining, "Text query exceeds BM25 word capacity");
        remaining -= terms.size();
    }
    return encoded;
}

bm25search::Queries ManagedIndex::Encode(const std::vector<std::string>& queries)
{
    std::lock_guard<std::mutex> lock(viewMutex_);
    return EncodeLocked(queries);
}

Bm25SearchResult ManagedIndex::Search(const bm25search::Queries& queries)
{
    std::lock_guard<std::mutex> lock(viewMutex_);
    return SearchLocked(queries, config_.queryCount);
}

Bm25SearchResult ManagedIndex::SearchLocked(const bm25search::Queries& queries, size_t queryCount)
{
    auto found = view_->search->Search(view_->deviceView, queries);
    const auto count = queryCount * config_.topK;
    Check(found.ids.size() == config_.queryCount * config_.topK && found.scores.size() == found.ids.size(),
          "Invalid managed BM25 device result size");

    Bm25SearchResult result;
    result.labels.reserve(count);
    for (size_t rank = 0; rank < count; ++rank)
    {
        const auto position = found.ids[rank];
        Check(position >= 0 && static_cast<size_t>(position) < view_->corpus->DocumentCount(),
              "Invalid managed BM25 document position");
        result.labels.push_back(view_->corpus->DocumentId(static_cast<size_t>(position)));
    }
    found.scores.resize(count);
    result.scores = std::move(found.scores);
    return result;
}

std::vector<float> ManagedIndex::ScoreTextByIds(const std::string& query, const std::vector<int64_t>& ids)
{
    std::lock_guard<std::mutex> lock(viewMutex_);
    RequireCurrentContext(config_);
    const auto encoded = EncodeLocked({query});
    if (ids.empty()) return {};
    const auto batch = view_->corpus->Candidates(ids, encoded.front());
    if (batch.docs.empty()) return std::vector<float>(ids.size(), 0.0F);
    return view_->search->ScoreCandidates(batch);
}

Bm25SearchResult ManagedIndex::SearchText(const std::vector<std::string>& queries)
{
    std::lock_guard<std::mutex> lock(viewMutex_);
    auto encoded = EncodeLocked(queries);
    encoded.resize(config_.queryCount);
    return SearchLocked(encoded, queries.size());
}
}  // namespace bm25
}  // namespace ascend
