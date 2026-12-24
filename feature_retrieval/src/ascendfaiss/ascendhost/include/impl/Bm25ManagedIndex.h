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

#ifndef ASCEND_BM25_MANAGED_INDEX_H
#define ASCEND_BM25_MANAGED_INDEX_H

#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

#include "ascendhost/include/impl/Bm25Corpus.h"

namespace ascend
{
namespace bm25
{
class ManagedIndex
{
   public:
    static std::unique_ptr<ManagedIndex> Create(const std::string& directory, const faiss::ascend::Bm25Config& config,
                                                const std::function<Corpus()>& loadCorpus);
    static std::unique_ptr<ManagedIndex> Open(const std::string& directory,
                                              const faiss::ascend::Bm25Config* config = nullptr);
    ~ManagedIndex();

    std::vector<float> ScoreTextByIds(const std::string& query, const std::vector<int64_t>& ids);
    void Add(const std::vector<faiss::ascend::Bm25Document>& documents);
    bm25search::Queries Encode(const std::vector<std::string>& queries);
    faiss::ascend::Bm25SearchResult Search(const bm25search::Queries& queries);
    faiss::ascend::Bm25SearchResult SearchText(const std::vector<std::string>& queries);

   private:
    struct View;
    ManagedIndex(const std::string& directory, bool create);
    void Configure(const faiss::ascend::Bm25Config& config);
    std::unique_ptr<View> BuildView(std::shared_ptr<const Corpus> corpus, size_t baseDocumentCount, const Index& base);
    static void ValidateCapacity(const Corpus& corpus, const faiss::ascend::Bm25Config& config);
    void StartCompaction();
    void RequestCompaction();
    void Compact();
    bm25search::Queries EncodeLocked(const std::vector<std::string>& queries) const;
    faiss::ascend::Bm25SearchResult SearchLocked(const bm25search::Queries& queries, size_t queryCount);

    faiss::ascend::Bm25Config config_;
    faiss::ascend::Bm25Config snapshotConfig_;
    CorpusStore store_;
    std::unique_ptr<View> view_;
    std::mutex viewMutex_;
    std::condition_variable compactionEvent_;
    bool stopping_ = false;
    bool compactionRequested_ = false;
    std::thread compactionThread_;
};
}  // namespace bm25
}  // namespace ascend

#endif  // ASCEND_BM25_MANAGED_INDEX_H
