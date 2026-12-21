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

#include <faiss/ascend/AscendIndexIVFSP.h>
#include <faiss/ascend/AscendMultiIndexSearch.h>
#include <faiss/impl/IDSelector.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

constexpr int DIM = 256;
constexpr int NONZERO = 32;
constexpr int NLIST = 1024;
constexpr int NPROBE = 16;
constexpr int HANDLE_BATCH = 16;
constexpr int SEARCH_LIST_SIZE = 32768;
constexpr int64_t RESOURCE_SIZE = 2LL * 1024 * 1024 * 1024;

using Index = faiss::ascend::AscendIndexIVFSP;

int TestDevice()
{
    const char *value = std::getenv("INDEXSDK_TEST_DEVICE");
    return value == nullptr ? 0 : std::stoi(value);
}

void Require(bool condition, const std::string &message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

template <typename Func>
void RequireThrows(Func &&func, const std::string &message)
{
    try
    {
        func();
    }
    catch (const std::exception &)
    {
        return;
    }
    throw std::runtime_error(message);
}

float Value(int64_t row, int col)
{
    uint64_t value =
        static_cast<uint64_t>(row) * 1315423911ULL + static_cast<uint64_t>(col) * 2654435761ULL + 0x9e3779b97f4a7c15ULL;
    value ^= value >> 33;
    value *= 0xff51afd7ed558ccdULL;
    value ^= value >> 33;
    return static_cast<float>(value & 0xffff) / 65535.0f;
}

std::vector<float> MakeVectors(int rows, int64_t startRow = 0)
{
    std::vector<float> result(static_cast<size_t>(rows) * DIM);
    for (int row = 0; row < rows; ++row)
    {
        for (int col = 0; col < DIM; ++col)
        {
            result[static_cast<size_t>(row) * DIM + col] = Value(startRow + row, col);
        }
    }
    return result;
}

faiss::idx_t EncodeId(uint8_t cid, uint32_t timestamp, uint16_t sequence)
{
    return (static_cast<faiss::idx_t>(cid) << 42) | (static_cast<faiss::idx_t>(timestamp) << 10) | sequence;
}

faiss::ascend::AscendIndexIVFSPConfig MakeConfig(bool filterable)
{
    faiss::ascend::AscendIndexIVFSPConfig config({TestDevice()}, RESOURCE_SIZE);
    config.filterable = filterable;
    config.handleBatch = HANDLE_BATCH;
    config.nprobe = NPROBE;
    config.searchListSize = SEARCH_LIST_SIZE;
    return config;
}

std::shared_ptr<Index> MakeTrainedIndex(bool filterable, const std::vector<float> &learn)
{
    auto index = std::make_shared<Index>(DIM, NONZERO, NLIST, faiss::ScalarQuantizer::QT_8bit, faiss::METRIC_L2,
                                         MakeConfig(filterable));
    faiss::ascend::AscendIndexCodeBookInitFromMemParams train(1, TestDevice(), 1.0f, 1024, 1024, false, "",
                                                              learn.data(), learn.size(), true);
    index->trainCodeBookFromMem(train);
    Require(index->is_trained, "memory train-and-add did not train the public index");
    return index;
}

struct SearchResult
{
    std::vector<float> distances;
    std::vector<faiss::idx_t> labels;
};

SearchResult Search(Index &index, const std::vector<float> &query, int batch = 1, int topk = 10)
{
    SearchResult result{std::vector<float>(batch * topk), std::vector<faiss::idx_t>(batch * topk)};
    index.search(batch, query.data(), topk, result.distances.data(), result.labels.data());
    return result;
}

void RequireSame(const SearchResult &lhs, const SearchResult &rhs, const std::string &name)
{
    Require(lhs.labels == rhs.labels, name + ": labels differ");
    Require(lhs.distances == rhs.distances, name + ": distances differ");
}

void CheckFilteredLabels(const std::vector<faiss::idx_t> &labels, int topk)
{
    for (size_t i = 0; i < labels.size(); ++i)
    {
        Require(labels[i] >= 0 && labels[i] != std::numeric_limits<faiss::idx_t>::max(),
                "filter returned no valid label at result " + std::to_string(i));
        uint8_t cid = static_cast<uint8_t>((labels[i] >> 42) & 0x7f);
        uint32_t timestamp = static_cast<uint32_t>((labels[i] >> 10) & 0xffffffffU);
        uint8_t expectedCid = i < static_cast<size_t>(topk) ? 3 : 5;
        Require(cid == expectedCid, "filter returned camera ID " + std::to_string(cid) + ", expected " +
                                        std::to_string(expectedCid) + " at result " + std::to_string(i));
        Require(timestamp >= 1000 && timestamp < 2000,
                "filter returned timestamp " + std::to_string(timestamp) + " at result " + std::to_string(i));
    }
}

void CheckMultiSearch(const std::shared_ptr<Index> &first, const std::shared_ptr<Index> &second,
                      const std::vector<float> &query, int batch, int topk, size_t indexCount = 2)
{
    Require(indexCount > 0, "multi-index count must be positive");
    std::vector<faiss::Index *> indexes;
    indexes.reserve(indexCount);
    for (size_t indexId = 0; indexId < indexCount; ++indexId)
    {
        if (indexCount <= 2)
        {
            indexes.push_back(indexId % 2 == 0 ? first.get() : second.get());
        }
        else
        {
            indexes.push_back(indexId < 32 ? first.get() : second.get());
        }
    }
    SearchResult multi{std::vector<float>(indexes.size() * batch * topk),
                       std::vector<faiss::idx_t>(indexes.size() * batch * topk)};
    faiss::ascend::Search(indexes, batch, query.data(), topk, multi.distances.data(), multi.labels.data(), false);

    for (size_t indexId = 0; indexId < indexes.size(); ++indexId)
    {
        for (int queryId = 0; queryId < batch; ++queryId)
        {
            size_t offset = (indexId * batch + queryId) * topk;
            Require(std::all_of(multi.labels.begin() + offset, multi.labels.begin() + offset + topk, [](faiss::idx_t id)
                                { return id == -1 || (id >= 0 && id != std::numeric_limits<faiss::idx_t>::max()); }),
                    "multi-index search returned an invalid label");
            Require(std::any_of(multi.labels.begin() + offset, multi.labels.begin() + offset + topk, [](faiss::idx_t id)
                                { return id >= 0 && id != std::numeric_limits<faiss::idx_t>::max(); }),
                    "multi-index search returned no valid label");
        }
    }

    SearchResult merged{std::vector<float>(batch * topk), std::vector<faiss::idx_t>(batch * topk)};
    faiss::ascend::Search(indexes, batch, query.data(), topk, merged.distances.data(), merged.labels.data(), true);
    Require(std::all_of(merged.labels.begin(), merged.labels.end(), [](faiss::idx_t id)
                        { return id == -1 || (id >= 0 && id != std::numeric_limits<faiss::idx_t>::max()); }),
            "merged multi-index search returned an invalid label");
    for (int queryId = 0; queryId < batch; ++queryId)
    {
        Require(std::any_of(merged.labels.begin() + queryId * topk, merged.labels.begin() + (queryId + 1) * topk,
                            [](faiss::idx_t id) { return id >= 0 && id != std::numeric_limits<faiss::idx_t>::max(); }),
                "merged multi-index search returned no valid label");
    }
}

void CheckMultiSearchFilters(const std::shared_ptr<Index> &index, const std::vector<float> &query, size_t indexCount)
{
    constexpr size_t filterWords = 6;
    std::vector<faiss::Index *> indexes(indexCount, index.get());
    std::vector<float> distances(indexCount);
    std::vector<faiss::idx_t> labels(indexCount);
    const std::vector<uint32_t> sharedFilter{1U << 3, 0, 0, 0, 1000, 2000};

    auto checkLabels = [&](const std::string &name)
    {
        for (faiss::idx_t id : labels)
        {
            Require(id >= 0 && id != std::numeric_limits<faiss::idx_t>::max(), name + " returned no valid label");
            Require(static_cast<uint8_t>((id >> 42) & 0x7f) == 3, name + " returned a label rejected by the filter");
        }
    };

    faiss::ascend::SearchWithFilter(indexes, 1, query.data(), 1, distances.data(), labels.data(), sharedFilter.data(),
                                    false);
    checkLabels("shared multi-index filter");

    std::vector<uint32_t> perIndexFilters(indexCount * filterWords);
    for (size_t indexId = 0; indexId < indexCount; ++indexId)
    {
        std::copy(sharedFilter.begin(), sharedFilter.end(), perIndexFilters.begin() + indexId * filterWords);
    }
    void *perQueryFilters[] = {perIndexFilters.data()};
    faiss::ascend::SearchWithFilter(indexes, 1, query.data(), 1, distances.data(), labels.data(), perQueryFilters,
                                    false);
    checkLabels("per-index multi-index filter");
}

void CheckMultiSearchFilterBatch(const std::shared_ptr<Index> &first, const std::vector<float> &base,
                                 const std::vector<faiss::idx_t> &ids)
{
    constexpr int batch = 8;
    constexpr int topk = 1;
    constexpr size_t filterWords = 6;
    std::vector<float> query(batch * DIM);
    std::vector<uint32_t> filters(batch * filterWords, 0);
    for (int row = 0; row < batch; ++row)
    {
        int baseRow = row % 2 == 0 ? 3 : 5;
        std::copy_n(base.data() + baseRow * DIM, DIM, query.data() + row * DIM);
        filters[row * filterWords] = 1U << baseRow;
        filters[row * filterWords + 4] = 1000;
        filters[row * filterWords + 5] = 2000;
    }
    auto searchFiltered = [&](Index &index)
    {
        SearchResult result{std::vector<float>(batch * topk), std::vector<faiss::idx_t>(batch * topk)};
        index.search_with_filter(batch, query.data(), topk, result.distances.data(), result.labels.data(),
                                 filters.data());
        return result;
    };
    auto expectedFirst = searchFiltered(*first);
    for (int row = 0; row < batch; ++row)
    {
        faiss::idx_t id = expectedFirst.labels[row];
        Require(id >= 0 && id != std::numeric_limits<faiss::idx_t>::max(),
                "batch filter reference returned no valid label");
        Require(((id >> 42) & 0x7f) == (row % 2 == 0 ? 3 : 5), "batch filter reference returned a rejected camera ID");
    }

    auto peer = std::make_shared<Index>(DIM, NONZERO, NLIST, *first, faiss::ScalarQuantizer::QT_8bit, faiss::METRIC_L2,
                                        MakeConfig(true));
    auto searchMulti = [&](bool peerFirst, bool merged)
    {
        std::vector<faiss::Index *> indexes = peerFirst ? std::vector<faiss::Index *>{peer.get(), first.get()}
                                                        : std::vector<faiss::Index *>{first.get(), peer.get()};
        size_t resultSize = static_cast<size_t>(merged ? 1 : 2) * batch * topk;
        SearchResult result{std::vector<float>(resultSize), std::vector<faiss::idx_t>(resultSize)};
        faiss::ascend::SearchWithFilter(indexes, batch, query.data(), topk, result.distances.data(),
                                        result.labels.data(), filters.data(), merged);
        return result;
    };
    auto checkSlices =
        [&](const SearchResult &actual, const SearchResult &left, const SearchResult &right, const std::string &name)
    {
        SearchResult expected = left;
        expected.distances.insert(expected.distances.end(), right.distances.begin(), right.distances.end());
        expected.labels.insert(expected.labels.end(), right.labels.begin(), right.labels.end());
        RequireSame(actual, expected, name);
    };
    // A trained index emptied by removal retains its codebook and returns
    // FP16 max distance and -1 labels without affecting the populated member.
    SearchResult expectedEmpty{std::vector<float>(batch * topk, 65504.0f), std::vector<faiss::idx_t>(batch * topk, -1)};
    auto checkEmptyPeer = [&](const std::string &name)
    {
        Require(peer->ntotal == 0, name + ": peer is not empty");
        checkSlices(searchMulti(false, false), expectedFirst, expectedEmpty, name + ": empty last");
        checkSlices(searchMulti(true, false), expectedEmpty, expectedFirst, name + ": empty first");
        RequireSame(searchMulti(false, true), expectedFirst, name + ": merged empty last");
        RequireSame(searchMulti(true, true), expectedFirst, name + ": merged empty first");
    };
    RequireThrows([&] { searchMulti(false, false); }, "untrained shared-codebook member was accepted");

    peer->add_with_ids(static_cast<faiss::idx_t>(ids.size()), base.data(), ids.data());
    auto expectedPeer = searchFiltered(*peer);
    auto populatedMulti = searchMulti(false, false);
    checkSlices(populatedMulti, expectedFirst, expectedPeer, "batch filter matches independent index searches");

    // Multi-search computes common L1 candidates using the first index. A
    // different nprobe on a later member must preserve that fallback contract.
    peer->setNumProbes(2 * NPROBE);
    RequireSame(searchMulti(false, false), populatedMulti, "batch filter with differing member nprobe");
    peer->setNumProbes(NPROBE);
    faiss::IDSelectorBatch allIds(ids.size(), ids.data());
    Require(peer->remove_ids(allIds) == ids.size(), "batch filter peer remove-all count mismatch");
    Require(peer->is_trained, "remove-all unexpectedly cleared the peer training state");
    checkEmptyPeer("batch filter with a member emptied by removal");
    peer->reset();
    Require(peer->ntotal == 0, "reset peer count mismatch");
    RequireThrows([&] { searchMulti(false, false); }, "reset untrained member was accepted");
    std::cout << "PASS multi_filter_batch_boundaries" << std::endl;
}

void Run()
{
    constexpr int count = 256;
    constexpr int topk = 20;
    auto learn = MakeVectors(NLIST * NONZERO, 9000000000LL);
    auto base = MakeVectors(count);
    auto query = MakeVectors(3, 7000000000LL);

    RequireThrows(
        [&] {
            Index invalid(DIM, NONZERO, NLIST, faiss::ScalarQuantizer::QT_8bit_uniform, faiss::METRIC_L2,
                          MakeConfig(false));
        },
        "unsupported quantizer was accepted");
    RequireThrows(
        [&]
        {
            Index invalid(DIM, NONZERO, NLIST, faiss::ScalarQuantizer::QT_8bit, faiss::METRIC_INNER_PRODUCT,
                          MakeConfig(false));
        },
        "unsupported metric was accepted");
    RequireThrows(
        [&]
        {
            auto config = MakeConfig(false);
            config.nprobe = 15;
            Index invalid(DIM, NONZERO, NLIST, faiss::ScalarQuantizer::QT_8bit, faiss::METRIC_L2, config);
        },
        "non-multiple nprobe was accepted");

    auto index = MakeTrainedIndex(true, learn);
    index->setVerbose(false);

    std::vector<faiss::idx_t> ids(count);
    for (int i = 0; i < count; ++i)
    {
        ids[i] = EncodeId(static_cast<uint8_t>(i % 8), 1000 + i, static_cast<uint16_t>(i));
    }
    index->add_with_ids(count, base.data(), ids.data());
    Require(index->ntotal == count, "add_with_ids ntotal mismatch");

    constexpr int tailCount = 17;
    auto tailIndex = std::make_shared<Index>(DIM, NONZERO, NLIST, *index, faiss::ScalarQuantizer::QT_8bit,
                                             faiss::METRIC_L2, MakeConfig(false));
    std::vector<float> tailBase(static_cast<size_t>(tailCount) * DIM);
    for (int row = 0; row < tailCount; ++row)
    {
        std::copy_n(base.data() + 3 * DIM, DIM, tailBase.data() + row * DIM);
    }
    std::vector<faiss::idx_t> tailIds(tailCount);
    std::iota(tailIds.begin(), tailIds.end(), 20000);
    tailIndex->add_with_ids(tailCount, tailBase.data(), tailIds.data());
    std::vector<float> tailQuery(base.begin() + 3 * DIM, base.begin() + 4 * DIM);
    auto tailResult = Search(*tailIndex, tailQuery, 1, tailCount);
    Require(std::all_of(tailResult.labels.begin(), tailResult.labels.end(),
                        [](faiss::idx_t id) { return id >= 20000 && id < 20000 + tailCount; }),
            "non-64-aligned list search returned an invalid label");

    RequireThrows([&] { index->setNumProbes(15); }, "invalid runtime nprobe was accepted");
    index->setNumProbes(32);
    Require(Search(*index, query, 2, topk).labels[0] >= 0, "setNumProbes search failed");
    index->setNumProbes(NPROBE);

    uint32_t filter[12] = {1U << 3, 0, 0, 0, 1000, 2000, 1U << 5, 0, 0, 0, 1000, 2000};
    constexpr int filterTopk = 1;
    std::vector<float> filterQuery(2 * DIM);
    std::copy_n(base.data() + 3 * DIM, DIM, filterQuery.data());
    std::copy_n(base.data() + 5 * DIM, DIM, filterQuery.data() + DIM);
    SearchResult filtered{std::vector<float>(2 * filterTopk), std::vector<faiss::idx_t>(2 * filterTopk)};
    index->search_with_filter(2, filterQuery.data(), filterTopk, filtered.distances.data(), filtered.labels.data(),
                              filter);
    CheckFilteredLabels(filtered.labels, filterTopk);
    std::vector<float> multiFilterQuery(base.begin() + 3 * DIM, base.begin() + 4 * DIM);
    CheckMultiSearchFilters(index, multiFilterQuery, 33);
    CheckMultiSearchFilterBatch(index, base, ids);

    faiss::idx_t batchIds[] = {ids[0], ids[1]};
    faiss::IDSelectorBatch batchSelector(2, batchIds);
    Require(index->remove_ids(batchSelector) == 2, "IDSelectorBatch remove count mismatch");
    Require(index->ntotal == count - 2, "batch remove ntotal mismatch");
    auto afterRemove = Search(*index, query, 2, topk);

    uint8_t *data = nullptr;
    size_t dataLen = 0;
    index->saveAllData(data, dataLen);
    std::unique_ptr<uint8_t[]> serializedData(data);
    Require(serializedData != nullptr && dataLen > 0, "memory save failed");
    auto loaded = Index::loadAllData(MakeConfig(false), serializedData.get(), dataLen);
    Require(loaded->ntotal == count - 2, "static load ntotal mismatch");
    RequireSame(afterRemove, Search(*loaded, query, 2, topk), "memory round trip");

    auto sharedLoaded = Index::loadAllData(MakeConfig(false), serializedData.get(), dataLen, loaded.get());
    Require(sharedLoaded->ntotal == count - 2, "shared load ntotal mismatch");
    RequireSame(afterRemove, Search(*sharedLoaded, query, 2, topk), "shared memory round trip");
    CheckMultiSearch(loaded, sharedLoaded, query, 2, 1);
    CheckMultiSearch(loaded, sharedLoaded, query, 3, 1);

    const std::string path = "/tmp/ivfsp_public_acceptance.index";
    index->saveAllData(path.c_str());
    auto fileLoaded = std::make_shared<Index>(DIM, NONZERO, NLIST, faiss::ScalarQuantizer::QT_8bit, faiss::METRIC_L2,
                                              MakeConfig(true));
    fileLoaded->loadAllData(path.c_str());
    RequireSame(afterRemove, Search(*fileLoaded, query, 2, topk), "file round trip");
    std::remove(path.c_str());

    auto secondBase = MakeVectors(64, 100000);
    std::vector<faiss::idx_t> secondIds(64);
    std::iota(secondIds.begin(), secondIds.end(), 10000);
    auto shared = std::make_shared<Index>(DIM, NONZERO, NLIST, *loaded, faiss::ScalarQuantizer::QT_8bit,
                                          faiss::METRIC_L2, MakeConfig(false));
    shared->add_with_ids(64, secondBase.data(), secondIds.data());
    faiss::IDSelectorRange rangeSelector(10010, 10020);
    Require(shared->remove_ids(rangeSelector) == 10, "IDSelectorRange remove count mismatch");
    Require(shared->ntotal == 54, "range remove ntotal mismatch");
    for (size_t indexCount : {31U, 32U, 33U, 64U})
    {
        CheckMultiSearch(loaded, shared, query, 2, 3, indexCount);
    }

    auto generated = std::make_shared<Index>(DIM, NONZERO, NLIST, *loaded, faiss::ScalarQuantizer::QT_8bit,
                                             faiss::METRIC_L2, MakeConfig(false));
    generated->add(64, secondBase.data());
    auto generatedResult = Search(*generated, query);
    Require(std::all_of(generatedResult.labels.begin(), generatedResult.labels.end(),
                        [](faiss::idx_t id) { return id == -1 || (id >= 0 && id < 64); }),
            "generated labels are out of range");

    const std::string codebookDir = "/tmp/ivfsp_public_codebook_" + std::to_string(getpid());
    const std::string codebookPath = codebookDir + "/codebook_256_32_1024.bin";
    const std::string learnPath = codebookDir + "/learn.bin";
    Require(mkdir(codebookDir.c_str(), 0700) == 0, "failed to create codebook directory");
    {
        std::ofstream output(learnPath, std::ios::binary | std::ios::trunc);
        Require(output.is_open(), "failed to open file-training input");
        output.write(reinterpret_cast<const char *>(learn.data()), learn.size() * sizeof(float));
        Require(output.good(), "failed to write file-training input");
    }
    auto fileTrainer = std::make_shared<Index>(DIM, NONZERO, NLIST, faiss::ScalarQuantizer::QT_8bit, faiss::METRIC_L2,
                                               MakeConfig(false));
    faiss::ascend::AscendIndexCodeBookInitParams fileTrain(1, TestDevice(), 1.0f, 1024, 1024, codebookDir, learnPath,
                                                           false);
    fileTrainer->trainCodeBook(fileTrain);
    auto fromCodebookFile =
        std::make_shared<Index>(DIM, NONZERO, NLIST, codebookPath.c_str(), faiss::ScalarQuantizer::QT_8bit,
                                faiss::METRIC_L2, MakeConfig(false));
    fromCodebookFile->add_with_ids(64, secondBase.data(), secondIds.data());
    Require(Search(*fromCodebookFile, query).labels[0] >= 0, "codebook-file constructor search failed");
    std::remove(codebookPath.c_str());
    std::remove(learnPath.c_str());
    rmdir(codebookDir.c_str());

    generated->reset();
    Require(generated->ntotal == 0, "reset ntotal mismatch");

    std::cout << "PASS public_api_acceptance" << std::endl;
}

}  // namespace

int main()
{
    const char *device = std::getenv("INDEXSDK_TEST_DEVICE");
    const char *models = std::getenv("MX_INDEX_MODELPATH");
    if (device == nullptr || *device == '\0' || models == nullptr || *models == '\0')
    {
#ifdef INDEXSDK_REQUIRE_NPU_TESTS
        std::cerr << "FAIL: mandatory NPU acceptance requires INDEXSDK_TEST_DEVICE and MX_INDEX_MODELPATH" << std::endl;
        return 1;
#else
        std::cout << "SKIP: INDEXSDK_TEST_DEVICE and MX_INDEX_MODELPATH are required" << std::endl;
        return 77;
#endif
    }
    try
    {
        Run();
        std::cout.flush();
        // CANN compiler DSOs can corrupt their process-global state during static teardown.
        std::_Exit(0);
    }
    catch (const std::exception &error)
    {
        std::cerr << "FAIL: " << error.what() << std::endl;
        std::cerr.flush();
        std::_Exit(1);
    }
}
