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

#include <gtest/gtest.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "AscendIndexBm25.h"

namespace
{
using ascend::bm25::Index;
using bm25search::Queries;
using faiss::ascend::AscendIndexBm25;
using faiss::ascend::Bm25Config;
using faiss::ascend::Bm25Exception;
using faiss::ascend::Bm25SearchResult;

struct Profile
{
    const char *name;
    int32_t documents;
    size_t queries;
    size_t maxQueryWords;
    size_t topK;
    int32_t commonTermPostings;
};

constexpr int32_t DOCUMENTS_PER_LEAF = 8192;
constexpr int32_t OUT_OF_VOCABULARY = 4;
constexpr float SCORE_TOLERANCE = 2e-6F;
constexpr Profile MINIMUM{"SingleDocument", 1, 1, 0, 1, 0};
constexpr Profile QUERY_LIMITS{"AllDocumentsAndMaxTerms", 32, 4, 96, 32, 0};
constexpr Profile PROFILES[] = {
    MINIMUM,
    QUERY_LIMITS,
    {"FiveDocumentsWithTies", 5, 4, 16, 3, 5},
    {"UnalignedSingleLeaf", DOCUMENTS_PER_LEAF - 1, 4, 16, 3, 0},
    {"CompactTail100", 129, 4, 16, 3, 100},
    {"FullLeafCompactAndDense", DOCUMENTS_PER_LEAF, 4, 16, 32, 1024},
    {"PaddedSecondLeaf", DOCUMENTS_PER_LEAF + 1, 4, 16, 3, 0},
    {"ExactMergeFanIn", 32 * DOCUMENTS_PER_LEAF, 4, 16, 3, 0},
    {"MultipleMergeLevels", 32 * DOCUMENTS_PER_LEAF + 1, 4, 16, 3, 0},
};

int deviceId = -1;

Index MakeIndex(const Profile &profile)
{
    std::vector<int32_t> sparse{
        0, 1, 2, DOCUMENTS_PER_LEAF - 1, DOCUMENTS_PER_LEAF, 32 * DOCUMENTS_PER_LEAF - 1, profile.documents - 1};
    sparse.erase(std::remove_if(sparse.begin(), sparse.end(), [&](int32_t doc) { return doc >= profile.documents; }),
                 sparse.end());
    std::sort(sparse.begin(), sparse.end());
    sparse.erase(std::unique(sparse.begin(), sparse.end()), sparse.end());

    std::vector<int32_t> docs = sparse;
    std::vector<float> tf;
    for (int32_t doc : sparse)
    {
        // Give the final real document a high score to expose errors with padded tails.
        tf.push_back(doc == profile.documents - 1 ? 8.0F : 1.0F);
    }
    for (int32_t doc = 0; doc < profile.commonTermPostings; ++doc)
    {
        docs.push_back(doc);
        // Vary scores while keeping ties at the Top-K cutoff for the 1024/1025-hit queries.
        tf.push_back(static_cast<float>(1 + doc % 193));
    }
    const int64_t commonTermEnd = static_cast<int64_t>(docs.size());
    docs.push_back(profile.documents - 1);
    tf.push_back(1.0F);

    const int64_t end = static_cast<int64_t>(docs.size());
    return Index({0, static_cast<int64_t>(sparse.size()), commonTermEnd, end, end}, docs, tf,
                 std::vector<float>(profile.documents, 1.0F), {1.0F, 0.5F, 0.0F, 2.0F});
}

Bm25Config MakeConfig(const Profile &profile)
{
    Bm25Config config;
    config.deviceId = deviceId;
    config.queryCount = profile.queries;
    config.maxQueryWords = profile.maxQueryWords;
    config.topK = profile.topK;
    return config;
}

// Score real documents directly from the public postings and rank globally on the CPU.
void CheckCpuReference(const Index &source, const Queries &queries, size_t topK, const Bm25SearchResult &result)
{
    ASSERT_EQ(result.labels.size(), queries.size() * topK);
    ASSERT_EQ(result.scores.size(), result.labels.size());
    for (size_t query = 0; query < queries.size(); ++query)
    {
        std::vector<float> scores(source.norm.size());
        for (int32_t term : queries[query])
        {
            if (static_cast<size_t>(term) >= source.idf.size())
            {
                continue;
            }
            for (int64_t posting = source.offsets[term]; posting < source.offsets[term + 1]; ++posting)
            {
                const int32_t doc = source.docs[posting];
                const float frequency = source.tf[posting];
                scores[doc] += (source.idf[term] * (2.2F * frequency)) / (frequency + source.norm[doc]);
            }
        }
        std::vector<int32_t> labels(scores.size());
        std::iota(labels.begin(), labels.end(), 0);
        std::partial_sort(labels.begin(), labels.begin() + topK, labels.end(), [&](int32_t lhs, int32_t rhs)
                          { return scores[lhs] > scores[rhs] || (scores[lhs] == scores[rhs] && lhs < rhs); });
        for (size_t rank = 0; rank < topK; ++rank)
        {
            SCOPED_TRACE(testing::Message() << "query=" << query << " rank=" << rank);
            const size_t position = query * topK + rank;
            const float expected = scores[labels[rank]];
            EXPECT_EQ(result.labels[position], labels[rank]);
            EXPECT_NEAR(result.scores[position], expected, SCORE_TOLERANCE * std::max(1.0F, std::abs(expected)));
        }
    }
}

class TestAscendIndexBm25DTProfile : public testing::TestWithParam<Profile>
{
};

TEST_P(TestAscendIndexBm25DTProfile, MatchesCpuTopK)
{
    const auto &profile = GetParam();
    const auto source = MakeIndex(profile);
    AscendIndexBm25 index(source, MakeConfig(profile));
    Queries queries(profile.queries);
    if (profile.maxQueryWords != 0)
    {
        // With five documents, term 0 gives four hits and a tie at the Top-K cutoff.
        // Term 1 gives 100 hits in CompactTail100, with 36 valid lanes in the final tile.
        // At 8192 docs, term 1 gives 1024 hits, and term 0 adds one more to the union.
        queries = {{0}, {1}, {1, 0}, {0, 0, OUT_OF_VOCABULARY, 2, 3}};
    }

    Bm25SearchResult result;
    ASSERT_EQ(index.Search(queries, result), ascend::APP_ERR_OK) << index.GetLastError().message.data();
    CheckCpuReference(source, queries, profile.topK, result);

    const auto firstResult = result;
    const Queries empty(profile.queries);
    ASSERT_EQ(index.Search(empty, result), ascend::APP_ERR_OK) << index.GetLastError().message.data();
    CheckCpuReference(source, empty, profile.topK, result);
    ASSERT_EQ(index.Search(queries, result), ascend::APP_ERR_OK) << index.GetLastError().message.data();
    CheckCpuReference(source, queries, profile.topK, result);
    EXPECT_EQ(result.labels, firstResult.labels);
    EXPECT_EQ(result.scores, firstResult.scores);
}

#ifndef INSTANTIATE_TEST_SUITE_P
#define INSTANTIATE_TEST_SUITE_P INSTANTIATE_TEST_CASE_P
#endif
INSTANTIATE_TEST_SUITE_P(Ascend950PR, TestAscendIndexBm25DTProfile, testing::ValuesIn(PROFILES),
                         [](const testing::TestParamInfo<Profile> &info) { return info.param.name; });

TEST(TestAscendIndexBm25DT, ScoresWithDifferentDocumentNormsAndTermWeights)
{
    auto source = MakeIndex(QUERY_LIMITS);
    source.norm[0] = 3.0F;
    source.norm[2] = 0.5F;
    source.norm.back() = 8.0F;
    // Assign the final posting to term 1 and doc 1 while keeping the same OM dimensions.
    source.offsets[2] = source.offsets[3];
    source.docs.back() = 1;

    AscendIndexBm25 index(source, MakeConfig(QUERY_LIMITS));
    const Queries queries{{0}, {1, 0, 1, OUT_OF_VOCABULARY}, {1}, {}};
    Bm25SearchResult result;
    ASSERT_EQ(index.Search(queries, result), ascend::APP_ERR_OK) << index.GetLastError().message.data();
    ASSERT_NO_FATAL_FAILURE(CheckCpuReference(source, queries, QUERY_LIMITS.topK, result));
    EXPECT_EQ(result.labels[0], 2);
    EXPECT_NEAR(result.scores[0], 2.2F / 1.5F, SCORE_TOLERANCE);
    EXPECT_EQ(result.labels[QUERY_LIMITS.topK], 1);
    EXPECT_NEAR(result.scores[QUERY_LIMITS.topK], 2.2F, SCORE_TOLERANCE);
}

TEST(TestAscendIndexBm25DT, RejectsInvalidQueriesAndRecovers)
{
    const auto source = MakeIndex(QUERY_LIMITS);
    auto config = MakeConfig(QUERY_LIMITS);
    ASSERT_EQ(aclrtGetCurrentContext(&config.context), ACL_SUCCESS);
    ASSERT_NE(config.context, nullptr);
    const Queries valid{std::vector<int32_t>(64, 0), std::vector<int32_t>(32, 0), {}, {}};
    const Queries rejected[] = {
        {{0}},
        {{-1}, {}, {}, {}},
        {{std::numeric_limits<int32_t>::max()}, {}, {}, {}},
        {std::vector<int32_t>(65, 0), {}, {}, {}},
        {std::vector<int32_t>(64, 0), std::vector<int32_t>(33, 0), {}, {}},
    };
    Bm25SearchResult result;
    {
        AscendIndexBm25 index(source, config);
        ASSERT_EQ(index.Search(valid, result), ascend::APP_ERR_OK) << index.GetLastError().message.data();
        CheckCpuReference(source, valid, config.topK, result);
        const auto previous = result;
        for (size_t test = 0; test < sizeof(rejected) / sizeof(rejected[0]); ++test)
        {
            SCOPED_TRACE(test);
            EXPECT_EQ(index.Search(rejected[test], result), ascend::APP_ERR_INVALID_PARAM);
            EXPECT_EQ(result.labels, previous.labels);
            EXPECT_EQ(result.scores, previous.scores);
            EXPECT_NE(index.GetLastError().message.front(), '\0');
        }

        ASSERT_EQ(index.Search(valid, result), ascend::APP_ERR_OK) << index.GetLastError().message.data();
        EXPECT_EQ(result.labels, previous.labels);
        EXPECT_EQ(result.scores, previous.scores);
    }
    aclrtContext currentContext = nullptr;
    ASSERT_EQ(aclrtGetCurrentContext(&currentContext), ACL_SUCCESS);
    ASSERT_EQ(currentContext, config.context);

    AscendIndexBm25 reopened(source, config);
    Bm25SearchResult reopenedResult;
    ASSERT_EQ(reopened.Search(valid, reopenedResult), ascend::APP_ERR_OK) << reopened.GetLastError().message.data();
    EXPECT_EQ(reopenedResult.labels, result.labels);
    EXPECT_EQ(reopenedResult.scores, result.scores);
}

TEST(TestAscendIndexBm25DT, RejectsOmWithUnmatchedTopK)
{
    const auto source = MakeIndex(QUERY_LIMITS);
    auto config = MakeConfig(QUERY_LIMITS);
    // All generated profiles use K=1, 3 or 32. K=31 is valid and has no matching OM.
    config.topK = 31;
    try
    {
        AscendIndexBm25 index(source, config);
        FAIL() << "Construction unexpectedly matched an OM for K=31";
    }
    catch (const Bm25Exception &error)
    {
        EXPECT_EQ(error.GetCode(), ascend::APP_ERR_INNER_ERROR);
        EXPECT_NE(error.GetErrorInfo().aclCode, ACL_SUCCESS);
        EXPECT_NE(std::string(error.what()).find("OM match"), std::string::npos);
    }
}

int WriteModelConfigs(const char *path)
{
    std::ofstream output(path);
    for (const auto &profile : PROFILES)
    {
        const auto index = MakeIndex(profile);
        output << index.norm.size() << '\t' << index.idf.size() << '\t' << index.docs.size() << '\t' << profile.queries
               << '\t' << profile.maxQueryWords << '\t' << profile.topK << '\n';
    }
    output.close();
    if (!output)
    {
        std::cerr << "Cannot write BM25 model configurations to " << path << '\n';
        return 1;
    }
    return 0;
}
}  // namespace

int main(int argc, char **argv)
{
    if (argc == 3 && std::strcmp(argv[1], "--write-model-configs") == 0)
    {
        return WriteModelConfigs(argv[2]);
    }
    testing::InitGoogleTest(&argc, argv);
    if (testing::GTEST_FLAG(list_tests))
    {
        return RUN_ALL_TESTS();
    }

    const char *device = std::getenv("MX_INDEX_DEVICE");
    const char *models = std::getenv("MX_INDEX_MODELPATH");
    if (!device || !models || !*models)
    {
        std::cerr << "Set MX_INDEX_DEVICE and MX_INDEX_MODELPATH before running BM25 device tests\n";
        return 1;
    }
    char *end = nullptr;
    errno = 0;
    const long parsed = std::strtol(device, &end, 10);
    if (errno != 0 || end == device || *end != '\0' || parsed < 0 || parsed > std::numeric_limits<int>::max())
    {
        std::cerr << "Invalid MX_INDEX_DEVICE: " << device << '\n';
        return 1;
    }
    deviceId = static_cast<int>(parsed);

    const aclError init = aclInit(nullptr);
    if (init != ACL_SUCCESS && init != ACL_ERROR_REPEAT_INITIALIZE)
    {
        std::cerr << "aclInit failed: " << init << '\n';
        return 1;
    }
    const aclError setDevice = aclrtSetDevice(deviceId);
    int result = 1;
    if (setDevice == ACL_SUCCESS)
    {
        result = RUN_ALL_TESTS();
        const aclError reset = aclrtResetDevice(deviceId);
        if (reset != ACL_SUCCESS)
        {
            std::cerr << "aclrtResetDevice failed: " << reset << '\n';
            result = 1;
        }
    }
    else
    {
        std::cerr << "aclrtSetDevice failed: " << setDevice << '\n';
    }
    if (init == ACL_SUCCESS)
    {
        const aclError finalize = aclFinalize();
        if (finalize != ACL_SUCCESS)
        {
            std::cerr << "aclFinalize failed: " << finalize << '\n';
            result = 1;
        }
    }
    return result;
}
