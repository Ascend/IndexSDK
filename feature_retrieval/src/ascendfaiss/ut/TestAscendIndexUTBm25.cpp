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

#include <dirent.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mockcpp/mockcpp.hpp>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "acl/acl.h"
#include "ascenddaemon/utils/AscendOperator.h"
#include "ascendhost/include/impl/Bm25Corpus.h"
#include "ascendhost/include/impl/Bm25Error.h"
#include "ascendhost/include/impl/Bm25QueryPacket.h"
#include "ascendhost/include/impl/Bm25SearchPlan.h"
#include "ascendhost/include/impl/Bm25SearchResources.h"
#include "ascendhost/include/index/AscendIndexBm25.h"

namespace
{
using ascend::bm25::Corpus;
using ascend::bm25::CorpusStore;
using ascend::bm25::Index;
using ascend::bm25::InvalidArgument;
using faiss::ascend::AscendIndexBm25;
using faiss::ascend::Bm25Config;
using faiss::ascend::Bm25Document;
using faiss::ascend::Bm25Exception;
using faiss::ascend::Bm25SearchResult;

static_assert(!std::is_default_constructible<AscendIndexBm25>::value, "BM25 requires an explicit constructor");
static_assert(!std::is_copy_constructible<AscendIndexBm25>::value, "BM25 cannot be copied");
static_assert(!std::is_move_constructible<AscendIndexBm25>::value, "BM25 cannot be moved");

TEST(TestAscendIndexUTBm25, ValidatesSparseIndex)
{
    EXPECT_NO_THROW(Index({0, 2, 2}, {0, 1}, {1, 2}, {1, 1}, {2, 0}));
    EXPECT_THROW(Index({0, 2}, {0, 0}, {1, 1}, {1, 1}, {2}), InvalidArgument);
    EXPECT_THROW(Index({0, 1}, {0}, {1.5F}, {1}, {2}), InvalidArgument);
    EXPECT_THROW(Index({0, 1}, {1}, {1}, {1}, {2}), InvalidArgument);
    EXPECT_THROW(Index({0, 2}, {0}, {1}, {1}, {2}), InvalidArgument);
    EXPECT_THROW(Index({0, 1}, {0}, {1}, {0}, {2}), InvalidArgument);
    EXPECT_THROW(Index({0, 1}, {0}, {1}, {1}, {std::numeric_limits<float>::infinity()}), InvalidArgument);
}

TEST(TestAscendIndexUTBm25, UsesTheSameUtf8TokenizerForBuildAddAndQueries)
{
    const auto base = Corpus::Build({{7, u8"Café 上海"}});
    const auto oldWords = base.Encode({u8"CAFÉ，上海？"});
    ASSERT_EQ(oldWords.front().size(), 3U);
    EXPECT_EQ(base.Encode({u8"café 上海"}), oldWords);
    EXPECT_TRUE(base.Encode({u8"北京"}).front().empty());

    const auto added = base.Append({{11, u8"北京，CAFÉ"}});
    EXPECT_EQ(added.Encode({u8"café 上海"}), oldWords);
    const auto novel = added.Encode({u8"北京？", u8"北 京"});
    ASSERT_EQ(novel[0].size(), 2U);
    EXPECT_EQ(novel[0], novel[1]);
    EXPECT_THROW(base.Append({{11, "\xc0\x80"}}), InvalidArgument);
    EXPECT_THROW(added.Encode({"\xc0\x80"}), InvalidArgument);
}

bool RemoveTree(const std::string& path)
{
    if (std::remove(path.c_str()) == 0) return true;
    const int error = errno;
    if (error == ENOENT) return true;
    if (error != ENOTEMPTY && error != EEXIST) return false;

    std::unique_ptr<DIR, int (*)(DIR*)> entries(opendir(path.c_str()), closedir);
    if (!entries) return false;
    for (;;)
    {
        errno = 0;
        const auto* entry = readdir(entries.get());
        if (entry == nullptr)
        {
            if (errno != 0) return false;
            break;
        }
        if (std::strcmp(entry->d_name, ".") != 0 && std::strcmp(entry->d_name, "..") != 0 &&
            !RemoveTree(path + "/" + entry->d_name))
            return false;
    }
    entries.reset();
    return std::remove(path.c_str()) == 0;
}

class TestBm25CorpusStore : public testing::Test
{
   protected:
    void SetUp() override
    {
        std::string temporaryRoot = "/tmp";
        for (const auto* variable : {"TMPDIR", "TMP", "TEMP", "TEMPDIR"})
        {
            if (const char* value = std::getenv(variable))
            {
                ASSERT_NE(*value, '\0');
                temporaryRoot = value;
                break;
            }
        }
        auto pattern = temporaryRoot + "/indexsdk-bm25-XXXXXX";
        ASSERT_NE(mkdtemp(&pattern[0]), nullptr);
        directory = std::move(pattern);
    }

    void TearDown() override
    {
        if (!directory.empty())
        {
            EXPECT_TRUE(RemoveTree(directory));
        }
    }

    std::string directory;
    const std::vector<Bm25Document> original{{91, "A red APPLE."}, {17, "Pears, pears!"}};
    const std::vector<Bm25Document> additions{{17, "Pears, pears!"}, {23, "Red blueberries."}, {100, "Blueberries!"}};
};

TEST_F(TestBm25CorpusStore, RecoversCompleteBatchesAndCompactsWithStableIds)
{
    const auto base = Corpus::Build(original);
    const std::vector<std::string> questions{"APPLE, apple?", "Blueberries?", "red pears"};
    const auto beforeIds = base.Encode(questions);
    ASSERT_EQ(beforeIds[0].size(), 2U);
    EXPECT_EQ(beforeIds[0][0], beforeIds[0][1]);
    EXPECT_TRUE(beforeIds[1].empty());
    {
        CorpusStore store(directory, true);
        store.SaveSnapshot(base);
        std::ofstream interrupted(directory + "/.batch.2.bin.tmp", std::ios::binary);
        interrupted << "partial write";
        interrupted.close();
        ASSERT_TRUE(interrupted.good());
    }
    bm25search::Queries committedIds;
    {
        CorpusStore store(directory, false);
        const auto restored = store.Load();
        EXPECT_EQ(restored.second, 2U);
        EXPECT_EQ(restored.first.DocumentCount(), 2U);
        EXPECT_EQ(restored.first.Encode(questions), beforeIds);
        EXPECT_THROW(restored.first.Append({{23, "Blueberries."}, {17, "Conflicting text."}}), InvalidArgument);
        EXPECT_EQ(restored.first.Encode(questions), beforeIds);

        const auto pending = restored.first.Append(additions);
        committedIds = pending.Encode(questions);
        EXPECT_EQ(committedIds[0], beforeIds[0]);
        ASSERT_EQ(committedIds[1].size(), 1U);
        EXPECT_EQ(committedIds[2], beforeIds[2]);
        EXPECT_EQ(pending.DocumentCount(), 4U);
        store.SaveBatch(pending, restored.first.DocumentCount(), restored.first.VocabularySize());
    }
    Index compacted = base.Append(additions).BuildIndex(0, 4);
    {
        CorpusStore store(directory, false);
        const auto restored = store.Load();
        EXPECT_EQ(restored.second, 2U);
        ASSERT_EQ(restored.first.DocumentCount(), 4U);
        EXPECT_EQ(restored.first.DocumentId(2), 23);
        EXPECT_EQ(restored.first.DocumentId(3), 100);
        EXPECT_EQ(restored.first.Encode(questions), committedIds);
        EXPECT_EQ(restored.first.Append(additions).DocumentCount(), 4U);
        auto replacement = store.StageSnapshot(restored.first, &compacted);
        EXPECT_EQ(store.Load().second, 2U);
        store.PublishSnapshot(std::move(replacement));
    }
    {
        CorpusStore store(directory, false);
        auto restored = store.Load();
        EXPECT_EQ(restored.second, 4U);
        EXPECT_EQ(restored.first.Encode(questions), committedIds);
        EXPECT_EQ(restored.first.Append(additions).DocumentCount(), 4U);
        const auto index = restored.first.TakeSnapshotIndex();
        EXPECT_EQ(index.offsets, compacted.offsets);
        EXPECT_EQ(index.docs, compacted.docs);
        EXPECT_EQ(index.tf, compacted.tf);
        EXPECT_EQ(index.norm, compacted.norm);
        EXPECT_EQ(index.idf, compacted.idf);
    }
}

TEST_F(TestBm25CorpusStore, CreatesAndReopensNestedDirectory)
{
    const auto nested = directory + "/first/second/";
    {
        CorpusStore store(nested, true);
        store.SaveSnapshot(Corpus::Build(original));
    }
    CorpusStore reopened(nested, false);
    EXPECT_EQ(reopened.Load().first.DocumentCount(), original.size());
}

TEST_F(TestBm25CorpusStore, RejectsMalformedCommittedFileNames)
{
    {
        CorpusStore store(directory, true);
        store.SaveSnapshot(Corpus::Build(original));
    }
    for (const auto* name : {"snapshot.02.bin", "batch.-1.bin", "batch.2x.bin", "batch.2147483648.bin"})
    {
        const auto path = directory + "/" + name;
        std::ofstream entry(path, std::ios::binary);
        entry.close();
        ASSERT_TRUE(entry.good());
        EXPECT_THROW((void)CorpusStore(directory, false), std::runtime_error) << name;
        ASSERT_EQ(std::remove(path.c_str()), 0);
    }
}

TEST_F(TestBm25CorpusStore, RejectsCorruptCommittedBatch)
{
    const auto base = Corpus::Build(original);
    {
        CorpusStore store(directory, true);
        store.SaveSnapshot(base);
        store.SaveBatch(base.Append(additions), base.DocumentCount(), base.VocabularySize());
    }
    {
        std::fstream batch(directory + "/batch.2.bin", std::ios::in | std::ios::out | std::ios::binary);
        batch.seekg(-1, std::ios::end);
        const int originalByte = batch.get();
        ASSERT_NE(originalByte, std::char_traits<char>::eof());
        batch.seekp(-1, std::ios::end);
        batch.put(static_cast<char>(originalByte ^ 1));
        batch.close();
        ASSERT_TRUE(batch.good());
    }
    CorpusStore store(directory, false);
    EXPECT_THROW(store.Load(), std::runtime_error);
}

TEST_F(TestBm25CorpusStore, RejectsBatchAfterReplacingItsCorpus)
{
    const auto base = Corpus::Build(original);
    const auto other = Corpus::Build({{91, "Pears, pears!"}, {17, "A red APPLE."}});
    ASSERT_EQ(base.DocumentCount(), other.DocumentCount());
    ASSERT_EQ(base.VocabularySize(), other.VocabularySize());
    const auto replacement = directory + "/replacement";
    {
        CorpusStore store(directory, true);
        store.SaveSnapshot(base);
        store.SaveBatch(base.Append(additions), base.DocumentCount(), base.VocabularySize());

        CorpusStore otherStore(replacement, true);
        otherStore.SaveSnapshot(other);
    }
    {
        std::ifstream source(replacement + "/snapshot.2.bin", std::ios::binary);
        ASSERT_TRUE(source.is_open());
        std::ofstream target(directory + "/snapshot.2.bin", std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(target.is_open());
        target << source.rdbuf();
        target.close();
        ASSERT_TRUE(target.good());
    }
    CorpusStore reopened(directory, false);
    EXPECT_THROW(reopened.Load(), std::runtime_error);
}

TEST_F(TestBm25CorpusStore, PreservesLaterBatchesWhenPublishingAPrefixSnapshot)
{
    const auto base = Corpus::Build(original);
    const auto prefix = base.Append(additions);
    const auto latest = prefix.Append({{101, "Fresh raspberries"}});
    {
        CorpusStore store(directory, true);
        store.SaveSnapshot(base);
        store.SaveBatch(prefix, base.DocumentCount(), base.VocabularySize());
        auto staged = store.StageSnapshot(prefix);
        store.SaveBatch(latest, prefix.DocumentCount(), prefix.VocabularySize());
        const auto beforeCompaction = store.Load();
        EXPECT_EQ(beforeCompaction.second, base.DocumentCount());
        EXPECT_EQ(beforeCompaction.first.DocumentCount(), latest.DocumentCount());
        store.PublishSnapshot(std::move(staged));
    }
    CorpusStore reopened(directory, false);
    const auto restored = reopened.Load();
    EXPECT_EQ(restored.second, prefix.DocumentCount());
    EXPECT_EQ(restored.first.DocumentCount(), latest.DocumentCount());
    EXPECT_EQ(restored.first.DocumentId(prefix.DocumentCount()), 101);
    EXPECT_EQ(restored.first.Encode({"blueberries raspberries"}), latest.Encode({"blueberries raspberries"}));
}

TEST(TestAscendIndexUTBm25, PlansSplitAndMerge)
{
    constexpr uint64_t documentsPerLeaf = bm25large::DOCUMENTS_PER_LEAF;
    const bm25large::Plan plan(32 * documentsPerLeaf + 1, 2, 3, 4, 10, 24);
    EXPECT_EQ(plan.paddedDocumentCount, 33 * documentsPerLeaf);
    EXPECT_EQ(plan.levelListCounts, (std::vector<uint64_t>{33, 2, 1}));
    EXPECT_EQ(bm25plan::BuildPostingDirectory({0, 2, 3}, {0, 8192, 8192}, 2 * documentsPerLeaf, 2),
              (std::vector<int64_t>{0, 1, 2, 2, 2, 3}));
    EXPECT_THROW(bm25large::Plan(documentsPerLeaf, 2, 3, 4, 0, 24), InvalidArgument);
    EXPECT_THROW(bm25large::Plan(documentsPerLeaf, 2, 3, 4, 33, 24), InvalidArgument);
}

TEST(TestAscendIndexUTBm25, PlansAlignedShardsWithinDirectoryBudget)
{
    const bm25large::Plan split(5183, 12, 45, 8, 10, 64, 4);
    EXPECT_EQ(split.leafCount, 4U);
    EXPECT_EQ(split.paddedDocumentCount, 5184U);
    EXPECT_EQ(bm25plan::BuildPostingDirectory({0, 5}, {1295, 1296, 2592, 3888, 5182}, 5184, 4, 5183),
              (std::vector<int64_t>{0, 1, 2, 3, 5}));
    EXPECT_EQ(bm25large::Plan(32, 12, 45, 8, 32, 64, 8).paddedDocumentCount, 256U);
    EXPECT_EQ(bm25large::Plan(8193, 12, 45, 8, 10, 64, 4).leafCount, 2U);
    EXPECT_EQ(bm25large::Plan(17, 10, 20, 1, 16, 64, 1, false, true).paddedDocumentCount, 24U);
    EXPECT_EQ(bm25large::Plan(8192, 100, 200, 1, 16, 64, 1, true).leafCount, 8U);
    EXPECT_EQ(bm25large::Plan(8192, 1U << 21, 200, 1, 16, 64, 1, true).leafCount, 2U);
    EXPECT_THROW(bm25large::Plan(32, 1, 1, 1, 1, 1, 0), InvalidArgument);
    EXPECT_THROW(bm25large::Plan(32, 1, 1, 1, 1, 1, 9), InvalidArgument);
}

TEST(TestAscendIndexUTBm25, StripesPostingsWithoutSeparatingFrequencies)
{
    const bm25large::Plan plan(16, 3, 6, 1, 1, 8, 2);
    std::vector<int32_t> docs;
    std::vector<float> tf;
    bm25plan::StripePostings({0, 4, 4, 6}, {0, 1, 2, 3, 0, 1}, {1, 2, 3, 4, 5, 6}, plan, docs, tf);
    EXPECT_EQ(docs, (std::vector<int32_t>{0, 1, 8, 9, 0, 8}));
    EXPECT_EQ(tf, (std::vector<float>{1, 4, 2, 3, 5, 6}));
    EXPECT_THROW(bm25plan::StripePostings({0, 2, 2, 2}, {1, 1}, {1, 2}, plan, docs, tf), std::runtime_error);
    EXPECT_THROW(bm25plan::StripePostings({0, 1, 1, 1}, {16}, {1}, plan, docs, tf), std::runtime_error);
}

TEST(TestAscendIndexUTBm25, BoundsDeltaMergesAndSkipsOnlyKnownMisses)
{
    EXPECT_EQ(bm25large::DeltaStart({100, 120}, {50, 40}, 121, 1), 1U);
    EXPECT_EQ(bm25large::DeltaStart({100, 4196}, {50, 40}, 4197, 1), 2U);
    EXPECT_EQ(bm25large::DeltaStart({8, 20}, {30, 131072}, 21, 1), 2U);
    EXPECT_EQ(bm25large::DeltaStart({8, 20}, {30, 40}, 21, 131073), 2U);
    bm25large::DeltaTerms terms, large;
    terms.Capture({0, 0, 1, 1, 3});
    EXPECT_FALSE(terms.MayMatch({{}, {0, 2, 4}}));
    EXPECT_TRUE(terms.MayMatch({{0}, {3, 3}}));
    large.Capture({0, 4097});
    EXPECT_TRUE(large.MayMatch({{1}}));
}

TEST(TestAscendIndexUTBm25, CachesDensestPostingListWithStableTies)
{
    const Index index({0, 1, 3, 5}, {0, 2, 3, 3, 4}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1});
    auto directory = bm25plan::BuildPostingDirectory(index.offsets, index.docs, 16, 1);
    const auto rows = bm25large::DenseRows(index, directory, 1, 16, bm25large::DenseCapacity(5));
    ASSERT_EQ(rows.size(), 16U);
    EXPECT_FLOAT_EQ(rows[2], 1.1F);
    EXPECT_FLOAT_EQ(rows[3], 1.1F);
    EXPECT_FLOAT_EQ(rows[4], 0.0F);
    EXPECT_EQ(directory, (std::vector<int64_t>{0, 1, (1LL << 32) + 1, 3, 3, 5}));
    EXPECT_EQ(bm25large::DenseCapacity(INT32_MAX - 7), 7U);
    directory = bm25plan::BuildPostingDirectory(index.offsets, index.docs, 16, 1);
    const auto frequencies = bm25large::DenseRows(index, directory, 1, 16, 16, true);
    ASSERT_EQ(frequencies.size(), 16U);
    EXPECT_FLOAT_EQ(frequencies[2], 1.0F);
    EXPECT_FLOAT_EQ(frequencies[3], 1.0F);
}

TEST(TestAscendIndexUTBm25, RejectsInvalidQueryWithoutChangingPacket)
{
    const bm25plan::PacketLayout queryPacketLayout(2, 3, 1);
    std::vector<unsigned char> queryPacketMemory(queryPacketLayout.inputBytes, 0xa5);
    EXPECT_THROW(queryPacketLayout.Pack({{1}, {-1}}, queryPacketMemory.data()), InvalidArgument);
    EXPECT_EQ(queryPacketMemory, std::vector<unsigned char>(queryPacketLayout.inputBytes, 0xa5));
    EXPECT_THROW(queryPacketLayout.Pack({{1, 2, 3}, {4}}, queryPacketMemory.data()), InvalidArgument);
    EXPECT_NO_THROW(queryPacketLayout.Pack({{}, {7, 7}}, queryPacketMemory.data()));
    int64_t offsets[3]{};
    int32_t terms[3]{};
    std::memcpy(offsets, queryPacketMemory.data(), sizeof(offsets));
    std::memcpy(terms, queryPacketMemory.data() + queryPacketLayout.wordOffsetBytes, sizeof(terms));
    EXPECT_EQ(offsets[1], 0);
    EXPECT_EQ(offsets[2], 2);
    EXPECT_EQ(terms[0], 7);
    EXPECT_EQ(terms[1], 7);
    EXPECT_EQ(terms[2], 0);
}

TEST(TestAscendIndexUTBm25, RejectsInvalidConstruction)
{
    Index sourceIndex({0, 1}, {0}, {1}, {1}, {2});
    Bm25Config config;
    config.deviceId = -1;
    try
    {
        AscendIndexBm25 index(sourceIndex, config);
        FAIL() << "Invalid device constructed a usable object";
    }
    catch (const Bm25Exception& error)
    {
        EXPECT_EQ(error.GetCode(), ascend::APP_ERR_INVALID_PARAM);
        EXPECT_EQ(error.GetErrorInfo().aclCode, 0);
        EXPECT_STREQ(error.what(), "Invalid device ID");
    }
    config.deviceId = 0;
    config.context = reinterpret_cast<aclrtContext>(1);
    config.queryCount = config.topK = 1;
    sourceIndex.docs[0] = 1;  // Public data mutated after Index validation.
    EXPECT_THROW(AscendIndexBm25(sourceIndex, config), Bm25Exception);
    sourceIndex.docs[0] = 0;
    config.topK = 0;
    EXPECT_THROW(AscendIndexBm25(sourceIndex, config), Bm25Exception);
    config.topK = 1;
    config.queryCount = 0;
    EXPECT_THROW(AscendIndexBm25(sourceIndex, config), Bm25Exception);
}

TEST(TestAscendIndexUTBm25, MapsAclFailure)
{
    ascend::bm25::ErrorInfo error;
    const auto failure = [] { ascend::bm25::RequireAcl(ACL_ERROR_INTERNAL_ERROR, "OM execution"); };
    EXPECT_EQ(ascend::bm25::InvokeSdkOperation(failure, &error), ascend::APP_ERR_INNER_ERROR);
    EXPECT_EQ(error.aclCode, ACL_ERROR_INTERNAL_ERROR);
    EXPECT_NE(std::strstr(error.message.data(), "OM execution"), nullptr);
}

class TestBm25Resources : public testing::Test
{
   protected:
    void SetUp() override
    {
        // The full UT binary's SocUtils may already own the simulator before main.
        // Reinitializing AscendCLMock replaces its device list without releasing it.
        uint32_t deviceCount = 0;
        ASSERT_EQ(aclrtGetDeviceCount(&deviceCount), ACL_SUCCESS);
        if (deviceCount == 0)
        {
            ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
            ownsAclInitialization = true;
        }
        else
        {
            ASSERT_EQ(aclrtGetCurrentContext(&callerContextBeforeFixture), ACL_SUCCESS);
            int32_t deviceId = -1;
            if (!callerContextBeforeFixture || aclrtGetDevice(&deviceId) != ACL_SUCCESS || deviceId != 0)
            {
                ASSERT_EQ(aclrtSetDevice(0), ACL_SUCCESS);
                selectedFixtureDevice = true;
            }
        }
        ASSERT_EQ(aclrtGetCurrentContext(&fixtureContext), ACL_SUCCESS);
        ASSERT_NE(fixtureContext, nullptr);
    }

    void TearDown() override
    {
        if (fixtureContext)
        {
            EXPECT_EQ(aclrtSetCurrentContext(fixtureContext), ACL_SUCCESS);
        }
        if (selectedAlternateDevice)
        {
            EXPECT_EQ(aclrtResetDevice(1), ACL_SUCCESS);
        }
        if (ownsAclInitialization)
        {
            EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
        }
        else
        {
            if (selectedFixtureDevice)
            {
                EXPECT_EQ(aclrtResetDevice(0), ACL_SUCCESS);
            }
            if (callerContextBeforeFixture)
            {
                EXPECT_EQ(aclrtSetCurrentContext(callerContextBeforeFixture), ACL_SUCCESS);
            }
        }
    }

    aclrtContext fixtureContext = nullptr;
    aclrtContext callerContextBeforeFixture = nullptr;
    bool selectedAlternateDevice = false;
    bool selectedFixtureDevice = false;
    bool ownsAclInitialization = false;
};

TEST_F(TestBm25Resources, RetainsOwnerAndArenasUntilContextIsRestored)
{
    bm25search::PlanResources resources;
    auto resourceOwner = std::make_shared<int>(1);
    const std::weak_ptr<int> weakResourceOwner = resourceOwner;
    ASSERT_NO_THROW(resources.runtime.Initialize(0, {fixtureContext, resourceOwner}));
    resourceOwner.reset();
    ASSERT_NO_THROW(resources.AllocatePinnedHostMemory(32));
    ASSERT_NO_THROW(resources.AllocateDeviceMemory(32));
    EXPECT_NO_THROW(resources.CheckGuards());
    ASSERT_EQ(aclrtSetDevice(1), ACL_SUCCESS);
    selectedAlternateDevice = true;
    EXPECT_FALSE(resources.Close());
    EXPECT_FALSE(weakResourceOwner.expired());
    ASSERT_EQ(aclrtSetCurrentContext(fixtureContext), ACL_SUCCESS);
    EXPECT_TRUE(resources.Close());
    EXPECT_TRUE(weakResourceOwner.expired());
    aclrtContext currentContext = nullptr;
    EXPECT_EQ(aclrtGetCurrentContext(&currentContext), ACL_SUCCESS);
    EXPECT_EQ(currentContext, fixtureContext);
}

class TestBm25SharedRuntime : public TestBm25Resources
{
   protected:
    static void SetUpTestSuite()
    {
        uint32_t deviceCount = 0;
        ASSERT_EQ(aclrtGetDeviceCount(&deviceCount), ACL_SUCCESS);
        if (deviceCount == 0)
        {
            ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
            ownsSharedAclInitialization = true;
        }
        ASSERT_EQ(aclrtGetCurrentContext(&sharedContext), ACL_SUCCESS);
        ASSERT_NE(sharedContext, nullptr);
        ASSERT_EQ(aclrtCreateStream(&sharedStream), ACL_SUCCESS);
    }

    static void TearDownTestSuite()
    {
        uint32_t deviceCount = 0;
        ASSERT_EQ(aclrtGetDeviceCount(&deviceCount), ACL_SUCCESS);
        ASSERT_GT(deviceCount, 0U);  // The fixture must not finalize the caller's simulator.
        aclrtContext currentContext = nullptr;
        EXPECT_EQ(aclrtGetCurrentContext(&currentContext), ACL_SUCCESS);
        EXPECT_EQ(currentContext, sharedContext);
        EXPECT_EQ(aclrtSynchronizeStream(sharedStream), ACL_SUCCESS);
        EXPECT_EQ(aclrtDestroyStream(sharedStream), ACL_SUCCESS);
        if (ownsSharedAclInitialization)
        {
            EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
            ownsSharedAclInitialization = false;
        }
    }

    static inline aclrtContext sharedContext = nullptr;
    static inline aclrtStream sharedStream = nullptr;
    static inline bool ownsSharedAclInitialization = false;
};

TEST_F(TestBm25SharedRuntime, PreservesCallerContextAndStreamAcrossFixtureLifetime)
{
    EXPECT_EQ(callerContextBeforeFixture, sharedContext);
    EXPECT_FALSE(ownsAclInitialization);
}

// Match the synchronous CPU callback to the descriptors of the real AscendCLMock handle.
aclError ExecuteBm25OnHost(aclopHandle* handle, int inputCount, const aclDataBuffer* const inputBuffers[],
                           int outputCount, aclDataBuffer* const outputBuffers[], aclrtStream stream)
{
    const bool isFused = std::strcmp(handle->opName, "Bm25FusedScoreTopK") == 0;
    if (!isFused && std::strcmp(handle->opName, "Bm25TopKMerge") != 0) return ACL_ERROR_FAILURE;
    if (!stream || inputCount != (isFused ? 7 : 2) || outputCount != (isFused ? 3 : 2) ||
        handle->numInputs != inputCount || handle->numOutPuts != outputCount)
        return ACL_ERROR_FAILURE;

    const auto* inputDesc = handle->inputDesc;
    const auto* outputDesc = handle->outputDesc;
    for (int index = 0; index < inputCount; ++index) EXPECT_EQ(inputDesc[index].format, ACL_FORMAT_ND);
    for (int index = 0; index < outputCount; ++index) EXPECT_EQ(outputDesc[index].format, ACL_FORMAT_ND);
    if (outputDesc[0].numDims != 3 || outputDesc[1].numDims != 3 || (!isFused && inputDesc[0].numDims != 3))
        return ACL_ERROR_FAILURE;

    const int64_t queryCount = outputDesc[0].dims[0];
    const int64_t outputListCount = outputDesc[0].dims[1];
    const int64_t topK = outputDesc[0].dims[2];
    const int64_t inputListCount = isFused ? outputListCount : inputDesc[0].dims[1];
    EXPECT_EQ(outputDesc[0].dataType, ACL_FLOAT);
    EXPECT_EQ(outputDesc[1].dataType, ACL_INT32);
    const auto& attributes = handle->opAttr->attrs;
    EXPECT_EQ(attributes.at("k"), topK);
    if (isFused)
    {
        constexpr size_t elementSizes[] = {sizeof(int64_t), sizeof(int32_t), sizeof(float),  sizeof(float),
                                           sizeof(float),   sizeof(int64_t), sizeof(int32_t)};
        constexpr aclDataType types[] = {ACL_INT64, ACL_INT32, ACL_FLOAT, ACL_FLOAT, ACL_FLOAT, ACL_INT64, ACL_INT32};
        for (int i = 0; i < inputCount; ++i)
            if (inputDesc[i].dataType != types[i] || inputDesc[i].numDims != 1 || !inputDesc[i].dims ||
                inputDesc[i].dims[0] < 0 || !inputBuffers[i] || !inputBuffers[i]->data ||
                static_cast<uint64_t>(inputDesc[i].dims[0]) > inputBuffers[i]->size / elementSizes[i])
                return ACL_ERROR_FAILURE;
        if (inputDesc[5].dims[0] - 1 != queryCount || inputListCount <= 0 || inputListCount >= inputDesc[0].dims[0] ||
            inputDesc[0].dims[0] / (inputListCount + 1) != inputDesc[4].dims[0] ||
            inputDesc[0].dims[0] % (inputListCount + 1) != 0 || attributes.at("shards") != inputListCount ||
            attributes.at("diagnostic_mode") != 0 || outputDesc[2].numDims != 1 || outputDesc[2].dims[0] != 1)
            return ACL_ERROR_FAILURE;
        *static_cast<float*>(outputBuffers[2]->data) = 0.0F;
    }
    else
    {
        EXPECT_EQ(outputListCount, (inputListCount + 31) / 32);
        EXPECT_GT(attributes.at("doc_count"), 0);
    }
    auto* outputScores = static_cast<float*>(outputBuffers[0]->data);
    auto* outputIds = static_cast<int32_t*>(outputBuffers[1]->data);
    for (int64_t queryIndex = 0; queryIndex < queryCount; ++queryIndex)
        for (int64_t outputListIndex = 0; outputListIndex < outputListCount; ++outputListIndex)
        {
            std::vector<std::pair<float, int32_t>> candidates;
            if (isFused)
            {
                const auto documentsPerLeaf = inputDesc[3].dims[0] / inputListCount;
                std::vector<float> leafScores(documentsPerLeaf, 0);
                const auto* postingDirectory = static_cast<const int64_t*>(inputBuffers[0]->data);
                const auto* postingIds = static_cast<const int32_t*>(inputBuffers[1]->data);
                const auto* termFrequencies = static_cast<const float*>(inputBuffers[2]->data);
                const auto* documentNorms = static_cast<const float*>(inputBuffers[3]->data);
                const auto* idf = static_cast<const float*>(inputBuffers[4]->data);
                const auto* queryWordOffsets = static_cast<const int64_t*>(inputBuffers[5]->data);
                const auto* queryWordIds = static_cast<const int32_t*>(inputBuffers[6]->data);
                const auto wordBegin = queryWordOffsets[queryIndex], wordEnd = queryWordOffsets[queryIndex + 1];
                if (wordBegin < 0 || wordEnd < wordBegin || wordEnd > inputDesc[6].dims[0]) return ACL_ERROR_FAILURE;
                for (auto queryWordPosition = wordBegin; queryWordPosition < wordEnd; ++queryWordPosition)
                {
                    const auto termId = queryWordIds[queryWordPosition];
                    if (termId < 0) return ACL_ERROR_FAILURE;
                    if (termId >= inputDesc[4].dims[0]) continue;
                    const auto position = termId * (inputListCount + 1) + outputListIndex;
                    const auto begin = postingDirectory[position], end = postingDirectory[position + 1];
                    if (begin < 0 || end < begin || end > std::min(inputDesc[1].dims[0], inputDesc[2].dims[0]))
                        return ACL_ERROR_FAILURE;
                    for (auto postingIndex = begin; postingIndex < end; ++postingIndex)
                    {
                        const int64_t documentId = postingIds[postingIndex];
                        const auto localId = documentId - outputListIndex * documentsPerLeaf;
                        if (localId < 0 || localId >= documentsPerLeaf) return ACL_ERROR_FAILURE;
                        const auto tf = termFrequencies[postingIndex];
                        leafScores[localId] += tf * 2.2F / (tf + documentNorms[documentId]) * idf[termId];
                    }
                }
                for (int64_t documentId = 0; documentId < documentsPerLeaf; ++documentId)
                    candidates.emplace_back(leafScores[documentId], outputListIndex * documentsPerLeaf + documentId);
            }
            else
            {
                const auto* inputScores = static_cast<const float*>(inputBuffers[0]->data);
                const auto* inputIds = static_cast<const int32_t*>(inputBuffers[1]->data);
                for (auto inputListIndex = outputListIndex * 32;
                     inputListIndex < std::min(inputListCount, (outputListIndex + 1) * 32); ++inputListIndex)
                    for (int64_t rank = 0; rank < topK; ++rank)
                    {
                        const auto candidateOffset = (queryIndex * inputListCount + inputListIndex) * topK + rank;
                        candidates.emplace_back(inputScores[candidateOffset], inputIds[candidateOffset]);
                    }
            }
            std::sort(
                candidates.begin(), candidates.end(), [](const auto& left, const auto& right)
                { return left.first > right.first || (left.first == right.first && left.second < right.second); });
            if (topK < 0 || static_cast<uint64_t>(topK) > candidates.size()) return ACL_ERROR_FAILURE;
            for (int64_t rank = 0; rank < topK; ++rank)
            {
                const auto candidateOffset = (queryIndex * outputListCount + outputListIndex) * topK + rank;
                outputScores[candidateOffset] = candidates[rank].first;
                outputIds[candidateOffset] = candidates[rank].second;
            }
        }
    return ACL_SUCCESS;
}

aclError CopyWithSimulator(void* dest, size_t capacity, const void* src, size_t bytes, aclrtMemcpyKind kind,
                           aclrtStream)
{
    // The CPU operator is synchronous, so its transfers must also complete inline.
    return aclrtMemcpy(dest, capacity, src, bytes, kind);
}

template <aclError Status>
bool StubModelDirectory(std::string, aclError* status)
{
    *status = Status;
    return Status == ACL_SUCCESS;
}

void StubModelInitialization(bool (*initialize)(std::string, aclError*) = StubModelDirectory<ACL_SUCCESS>)
{
    MOCKER(static_cast<bool (*)(std::string, aclError*)>(ascend::AscendOperatorManager::Init))
        .stubs()
        .will(invoke(initialize));
}

void StubOfflineExecution()
{
    MOCKER(&aclopExecWithHandle).stubs().will(invoke(ExecuteBm25OnHost));
    MOCKER(&aclrtMemcpyAsync).stubs().will(invoke(CopyWithSimulator));
}

void StubMergeExecutionFailure()
{
    MOCKER(&aclopExecWithHandle)
        .expects(exactly(2))
        .will(invoke(+[](aclopHandle* handle, int inputCount, const aclDataBuffer* const inputs[], int outputCount,
                         aclDataBuffer* const outputs[], aclrtStream stream) -> aclError
                     {
                         if (std::strcmp(handle->opName, "Bm25TopKMerge") == 0)
                         {
                             EXPECT_EQ(inputCount, 2);
                             return ACL_ERROR_INTERNAL_ERROR;
                         }
                         return ExecuteBm25OnHost(handle, inputCount, inputs, outputCount, outputs, stream);
                     }));
}

void ExpectConstructionFailure(const Index& sourceIndex, const Bm25Config& config, aclError expectedAclCode,
                               const char* operation)
{
    try
    {
        AscendIndexBm25 index(sourceIndex, config);
        ADD_FAILURE() << "Construction succeeded despite failure in " << operation;
    }
    catch (const Bm25Exception& error)
    {
        EXPECT_EQ(error.GetCode(), ascend::APP_ERR_INNER_ERROR);
        EXPECT_EQ(error.GetErrorInfo().aclCode, expectedAclCode);
        EXPECT_NE(std::strstr(error.what(), operation), nullptr) << error.what();
    }
}

class TestBm25Construction : public TestBm25Resources
{
   protected:
    void SetUp() override
    {
        ASSERT_NO_FATAL_FAILURE(TestBm25Resources::SetUp());
        const char* onlineModeSetting = std::getenv("MX_INDEX_USE_ONLINEOP");
        if (onlineModeSetting)
        {
            hadOnlineModeSetting = true;
            previousOnlineModeSetting = onlineModeSetting;
        }
        unsetenv("MX_INDEX_USE_ONLINEOP");
        ASSERT_EQ(aclrtCreateStream(&callerStream), ACL_SUCCESS);
        config.context = fixtureContext;
        config.queryCount = config.topK = config.maxQueryWords = 1;
    }
    void TearDown() override
    {
        EXPECT_NO_THROW(GlobalMockObject::verify());
        if (hadOnlineModeSetting)
            setenv("MX_INDEX_USE_ONLINEOP", previousOnlineModeSetting.c_str(), 1);
        else
            unsetenv("MX_INDEX_USE_ONLINEOP");
        aclrtContext currentContext = nullptr;
        EXPECT_EQ(aclrtGetCurrentContext(&currentContext), ACL_SUCCESS);
        EXPECT_EQ(currentContext, fixtureContext);
        if (callerStream)
        {
            EXPECT_EQ(aclrtSynchronizeStream(callerStream), ACL_SUCCESS);
            EXPECT_EQ(aclrtDestroyStream(callerStream), ACL_SUCCESS);
        }
        TestBm25Resources::TearDown();
    }
    void StubSearch()
    {
        StubModelInitialization();
        StubOfflineExecution();
    }

    const Index sourceIndex{{0, 1}, {0}, {1}, {1}, {2}};
    Bm25Config config;
    aclrtStream callerStream = nullptr;
    bool hadOnlineModeSetting = false;
    std::string previousOnlineModeSetting;
};

TEST_F(TestBm25Construction, ReleasesSdkResourcesAfterSearchAndPreservesCallerResources)
{
    config.context = nullptr;  // Resolve the caller's current context.
    for (int objectCycle = 0; objectCycle < 2; ++objectCycle)
    {
        aclrtStream executionStream = nullptr;
        ASSERT_EQ(aclrtCreateStream(&executionStream), ACL_SUCCESS);
        ASSERT_NE(executionStream, callerStream);
        MOCKER(&aclrtCreateStream).expects(once()).with(outBoundP(&executionStream)).will(returnValue(ACL_SUCCESS));
        StubSearch();
        auto resourceOwner = std::make_shared<int>(1);
        const std::weak_ptr<int> weakResourceOwner = resourceOwner;
        config.resources = std::shared_ptr<ascend::AscendResourcesProxy>(
            resourceOwner, reinterpret_cast<ascend::AscendResourcesProxy*>(resourceOwner.get()));
        resourceOwner.reset();
        {
            AscendIndexBm25 index(sourceIndex, config);
            config.resources.reset();
            EXPECT_FALSE(weakResourceOwner.expired());
            Bm25SearchResult result{{3.0F}, {9}};
            EXPECT_EQ(index.Search({{-1}}, result), ascend::APP_ERR_INVALID_PARAM);
            EXPECT_EQ(result.scores, std::vector<float>{3.0F});
            EXPECT_EQ(result.labels, std::vector<int64_t>{9});
            ASSERT_EQ(index.Search({{0}}, result), ascend::APP_ERR_OK);
            EXPECT_EQ(result.scores, std::vector<float>{2.2F});
            EXPECT_EQ(result.labels, std::vector<int64_t>{0});
            EXPECT_EQ(index.GetLastError().message[0], '\0');
        }
        GlobalMockObject::verify();
        EXPECT_TRUE(weakResourceOwner.expired());
        // AscendCLMock checks whether the stream is still registered before accessing it.
        EXPECT_NE(aclrtSynchronizeStream(executionStream), ACL_SUCCESS);
        aclrtContext currentContext = nullptr;
        ASSERT_EQ(aclrtGetCurrentContext(&currentContext), ACL_SUCCESS);
        EXPECT_EQ(currentContext, fixtureContext);
        EXPECT_EQ(aclrtSynchronizeStream(callerStream), ACL_SUCCESS);
    }
}

TEST_F(TestBm25Construction, PreservesRawContextErrorBeforeSubmission)
{
    StubSearch();
    AscendIndexBm25 index(sourceIndex, config);
    MOCKER(&aclrtGetCurrentContext).expects(once()).will(returnValue(ACL_ERROR_INTERNAL_ERROR));
    Bm25SearchResult result{{3}, {9}};
    EXPECT_EQ(index.Search({{}}, result), ascend::APP_ERR_INNER_ERROR);
    EXPECT_EQ(index.GetLastError().aclCode, ACL_ERROR_INTERNAL_ERROR);
    EXPECT_EQ(result.scores, std::vector<float>{3});
    GlobalMockObject::verify();
    StubOfflineExecution();
    EXPECT_EQ(index.Search({{}}, result), ascend::APP_ERR_OK);
}

TEST_F(TestBm25Construction, ScoresRanksAndMergesMultipleLevels)
{
    StubModelInitialization();
    MOCKER(&aclrtMemcpyAsync).stubs().will(invoke(CopyWithSimulator));
    // The bootstrap and three valid searches each execute one score op and two merge levels.
    MOCKER(&aclopExecWithHandle).expects(exactly(4 * 3)).will(invoke(ExecuteBm25OnHost));
    constexpr int32_t lastLeafDocumentId = 32 * 8192;
    const Index multiLeafIndex({0, 2}, {0, lastLeafDocumentId}, {1, 2}, std::vector<float>(lastLeafDocumentId + 1, 1),
                               {1});
    config.queryCount = 2;
    config.topK = 3;
    config.maxQueryWords = 4;
    AscendIndexBm25 index(multiLeafIndex, config);
    Bm25SearchResult result;
    ASSERT_EQ(index.Search({{0}, {0, 0}}, result), ascend::APP_ERR_OK);
    EXPECT_EQ(result.labels, (std::vector<int64_t>{lastLeafDocumentId, 0, 1, lastLeafDocumentId, 0, 1}));
    const std::vector<float> expectedScores{4.4F / 3, 1.1F, 0, 8.8F / 3, 2.2F, 0};
    ASSERT_EQ(result.scores.size(), expectedScores.size());
    for (size_t resultIndex = 0; resultIndex < expectedScores.size(); ++resultIndex)
        EXPECT_NEAR(result.scores[resultIndex], expectedScores[resultIndex], 2e-6F);
    const auto firstSearchResult = result;
    EXPECT_EQ(index.Search({{-1}, {}}, result), ascend::APP_ERR_INVALID_PARAM);
    EXPECT_EQ(result.scores, firstSearchResult.scores);
    EXPECT_EQ(result.labels, firstSearchResult.labels);
    ASSERT_EQ(index.Search({{}, {1}}, result), ascend::APP_ERR_OK);
    EXPECT_EQ(result.labels, (std::vector<int64_t>{0, 1, 2, 0, 1, 2}));
    EXPECT_EQ(result.scores, std::vector<float>(6, 0));
    ASSERT_EQ(index.Search({{0}, {0, 0}}, result), ascend::APP_ERR_OK);
    EXPECT_EQ(result.scores, firstSearchResult.scores);
    EXPECT_EQ(result.labels, firstSearchResult.labels);
}

TEST_F(TestBm25Construction, RejectsOmForDifferentQueryConfigurationDuringConstruction)
{
    StubModelInitialization();
    config.queryCount = 2;
    MOCKER(&aclopCreateHandle)
        .expects(once())
        .will(invoke(+[](const char*, int, const aclTensorDesc* const[], int, const aclTensorDesc* const outputs[],
                         const aclopAttr*, aclopHandle**) -> aclError
                     {
                         EXPECT_EQ(outputs[0]->dims[0], 2);  // Only the Q=1 model is installed in this case.
                         return ACL_ERROR_FAILURE;
                     }));
    ExpectConstructionFailure(sourceIndex, config, ACL_ERROR_FAILURE, "OM match Bm25FusedScoreTopK");
    GlobalMockObject::verify();
    StubSearch();
    config.queryCount = 1;
    EXPECT_NO_THROW(AscendIndexBm25(sourceIndex, config));
}

TEST_F(TestBm25Construction, RejectsLegacyVendorAndOnlineConfiguration)
{
    config.vendorDirectory = "/unused/vendor";
    try
    {
        AscendIndexBm25 index(sourceIndex, config);
        FAIL();
    }
    catch (const Bm25Exception& error)
    {
        EXPECT_EQ(error.GetCode(), ascend::APP_ERR_INVALID_PARAM);
    }
    config.vendorDirectory.clear();
    setenv("MX_INDEX_USE_ONLINEOP", "1", 1);
    EXPECT_THROW(AscendIndexBm25(sourceIndex, config), Bm25Exception);
}

TEST_F(TestBm25Construction, InternalCleanupRetainsResourcesAfterFailure)
{
    const auto checkRetry = [&](const char* failedStep, void (*injectCleanupFailure)())
    {
        SCOPED_TRACE(failedStep);
        auto resourceOwner = std::make_shared<int>(1);
        const std::weak_ptr<int> weakResourceOwner = resourceOwner;
        bm25search::PlanResources resources;
        ASSERT_NO_THROW(resources.runtime.Initialize(0, {fixtureContext, resourceOwner}));
        resourceOwner.reset();
        void* deviceMemory = resources.AllocateDeviceMemory(32);
        resources.CreateDataBuffer(deviceMemory, 32);
        resources.AllocatePinnedHostMemory(32);
        ascend::AscendOpDesc operatorDescriptor("Bm25FusedScoreTopK");
        resources.offlineOperators.push_back(std::make_unique<ascend::AscendOperator>(operatorDescriptor));
        ASSERT_EQ(resources.offlineOperators.back()->initWithStatus(), ACL_SUCCESS);
        injectCleanupFailure();
        ascend::bm25::ErrorInfo error;
        EXPECT_EQ(ascend::bm25::InvokeSdkOperation([&] { resources.CloseChecked(); }, &error),
                  ascend::APP_ERR_INNER_ERROR);
        EXPECT_EQ(error.aclCode, ACL_ERROR_INTERNAL_ERROR);
        EXPECT_NE(std::strstr(error.message.data(), failedStep), nullptr);
        EXPECT_FALSE(weakResourceOwner.expired());
        EXPECT_NE(resources.runtime.executionStream, nullptr);
        GlobalMockObject::verify();
        EXPECT_NO_THROW(resources.CloseChecked());
        EXPECT_TRUE(resources.offlineOperators.empty());
        EXPECT_TRUE(resources.dataBuffers.empty());
        EXPECT_TRUE(resources.pinnedHostAllocations.empty());
        EXPECT_TRUE(resources.deviceAllocations.allocations.empty());
        EXPECT_EQ(resources.runtime.executionStream, nullptr);
        EXPECT_TRUE(weakResourceOwner.expired());
    };
    checkRetry("synchronize BM25 before cleanup",
               []
               {
                   MOCKER(&aclrtSynchronizeStream).expects(once()).will(returnValue(ACL_ERROR_INTERNAL_ERROR));
                   MOCKER(&aclopDestroyHandle).expects(never());
                   MOCKER(&aclDestroyDataBuffer).expects(never());
               });
    checkRetry("destroy BM25 aclDataBuffer",
               [] { MOCKER(&aclDestroyDataBuffer).expects(once()).will(returnValue(ACL_ERROR_INTERNAL_ERROR)); });
    checkRetry("free BM25 pinned arena",
               [] { MOCKER(&aclrtFreeHost).expects(once()).will(returnValue(ACL_ERROR_INTERNAL_ERROR)); });
    checkRetry("free BM25 device arena",
               [] { MOCKER(&aclrtFree).expects(once()).will(returnValue(ACL_ERROR_INTERNAL_ERROR)); });
    checkRetry("destroy BM25 stream",
               [] { MOCKER(&aclrtDestroyStream).expects(once()).will(returnValue(ACL_ERROR_INTERNAL_ERROR)); });
}

TEST_F(TestBm25Construction, UnwindsEveryResourcePreparationStage)
{
    struct FailureCase
    {
        const char* operation;
        aclError aclCode;
        void (*stub)();
    };
    const FailureCase failureCases[] = {
        {"create BM25 stream", ACL_ERROR_INTERNAL_ERROR,
         [] { MOCKER(&aclrtCreateStream).expects(once()).will(returnValue(ACL_ERROR_INTERNAL_ERROR)); }},
        {"allocate BM25 device arena", ACL_ERROR_BAD_ALLOC,
         [] { MOCKER(&aclrtMalloc).expects(once()).will(returnValue(ACL_ERROR_BAD_ALLOC)); }},
        {"allocate pinned plan arena", ACL_ERROR_BAD_ALLOC,
         [] { MOCKER(&aclrtMallocHost).expects(once()).will(returnValue(ACL_ERROR_BAD_ALLOC)); }},
        {"aclCreateTensorDesc", 0,
         [] { MOCKER(&aclCreateTensorDesc).expects(once()).will(returnValue(static_cast<aclTensorDesc*>(nullptr))); }},
        {"aclCreateDataBuffer", 0,
         [] { MOCKER(&aclCreateDataBuffer).expects(once()).will(returnValue(static_cast<aclDataBuffer*>(nullptr))); }},
        {"aclopCreateAttr", 0,
         [] { MOCKER(&aclopCreateAttr).expects(once()).will(returnValue(static_cast<aclopAttr*>(nullptr))); }},
        {"OM match Bm25FusedScoreTopK", ACL_ERROR_FAILURE,
         [] { MOCKER(&aclopCreateHandle).expects(once()).will(returnValue(ACL_ERROR_FAILURE)); }},
        {"aclopExecWithHandle BM25 OM level=0", ACL_ERROR_INTERNAL_ERROR,
         []
         {
             MOCKER(&aclrtMemcpyAsync).stubs().will(invoke(CopyWithSimulator));
             MOCKER(&aclopExecWithHandle).expects(once()).will(returnValue(ACL_ERROR_INTERNAL_ERROR));
         }},
        {"aclopExecWithHandle BM25 OM level=1", ACL_ERROR_INTERNAL_ERROR,
         []
         {
             MOCKER(&aclrtMemcpyAsync).stubs().will(invoke(CopyWithSimulator));
             StubMergeExecutionFailure();
         }},
        {"large query H2D", ACL_ERROR_INTERNAL_ERROR,
         [] { MOCKER(&aclrtMemcpyAsync).expects(once()).will(returnValue(ACL_ERROR_INTERNAL_ERROR)); }},
        {"large topK D2H", ACL_ERROR_INTERNAL_ERROR,
         []
         {
             MOCKER(&aclopExecWithHandle).stubs().will(invoke(ExecuteBm25OnHost));
             MOCKER(&aclrtMemcpyAsync)
                 .expects(exactly(2))
                 .will(invoke(+[](void* destination, size_t capacity, const void* source, size_t bytes,
                                  aclrtMemcpyKind kind, aclrtStream stream) -> aclError
                              {
                                  if (kind == ACL_MEMCPY_DEVICE_TO_HOST) return ACL_ERROR_INTERNAL_ERROR;
                                  EXPECT_EQ(kind, ACL_MEMCPY_HOST_TO_DEVICE);
                                  return CopyWithSimulator(destination, capacity, source, bytes, kind, stream);
                              }));
         }},
        {"complete Search through result D2H", ACL_ERROR_INTERNAL_ERROR,
         []
         {
             StubOfflineExecution();
             MOCKER(&aclrtSynchronizeStream)
                 .stubs()
                 .will(returnValue(ACL_ERROR_INTERNAL_ERROR))
                 .then(returnValue(ACL_SUCCESS));
         }},
    };

    for (const auto& failure : failureCases)
    {
        SCOPED_TRACE(failure.operation);
        StubModelInitialization();
        failure.stub();
        ExpectConstructionFailure(sourceIndex, config, failure.aclCode, failure.operation);
        GlobalMockObject::verify();
    }

    StubModelInitialization(StubModelDirectory<ACL_ERROR_INTERNAL_ERROR>);
    ExpectConstructionFailure(sourceIndex, config, ACL_ERROR_INTERNAL_ERROR, "aclopSetModelDir");
    GlobalMockObject::verify();

    // Supply a handle created by AscendCLMock, then fail the second match before any execution.
    aclopHandle* fusedHandle = nullptr;
    ASSERT_EQ(aclopCreateHandle("Bm25FusedScoreTopK", 0, nullptr, 0, nullptr, nullptr, &fusedHandle), ACL_SUCCESS);
    StubModelInitialization();
    MOCKER(&aclopCreateHandle)
        .expects(exactly(2))
        .with(any(), any(), any(), any(), any(), any(), outBoundP(&fusedHandle))
        .will(invoke(+[](const char* operatorName, int, const aclTensorDesc* const[], int, const aclTensorDesc* const[],
                         const aclopAttr*, aclopHandle** handle) -> aclError
                     {
                         if (std::strcmp(operatorName, "Bm25FusedScoreTopK") == 0) return ACL_SUCCESS;
                         EXPECT_STREQ(operatorName, "Bm25TopKMerge");
                         *handle = nullptr;
                         return ACL_ERROR_FAILURE;
                     }));
    ExpectConstructionFailure(sourceIndex, config, ACL_ERROR_FAILURE, "OM match Bm25TopKMerge");
}

TEST_F(TestBm25Construction, DestructorRetainsResourcesWhenSynchronizationFails)
{
    aclrtStream executionStream = nullptr;
    void* allocation = nullptr;
    aclDataBuffer* dataBuffer = nullptr;
    {
        bm25search::PlanResources resources;
        ASSERT_NO_THROW(resources.runtime.Initialize(0, {fixtureContext, {}}));
        executionStream = resources.runtime.executionStream;
        void* deviceMemory = resources.AllocateDeviceMemory(32);
        allocation = resources.deviceAllocations.allocations.back();
        dataBuffer = resources.CreateDataBuffer(deviceMemory, 32);
        MOCKER(&aclrtSynchronizeStream).expects(once()).will(returnValue(ACL_ERROR_INTERNAL_ERROR));
        MOCKER(&aclDestroyDataBuffer).expects(never());
        MOCKER(&aclrtFree).expects(never());
        MOCKER(&aclrtDestroyStream).expects(never());
    }
    GlobalMockObject::verify();
    // Reclaim the retained simulator resources once the injected failure is gone.
    ASSERT_EQ(aclrtSynchronizeStream(executionStream), ACL_SUCCESS);
    EXPECT_EQ(aclDestroyDataBuffer(dataBuffer), ACL_SUCCESS);
    EXPECT_EQ(aclrtFree(allocation), ACL_SUCCESS);
    EXPECT_EQ(aclrtDestroyStream(executionStream), ACL_SUCCESS);
}

TEST_F(TestBm25Construction, ReleasesOwnerWhenConstructionFails)
{
    auto resourceOwner = std::make_shared<int>(1);
    const std::weak_ptr<int> weakResourceOwner = resourceOwner;
    config.resources = std::shared_ptr<ascend::AscendResourcesProxy>(
        resourceOwner, reinterpret_cast<ascend::AscendResourcesProxy*>(resourceOwner.get()));
    resourceOwner.reset();
    StubModelInitialization();
    MOCKER(&aclrtMemcpyAsync).stubs().will(invoke(CopyWithSimulator));
    StubMergeExecutionFailure();
    ExpectConstructionFailure(sourceIndex, config, ACL_ERROR_INTERNAL_ERROR, "aclopExecWithHandle BM25 OM level=1");
    config.resources.reset();
    EXPECT_TRUE(weakResourceOwner.expired());
}

TEST_F(TestBm25Construction, ProtectsStateAfterRuntimeFailure)
{
    StubSearch();
    AscendIndexBm25 index(sourceIndex, config);
    GlobalMockObject::verify();
    MOCKER(&aclrtMemcpyAsync).stubs().will(invoke(CopyWithSimulator));
    StubMergeExecutionFailure();
    Bm25SearchResult result{{3.0F}, {9}};
    EXPECT_EQ(index.Search({{}}, result), ascend::APP_ERR_INNER_ERROR);
    const auto error = index.GetLastError();
    EXPECT_EQ(error.aclCode, ACL_ERROR_INTERNAL_ERROR);
    EXPECT_NE(std::strstr(error.message.data(), "aclopExecWithHandle BM25 OM level=1"), nullptr);
    GlobalMockObject::verify();
    EXPECT_EQ(index.Search({{}}, result), ascend::APP_ERR_ILLEGAL_OPERATION);
    EXPECT_EQ(result.scores, std::vector<float>{3.0F});
    EXPECT_EQ(result.labels, std::vector<int64_t>{9});
}

}  // namespace
