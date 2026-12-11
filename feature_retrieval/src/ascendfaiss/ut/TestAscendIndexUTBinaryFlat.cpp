/*
 * -------------------------------------------------------------------------
 * This file is part of the IndexSDK project.
 * Copyright (c) 2025 Huawei Technologies Co.,Ltd.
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

#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <mockcpp/mockcpp.hpp>
#include <mutex>
#include <thread>

#include "AscendIndexBinaryFlat.h"
#include "BinaryFlatTopK.h"
#include "Common.h"
#include "ascenddaemon/impl/Index.h"
#include "ascendhost/include/impl/AscendIndexBinaryFlatImpl.h"
#include "faiss/impl/AuxIndexStructures.h"
#include "faiss/impl/IDSelector.h"
#include "ut/stub/binaryflat/ScopedA3Soc.h"

namespace ascend
{

void StubSetRemoveFast(bool useRemoveFast) { faiss::ascend::AscendIndexBinaryFlatImpl::isRemoveFast = useRemoveFast; }

void BinaryFlatUint8Test(idx_t ntotal, int dims, idx_t queryNum, idx_t k)
{
    auto conf = faiss::ascend::AscendIndexBinaryFlatConfig({0});
    faiss::ascend::AscendIndexBinaryFlat *index = new faiss::ascend::AscendIndexBinaryFlat(dims, conf);
    std::vector<uint8_t> features(ntotal * dims / BITELN);
    FeatureGenerator(features);
    index->add(ntotal, features.data());
    EXPECT_EQ(static_cast<idx_t>(index->ntotal), ntotal);
    std::vector<int32_t> dist(k * queryNum, -1);
    std::vector<faiss::idx_t> label(k * queryNum, -1);
    index->search(queryNum, features.data(), k, dist.data(), label.data());

    faiss::IndexBinaryFlat *faissIndex = new faiss::IndexBinaryFlat(dims);
    faissIndex->add(ntotal, features.data());
    faiss::ascend::AscendIndexBinaryFlat *index2 = new faiss::ascend::AscendIndexBinaryFlat(dims, conf);
    index2->copyFrom(faissIndex);
    EXPECT_EQ(faissIndex->ntotal, index2->ntotal);
    faiss::IndexBinaryFlat *faissIndexCopyed = new faiss::IndexBinaryFlat(dims);
    index2->copyTo(faissIndexCopyed);
    EXPECT_EQ(faissIndexCopyed->ntotal, index2->ntotal);
    delete index2;
    faissIndex->reset();
    faiss::IndexBinaryIDMap idIndex(faissIndex);
    faiss::ascend::AscendIndexBinaryFlat indexbyId(&idIndex, conf);
    indexbyId.copyFrom(faissIndexCopyed);
    EXPECT_EQ(indexbyId.ntotal, faissIndexCopyed->ntotal);
    delete faissIndexCopyed;
    faiss::ascend::AscendIndexBinaryFlat indexByFaiss(faissIndex, conf);
    indexByFaiss.copyFrom(&idIndex);
    EXPECT_EQ(idIndex.ntotal, indexByFaiss.ntotal);
    faiss::IndexBinaryIDMap idIndexCopyed(faissIndex);
    indexByFaiss.copyTo(&idIndexCopyed);
    EXPECT_EQ(idIndexCopyed.ntotal, indexByFaiss.ntotal);
    delete faissIndex;
    int delRangeMin = 10;
    int delRangeMax = 100;
    faiss::IDSelectorRange del(delRangeMin, delRangeMax);
    size_t indexRmedCnt = index->remove_ids(del);
    EXPECT_EQ(indexRmedCnt, static_cast<size_t>(delRangeMax - delRangeMin));
    index->reset();
    EXPECT_EQ(index->ntotal, 0);
    std::vector<faiss::idx_t> ids(ntotal);
    std::iota(ids.begin(), ids.end(), 0);
    auto rng = std::default_random_engine{};
    std::shuffle(std::begin(ids), std::end(ids), rng);
    index->add_with_ids(ntotal, features.data(), ids.data());
    EXPECT_EQ(static_cast<idx_t>(index->ntotal), ntotal);
    delete index;
}

void BinaryFlatFloatTest()
{
    int64_t ntotal = 1000;
    int dims = 512;
    int queryNum = 1;
    int k = 10;
    int bitUint8 = 8;
    bool isUsedFloat = true;
    std::vector<int> topks = {1000};

    std::vector<float> queries(queryNum * dims, 0);
    for (size_t i = 0; i < queries.size(); i++)
    {
        queries[i] = drand48();
    }
    std::vector<uint8_t> featuresInt8(ntotal * dims / bitUint8);
    FeatureGenerator(featuresInt8);

    auto conf = faiss::ascend::AscendIndexBinaryFlatConfig({0}, 1024 * 1024 * 1024);
    faiss::ascend::AscendIndexBinaryFlat index(dims, conf, isUsedFloat);
    index.add(ntotal, featuresInt8.data());

    std::vector<float> distances(queryNum * k, -1);
    std::vector<int64_t> labels(queryNum * k, -1);
    index.search(queryNum, queries.data(), k, distances.data(), labels.data());
}

void BinaryFlatUint8TestWithRemoveFast(idx_t ntotal, int dims, idx_t queryNum, idx_t k)
{
    MOCKER_CPP(&faiss::ascend::AscendIndexBinaryFlatImpl::setRemoveFast)
        .expects(once())
        .will(invoke(StubSetRemoveFast));
    MOCKER_CPP(&faiss::ascend::AscendIndexBinaryFlatImpl::removeSingle).expects(atLeast(1));

    auto conf = faiss::ascend::AscendIndexBinaryFlatConfig({0});
    faiss::ascend::AscendIndexBinaryFlat::setRemoveFast(true);
    faiss::ascend::AscendIndexBinaryFlat index(dims, conf);
    std::vector<uint8_t> features(ntotal * dims / BITELN);
    FeatureGenerator(features);
    index.add(ntotal, features.data());
    EXPECT_EQ(static_cast<idx_t>(index.ntotal), ntotal);

    int delRangeMin = 10;
    int delRangeMax = 100;
    faiss::IDSelectorRange delRange(delRangeMin, delRangeMax);
    size_t indexRmedCnt = index.remove_ids(delRange);
    std::vector<faiss::idx_t> delVec = {0, 1, 2, 4, 6, 9};
    faiss::IDSelectorBatch delBatchs(delVec.size(), delVec.data());
    indexRmedCnt = index.remove_ids(delBatchs);
    index.reset();
    EXPECT_EQ(index.ntotal, 0);

    GlobalMockObject::verify();
}

TEST(TestAscendIndexUTBinaryFlat, all)
{
    idx_t ntotal = 10000;
    int dims = 512;
    idx_t queryNum = 1;
    idx_t k = 10;
    BinaryFlatUint8Test(ntotal, dims, queryNum, k);
    BinaryFlatUint8TestWithRemoveFast(ntotal, dims, queryNum, k);
    BinaryFlatFloatTest();
}

TEST(TestAscendIndexUTBinaryFlat, topKWorkspaceBoundaries)
{
    EXPECT_EQ(BinaryFlatTopK::Width(0), 0U);
    EXPECT_EQ(BinaryFlatTopK::Width(1), 16U);
    EXPECT_EQ(BinaryFlatTopK::Selected(128, 256), 1U);
    EXPECT_EQ(BinaryFlatTopK::Selected(128 * 300, 256), 256U);
    EXPECT_EQ(BinaryFlatTopK::CandidateWidth(100, 256), 256U);
    EXPECT_EQ(BinaryFlatTopK::CandidateWidth(128 * 300, 100), 12800U);
    EXPECT_EQ(BinaryFlatTopK::ScratchSize(128, BinaryFlatTopK::MAX_PAGE, 256) % 512, 0U);
}

class TestBinaryFlatA3Route : public ::testing::TestWithParam<bool>
{
};

TEST_P(TestBinaryFlatA3Route, DistanceOperator)
{
    ScopedA3Soc soc;

    constexpr idx_t ntotal = 32;
    constexpr int dims = 256;
    constexpr idx_t queryNum = 2;
    constexpr idx_t k = 4;
    auto config = faiss::ascend::AscendIndexBinaryFlatConfig({0});
    std::vector<uint8_t> features(ntotal * dims / BITELN);
    FeatureGenerator(features);

    const bool floatQuery = GetParam();
    faiss::ascend::AscendIndexBinaryFlat index(dims, config, floatQuery);
    ASSERT_TRUE(index.impl_->isAscendA2A3);
    const auto &ops = floatQuery ? index.impl_->distComputeFloatOps : index.impl_->distComputeOps;
    ASSERT_EQ(ops.at(1)->opDesc.opType, floatQuery ? "AscendcDistanceBinaryFloat" : "AscendcDistanceFlatHamming");
    index.add(ntotal, features.data());
    std::vector<faiss::idx_t> labels(queryNum * k, -1);
    if (!floatQuery)
    {
        std::vector<int32_t> distances(queryNum * k, -1);
        index.search(queryNum, features.data(), k, distances.data(), labels.data());
    }
    else
    {
        std::vector<float> queries(queryNum * dims, 1.0f);
        std::vector<float> distances(queryNum * k, -1.0f);
        index.search(queryNum, queries.data(), k, distances.data(), labels.data());
    }
    EXPECT_EQ(static_cast<idx_t>(index.ntotal), ntotal);
}

INSTANTIATE_TEST_SUITE_P(BinaryFlatA3, TestBinaryFlatA3Route, ::testing::Bool());

TEST(TestAscendIndexUTBinaryFlat, legacy310PDistanceDescriptors)
{
    ScopedA3Soc restoreSoc;
    faiss::ascend::SocUtils::GetInstance().socAttr.socType = faiss::ascend::SocUtils::SocType::SOC_310P;
    for (int dim : {256, 512, 1024})
    {
        for (bool floatQuery : {false, true})
        {
            faiss::ascend::AscendIndexBinaryFlat index(dim, faiss::ascend::AscendIndexBinaryFlatConfig({0}),
                                                       floatQuery);
            ASSERT_FALSE(index.impl_->isAscendA2A3);
            const int height = dim == 1024 ? 16 : 32;
            for (auto batch : faiss::ascend::BATCH_SIZES)
            {
                const auto &desc = index.impl_->distComputeOps.at(batch)->opDesc;
                ASSERT_EQ(desc.opType, "DistanceFlatHamming");
                const std::vector<int64_t> expected{262144 / height, dim / 32, height, 4};
                ASSERT_EQ(aclGetTensorDescNumDims(desc.inputDesc.at(1)), expected.size());
                for (size_t axis = 0; axis < expected.size(); ++axis)
                {
                    int64_t size = 0;
                    ASSERT_EQ(aclGetTensorDescDimV2(desc.inputDesc.at(1), axis, &size), ACL_SUCCESS);
                    EXPECT_EQ(size, expected[axis]);
                }
                EXPECT_EQ(index.impl_->distComputeFloatOps.at(batch)->opDesc.opType, "DistanceBinaryFloat");
            }
            index.impl_->ids = {10, 20};
            uint16_t scores[] = {0, 0x5c00, 0xfbff};
            faiss::idx_t labels[] = {1, 0, -1};
            int32_t distances[3] = {};
            index.impl_->postProcess(static_cast<faiss::idx_t>(1), 3, scores, distances, labels);
            EXPECT_EQ(std::vector<int32_t>(distances, distances + 3),
                      (std::vector<int32_t>{dim / 2, (dim - 256) / 2, (dim + 65504) / 2}));
            EXPECT_EQ(std::vector<faiss::idx_t>(labels, labels + 3), (std::vector<faiss::idx_t>{20, 10, -1}));
        }
    }
}

TEST(TestAscendIndexUTBinaryFlat, a3CpuConstructorsInitializeBeforeCopy)
{
    ScopedA3Soc soc;
    constexpr idx_t count = 17;
    auto config = faiss::ascend::AscendIndexBinaryFlatConfig({0});
    for (int dim : {256, 512, 1024})
    {
        std::vector<uint8_t> codes(count * dim / BITELN);
        for (size_t i = 0; i < codes.size(); ++i)
        {
            codes[i] = static_cast<uint8_t>(i * 37 + i / (dim / BITELN));
        }
        faiss::IndexBinaryFlat source(dim);
        source.add(count, codes.data());
        faiss::ascend::AscendIndexBinaryFlat index(&source, config);
        faiss::IndexBinaryFlat restored(dim);
        index.copyTo(&restored);
        EXPECT_EQ(restored.ntotal, count);
        // Mock TransdataRaw returns zeros; this UT covers initialization and metadata, not device bytes.
        EXPECT_EQ(restored.xb.size(), codes.size());
        EXPECT_EQ(restored.d, dim);

        source.reset();
        faiss::IndexBinaryIDMap mapped(&source);
        std::vector<faiss::idx_t> ids(count);
        std::iota(ids.begin(), ids.end(), 1000);
        mapped.add_with_ids(count, codes.data(), ids.data());
        faiss::ascend::AscendIndexBinaryFlat mappedIndex(&mapped, config);
        faiss::IndexBinaryFlat restoredCodes(dim);
        faiss::IndexBinaryIDMap restoredMap(&restoredCodes);
        mappedIndex.copyTo(&restoredMap);
        EXPECT_EQ(restoredMap.id_map, ids);
        EXPECT_EQ(restoredCodes.xb.size(), codes.size());
        EXPECT_EQ(restoredMap.ntotal, count);
    }
}

}  // namespace ascend
