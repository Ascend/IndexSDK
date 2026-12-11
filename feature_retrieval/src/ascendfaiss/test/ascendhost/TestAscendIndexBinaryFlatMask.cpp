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
#include <faiss/ascend/AscendIndexTS.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

using FeatureAttr = faiss::ascend::FeatureAttr;
using AttrFilter = faiss::ascend::AttrFilter;

// Run with real BinaryFlat shared/non-shared mask models; the ACL mock does not compute distances.
TEST(TestAscendIndexTS, BinaryFlatMaskedResults)
{
    constexpr uint32_t dim = 256;
    constexpr uint32_t count = 64;
    constexpr uint32_t queryCount = 2;
    constexpr uint32_t topk = 4;
    constexpr uint32_t tokenCount = 2500;
    faiss::ascend::AscendIndexTS index;
    ASSERT_EQ(index.Init(0, dim, tokenCount, faiss::ascend::AlgorithmType::FLAT_HAMMING), 0);
    std::vector<uint8_t> base(count * dim / 8, 0);
    std::vector<int64_t> labels(count);
    std::vector<FeatureAttr> attributes(count);
    for (uint32_t i = 0; i < count; ++i)
    {
        labels[i] = i;
        attributes[i].time = 0;
        attributes[i].tokenId = i % 2;
        // Distance to an all-zero query is exactly i, so top-k has no ties.
        for (uint32_t bit = 0; bit < i; ++bit)
        {
            base[i * dim / 8 + bit / 8] |= static_cast<uint8_t>(1U << (bit % 8));
        }
    }
    ASSERT_EQ(index.AddFeature(count, base.data(), attributes.data(), labels.data()), 0);
    std::vector<uint8_t> query(queryCount * dim / 8, 0);
    std::vector<uint8_t> evenTokens((tokenCount + 7) / 8, 0);
    std::vector<uint8_t> oddTokens(evenTokens.size(), 0);
    evenTokens[0] = 1;
    oddTokens[0] = 2;
    std::vector<AttrFilter> filters(queryCount);
    for (auto &filter : filters)
    {
        filter.timesStart = -1;
        filter.timesEnd = 1;
        filter.tokenBitSet = evenTokens.data();
        filter.tokenBitSetLen = static_cast<uint32_t>(evenTokens.size());
    }
    for (bool shared : {true, false})
    {
        filters[1].tokenBitSet = shared ? evenTokens.data() : oddTokens.data();
        std::vector<int64_t> found(queryCount * topk, -1);
        std::vector<float> distances(queryCount * topk, -1);
        std::vector<uint32_t> valid(queryCount, 0);
        ASSERT_EQ(index.Search(queryCount, query.data(), filters.data(), shared, topk, found.data(), distances.data(),
                               valid.data()),
                  0);
        for (uint32_t q = 0; q < queryCount; ++q)
        {
            ASSERT_EQ(valid[q], topk);
            for (uint32_t k = 0; k < topk; ++k)
            {
                const int64_t expected = 2 * k + ((!shared && q == 1) ? 1 : 0);
                EXPECT_EQ(found[q * topk + k], expected);
                EXPECT_FLOAT_EQ(distances[q * topk + k], static_cast<float>(expected));
            }
        }
    }
}

int main(int argc, char **argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
