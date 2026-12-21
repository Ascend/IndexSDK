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

#include "common/utils/SocUtils.h"

namespace
{
struct SocCase
{
    const char *name;
    int coreNum;
};
}  // namespace

TEST(SocUtils, Keeps310PFlagShape)
{
    faiss::ascendSearch::SocUtils socUtils;
    ASSERT_TRUE(socUtils.Parse310PData("Ascend310P3"));
    EXPECT_EQ(socUtils.GetCoreNum(), 8);
    EXPECT_FALSE(socUtils.Parse310PData("Ascend310"));
}

TEST(SocUtils, ParsesA2ModelsWithExactCoreCounts)
{
    faiss::ascendSearch::SocUtils socUtils;
    const SocCase cases[] = {
        {"Ascend910B1", 48},
        {"Ascend910B2", 48},
        {"Ascend910B3", 40},
        {"Ascend910B4", 40},
    };

    for (const auto &testCase : cases)
    {
        ASSERT_TRUE(socUtils.ParseA2Data(testCase.name));
        EXPECT_EQ(socUtils.GetCoreNum(), testCase.coreNum);
        EXPECT_TRUE(socUtils.IsAscend910B());
        EXPECT_TRUE(socUtils.SupportsIVFSPBatchedAscendC());
        EXPECT_FALSE(socUtils.IsAscendA3());
    }
}

TEST(SocUtils, ParsesA3ModelsWithExactCoreCounts)
{
    faiss::ascendSearch::SocUtils socUtils;
    const SocCase cases[] = {
        {"Ascend910_9392", 48},
        {"Ascend910_9382", 48},
        {"Ascend910_9372", 40},
        {"Ascend910_9362", 40},
    };

    for (const auto &testCase : cases)
    {
        ASSERT_TRUE(socUtils.ParseA3Data(testCase.name));
        EXPECT_EQ(socUtils.GetCoreNum(), testCase.coreNum);
        EXPECT_TRUE(socUtils.IsAscend910B());
        EXPECT_TRUE(socUtils.SupportsIVFSPBatchedAscendC());
        EXPECT_TRUE(socUtils.IsAscendA3());
    }
    EXPECT_FALSE(socUtils.ParseA3Data("Ascend910_93"));
}

TEST(SocUtils, BatchedIVFSPExcludesLegacyAndUnsupportedModels)
{
    faiss::ascendSearch::SocUtils socUtils;
    socUtils.socType = faiss::ascendSearch::SocUtils::SOC_310P;
    EXPECT_FALSE(socUtils.SupportsIVFSPBatchedAscendC());
    socUtils.socType = faiss::ascendSearch::SocUtils::SOC_INVALID;
    EXPECT_FALSE(socUtils.SupportsIVFSPBatchedAscendC());
}
