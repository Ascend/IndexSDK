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

#include <faiss/ascend/AscendIndexBm25.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using faiss::ascend::AscendIndexBm25;
using faiss::ascend::Bm25Config;
using faiss::ascend::Bm25SearchResult;

void Require(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

void RequireSuccess(const AscendIndexBm25& bm25Index, ascend::APP_ERROR status)
{
    if (status != ascend::APP_ERR_OK)
    {
        throw std::runtime_error(bm25Index.GetLastError().message.data());
    }
}

void CheckResult(const Bm25SearchResult& result, const std::vector<int64_t>& expectedLabels,
                 const std::vector<float>& expectedScores)
{
    Require(result.labels == expectedLabels && result.scores.size() == expectedScores.size(),
            "BM25 result shape or ranking differs");
    for (size_t resultIndex = 0; resultIndex < expectedScores.size(); ++resultIndex)
    {
        Require(std::isfinite(result.scores[resultIndex]) &&
                    std::abs(result.scores[resultIndex] - expectedScores[resultIndex]) <= 2e-6F,
                "BM25 score differs from the expected score");
    }
}

void RunBm25Example(int deviceId)
{
    const char* modelDirectory = std::getenv("MX_INDEX_MODELPATH");
    std::cout << "BM25 offline OM directory: " << (modelDirectory ? modelDirectory : "modelpath") << '\n';
    Require(aclrtSetDevice(deviceId) == ACL_SUCCESS, "aclrtSetDevice failed");
    Bm25Config config;
    config.deviceId = deviceId;
    config.queryCount = 4;
    config.topK = 3;
    config.maxQueryWords = 8;
    Require(aclrtGetCurrentContext(&config.context) == ACL_SUCCESS && config.context != nullptr,
            "Could not obtain the active ACL context");
    struct CallerStream
    {
        aclrtStream streamHandle = nullptr;
        ~CallerStream()
        {
            if (streamHandle)
            {
                (void)aclrtDestroyStream(streamHandle);
            }
        }
    } callerStream;
    Require(aclrtCreateStream(&callerStream.streamHandle) == ACL_SUCCESS, "Could not create a caller stream");

    // Document 8192 sits on a second leaf. Both queries must pass through TopK Merge.
    constexpr int32_t secondLeafDocumentId = 8192;
    const ascend::bm25::Index sourceIndex({0, 3, 5}, {0, 1, secondLeafDocumentId, 1, secondLeafDocumentId},
                                          {1, 1, 2, 1, 1}, std::vector<float>(secondLeafDocumentId + 1, 1.0F),
                                          {1, 0.5F});
    const bm25search::Queries baselineQueries{{0}, {1, 1}, {}, {2}};
    const bm25search::Queries alternateQueries{{1}, {0, 1}, {0, 0}, {0, 2}};
    constexpr float unitFrequencyScore = 2.2F / 2.0F;
    constexpr float doubleFrequencyScore = 4.4F / 3.0F;
    constexpr float halfIdfScore = 1.1F / 2.0F;
    for (int objectCycle = 0; objectCycle < 2; ++objectCycle)
    {
        {
            AscendIndexBm25 bm25Index(sourceIndex, config);
            Bm25SearchResult result;
            RequireSuccess(bm25Index, bm25Index.Search(baselineQueries, result));
            CheckResult(result, {secondLeafDocumentId, 0, 1, 1, secondLeafDocumentId, 0, 0, 1, 2, 0, 1, 2},
                        {doubleFrequencyScore, unitFrequencyScore, unitFrequencyScore, 2 * halfIdfScore,
                         2 * halfIdfScore, 0, 0, 0, 0, 0, 0, 0});
            const auto baselineResult = result;
            Require(bm25Index.Search({{-1}, {}, {}, {}}, result) == ascend::APP_ERR_INVALID_PARAM,
                    "BM25 accepted an invalid word ID");
            Require(result.labels == baselineResult.labels && result.scores == baselineResult.scores,
                    "Rejected query changed the previous result");
            RequireSuccess(bm25Index, bm25Index.Search(alternateQueries, result));
            CheckResult(
                result,
                {1, secondLeafDocumentId, 0, secondLeafDocumentId, 1, 0, secondLeafDocumentId, 0, 1,
                 secondLeafDocumentId, 0, 1},
                {halfIdfScore, halfIdfScore, 0, doubleFrequencyScore + halfIdfScore, unitFrequencyScore + halfIdfScore,
                 unitFrequencyScore, 2 * doubleFrequencyScore, 2 * unitFrequencyScore, 2 * unitFrequencyScore,
                 doubleFrequencyScore, unitFrequencyScore, unitFrequencyScore});
            RequireSuccess(bm25Index, bm25Index.Search(baselineQueries, result));
            Require(result.labels == baselineResult.labels && result.scores == baselineResult.scores,
                    "BM25 A/B/A OM execution differs");
        }
        aclrtContext currentContext = nullptr;
        Require(aclrtGetCurrentContext(&currentContext) == ACL_SUCCESS && currentContext == config.context,
                "BM25 destruction changed the caller's context");
        Require(aclrtSynchronizeStream(callerStream.streamHandle) == ACL_SUCCESS,
                "BM25 destruction invalidated the caller's stream");
    }
}
}  // namespace

int main(int argc, char** argv)
{
    if (argc > 2)
    {
        std::cerr << "Usage: " << argv[0] << " [device_id]\n";
        return 1;
    }
    try
    {
        size_t parsedCharacters = 0;
        const std::string deviceArgument = argc == 2 ? argv[1] : "0";
        const int deviceId = std::stoi(deviceArgument, &parsedCharacters);
        Require(parsedCharacters == deviceArgument.size() && deviceId >= 0, "Invalid device ID");
        const auto initStatus = aclInit(nullptr);
        Require(initStatus == ACL_SUCCESS || initStatus == ACL_ERROR_REPEAT_INITIALIZE, "aclInit failed");
        // SocUtils in the SDK may have initialized ACL before main. Only release our own initialization.
        const bool ownsAcl = initStatus == ACL_SUCCESS;
        try
        {
            RunBm25Example(deviceId);
            Require(aclrtResetDevice(deviceId) == ACL_SUCCESS, "aclrtResetDevice failed");
        }
        catch (...)
        {
            if (ownsAcl)
            {
                (void)aclFinalize();
            }
            throw;
        }
        if (ownsAcl)
        {
            Require(aclFinalize() == ACL_SUCCESS, "aclFinalize failed");
        }
        std::cout << "PASS: BM25 OM split search, invalid-query recovery and context lifetime\n";
        return 0;
    }
    catch (const faiss::ascend::Bm25Exception& error)
    {
        std::cerr << "BM25 construction failed: SDK=" << error.GetCode() << ", ACL=" << error.GetErrorInfo().aclCode
                  << ", " << error.what() << '\n';
        return 1;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
