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

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using faiss::ascend::AscendIndexBm25;
using faiss::ascend::Bm25Config;
using faiss::ascend::Bm25SearchResult;
using Clock = std::chrono::steady_clock;

void Require(bool valid, const std::string& message)
{
    if (!valid) throw std::runtime_error(message);
}

void RequireAcl(aclError status, const char* operation)
{
    Require(status == ACL_SUCCESS, std::string(operation) + " ACL=" + std::to_string(status));
}

void RequireSuccess(const AscendIndexBm25& index, ascend::APP_ERROR status)
{
    if (status != ascend::APP_ERR_OK)
    {
        const auto error = index.GetLastError();
        throw std::runtime_error("BM25 SDK=" + std::to_string(status) + " ACL=" + std::to_string(error.aclCode) + " " +
                                 error.message.data());
    }
}

int ParseNumber(const char* argument, int minimum, int maximum)
{
    size_t used = 0;
    const auto value = std::stoll(argument, &used);
    Require(used == std::strlen(argument) && value >= minimum && value <= maximum,
            "Invalid benchmark numeric argument");
    return static_cast<int>(value);
}

template <class T>
size_t ElementCount(const std::string& path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    Require(file.is_open(), "Cannot open " + path);
    const auto bytes = file.tellg();
    Require(bytes > 0 && bytes % sizeof(T) == 0 && bytes / sizeof(T) <= INT32_MAX, "Invalid binary size " + path);
    return static_cast<size_t>(bytes / sizeof(T));
}

template <class T>
std::vector<T> Read(const std::string& path)
{
    std::vector<T> values(ElementCount<T>(path));
    std::ifstream file(path, std::ios::binary);
    Require(static_cast<bool>(file.read(reinterpret_cast<char*>(values.data()), values.size() * sizeof(T))),
            "Cannot read " + path);
    return values;
}

bm25search::Queries LoadQueries(const std::string& path)
{
    std::ifstream file(path);
    std::string magic;
    int64_t queryCount = 0;
    Require(static_cast<bool>(file >> magic >> queryCount) && magic == "BM25_QUERY_IDS_V1" && queryCount >= 1 &&
                queryCount <= 10000,
            "Invalid query header " + path);
    bm25search::Queries queries(static_cast<size_t>(queryCount));
    for (auto& query : queries)
    {
        int64_t wordCount = 0;
        Require(static_cast<bool>(file >> wordCount) && wordCount >= 0 && wordCount <= 64,
                "Invalid query length " + path);
        query.reserve(static_cast<size_t>(wordCount));
        for (int64_t position = 0; position < wordCount; ++position)
        {
            int64_t wordId = 0;
            Require(static_cast<bool>(file >> wordId) && wordId >= 0 && wordId < INT32_MAX,
                    "Invalid query word ID " + path);
            query.push_back(static_cast<int32_t>(wordId));
        }
    }
    file >> std::ws;
    Require(file.eof(), "Unexpected trailing query data " + path);
    return queries;
}

size_t WordCount(const bm25search::Queries& queries)
{
    size_t total = 0;
    for (const auto& query : queries) total += query.size();
    return total;
}

struct Workload
{
    size_t documents, vocabulary, postings;
    Bm25Config config;
    std::array<bm25search::Queries, 2> queries;

    explicit Workload(const std::string& path)
        : documents(ElementCount<float>(path + "/index/doc_norm.bin")),
          vocabulary(ElementCount<float>(path + "/index/idf.bin")),
          postings(ElementCount<int32_t>(path + "/index/posting_doc_ids.bin")),
          queries{{LoadQueries(path + "/A.txt"), LoadQueries(path + "/B.txt")}}
    {
        Require(queries[0].size() == queries[1].size() && queries[0] != queries[1],
                "A/B must be different batches with equal query counts");
        const auto resultCount = ElementCount<int32_t>(path + "/A/expected_top_ids.bin");
        Require(resultCount % queries[0].size() == 0 &&
                    resultCount == ElementCount<int32_t>(path + "/B/expected_top_ids.bin") &&
                    resultCount == ElementCount<float>(path + "/A/expected_top_scores.bin") &&
                    resultCount == ElementCount<float>(path + "/B/expected_top_scores.bin"),
                "Oracle result shapes differ");
        config.queryCount = queries[0].size();
        config.maxQueryWords = std::max(WordCount(queries[0]), WordCount(queries[1]));
        config.topK = resultCount / config.queryCount;
        Require(config.topK >= 1 && config.topK <= 32 && documents >= config.topK && config.maxQueryWords <= 16777216 &&
                    ElementCount<float>(path + "/index/posting_tf.bin") == postings &&
                    ElementCount<int64_t>(path + "/index/term_offsets.bin") == vocabulary + 1,
                "Unsupported index/query/K dimensions");
    }
};

void CheckOracle(const Bm25SearchResult& result, const std::string& path)
{
    const auto ids = Read<int32_t>(path + "/expected_top_ids.bin");
    const auto scores = Read<float>(path + "/expected_top_scores.bin");
    Require(result.labels.size() == ids.size() && result.scores.size() == scores.size(), "Oracle shape differs");
    for (size_t rank = 0; rank < ids.size(); ++rank)
        Require(result.labels[rank] == ids[rank] && std::isfinite(result.scores[rank]) && std::isfinite(scores[rank]) &&
                    result.scores[rank] >= 0 &&
                    std::abs(static_cast<double>(result.scores[rank]) - scores[rank]) <=
                        1e-6 + 2e-6 * std::abs(scores[rank]),
                "Oracle score/ranking differs at " + path + " rank=" + std::to_string(rank));
}

ascend::bm25::Index LoadIndex(const std::string& path)
{
    return ascend::bm25::Index(Read<int64_t>(path + "/index/term_offsets.bin"),
                               Read<int32_t>(path + "/index/posting_doc_ids.bin"),
                               Read<float>(path + "/index/posting_tf.bin"), Read<float>(path + "/index/doc_norm.bin"),
                               Read<float>(path + "/index/idf.bin"));
}

template <class T>
void SaveQualityResult(const std::string& path, const std::vector<T>& values)
{
    std::ofstream stream(path, std::ios::binary);
    stream.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
    stream.close();
    Require(static_cast<bool>(stream), "Cannot write quality output " + path);
}

void VerifyQuality(const std::string& path, Workload& workload, const std::string& output)
{
    RequireAcl(aclrtSetDevice(workload.config.deviceId), "select quality device");
    RequireAcl(aclrtGetCurrentContext(&workload.config.context), "get quality context");
    AscendIndexBm25 index(LoadIndex(path), workload.config);
    for (size_t slot = 0; slot < workload.queries.size(); ++slot)
    {
        Bm25SearchResult result;
        RequireSuccess(index, index.Search(workload.queries[slot], result));
        const std::string group = slot == 0 ? "/A" : "/B";
        CheckOracle(result, path + group);
        // Frozen device IDs use INT32. CheckOracle has verified the same IDs before narrowing.
        const std::vector<int32_t> ids(result.labels.begin(), result.labels.end());
        SaveQualityResult(output + group + "_ids.bin", ids);
        SaveQualityResult(output + group + "_scores.bin", result.scores);
    }
}

struct Sample
{
    int cycle, queryCase;
    double milliseconds;
};

void SaveReport(const std::string& path, const Workload& workload, int warmup, int repeats, double constructionMs,
                const std::vector<Sample>& samples)
{
    Require(!std::ifstream(path).good(), "Report already exists " + path);
    std::ofstream report(path);
    report << std::setprecision(17) << "{\"backend\":\"IndexSDK_BM25_OM\",\"device\":" << workload.config.deviceId
           << ",\"docs\":" << workload.documents << ",\"vocab_size\":" << workload.vocabulary
           << ",\"posting_count\":" << workload.postings << ",\"queries\":" << workload.config.queryCount
           << ",\"capacity_words\":" << workload.config.maxQueryWords << ",\"k\":" << workload.config.topK
           << ",\"warmup\":" << warmup << ",\"repeats\":" << repeats << ",\"cold_init_ms\":" << constructionMs
           << ",\"timer\":\"steady_clock around public Search through returned CPU scores and INT64 labels\""
              ",\"oracle_checked\":true,\"repeated_bits_checked\":true,\"samples\":[";
    for (size_t index = 0; index < samples.size(); ++index)
    {
        const auto& sample = samples[index];
        report << (index ? "," : "") << "{\"cycle\":" << sample.cycle << ",\"case\":\""
               << (sample.queryCase == 0 ? 'A' : 'B') << "\",\"call_wall_ms\":" << sample.milliseconds << "}";
    }
    report << "],\"summary\":{";
    for (int queryCase = 0; queryCase < 2; ++queryCase)
    {
        std::vector<double> latencies;
        for (const auto& sample : samples)
            if (sample.queryCase == queryCase) latencies.push_back(sample.milliseconds);
        std::sort(latencies.begin(), latencies.end());
        const auto count = latencies.size();
        const double median = (latencies[(count - 1) / 2] + latencies[count / 2]) / 2;
        const double p95 = latencies[(95 * count + 99) / 100 - 1];
        const double qps =
            1000.0 * workload.config.queryCount * count / std::accumulate(latencies.begin(), latencies.end(), 0.0);
        report << (queryCase ? "," : "") << "\"" << (queryCase == 0 ? 'A' : 'B') << "\":{\"median_batch_ms\":" << median
               << ",\"p95_batch_ms\":" << p95 << ",\"search_qps\":" << qps << "}";
        std::cout << (queryCase == 0 ? 'A' : 'B') << " median_batch_ms=" << median << " p95_batch_ms=" << p95
                  << " search_qps=" << qps << '\n';
    }
    report << "}}\n";
    report.close();
    Require(static_cast<bool>(report), "Cannot write report " + path);
}

void Benchmark(const std::string& path, Workload& workload, const std::string& report, int warmup, int repeats)
{
    RequireAcl(aclrtSetDevice(workload.config.deviceId), "select benchmark device");
    RequireAcl(aclrtGetCurrentContext(&workload.config.context), "get benchmark context");
    const auto sourceIndex = LoadIndex(path);
    std::vector<Sample> samples;
    samples.reserve(static_cast<size_t>(repeats) * 2);
    double constructionMs = 0;
    {
        const auto constructionStart = Clock::now();
        AscendIndexBm25 index(sourceIndex, workload.config);
        constructionMs = std::chrono::duration<double, std::milli>(Clock::now() - constructionStart).count();
        std::array<Bm25SearchResult, 2> reference;
        for (int queryCase = 0; queryCase < 2; ++queryCase)
        {
            RequireSuccess(index, index.Search(workload.queries[queryCase], reference[queryCase]));
            CheckOracle(reference[queryCase], path + (queryCase == 0 ? "/A" : "/B"));
        }
        for (int cycle = -warmup; cycle < repeats; ++cycle)
            for (int slot = 0; slot < 2; ++slot)
            {
                const int queryCase = slot ^ ((cycle + warmup) & 1);
                Bm25SearchResult result;
                const auto start = Clock::now();
                const auto status = index.Search(workload.queries[queryCase], result);
                const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                RequireSuccess(index, status);
                Require(elapsed > 0 && std::isfinite(elapsed), "Invalid Search timing sample");
                Require(result.labels == reference[queryCase].labels &&
                            result.scores.size() == reference[queryCase].scores.size() &&
                            std::memcmp(result.scores.data(), reference[queryCase].scores.data(),
                                        result.scores.size() * sizeof(float)) == 0,
                        "Alternating Search scores/ranking bits changed");
                if (cycle >= 0) samples.push_back({cycle, queryCase, elapsed});
            }
    }
    SaveReport(report, workload, warmup, repeats, constructionMs, samples);
}
}  // namespace

int main(int argc, char** argv)
{
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "Requires IEEE FP32");
    try
    {
        const uint16_t endian = 1;
        Require(*reinterpret_cast<const unsigned char*>(&endian) == 1, "Requires little-endian inputs");
        if (argc == 3 && std::string(argv[1]) == "--describe")
        {
            const Workload workload(argv[2]);
            std::cout << "--docs " << workload.documents << " --vocab-size " << workload.vocabulary
                      << " --posting-count " << workload.postings << " --query-count " << workload.config.queryCount
                      << " --max-query-words " << workload.config.maxQueryWords << " --top-k " << workload.config.topK
                      << '\n';
            return 0;
        }
        const bool quality = argc == 5 && std::string(argv[1]) == "--verify-quality";
        Require(argc == 6 || quality,
                "Usage: TestAscendIndexBm25Performance INPUT DEVICE REPORT_JSON WARMUP REPEATS\n"
                "       TestAscendIndexBm25Performance --describe INPUT\n"
                "       TestAscendIndexBm25Performance --verify-quality INPUT DEVICE OUTPUT_DIRECTORY");
        const std::string input = argv[quality ? 2 : 1];
        const int device = ParseNumber(argv[quality ? 3 : 2], 0, INT32_MAX);
        const int warmup = quality ? 0 : ParseNumber(argv[4], 1, 10000);
        const int repeats = quality ? 0 : ParseNumber(argv[5], 10, 100000);
        Require(quality || !std::ifstream(argv[3]).good(), "Report already exists");
        Workload workload(input);
        workload.config.deviceId = device;
        const auto initialized = aclInit(nullptr);
        Require(initialized == ACL_SUCCESS || initialized == ACL_ERROR_REPEAT_INITIALIZE, "aclInit failed");
        const bool ownsAcl = initialized == ACL_SUCCESS;
        try
        {
            if (quality)
            {
                VerifyQuality(input, workload, argv[4]);
            }
            else
            {
                Benchmark(input, workload, argv[3], warmup, repeats);
            }
            RequireAcl(aclrtResetDevice(device), "reset benchmark device");
        }
        catch (...)
        {
            if (ownsAcl) (void)aclFinalize();
            throw;
        }
        if (ownsAcl) RequireAcl(aclFinalize(), "finalize benchmark runtime");
        std::cout << (quality ? "PASS BM25 OM quality, oracle scores/ranking\n"
                              : "PASS BM25 OM performance, oracle scores/ranking and repeated bits\n");
        return 0;
    }
    catch (const faiss::ascend::Bm25Exception& error)
    {
        std::cerr << "BM25 SDK=" << error.GetCode() << " ACL=" << error.GetErrorInfo().aclCode << " " << error.what()
                  << '\n';
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
    }
    return 1;
}
