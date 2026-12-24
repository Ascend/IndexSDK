/*
 * This file is part of the IndexSDK project.
 * Copyright (c) 2026 Huawei Technologies Co.,Ltd.
 * Licensed under Mulan PSL v2. See the repository LICENSE for details.
 */

#include <faiss/ascend/AscendIndexBm25.h>
#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace
{
using faiss::ascend::AscendIndexBm25;
using faiss::ascend::Bm25Config;
using faiss::ascend::Bm25Document;
using faiss::ascend::Bm25FileCorpus;
using faiss::ascend::Bm25SearchResult;

constexpr char REJECTED_WORD[] = "zzqindexsdkrejectedbm25document";
constexpr std::array<size_t, 2> NOVEL_QUESTION_ROWS{0, 3};

void Require(bool condition, const std::string& message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

void RequireSuccess(const AscendIndexBm25& index, ascend::APP_ERROR status)
{
    if (status != ascend::APP_ERR_OK)
    {
        throw std::runtime_error(index.GetLastError().message.data());
    }
}

Bm25FileCorpus ReadCorpus(const std::string& directory)
{
    std::ifstream input(directory + ".ids");
    Bm25FileCorpus corpus;
    for (int64_t id; input >> id;)
    {
        corpus.documents.push_back({id, directory + '/' + std::to_string(id) + ".txt"});
    }
    Require(input.eof() && !input.bad() && !corpus.documents.empty(), "Could not read document IDs from " + directory);
    return corpus;
}

std::vector<Bm25Document> ReadDocuments(const Bm25FileCorpus& corpus)
{
    std::vector<Bm25Document> documents;
    for (const auto& document : corpus.documents)
    {
        std::ifstream input(document.path, std::ios::binary);
        Require(input.good(), "Cannot open " + document.path);
        std::string text(std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{});
        Require(!input.bad(), "Cannot read " + document.path);
        documents.push_back({document.id, std::move(text)});
    }
    return documents;
}

struct Fixture
{
    Bm25FileCorpus base;
    std::vector<Bm25Document> delta;
    std::vector<std::string> questions;
    std::array<int64_t, NOVEL_QUESTION_ROWS.size()> novelDocumentIds{};
};

Fixture ReadFixture(const std::string& directory)
{
    Fixture fixture;
    fixture.base = ReadCorpus(directory + "/base");
    fixture.delta = ReadDocuments(ReadCorpus(directory + "/delta"));
    std::ifstream questions(directory + "/questions.txt", std::ios::binary);
    for (std::string question; std::getline(questions, question);)
    {
        fixture.questions.push_back(std::move(question));
    }
    Require(questions.eof() && fixture.questions.size() == 4, "Expected four raw questions");
    std::ifstream expected(directory + "/novel_documents.txt");
    for (auto& id : fixture.novelDocumentIds)
    {
        Require(static_cast<bool>(expected >> id), "Missing expected document for a novel word");
    }
    return fixture;
}

void CheckResult(const Bm25SearchResult& actual, const Bm25SearchResult& expected, const std::string& step)
{
    Require(actual.labels == expected.labels && actual.scores.size() == expected.scores.size(),
            step + " differs in Top-K IDs, order, or result size");
    for (size_t i = 0; i < expected.scores.size(); ++i)
    {
        const float tolerance = 2e-6F * std::max(1.0F, std::abs(expected.scores[i]));
        Require(std::isfinite(actual.scores[i]) && std::isfinite(expected.scores[i]) &&
                    std::abs(actual.scores[i] - expected.scores[i]) <= tolerance,
                step + " differs in Top-K score at result " + std::to_string(i));
    }
}

Bm25SearchResult SearchQuestions(AscendIndexBm25& index, const Bm25Config& config,
                                 const std::vector<std::string>& questions, bm25search::Queries& encoded)
{
    Bm25SearchResult textResult;
    RequireSuccess(index, index.SearchText(questions, textResult));
    RequireSuccess(index, index.EncodeQueries(questions, encoded));
    Require(encoded.size() == questions.size(), "Unexpected encoded query count");
    auto padded = encoded;
    padded.resize(config.queryCount);
    Bm25SearchResult idResult;
    RequireSuccess(index, index.Search(padded, idResult));
    Require(textResult.labels.size() == questions.size() * config.topK &&
                textResult.scores.size() == textResult.labels.size() &&
                idResult.labels.size() == config.queryCount * config.topK &&
                idResult.scores.size() == idResult.labels.size(),
            "Unexpected raw or encoded query result shape");
    idResult.labels.resize(textResult.labels.size());
    idResult.scores.resize(textResult.scores.size());
    CheckResult(textResult, idResult, "SearchText vs Search");
    return textResult;
}

void WriteEncoded(const std::string& path, const bm25search::Queries& encoded)
{
    std::ofstream output(path);
    for (const auto& query : encoded)
    {
        output << query.size();
        for (const auto id : query)
        {
            output << ' ' << id;
        }
        output << '\n';
    }
    output.close();
    Require(output.good(), "Cannot save committed word IDs to " + path);
}

void CheckEncoded(const std::string& path, const bm25search::Queries& encoded)
{
    std::ifstream input(path);
    for (const auto& query : encoded)
    {
        size_t count = 0;
        Require(static_cast<bool>(input >> count) && count == query.size(), "Word count changed after restart");
        for (const auto id : query)
        {
            int32_t previousId = -1;
            Require(static_cast<bool>(input >> previousId) && previousId == id, "Word ID changed after restart");
        }
    }
}

void CheckRejectedBatch(AscendIndexBm25& index, const Bm25Config& config, const Fixture& fixture,
                        const std::vector<Bm25Document>& batch, const Bm25SearchResult& previous,
                        const bm25search::Queries& previousIds, const std::string& step)
{
    Require(index.Add(batch) != ascend::APP_ERR_OK, step + " succeeded");
    bm25search::Queries rejectedWord;
    RequireSuccess(index, index.EncodeQueries({REJECTED_WORD}, rejectedWord));
    Require(rejectedWord.size() == 1 && rejectedWord.front().empty(), step + " published a rejected word");
    bm25search::Queries ids;
    const auto result = SearchQuestions(index, config, fixture.questions, ids);
    Require(ids == previousIds, step + " changed the vocabulary");
    CheckResult(result, previous, step);
}

void CheckNovelWords(const Fixture& fixture, const Bm25Config& config, const Bm25SearchResult& result,
                     const bm25search::Queries& ids)
{
    for (size_t probe = 0; probe < NOVEL_QUESTION_ROWS.size(); ++probe)
    {
        const size_t row = NOVEL_QUESTION_ROWS[probe];
        const size_t firstHit = row * config.topK;
        Require(ids[row].size() == 1, "Novel word did not receive a word ID");
        Require(result.labels[firstHit] == fixture.novelDocumentIds[probe] && result.scores[firstHit] > 0,
                "A committed document did not rank first for its novel word");
    }
    Require(std::find(ids[1].begin(), ids[1].end(), ids.front().front()) != ids[1].end(),
            "The original SciFact question did not encode the novel word");
}

void WaitForSnapshot(const std::string& directory, uint64_t documentCount,
                     std::chrono::milliseconds interval = std::chrono::milliseconds(50))
{
    const auto snapshot = directory + "/snapshot." + std::to_string(documentCount) + ".bin";
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(2);
    while (!std::ifstream(snapshot, std::ios::binary).good())
    {
        Require(std::chrono::steady_clock::now() < deadline, "Timed out waiting for background compaction");
        std::this_thread::sleep_for(interval);
    }
}

void CheckAgainstFullBuild(const Fixture& fixture, const Bm25Config& config, const std::string& directory,
                           const Bm25SearchResult& actual, bool reopen)
{
    bm25search::Queries fullIds;
    Bm25SearchResult expected;
    if (reopen)
    {
        AscendIndexBm25 full(directory);
        expected = SearchQuestions(full, config, fixture.questions, fullIds);
    }
    else
    {
        auto documents = ReadDocuments(fixture.base);
        documents.insert(documents.end(), fixture.delta.begin(), fixture.delta.end());
        AscendIndexBm25 full(documents, directory, config);
        expected = SearchQuestions(full, config, fixture.questions, fullIds);
    }
    CheckNovelWords(fixture, config, expected, fullIds);
    CheckResult(actual, expected, "Incremental vs full build");
}

Bm25SearchResult Commit(const Fixture& fixture, const Bm25Config& config, const std::string& directory)
{
    const auto indexDirectory = directory + "/index";
    AscendIndexBm25 index(fixture.base, indexDirectory, config);
    bm25search::Queries beforeIds;
    const auto beforeResult = SearchQuestions(index, config, fixture.questions, beforeIds);
    for (const size_t row : NOVEL_QUESTION_ROWS)
    {
        Require(beforeIds[row].empty(), "A novel word was present in the base corpus");
    }

    const auto maxDeltaId =
        std::max_element(fixture.delta.begin(), fixture.delta.end(),
                         [](const Bm25Document& left, const Bm25Document& right) { return left.id < right.id; })
            ->id;
    const auto maxBaseId = std::max_element(fixture.base.documents.begin(), fixture.base.documents.end(),
                                            [](const auto& left, const auto& right) { return left.id < right.id; })
                               ->id;
    const auto maxId = std::max(maxDeltaId, maxBaseId);
    Require(maxId < std::numeric_limits<int64_t>::max(), "Fixture leaves no ID for a rejected candidate");
    const Bm25Document rejected{maxId + 1, REJECTED_WORD};
    const Bm25Document conflict{fixture.base.documents.front().id, REJECTED_WORD};
    CheckRejectedBatch(index, config, fixture, {rejected, conflict}, beforeResult, beforeIds, "Conflicting batch");
    auto overflow = fixture.delta;
    overflow.push_back(rejected);
    CheckRejectedBatch(index, config, fixture, overflow, beforeResult, beforeIds, "Over-capacity batch");

    RequireSuccess(index, index.Add(fixture.delta));
    bm25search::Queries afterIds;
    const auto after = SearchQuestions(index, config, fixture.questions, afterIds);
    CheckNovelWords(fixture, config, after, afterIds);
    Require(afterIds[2] == beforeIds[2] && !afterIds[2].empty(), "An existing word ID changed during Add");
    RequireSuccess(index, index.Add(fixture.delta));
    bm25search::Queries retryIds;
    const auto retry = SearchQuestions(index, config, fixture.questions, retryIds);
    Require(retryIds == afterIds, "An idempotent Add changed the vocabulary");
    CheckResult(retry, after, "Idempotent Add");
    WriteEncoded(directory + "/word_ids.txt", afterIds);
    if (config.compactionThreshold != 0)
    {
        WaitForSnapshot(indexDirectory, config.maxDocuments);
        bm25search::Queries compactedIds;
        const auto compacted = SearchQuestions(index, config, fixture.questions, compactedIds);
        Require(compactedIds == afterIds, "Compaction changed word IDs");
        CheckResult(compacted, after, "Background compaction");
    }
    return after;
}

Bm25SearchResult Reopen(const Fixture& fixture, const Bm25Config& config, const std::string& directory)
{
    AscendIndexBm25 index(directory + "/index");
    bm25search::Queries ids;
    const auto recovered = SearchQuestions(index, config, fixture.questions, ids);
    CheckNovelWords(fixture, config, recovered, ids);
    CheckEncoded(directory + "/word_ids.txt", ids);
    RequireSuccess(index, index.Add(fixture.delta));
    bm25search::Queries retryIds;
    CheckResult(SearchQuestions(index, config, fixture.questions, retryIds), recovered, "Add retry after restart");
    Require(retryIds == ids, "An Add retry after restart changed the vocabulary");
    return recovered;
}

class AclDevice
{
   public:
    explicit AclDevice(int device) : device_(device)
    {
        const auto init = aclInit(nullptr);
        Require(init == ACL_SUCCESS || init == ACL_ERROR_REPEAT_INITIALIZE, "aclInit failed");
        ownsAcl_ = init == ACL_SUCCESS;
        if (aclrtSetDevice(device_) != ACL_SUCCESS)
        {
            if (ownsAcl_)
            {
                (void)aclFinalize();
            }
            throw std::runtime_error("aclrtSetDevice failed");
        }
    }

    ~AclDevice()
    {
        (void)aclrtResetDevice(device_);
        if (ownsAcl_)
        {
            (void)aclFinalize();
        }
    }

   private:
    int device_;
    bool ownsAcl_ = false;
};

Bm25Config MakeConfig(const Fixture& fixture, int deviceId)
{
    Bm25Config config;
    config.deviceId = deviceId;
    config.queryCount = 5;
    config.topK = 5;
    config.maxQueryWords = 128;
    config.maxDocuments = fixture.base.documents.size() + fixture.delta.size();
    config.maxVocabulary = 16384;
    config.maxPostings = 65536;
    config.compactionThreshold = 0;
    Require(aclrtGetCurrentContext(&config.context) == ACL_SUCCESS && config.context != nullptr,
            "Could not obtain the active ACL context");
    return config;
}

void Run(const std::string& phase, int deviceId, const std::string& fixtureDirectory, const std::string& directory)
{
    const auto fixture = ReadFixture(fixtureDirectory);
    AclDevice device(deviceId);
    auto config = MakeConfig(fixture, deviceId);
    config.compactionThreshold = phase == "compact" ? fixture.delta.size() : 0;
    const bool reopen = phase == "restore";
    const auto result = reopen ? Reopen(fixture, config, directory) : Commit(fixture, config, directory);
    config.compactionThreshold = 0;
    CheckAgainstFullBuild(fixture, config, directory + "/reference", result, reopen);
    std::cout << "PASS " << phase << " question=" << fixture.questions.front() << " document=" << result.labels.front()
              << " score=" << result.scores.front() << '\n';
}

using Clock = std::chrono::steady_clock;

struct Measurements
{
    std::ostream& csv;
    int round;

    void Write(const char* metric, Clock::time_point begin, Clock::time_point end) const
    {
        if (round != 0)
        {
            csv << round << ',' << metric << ',' << std::chrono::duration<double, std::milli>(end - begin).count()
                << '\n';
        }
    }
};

Bm25SearchResult QueryText(AscendIndexBm25& index, const Fixture& fixture)
{
    Bm25SearchResult result;
    RequireSuccess(index, index.SearchText(fixture.questions, result));
    return result;
}

Bm25SearchResult TimeIncrementalBuild(const Fixture& fixture, const std::vector<Bm25Document>& base,
                                      const Bm25Config& config, const std::string& directory,
                                      const Measurements& measurements)
{
    const auto start = Clock::now();
    AscendIndexBm25 index(base, directory, config);
    const auto addStart = Clock::now();
    RequireSuccess(index, index.Add(fixture.delta));
    const auto addEnd = Clock::now();
    const auto result = QueryText(index, fixture);
    const auto queryEnd = Clock::now();

    bm25search::Queries words;
    const auto encodeStart = Clock::now();
    RequireSuccess(index, index.EncodeQueries(fixture.questions, words));
    const auto encodeEnd = Clock::now();
    CheckNovelWords(fixture, config, result, words);
    words.resize(config.queryCount);
    Bm25SearchResult encodedResult;
    const auto searchStart = Clock::now();
    RequireSuccess(index, index.Search(words, encodedResult));
    const auto searchEnd = Clock::now();
    Require(encodedResult.labels.size() == config.queryCount * config.topK &&
                encodedResult.scores.size() == encodedResult.labels.size(),
            "Unexpected result shape in timed Search");
    encodedResult.labels.resize(result.labels.size());
    encodedResult.scores.resize(result.scores.size());
    CheckResult(encodedResult, result, "Timed Search vs SearchText");

    measurements.Write("base_build", start, addStart);
    measurements.Write("add", addStart, addEnd);
    measurements.Write("incremental_first_text_query", addEnd, queryEnd);
    measurements.Write("incremental_update_to_query", addStart, queryEnd);
    measurements.Write("incremental_from_empty_to_query", start, queryEnd);
    measurements.Write("encode_queries", encodeStart, encodeEnd);
    measurements.Write("search_ids", searchStart, searchEnd);
    return result;
}

Bm25SearchResult TimeFullBuild(const Fixture& fixture, const std::vector<Bm25Document>& documents,
                               const Bm25Config& config, const std::string& directory, const Measurements& measurements)
{
    const auto start = Clock::now();
    AscendIndexBm25 index(documents, directory, config);
    const auto built = Clock::now();
    const auto result = QueryText(index, fixture);
    const auto queried = Clock::now();
    measurements.Write("full_build", start, built);
    measurements.Write("full_first_text_query", built, queried);
    measurements.Write("full_rebuild_to_query", start, queried);
    return result;
}

void TimeReopen(const Fixture& fixture, const std::string& directory, const Bm25SearchResult& expected,
                const Measurements& measurements, const char* openMetric, const char* queryMetric)
{
    const auto start = Clock::now();
    AscendIndexBm25 index(directory);
    const auto opened = Clock::now();
    const auto result = QueryText(index, fixture);
    const auto queried = Clock::now();
    CheckResult(result, expected, "Timed reopen");
    measurements.Write(openMetric, start, opened);
    measurements.Write(queryMetric, opened, queried);
}

void TimeCompaction(const Fixture& fixture, const std::vector<Bm25Document>& base, Bm25Config config,
                    const std::string& directory, const Bm25SearchResult& expected, const Measurements& measurements)
{
    config.compactionThreshold = fixture.delta.size();
    {
        AscendIndexBm25 index(base, directory, config);
        const auto start = Clock::now();
        RequireSuccess(index, index.Add(fixture.delta));
        const auto addEnd = Clock::now();
        WaitForSnapshot(directory, config.maxDocuments, std::chrono::milliseconds(1));
        const auto snapshotObserved = Clock::now();
        const auto result = QueryText(index, fixture);
        const auto queried = Clock::now();
        CheckResult(result, expected, "Timed compaction");
        measurements.Write("add_with_compaction", start, addEnd);
        measurements.Write("compaction_wait_after_add", addEnd, snapshotObserved);
        measurements.Write("compaction_first_text_query", snapshotObserved, queried);
        measurements.Write("compaction_update_to_query", start, queried);
    }
    TimeReopen(fixture, directory, expected, measurements, "restore_compacted", "restore_compacted_first_text_query");
}

void RunTiming(int deviceId, const std::string& fixtureDirectory, const std::string& directory, int rounds)
{
    const auto fixture = ReadFixture(fixtureDirectory);
    const auto base = ReadDocuments(fixture.base);
    auto allDocuments = base;
    allDocuments.insert(allDocuments.end(), fixture.delta.begin(), fixture.delta.end());
    AclDevice device(deviceId);
    const auto config = MakeConfig(fixture, deviceId);

    std::ofstream csv(directory + "/samples.csv");
    Require(csv.good(), "Cannot open timing samples.csv");
    csv.imbue(std::locale::classic());
    csv << "round,metric,milliseconds\n" << std::setprecision(12);
    for (int round = 0; round <= rounds; ++round)
    {
        const Measurements measurements{csv, round};
        const auto sample = directory + "/round-" + std::to_string(round);
        Bm25SearchResult incremental, full;
        const auto update = [&]
        { incremental = TimeIncrementalBuild(fixture, base, config, sample + "/incremental", measurements); };
        const auto rebuild = [&]
        { full = TimeFullBuild(fixture, allDocuments, config, sample + "/full", measurements); };
        if (round % 2 == 0)
        {
            rebuild();
            update();
        }
        else
        {
            update();
            rebuild();
        }
        CheckResult(incremental, full, "Timed increment vs full build");
        TimeReopen(fixture, sample + "/incremental", full, measurements, "restore_journal",
                   "restore_journal_first_text_query");
        TimeCompaction(fixture, base, config, sample + "/compact", full, measurements);
        csv.flush();
        Require(csv.good(), "Cannot write timing samples.csv");
    }
}

void CheckOpenFails(const std::string& directory)
{
    try
    {
        AscendIndexBm25 duplicate(directory);
    }
    catch (const faiss::ascend::Bm25Exception&)
    {
        return;
    }
    throw std::runtime_error("A second BM25 object acquired the live index directory");
}

void CheckDeltaBoundaries(Bm25Config config, const std::string& directory)
{
    config.queryCount = 1;
    config.topK = 16;
    Require(aclrtGetCurrentContext(&config.context) == ACL_SUCCESS && config.context, "Missing ACL context");
    std::vector<Bm25Document> docs;
    for (int i = 0; i < 32; ++i) docs.push_back({i + 1, "base common"});
    const auto path = directory + "/tail-index";
    const auto verify = [&](AscendIndexBm25& index, AscendIndexBm25& reference)
    {
        for (const std::string query : {"base", "tail32", "tail159", "tail160", "tail287", "tail288", "common common",
                                        "tail160 base", "notpresent"})
        {
            Bm25SearchResult actual, expected;
            RequireSuccess(index, index.SearchText({query}, actual));
            RequireSuccess(reference, reference.SearchText({query}, expected));
            CheckResult(actual, expected, "Tail check " + query);
        }
    };
    {
        AscendIndexBm25 index(docs, path, config);
        for (size_t count : {127, 1, 1, 127, 1})
        {
            const auto begin = docs.size();
            for (size_t id = begin; id < begin + count; ++id)
                docs.push_back({static_cast<int64_t>(id + 1), "common tail" + std::to_string(id)});
            const std::vector<Bm25Document> delta(docs.begin() + begin, docs.end());
            RequireSuccess(index, index.Add(delta));
            AscendIndexBm25 reference(docs, directory + "/tail-ref-" + std::to_string(docs.size()), config);
            verify(index, reference);
        }
    }
    AscendIndexBm25 reopened(path, config);
    AscendIndexBm25 reference(docs, directory + "/tail-ref-final", config);
    verify(reopened, reference);
    std::cout << "PASS tail boundaries 127/128/129/256/257 and journal replay\n";
}

void RunEdgeChecks(int deviceId, const std::string& directory)
{
    AclDevice device(deviceId);
    Bm25Config config;
    config.deviceId = deviceId;
    config.queryCount = 2;
    config.topK = 2;
    config.compactionThreshold = 0;
    const auto* mode = std::getenv("MX_INDEX_BM25_MANAGED_PRECOMPUTE");
    if (mode && std::string(mode) == "2") CheckDeltaBoundaries(config, directory);
    const std::vector<std::string> questions{"raptor", "zzqmissingterm"};
    const std::vector<Bm25Document> base{{190, "oak oak birch"}, {171, "oak elm"}};
    const std::vector<Bm25Document> first{{50, "raptor oak"}};
    const std::vector<Bm25Document> blank{{7, "!!!"}};
    const std::vector<Bm25Document> last{{77, "raptor falcon"}};
    const auto indexDirectory = directory + "/index";
    const auto fifo = directory + "/not-a-document";
    Require(mkfifo(fifo.c_str(), 0600) == 0, "Cannot create the test FIFO");
    try
    {
        AscendIndexBm25 invalid(Bm25FileCorpus{{{1, fifo}}}, directory + "/invalid-input", config);
        throw std::runtime_error("Accepted a FIFO as an uploaded document");
    }
    catch (const faiss::ascend::Bm25Exception& error)
    {
        Require(error.GetCode() == ascend::APP_ERR_INVALID_PARAM, "Wrong error for a nonregular document");
    }
    const auto cappedDirectory = directory + "/capped";
    auto cappedConfig = config;
    cappedConfig.maxDocuments = base.size();
    {
        AscendIndexBm25 creation(base, cappedDirectory, cappedConfig);
    }
    {
        ++cappedConfig.maxDocuments;
        AscendIndexBm25 override(cappedDirectory, cappedConfig);
        Require(override.Add(first) != ascend::APP_ERR_OK, "Accepted a batch the snapshot could not recover");
    }
    {
        AscendIndexBm25 reopen(cappedDirectory);
        Bm25SearchResult result;
        RequireSuccess(reopen, reopen.SearchText(questions, result));
        Require(result.scores[0] == 0, "Rejected batch became visible after reopening");
    }
    {
        AscendIndexBm25 index(base, indexDirectory, config);
        CheckOpenFails(indexDirectory);
        Bm25SearchResult before, after;
        RequireSuccess(index, index.SearchText(questions, before));

        const auto batch = indexDirectory + "/batch.2.bin";
        std::ofstream collision(batch, std::ios::binary);
        collision << "test collision\n";
        collision.close();
        Require(collision.good(), "Could not create the test journal collision");
        Require(index.Add(first) != ascend::APP_ERR_OK, "Batch with a journal collision was committed");
        bm25search::Queries words;
        RequireSuccess(index, index.EncodeQueries({questions.front()}, words));
        Require(words.size() == 1 && words[0].empty(), "Failed journal publication exposed a new word");
        RequireSuccess(index, index.SearchText(questions, after));
        CheckResult(after, before, "Failed journal publication");
        Require(std::remove(batch.c_str()) == 0, "Could not remove the test journal collision");

        RequireSuccess(index, index.Add(first));
        RequireSuccess(index, index.SearchText(questions, after));
        Require(after.labels.size() == 4 && after.scores.size() == 4 && after.labels[2] == base[0].id &&
                    after.labels[3] == base[1].id && after.scores[2] == 0.0F && after.scores[3] == 0.0F,
                "Incorrect zero-score candidates after adding one document");
        Require(after.labels[0] == first[0].id && after.scores[0] > 0, "One-document batch was not searchable");
        std::vector<int64_t> candidates(80, base[0].id);
        candidates[37] = candidates.back() = first[0].id;
        std::vector<float> scores;
        RequireSuccess(index, index.ScoreTextByIds(questions.front(), candidates, scores));
        Require(scores.size() == 80 && scores[0] == 0 && scores[37] == after.scores[0] && scores.back() == scores[37],
                "Candidate scores differ from managed ranking");
        const auto previous = scores;
        Require(index.ScoreTextByIds("", {-1}, scores) != ascend::APP_ERR_OK && scores == previous,
                "Unknown candidate replaced output");
        RequireSuccess(index, index.ScoreTextByIds("", candidates, scores));
        Require(scores == std::vector<float>(80, 0), "Empty query must score zero");
        RequireSuccess(index, index.ScoreTextByIds(questions.front(), {}, scores));
        Require(scores.empty(), "Expected empty scores for an empty candidate set");
        RequireSuccess(index, index.Add(blank));
        RequireSuccess(index, index.Add(last));
        RequireSuccess(index, index.Add(first));
    }

    config.topK = 5;
    AscendIndexBm25 recovered(indexDirectory, config);
    auto allDocuments = base;
    allDocuments.insert(allDocuments.end(), first.begin(), first.end());
    allDocuments.insert(allDocuments.end(), blank.begin(), blank.end());
    allDocuments.insert(allDocuments.end(), last.begin(), last.end());
    AscendIndexBm25 full(allDocuments, directory + "/reference", config);
    bm25search::Queries recoveredWords, fullWords;
    const auto actual = SearchQuestions(recovered, config, questions, recoveredWords);
    const auto expected = SearchQuestions(full, config, questions, fullWords);
    Require(recoveredWords == fullWords, "Word IDs differ after restoring multiple batches");
    CheckResult(actual, expected, "Restore multiple short batches with larger topK");
    const std::vector<int64_t> ingestionOrder{190, 171, 50, 7, 77};
    Require(std::equal(ingestionOrder.begin(), ingestionOrder.end(), actual.labels.begin() + config.topK),
            "Unknown-word query did not preserve zero-score tie order");
    std::cout << "PASS edge candidate_scores_80 multi_batch short_delta blank_delta journal_rollback directory_lock "
                 "topk_override "
                 "durable_capacity regular_files\n";
}

void CheckCorpusQueries(AscendIndexBm25& incremental, AscendIndexBm25& full, const Bm25Config& config,
                        const std::string& fixtureDirectory)
{
    std::ifstream source(fixtureDirectory + "/questions.txt", std::ios::binary);
    Require(source.good(), "Could not open the SciFact test questions");
    size_t checked = 0;
    std::vector<std::string> queries;
    while (source.peek() != std::char_traits<char>::eof())
    {
        queries.clear();
        for (std::string question; queries.size() < config.queryCount && std::getline(source, question);)
        {
            queries.push_back(std::move(question));
        }
        bm25search::Queries incrementalWords, fullWords;
        const auto actual = SearchQuestions(incremental, config, queries, incrementalWords);
        const auto expected = SearchQuestions(full, config, queries, fullWords);
        Require(incrementalWords == fullWords, "Word IDs differ from full SciFact build");
        CheckResult(actual, expected, "Full SciFact query batch beginning at " + std::to_string(checked));
        checked += queries.size();
    }
    Require(source.eof() && !source.bad() && checked == 300, "Expected all 300 SciFact test questions");
}

void RunFullCorpus(int deviceId, const std::string& fixtureDirectory, const std::string& directory, bool reopen)
{
    AclDevice device(deviceId);
    Bm25Config config;
    config.deviceId = deviceId;
    config.queryCount = 8;
    config.maxQueryWords = 512;
    config.compactionThreshold = 0;
    const auto indexDirectory = directory + "/index";
    const auto referenceDirectory = directory + "/reference";
    if (reopen)
    {
        AscendIndexBm25 incremental(indexDirectory);
        AscendIndexBm25 full(referenceDirectory);
        CheckCorpusQueries(incremental, full, config, fixtureDirectory);
    }
    else
    {
        auto base = ReadCorpus(fixtureDirectory + "/base");
        const auto deltaFiles = ReadCorpus(fixtureDirectory + "/delta");
        const auto delta = ReadDocuments(deltaFiles);
        Require(base.documents.size() == 4096 && delta.size() == 1087, "Expected the full 5,183-document corpus");
        AscendIndexBm25 incremental(base, indexDirectory, config);
        const auto begin = delta.begin();
        const auto midpoint = begin + delta.size() / 2;
        RequireSuccess(incremental, incremental.Add(std::vector<Bm25Document>(begin, begin + 1)));
        RequireSuccess(incremental, incremental.Add(std::vector<Bm25Document>(begin + 1, midpoint)));
        RequireSuccess(incremental, incremental.Add(std::vector<Bm25Document>(midpoint, delta.end())));
        base.documents.insert(base.documents.end(), deltaFiles.documents.begin(), deltaFiles.documents.end());
        AscendIndexBm25 full(base, referenceDirectory, config);
        CheckCorpusQueries(incremental, full, config, fixtureDirectory);
    }
    std::cout << "PASS " << (reopen ? "full-restore" : "full-commit") << " documents=5183 questions=300 top_k=10\n";
}
}  // namespace

int main(int argc, char** argv)
{
    if (argc != 5 && argc != 6)
    {
        std::cerr << "Usage: " << argv[0]
                  << " <commit|compact|restore|timing|edge|full-commit|full-restore>"
                     " <device_id> <fixture_dir> <work_dir> [timing_rounds]\n";
        return 2;
    }
    try
    {
        const std::string phase = argv[1];
        const bool timing = phase == "timing";
        Require(argc == (timing ? 6 : 5), "Invalid argument count");
        const std::string deviceArgument = argv[2];
        size_t characters = 0;
        const int device = std::stoi(deviceArgument, &characters);
        Require(characters == deviceArgument.size() && device >= 0, "Invalid device ID");
        if (timing)
        {
            const std::string roundsArgument = argv[5];
            const int rounds = std::stoi(roundsArgument, &characters);
            Require(characters == roundsArgument.size() && rounds >= 1 && rounds <= 100,
                    "Expected 1..100 timing rounds");
            RunTiming(device, argv[3], argv[4], rounds);
        }
        else if (phase == "edge")
        {
            RunEdgeChecks(device, argv[4]);
        }
        else if (phase == "full-commit" || phase == "full-restore")
        {
            RunFullCorpus(device, argv[3], argv[4], phase == "full-restore");
        }
        else
        {
            Require(phase == "commit" || phase == "compact" || phase == "restore", "Invalid acceptance phase");
            Run(phase, device, argv[3], argv[4]);
        }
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
