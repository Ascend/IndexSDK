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

#ifndef ASCEND_BM25_SEARCH_PLAN_H
#define ASCEND_BM25_SEARCH_PLAN_H
// Compute the leaf layout, merge levels and memory bounds before allocating device memory.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "ascendhost/include/impl/Bm25Error.h"
namespace bm25large
{
constexpr double BM25_K1 = 1.2;
constexpr float TF_SCALE = static_cast<float>(BM25_K1 + 1);
// The OM generator knows only M. Bound additional device memory by 16 bytes/posting and 256 MiB.
inline uint64_t DenseCapacity(uint64_t postings)
{
    return std::min<uint64_t>(std::min<uint64_t>(postings * 4, 1ULL << 26), INT32_MAX - postings);
}

// Bound temporary host storage while converting the immutable TF prefix into scores.
// Index construction already validated the CSR offsets, document IDs and parameters.
template <typename Source, typename Upload>
void UploadContributions(const Source& index, Upload upload)
{
    constexpr size_t chunk = 1U << 20;
    std::vector<float> buffer(std::min(chunk, index.tf.size()));
    size_t term = 0;
    for (size_t base = 0; base < index.tf.size(); base += chunk)
    {
        const size_t n = std::min(chunk, index.tf.size() - base);
        for (size_t i = 0; i < n; ++i)
        {
            const size_t pos = base + i;
            while (static_cast<size_t>(index.offsets[term + 1]) <= pos) ++term;
            const float tf = index.tf[pos];
            buffer[i] = ((tf * TF_SCALE) * index.idf[term]) / (tf + index.norm[index.docs[pos]]);
        }
        upload(base, buffer.data(), n);
    }
}

// Immutable OM indexes and complete Managed snapshots share this layout. Directory low words are unchanged CSR
// boundaries. A nonzero high word selects a one-based FP32 row in the TF suffix.
template <typename Source>
std::vector<float> DenseRows(const Source& index, std::vector<int64_t>& directory, size_t leaves, size_t width,
                             size_t capacity, bool frequencies = false)
{
    const size_t slots = capacity / width;
    if (!slots) return {};
    const size_t minimum = (width + 15) / 16;
    std::vector<size_t> histogram(width + 1);
    const auto visit = [&](auto fn)
    {
        for (size_t term = 0; term < index.idf.size(); ++term)
        {
            if (static_cast<size_t>(index.offsets[term + 1] - index.offsets[term]) < minimum) continue;
            for (size_t leaf = 0; leaf < leaves; ++leaf)
            {
                const size_t entry = term * (leaves + 1) + leaf;
                const size_t begin = directory[entry], end = directory[entry + 1];
                if (end - begin >= minimum) fn(term, leaf, entry, begin, end);
            }
        }
    };
    visit([&](size_t, size_t, size_t, size_t lo, size_t hi) { ++histogram[hi - lo]; });
    size_t cutoff = width, selected = 0;
    for (; cutoff > minimum && histogram[cutoff] < slots - selected; --cutoff) selected += histogram[cutoff];
    size_t ties = std::min(slots - selected, histogram[cutoff]);
    std::vector<float> rows((selected + ties) * width, 0.0F);
    size_t used = 0;
    visit(
        [&](size_t term, size_t leaf, size_t entry, size_t begin, size_t end)
        {
            if (end - begin < cutoff || (end - begin == cutoff && !ties)) return;
            if (end - begin == cutoff) --ties;
            float* row = rows.data() + used * width;
            for (size_t i = begin; i < end; ++i)
            {
                const size_t doc = index.docs[i];
                const float tf = index.tf[i];
                const float score = frequencies ? tf : ((tf * TF_SCALE) * index.idf[term]) / (tf + index.norm[doc]);
                if (!frequencies && !std::isfinite(score))
                {
                    std::fill_n(row, width, 0.0F);
                    return;  // Keep the original checked scoring path on overflow.
                }
                row[doc - leaf * width] = score;
            }
            directory[entry] |= static_cast<int64_t>(++used) << 32;
        });
    rows.resize(used * width);
    return rows;
}

constexpr uint64_t DOCUMENTS_PER_LEAF = 8192, MERGE_FAN_IN = 32, MAX_LEAF_COUNT = 65536,
                   INT32_DIMENSION_LIMIT = 2147483647;
constexpr uint64_t MAX_QUERY_COUNT = 10000;
constexpr uint64_t MAX_QUERY_WORD_CAPACITY = 16777216;
// Keep in sync with kTerms in bm25_fused_score_top_k_layout.h.
constexpr uint32_t MAX_QUERY_WORDS_PER_QUERY = 64;
constexpr uint64_t MAX_TOP_K = 32;
inline void CheckPlanArgument(bool condition, const char* errorMessage)
{
    if (!condition) throw ascend::bm25::InvalidArgument(errorMessage);
}
inline uint64_t CheckedAdd(uint64_t left, uint64_t right)
{
    CheckPlanArgument(left <= UINT64_MAX - right, "Plan addition overflow");
    return left + right;
}
inline uint64_t CheckedMultiply(uint64_t left, uint64_t right)
{
    CheckPlanArgument(!right || left <= UINT64_MAX / right, "Plan product overflow");
    return left * right;
}
inline uint64_t AlignTo32Bytes(uint64_t byteCount) { return CheckedMultiply(CheckedAdd(byteCount, 31) / 32, 32); }
struct QueryPacketSizes
{
    size_t wordOffsetBytes, inputBytes, idOffsetBytes, outputBytes;
};
inline QueryPacketSizes CalculateQueryPacketSizes(uint64_t queryCount, uint64_t wordCapacity, uint64_t topK,
                                                  const char* invalidCapacityMessage)
{
    CheckPlanArgument(queryCount >= 1 && queryCount <= MAX_QUERY_COUNT && wordCapacity <= MAX_QUERY_WORD_CAPACITY &&
                          topK >= 1 && topK <= MAX_TOP_K,
                      invalidCapacityMessage);
    const auto wordOffsetBytes = AlignTo32Bytes(CheckedMultiply(CheckedAdd(queryCount, 1), sizeof(int64_t)));
    const auto wordBytes = CheckedMultiply(std::max<uint64_t>(1, wordCapacity), sizeof(int32_t));
    const auto inputBytes = AlignTo32Bytes(CheckedAdd(wordOffsetBytes, wordBytes));
    const auto resultCount = CheckedMultiply(queryCount, topK);
    const auto idOffsetBytes = AlignTo32Bytes(CheckedMultiply(resultCount, sizeof(float)));
    const auto outputBytes = AlignTo32Bytes(CheckedAdd(idOffsetBytes, CheckedMultiply(resultCount, sizeof(int32_t))));
    CheckPlanArgument(
        inputBytes <= std::numeric_limits<size_t>::max() && outputBytes <= std::numeric_limits<size_t>::max(),
        "Packet size overflow");
    return {static_cast<size_t>(wordOffsetBytes), static_cast<size_t>(inputBytes), static_cast<size_t>(idOffsetBytes),
            static_cast<size_t>(outputBytes)};
}
// Merge deltas at block boundaries, bounding both documents and postings without rebuilding the base.
inline size_t DeltaStart(const std::vector<size_t>& ends, const std::vector<size_t>& postings, size_t documents,
                         size_t addedPostings)
{
    constexpr size_t block = 128, maxDocs = 4096, maxPostings = 131072;
    size_t keep = ends.size();
    if (keep <= 1 || addedPostings > maxPostings) return keep;
    size_t remaining = maxPostings - addedPostings;
    if (documents - ends[keep - 2] <= block && postings.back() <= remaining)
    {
        --keep;
        remaining -= postings.back();
    }
    // Do not repeatedly copy a large delta on every single-document Add.
    if (documents - ends[keep - 1] < block) return keep;
    while (keep > 1 && documents - ends[keep - 2] <= maxDocs && postings[keep - 1] <= remaining)
    {
        remaining -= postings[keep - 1];
        --keep;
    }
    return keep;
}

// No negative BM25 scores. A suffix with no postings for any requested
// term can only add zeros, which lose ties to earlier document positions.
struct DeltaTerms
{
    static constexpr size_t limit = 4096;
    std::vector<int32_t> terms;
    bool complete = false;

    void Capture(const std::vector<int64_t>& offsets)
    {
        if (offsets.empty() || static_cast<size_t>(offsets.back()) > limit) return;
        for (size_t term = 0; term + 1 < offsets.size(); ++term)
            if (offsets[term] != offsets[term + 1]) terms.push_back(static_cast<int32_t>(term));
        complete = true;
    }

    bool MayMatch(const std::vector<std::vector<int32_t>>& queries) const
    {
        if (!complete) return true;
        for (const auto& query : queries)
            for (auto term : query)
                if (std::binary_search(terms.begin(), terms.end(), term)) return true;
        return false;
    }
};

struct Plan
{
    uint64_t documentCount, paddedDocumentCount, leafCount, queryCount, topK, vocabSize, postingCount, inputBytes,
        outputBytes, indexBytes, candidateBytes = 0, plannedDeviceBytes;
    std::vector<uint64_t> levelListCounts;
    Plan(uint64_t documentCount, uint64_t vocabSize, uint64_t postingCount, uint64_t queryCount, uint64_t topK,
         uint64_t queryWordCapacity, uint64_t smallIndexShards = 1, bool boundedManaged = false,
         bool compactWidth = false)
        : documentCount(documentCount),
          queryCount(queryCount),
          topK(topK),
          vocabSize(vocabSize),
          postingCount(postingCount)
    {
        constexpr const char* invalidDimensions = "Unsupported index/query/K dimensions";
        CheckPlanArgument(documentCount >= topK && documentCount <= INT32_DIMENSION_LIMIT && vocabSize >= 1 &&
                              vocabSize < INT32_DIMENSION_LIMIT && postingCount >= 1 &&
                              postingCount <= INT32_DIMENSION_LIMIT,
                          invalidDimensions);
        const auto packetSizes = CalculateQueryPacketSizes(queryCount, queryWordCapacity, topK, invalidDimensions);
        inputBytes = packetSizes.inputBytes;
        outputBytes = packetSizes.outputBytes;
        leafCount = CheckedAdd(documentCount, DOCUMENTS_PER_LEAF - 1) / DOCUMENTS_PER_LEAF;
        paddedDocumentCount = CheckedMultiply(leafCount, DOCUMENTS_PER_LEAF);
        // Optional OM split: keep every leaf 32-byte aligned and large enough for K zero-score hits.
        CheckPlanArgument(smallIndexShards >= 1 && smallIndexShards <= 8, "Invalid small index shard count");
        uint64_t requested = leafCount == 1 ? smallIndexShards : leafCount;
        if (boundedManaged && queryCount == 1 && leafCount < MERGE_FAN_IN)
        {
            // Target one eighth of the kernel's maximum document range per task.
            // Never add a merge level or more than 16 MiB of directory entries per section.
            constexpr uint64_t target = DOCUMENTS_PER_LEAF / 8;
            constexpr uint64_t extraDirectoryBytes = 16ULL << 20;
            const auto extra = extraDirectoryBytes / (sizeof(int64_t) * vocabSize);
            const auto desired = std::max(smallIndexShards, (documentCount + target - 1) / target);
            requested = std::min({desired, MERGE_FAN_IN, leafCount + extra});
        }
        // A2 batches and short deltas can use an aligned span even without extra shards.
        // This leaves the task count and directory budget unchanged.
        if (requested > leafCount || compactWidth)
        {
            leafCount = requested;
            const auto width = std::max(topK, (documentCount + leafCount - 1) / leafCount);
            paddedDocumentCount = leafCount * ((width + 7) / 8 * 8);
        }
        CheckPlanArgument(leafCount <= MAX_LEAF_COUNT && paddedDocumentCount <= INT32_DIMENSION_LIMIT &&
                              queryCount <= INT32_DIMENSION_LIMIT / paddedDocumentCount,
                          "Padded index/Q*N exceeds explicit INT32 contract");
        levelListCounts.push_back(leafCount);
        do
        {
            levelListCounts.push_back(CheckedAdd(levelListCounts.back(), MERGE_FAN_IN - 1) / MERGE_FAN_IN);
        } while (levelListCounts.back() > 1);
        indexBytes = CheckedAdd(
            CheckedAdd(CheckedMultiply(postingCount, 8), CheckedMultiply(paddedDocumentCount, 4)),
            CheckedAdd(CheckedMultiply(vocabSize, 4), CheckedMultiply(CheckedMultiply(vocabSize, leafCount + 1), 8)));
        for (auto levelListCount : levelListCounts)
            candidateBytes = CheckedAdd(
                candidateBytes, CheckedMultiply(CheckedMultiply(CheckedMultiply(queryCount, levelListCount), topK), 8));
        // Five index arenas, score/id pair per tree level, input/output/placeholder arenas.
        plannedDeviceBytes =
            CheckedAdd(CheckedAdd(indexBytes, candidateBytes),
                       CheckedAdd(CheckedAdd(inputBytes, outputBytes),
                                  CheckedAdd(4, CheckedMultiply(8 + 2 * levelListCounts.size(), 128))));
    }
};
}  // namespace bm25large

namespace bm25plan
{
// Within each physical leaf the original positions are strictly increasing.
// Stable counting scatter keeps posting frequencies paired with their documents.
inline size_t StripedPosition(size_t id, size_t leaves, size_t width)
{
    // Rotate each row to avoid mapping periodic IDs to the same lane.
    // The kernel uses the same unsigned 32-bit product when undoing this rotation.
    const uint32_t row = static_cast<uint32_t>(id / leaves);
    const uint32_t rotation = (row * 2654435769U) >> 16;
    return ((id % leaves + rotation) % leaves) * width + row;
}

inline void StripePostings(const std::vector<int64_t>& offsets, const std::vector<int32_t>& docs,
                           const std::vector<float>& tf, const bm25large::Plan& plan, std::vector<int32_t>& outDocs,
                           std::vector<float>& outTf)
{
    if (offsets.size() != plan.vocabSize + 1 || offsets.front() != 0 ||
        offsets.back() != static_cast<int64_t>(docs.size()) || docs.size() != tf.size())
        throw std::runtime_error("Invalid striped posting shape");
    outDocs.resize(docs.size());
    outTf.resize(tf.size());
    const size_t leaves = plan.leafCount, width = plan.paddedDocumentCount / leaves;
    std::vector<size_t> cursor(leaves + 1);
    for (size_t term = 0; term < plan.vocabSize; ++term)
    {
        const size_t begin = offsets[term], end = offsets[term + 1];
        if (begin > end || end > docs.size()) throw std::runtime_error("Invalid striped offsets");
        if (begin == end) continue;
        std::fill(cursor.begin(), cursor.end(), 0);
        for (size_t i = begin; i < end; ++i)
        {
            if (docs[i] < 0 || static_cast<size_t>(docs[i]) >= plan.documentCount ||
                (i > begin && docs[i] <= docs[i - 1]))
                throw std::runtime_error("Invalid striped posting order");
            ++cursor[1 + StripedPosition(docs[i], leaves, width) / width];
        }
        cursor[0] = begin;
        for (size_t leaf = 1; leaf < leaves; ++leaf) cursor[leaf] += cursor[leaf - 1];
        for (size_t i = begin; i < end; ++i)
        {
            const size_t physical = StripedPosition(docs[i], leaves, width);
            const size_t target = cursor[physical / width]++;
            outDocs[target] = static_cast<int32_t>(physical);
            outTf[target] = tf[i];
        }
    }
}

inline std::vector<int64_t> BuildPostingDirectory(const std::vector<int64_t>& termOffsets,
                                                  const std::vector<int32_t>& postingDocIds, size_t documentCount,
                                                  size_t leafCount, size_t realDocumentCount = SIZE_MAX)
{
    if (!documentCount || !leafCount || leafCount > documentCount || termOffsets.size() < 2 ||
        termOffsets.front() != 0 || termOffsets.back() != static_cast<int64_t>(postingDocIds.size()))
        throw std::runtime_error("Invalid directory dimensions");
    const size_t vocabSize = termOffsets.size() - 1;
    if (vocabSize > SIZE_MAX / (leafCount + 1)) throw std::runtime_error("Directory size overflow");
    std::vector<int64_t> postingDirectory(vocabSize * (leafCount + 1));
    // Leaf boundaries use the padded span. Postings must reference real documents.
    const auto documentLimit = std::min(documentCount, realDocumentCount);
    for (size_t termId = 0; termId < vocabSize; ++termId)
    {
        const int64_t postingBegin = termOffsets[termId];
        const int64_t postingEnd = termOffsets[termId + 1];
        if (postingBegin < 0 || postingEnd < postingBegin || postingEnd > static_cast<int64_t>(postingDocIds.size()))
            throw std::runtime_error("Invalid directory term boundaries");
        auto postingCursor = postingDocIds.begin() + postingBegin;
        auto postingEndIterator = postingDocIds.begin() + postingEnd;
        for (auto posting = postingCursor; posting != postingEndIterator; ++posting)
        {
            if (*posting < 0 || static_cast<size_t>(*posting) >= documentLimit ||
                (posting != postingCursor && *(posting - 1) >= *posting))
                throw std::runtime_error("Invalid posting document ID or order");
        }
        for (size_t leafIndex = 0; leafIndex <= leafCount; ++leafIndex)
        {
            const int64_t leafBoundaryDocId =
                static_cast<int64_t>(documentCount) * static_cast<int64_t>(leafIndex) / static_cast<int64_t>(leafCount);
            postingCursor = std::lower_bound(postingCursor, postingEndIterator, leafBoundaryDocId);
            postingDirectory[termId * (leafCount + 1) + leafIndex] =
                static_cast<int64_t>(postingCursor - postingDocIds.begin());
        }
        if (postingDirectory[termId * (leafCount + 1)] != postingBegin ||
            postingDirectory[termId * (leafCount + 1) + leafCount] != postingEnd)
            throw std::runtime_error("Directory endpoints disagree with index");
    }
    return postingDirectory;
}
}  // namespace bm25plan

#endif  // ASCEND_BM25_SEARCH_PLAN_H
