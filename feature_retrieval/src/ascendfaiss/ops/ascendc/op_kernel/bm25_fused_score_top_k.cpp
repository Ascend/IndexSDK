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

#include "bm25_top_k.h"
#include "kernel_tiling/kernel_tiling.h"

namespace bm25a2a3
{
// Same padded leaf and [term][leaf + 1] directory as bm25large::Plan.
// A task owns one complete (query, leaf) pair. No atomic writes or cross-core reduction.
constexpr uint32_t LEAF = 8192;
constexpr uint32_t TILE = 256;
// Bound the cost of revisiting posting IDs, including repeats and DMA alignment.
constexpr uint32_t ID_BUDGET = LEAF / 4;
static_assert(ID_BUDGET >= TILE && TILE % 8 == 0, "Invalid BM25 ID buffer");
constexpr uint32_t MAX_TERMS = 64;
constexpr float MAX_FP32 = 3.402823466e+38F;

class LeafScorer
{
   public:
    __aicore__ inline LeafScorer() = default;

    __aicore__ inline void Init(TPipe &pipe, GM_ADDR directory, GM_ADDR docs, GM_ADDR tf, GM_ADDR norms, GM_ADDR idf,
                                GM_ADDR offsets, GM_ADDR terms, uint32_t leaves, uint32_t vocab, uint32_t postings,
                                uint32_t capacity, uint32_t denseCount = 0)
    {
        directory_ = reinterpret_cast<__gm__ const int64_t *>(directory);
        docs_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(docs));
        tf_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tf));
        norms_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(norms));
        idf_ = reinterpret_cast<__gm__ const float *>(idf);
        offsets_ = reinterpret_cast<__gm__ const int64_t *>(offsets);
        terms_ = reinterpret_cast<__gm__ const int32_t *>(terms);
        leaves_ = leaves;
        vocab_ = vocab;
        postings_ = postings;
        capacity_ = capacity;
        precomputed_ = (denseCount & 0x80000000U) != 0;
        denseTf_ = (denseCount & 0x40000000U) != 0;
        denseCount_ = denseCount & 0x3fffffffU;
        if (denseCount_)
        {
            pipe.InitBuffer(denseStorage_, LEAF * sizeof(float));
            dense_ = denseStorage_.Get<float>();
        }

        // 75 KiB per core: scores, norms, three FP32 tiles and a bounded posting ID buffer.
        pipe.InitBuffer(leafStorage_, 2 * LEAF * sizeof(float));
        pipe.InitBuffer(tileStorage_, 3 * TILE * sizeof(float));
        pipe.InitBuffer(docStorage_, ID_BUDGET * sizeof(int32_t));
        scores_ = leafStorage_.Get<float>();
        normsLocal_ = scores_[LEAF];
        frequency_ = tileStorage_.Get<float>();
        denominator_ = frequency_[TILE];
        contribution_ = frequency_[2 * TILE];
        ids_ = docStorage_.Get<int32_t>();
    }

    // The caller must finish consuming this UB view before starting the next leaf.
    __aicore__ inline LocalTensor<float> Scores() { return scores_; }

    __aicore__ inline bool Sparse() const { return retain_; }
    __aicore__ inline uint32_t RetainedCount() const { return retained_; }
    __aicore__ inline LocalTensor<int32_t> RetainedIds() { return ids_; }

    __aicore__ inline bool Score(uint32_t query, uint32_t leaf, uint32_t width = LEAF, bool retainIds = false)
    {
        retained_ = 0;
        retain_ = retainIds;
        budget_ = width / 4;
        const int64_t begin = offsets_[query];
        const int64_t end = offsets_[query + 1];
        if (begin < 0 || end < begin || end > capacity_ || end - begin > MAX_TERMS) return false;

        first_ = leaf * width;
        width_ = width;
        if (!precomputed_)
            DataCopyPad(normsLocal_, norms_[first_], {1, width * 4U, 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
        Duplicate(scores_, 0.0F, width);
        if (!precomputed_) Sync<HardEvent::MTE2_S>();
        Sync<HardEvent::V_S>();

        // Repeated query words contribute repeatedly. A section predating a new word skips it.
        for (int64_t i = begin; i < end; ++i)
        {
            const int32_t term = terms_[i];
            if (term < 0) return false;
            if (static_cast<uint32_t>(term) >= vocab_) continue;
            const uint64_t entry = static_cast<uint64_t>(term) * (leaves_ + 1) + leaf;
            const int64_t start = directory_[entry], endOffset = directory_[entry + 1];
            if (start < 0 || endOffset < 0) return false;
            const int64_t lo = denseCount_ ? static_cast<uint32_t>(start) : start;
            const int64_t hi = denseCount_ ? static_cast<uint32_t>(endOffset) : endOffset;
            if (hi < lo || hi > postings_ || hi - lo > width) return false;
            const uint32_t row = static_cast<uint32_t>(start >> 32);
            if (!row && lo == hi) continue;
            const float weight = precomputed_ || (row && !denseTf_) ? 0.0F : idf_[term];
            if (!(weight >= 0.0F && weight <= MAX_FP32)) return false;
            if (row)
            {
                if (lo == hi || row > denseCount_ / width) return false;
                retain_ = false;
                // Preserve query order across cached rows, sparse postings and repeated terms.
                Sync<HardEvent::S_V>();
                DataCopyPad(dense_, tf_[postings_ + (row - 1) * width], {1, width * 4U, 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_V>();
                if (denseTf_)
                {
                    // Use the current view statistics. Zero TF contributes zero, including padding.
                    for (uint32_t offset = 0; offset < width; offset += TILE)
                    {
                        const uint32_t n = width - offset < TILE ? width - offset : TILE;
                        Compute(dense_[offset], normsLocal_[offset], weight, n);
                        PipeBarrier<PIPE_V>();
                        Add(scores_[offset], scores_[offset], contribution_, n);
                        PipeBarrier<PIPE_V>();
                    }
                }
                else
                    Add(scores_, scores_, dense_, width);
                Sync<HardEvent::V_MTE2>();
                Sync<HardEvent::V_S>();
                continue;
            }
            if (!Accumulate(static_cast<uint32_t>(lo), static_cast<uint32_t>(hi), weight)) return false;
        }
        return true;
    }

   private:
    // Preserve the 950 FP32 operation order, including the two separate multiplies.
    __aicore__ inline void Compute(LocalTensor<float> tf, LocalTensor<float> norms, float weight, uint32_t n)
    {
        Add(denominator_, tf, norms, n);
        Muls(contribution_, tf, 2.2F, n);
        PipeBarrier<PIPE_V>();
        Muls(contribution_, contribution_, weight, n);
        PipeBarrier<PIPE_V>();
        Div(contribution_, contribution_, denominator_, n);
    }

    __aicore__ inline bool Accumulate(uint32_t pos, uint32_t end, float weight)
    {
        int32_t previous = static_cast<int32_t>(first_) - 1;
        while (pos < end)
        {
            const uint32_t n = end - pos < TILE ? end - pos : TILE;
            // Each posting list may start and end at a non-32-byte boundary.
            DataCopyExtParams copy{1, n * 4U, 0, 0, 0};
            // Keep the original DMA destinations until selection. On overflow the first tile
            // becomes scratch again and the caller scans the full score row.
            const uint32_t aligned = (n + 7U) & ~7U;
            if (retained_ + aligned > budget_) retain_ = false;
            auto tileIds = ids_[retain_ ? retained_ : 0];
            const uint8_t pad = retain_ ? static_cast<uint8_t>(aligned - n) : 0;
            DataCopyPad(tileIds, docs_[pos], copy, DataCopyPadExtParams<int32_t>{pad != 0, 0, pad, 0});
            if (retain_) retained_ += aligned;
            DataCopyPad(frequency_, tf_[pos], copy, DataCopyPadExtParams<float>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>();
            const bool valid = precomputed_ ? ScoreTile<true>(tileIds, n, weight, previous)
                                            : ScoreTile<false>(tileIds, n, weight, previous);
            Sync<HardEvent::S_MTE2>();
            if (!valid) return false;
            pos += n;
        }
        return true;
    }

    // Group only within a posting list. The next term may update the same document.
    template <uint32_t N, bool Cached>
    __aicore__ inline bool GatherGroup(LocalTensor<int32_t> ids, uint32_t start, int32_t &previous)
    {
        auto tfBits = frequency_.ReinterpretCast<uint32_t>();
        auto normBits = normsLocal_.ReinterpretCast<uint32_t>();
        auto dst = denominator_.ReinterpretCast<uint32_t>();
        uint32_t local[N], invalid = 0;
#pragma unroll
        for (uint32_t j = 0; j < N; ++j)
        {
            const int32_t doc = ids.GetValue(start + j);
            const uint32_t tf = tfBits.GetValue(start + j);
            invalid |= static_cast<uint32_t>(doc <= previous);
            local[j] = static_cast<uint32_t>(doc) - first_;
            invalid |= static_cast<uint32_t>(local[j] >= width_);
            // Cached scores must be finite and nonnegative. Raw FP32 frequencies must be in [1, 2^24].
            invalid |= static_cast<uint32_t>(Cached ? !Valid(tf) : tf - 0x3f800000U > 0x4b800000U - 0x3f800000U);
            previous = doc;
        }
        if (invalid || Cached) return invalid == 0;  // Check every address before any indirect load.
#pragma unroll
        for (uint32_t j = 0; j < N; ++j)
        {
            const uint32_t norm = normBits.GetValue(local[j]);
            invalid |= static_cast<uint32_t>(norm - 1U >= 0x7f7fffffU);  // finite and strictly positive
            dst.SetValue(start + j, norm);
        }
        return invalid == 0;
    }

    template <uint32_t N>
    __aicore__ inline bool ScatterGroup(LocalTensor<int32_t> ids, uint32_t start, LocalTensor<float> values)
    {
        // GatherGroup established strict ID order, hence all N destinations are distinct.
        uint32_t local[N], invalid = 0;
        float totals[N];
#pragma unroll
        for (uint32_t j = 0; j < N; ++j)
        {
            local[j] = static_cast<uint32_t>(ids.GetValue(start + j)) - first_;
            totals[j] = scores_.GetValue(local[j]) + values.GetValue(start + j);
            invalid |= static_cast<uint32_t>(!(totals[j] >= 0.0F && totals[j] <= MAX_FP32));
        }
        if (invalid) return false;
#pragma unroll
        for (uint32_t j = 0; j < N; ++j) scores_.SetValue(local[j], totals[j]);
        return true;
    }

    template <bool Cached>
    __aicore__ inline bool ScoreTile(LocalTensor<int32_t> tileIds, uint32_t n, float weight, int32_t &previous)
    {
        constexpr uint32_t group = 4;
        const uint32_t full = n / group * group;
        for (uint32_t i = 0; i < full; i += group)
            if (!GatherGroup<group, Cached>(tileIds, i, previous)) return false;
        for (uint32_t i = full; i < n; ++i)
            if (!GatherGroup<1, Cached>(tileIds, i, previous)) return false;
        if (!Cached)
        {
            Sync<HardEvent::S_V>();
            Compute(frequency_, denominator_, weight, n);
            Sync<HardEvent::V_S>();
        }
        auto values = Cached ? frequency_ : contribution_;
        for (uint32_t i = 0; i < full; i += group)
            if (!ScatterGroup<group>(tileIds, i, values)) return false;
        for (uint32_t i = full; i < n; ++i)
            if (!ScatterGroup<1>(tileIds, i, values)) return false;
        return true;
    }

    __gm__ const int64_t *directory_, *offsets_;
    __gm__ const float *idf_;
    __gm__ const int32_t *terms_;
    bool retain_, precomputed_, denseTf_;
    uint32_t retained_, budget_, denseCount_;
    uint32_t leaves_, vocab_, postings_, capacity_, first_, width_;
    GlobalTensor<int32_t> docs_;
    GlobalTensor<float> tf_, norms_;
    TBuf<TPosition::VECCALC> leafStorage_, tileStorage_, docStorage_, denseStorage_;
    LocalTensor<float> scores_, normsLocal_, frequency_, denominator_, contribution_, dense_;
    LocalTensor<int32_t> ids_;
};
}  // namespace bm25a2a3

extern "C" __global__ __aicore__ void bm25_fused_score_top_k(GM_ADDR term_offsets, GM_ADDR posting_doc_ids,
                                                             GM_ADDR posting_tf, GM_ADDR doc_norm, GM_ADDR idf,
                                                             GM_ADDR query_offsets, GM_ADDR query_term_ids,
                                                             GM_ADDR partial_scores, GM_ADDR partial_ids,
                                                             GM_ADDR debug_scores, GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    using bm25a2a3::Sync;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(data, tiling);
    (void)workspace;
    TPipe pipe;
    bm25a2a3::LeafScorer scorer;
    scorer.Init(pipe, term_offsets, posting_doc_ids, posting_tf, doc_norm, idf, query_offsets, query_term_ids,
                data.shards, data.vocabSize, data.postingCount, data.queryStorageCount, data.denseCount);
    bm25a2a3::TopK top;
    top.Init(pipe, partial_scores, partial_ids, data.k);
    GlobalTensor<float> raw, debug;
    raw.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(posting_tf));
    debug.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(debug_scores));
    const uint32_t width = data.docCount / data.shards;
    const DataCopyExtParams copy{1, width * 4U, 0, 0, 0};
    const bool striped = data.debug == 3;
    const bool normal = data.debug == 0 || striped;
    auto scores = scorer.Scores();
    auto bits = scores.ReinterpretCast<uint32_t>();
    for (uint32_t task = GetBlockIdx(); task < data.queryCount * data.shards; task += data.blockNum)
    {
        const uint32_t leaf = task % data.shards;
        bool valid = true;
        if (data.debug == 2)
        {
            // Selector diagnostic uses posting_tf as a raw [query, document] matrix.
            DataCopyPad(scores, raw[task * width], copy, DataCopyPadExtParams<float>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>();
        }
        else
            valid = scorer.Score(task / data.shards, leaf, width, normal);

        // Seed the first K IDs before skipping zeros. Diagnostics always scan the full row.
        const bool sparse = valid && normal && scorer.Sparse();
        const uint32_t first = leaf * width;
        for (uint32_t d = 0; valid && d < data.k; ++d)
        {
            const uint32_t value = bits.GetValue(d);
            valid = bm25a2a3::Valid(value);
            if (valid) top.Offer({value, static_cast<int32_t>(first + d)});
        }
        if (valid && !sparse) valid = top.ScanTail(bits, first, width);
        if (sparse)
        {
            auto ids = scorer.RetainedIds();
            for (uint32_t i = 0; valid && i < scorer.RetainedCount(); ++i)
            {
                const uint32_t doc = static_cast<uint32_t>(ids.GetValue(i));
                if (doc < first + data.k) continue;  // Also skips zero-filled DMA padding.
                const uint32_t local = doc - first;
                const uint32_t value = bits.GetValue(local);
                valid = bm25a2a3::Valid(value);
                if (!valid || (value & bm25a2a3::MAGNITUDE) == 0) continue;
                top.Offer({value, static_cast<int32_t>(doc)});
                // Scoring is complete. Consume once even for repeated words and overlapping lists.
                bits.SetValue(local, 0U);
            }
        }
        if (!normal || task == 0)
        {
            if (normal)
                scores.SetValue(0, 0.0F);
            else if (!valid && data.debug == 1)
            {
                Sync<HardEvent::S_V>();
                Duplicate(scores, -1.0F, width);
                Sync<HardEvent::V_S>();
            }
            Sync<HardEvent::S_MTE3>();
            DataCopyPad(debug[task * width], scores, DataCopyExtParams{1, normal ? 4U : width * 4U, 0, 0, 0});
            Sync<HardEvent::MTE3_S>();
        }
        top.Finish(task, valid, striped ? data.shards : 0U, first, leaf);
        Sync<HardEvent::S_V>();
        Sync<HardEvent::S_MTE2>();
    }
}
