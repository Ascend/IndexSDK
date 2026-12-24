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

#ifndef INDEXSDK_BM25_A2_A3_TOP_K_H
#define INDEXSDK_BM25_A2_A3_TOP_K_H

#include "kernel_operator.h"

namespace bm25a2a3
{
using namespace AscendC;

template <HardEvent Event>
__aicore__ inline void Sync()
{
    SetFlag<Event>(0);
    WaitFlag<Event>(0);
}

constexpr uint32_t MAX_K = 32, FAN_IN = 32;

struct Hit
{
    uint32_t bits;
    int32_t id;
};

// Nonnegative IEEE-754 values sort by magnitude bits. Compare +0 and -0 as equal,
// preserve the original bits in output and avoid flushing subnormal scores to zero.
constexpr uint32_t MAGNITUDE = 0x7fffffffU;
constexpr uint32_t INVALID_SCORE = 0xbf800000U;  // -1.0F
__aicore__ inline bool Better(Hit a, Hit b)
{
    const uint32_t x = a.bits & MAGNITUDE, y = b.bits & MAGNITUDE;
    return x > y || (x == y && a.id < b.id);
}

__aicore__ inline bool Valid(uint32_t bits) { return bits < 0x7f800000U || bits == 0x80000000U; }

// The worst retained hit is the root. Heap sort then emits best first with no FP16 conversion.
class TopK
{
   public:
    __aicore__ inline TopK() = default;

    __aicore__ inline void Init(TPipe &pipe, GM_ADDR scores, GM_ADDR ids, uint32_t k)
    {
        k_ = k;
        pipe.InitBuffer(scoreBuf_, MAX_K * sizeof(float));
        pipe.InitBuffer(idBuf_, MAX_K * sizeof(int32_t));
        scores_ = scoreBuf_.Get<uint32_t>();
        ids_ = idBuf_.Get<int32_t>();
        outScores_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(scores));
        outIds_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ids));
        size_ = 0;
    }

    __aicore__ inline void Offer(Hit item)
    {
        if (size_ == k_)
        {
            if (!Better(item, root_)) return;
            Sift(item, k_);
            root_ = Read(0);
            return;
        }
        uint32_t pos = size_++;
        while (pos != 0)
        {
            const uint32_t parent = (pos - 1) / 2;
            const Hit other = Read(parent);
            if (!Better(other, item)) break;
            Write(pos, other);
            pos = parent;
        }
        Write(pos, item);
        if (size_ == k_) root_ = Read(0);
    }

    // After seeding K hits, later IDs cannot win a tie. Load independent scores
    // together and enter the heap path only for potentially competitive groups.
    __aicore__ inline bool ScanTail(LocalTensor<uint32_t> bits, uint32_t first, uint32_t width)
    {
        uint32_t i = k_;
        constexpr uint32_t group = 8;
        for (; i + group <= width; i += group)
        {
            const uint32_t floorBits = root_.bits & MAGNITUDE;
            uint32_t values[group], candidates = 0;
#pragma unroll
            for (uint32_t j = 0; j < group; ++j)
            {
                values[j] = bits.GetValue(i + j);
                // Invalid values also exceed every finite nonnegative threshold.
                candidates |= static_cast<uint32_t>(values[j] > floorBits);
            }
            if (!candidates) continue;
            for (uint32_t j = 0; j < group; ++j)
            {
                if (!Valid(values[j])) return false;
                if (values[j] > floorBits) Offer({values[j], static_cast<int32_t>(first + i + j)});
            }
        }
        for (; i < width; ++i)
        {
            const uint32_t value = bits.GetValue(i);
            if (!Valid(value)) return false;
            Offer({value, static_cast<int32_t>(first + i)});
        }
        return true;
    }

    __aicore__ inline void Finish(uint64_t task, bool valid, uint32_t stride = 0, uint32_t first = 0, uint32_t leaf = 0)
    {
        if (!valid || size_ != k_)
            for (uint32_t i = 0; i < k_; ++i) Write(i, {INVALID_SCORE, -1});
        else
        {
            for (uint32_t last = k_ - 1; last > 0; --last)
            {
                const Hit tail = Read(last);
                Write(last, Read(0));
                Sift(tail, last);
            }
            // Restore logical IDs before merging. The increasing map preserves tie order.
            for (uint32_t i = 0; stride && i < k_; ++i)
            {
                const uint32_t local = static_cast<uint32_t>(ids_.GetValue(i)) - first;
                const uint32_t rotation = ((local * 2654435769U) >> 16) % stride;
                const uint32_t lane = (leaf + stride - rotation) % stride;
                ids_.SetValue(i, static_cast<int32_t>(local * stride + lane));
            }
        }
        Sync<HardEvent::S_MTE3>();
        const DataCopyExtParams copy{1, k_ * 4U, 0, 0, 0};
        DataCopyPad(outScores_[task * k_], scores_, copy);
        DataCopyPad(outIds_[task * k_], ids_, copy);
        Sync<HardEvent::MTE3_S>();
        size_ = 0;
    }

   private:
    __aicore__ inline Hit Read(uint32_t i) { return {scores_.GetValue(i), ids_.GetValue(i)}; }

    __aicore__ inline void Write(uint32_t i, Hit item)
    {
        scores_.SetValue(i, item.bits);
        ids_.SetValue(i, item.id);
    }

    __aicore__ inline void Sift(Hit item, uint32_t length)
    {
        uint32_t pos = 0;
        while (2 * pos + 1 < length)
        {
            uint32_t child = 2 * pos + 1;
            Hit worse = Read(child);
            if (child + 1 < length && Better(worse, Read(child + 1))) worse = Read(++child);
            if (!Better(item, worse)) break;
            Write(pos, worse);
            pos = child;
        }
        Write(pos, item);
    }

    uint32_t k_, size_;
    Hit root_;
    TBuf<TPosition::VECCALC> scoreBuf_, idBuf_;
    LocalTensor<uint32_t> scores_;
    LocalTensor<int32_t> ids_;
    GlobalTensor<uint32_t> outScores_;
    GlobalTensor<int32_t> outIds_;
};

// Tree groups contain at most 32 sorted lists. Section inputs use one list per call.
// IDs in a tree are already section-relative; only a newly appended section needs a base.
class MergeInput
{
   public:
    __aicore__ inline MergeInput() = default;

    __aicore__ inline void Init(TPipe &pipe)
    {
        pipe.InitBuffer(scoreBuf_, FAN_IN * MAX_K * sizeof(float));
        pipe.InitBuffer(idBuf_, FAN_IN * MAX_K * sizeof(int32_t));
        scores_ = scoreBuf_.Get<uint32_t>();
        ids_ = idBuf_.Get<int32_t>();
    }

    __aicore__ inline bool Merge(TopK &out, GM_ADDR scores, GM_ADDR ids, uint64_t start, uint32_t lists, uint32_t k,
                                 uint32_t count, int32_t base = 0)
    {
        GlobalTensor<uint32_t> srcScores;
        GlobalTensor<int32_t> srcIds;
        srcScores.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(scores) + start);
        srcIds.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ids) + start);
        const DataCopyExtParams copy{1, lists * k * 4U, 0, 0, 0};
        DataCopyPad(scores_, srcScores, copy, DataCopyPadExtParams<uint32_t>{false, 0, 0, 0});
        DataCopyPad(ids_, srcIds, copy, DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_S>();
        bool valid = true;
        for (uint32_t list = 0; list < lists && valid; ++list)
        {
            Hit previous{0, -1};
            for (uint32_t rank = 0; rank < k; ++rank)
            {
                const uint32_t i = list * k + rank;
                const Hit item{scores_.GetValue(i), ids_.GetValue(i)};
                const bool padding = rank >= count;
                valid = Valid(item.bits) && item.id >= 0 && (rank == 0 || Better(previous, item)) &&
                        (padding == (static_cast<uint32_t>(item.id) >= count)) &&
                        (!padding || (item.bits & MAGNITUDE) == 0);
                if (!valid) break;
                previous = item;
                if (!padding) out.Offer({item.bits, item.id + base});
            }
        }
        Sync<HardEvent::S_MTE2>();
        return valid;
    }

   private:
    TBuf<TPosition::VECCALC> scoreBuf_, idBuf_;
    LocalTensor<uint32_t> scores_;
    LocalTensor<int32_t> ids_;
};
}  // namespace bm25a2a3
#endif
