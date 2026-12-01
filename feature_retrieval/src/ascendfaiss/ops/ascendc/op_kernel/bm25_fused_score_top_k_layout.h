/* Copyright (c) 2026 Huawei Technologies Co.,Ltd. Licensed under Mulan PSL v2. */
#ifndef ASCEND_BM25_FUSED_SCORE_TOP_K_LAYOUT_H
#define ASCEND_BM25_FUSED_SCORE_TOP_K_LAYOUT_H

#include <cstdint>

namespace bm25fused
{
constexpr uint32_t kThreads = 256;
constexpr uint32_t kWarp = 32;
constexpr uint32_t kWarps = kThreads / kWarp;
// Explicit TBuf allocation, never an assumed UB address. Layout in uint32_t words:
// histogram[2048], scan totals[16], control[8], selected keys/IDs[32], positive raw bits/IDs[1024].
constexpr uint32_t kScan = 2048;
constexpr uint32_t kControl = kScan + 2 * kWarps;
constexpr uint32_t kCandidateKeys = kControl + 8;
constexpr uint32_t kCandidateIds = kCandidateKeys + 32;
constexpr uint32_t kCapacity = 1024;
constexpr uint32_t kMaxDocs = 8192;
static_assert(kMaxDocs <= kThreads * 64, "Two 32-bit membership masks per thread");
constexpr uint32_t kPositiveBits = kCandidateIds + 32;
constexpr uint32_t kPositiveIds = kPositiveBits + kCapacity;
constexpr uint32_t kSelectScratchBytes = (kPositiveIds + kCapacity) * sizeof(uint32_t);
static_assert(kSelectScratchBytes % 32 == 0, "Selector scratch must be 32-byte aligned");

// Three disjoint regions: full local scores, score metadata, accepted selector scratch.
constexpr uint32_t kTerms = 64;
constexpr uint32_t kBegins = kMaxDocs, kEnds = kBegins + 2 * kTerms;
constexpr uint32_t kTermIds = kEnds + 2 * kTerms, kScoreControl = kTermIds + kTerms;
constexpr uint32_t kSelection = kScoreControl + 16;
constexpr uint32_t kBufferBytes = kSelection * sizeof(uint32_t) + kSelectScratchBytes;
constexpr uint32_t kDynamicUbBytes = 64 * 1024;
static_assert(kSelection % 8 == 0 && kDynamicUbBytes % 32 == 0, "UB layout must be 32-byte aligned");
static_assert(kBufferBytes <= kDynamicUbBytes, "Declared dynamic UB must cover the TBuf layout");
}  // namespace bm25fused

#endif
