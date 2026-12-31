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

#include "ascenddaemon/impl/IndexIVFRaBitQ.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ascenddaemon/impl/AuxIndexStructures.h"
#include "ascenddaemon/utils/CoarseCenterVerify.h"
#include "ascenddaemon/utils/DevVecMemStrategyIntf.h"
#include "ascenddaemon/utils/Limits.h"
#include "ascenddaemon/utils/MemDebug.h"
#include "common/utils/CommonUtils.h"
#include "common/utils/LogUtils.h"
#include "common/utils/OpLauncher.h"
#include "ops/cpukernel/impl/utils/kernel_shared_def.h"

namespace ascend
{
namespace
{
enum class RabitqSelectorFilterStage
{
    AUTO,
    PRE,
    POST,
    BOTH
};

RabitqSelectorFilterStage GetRabitqSelectorFilterStage()
{
    const char *env = std::getenv("IVFRABITQ_SELECTOR_FILTER_STAGE");
    if (env == nullptr || env[0] == '\0' || std::strcmp(env, "auto") == 0)
    {
        return RabitqSelectorFilterStage::AUTO;
    }
    if (std::strcmp(env, "pre") == 0 || std::strcmp(env, "prefilter") == 0)
    {
        return RabitqSelectorFilterStage::PRE;
    }
    if (std::strcmp(env, "post") == 0 || std::strcmp(env, "postfilter") == 0)
    {
        return RabitqSelectorFilterStage::POST;
    }
    if (std::strcmp(env, "both") == 0)
    {
        return RabitqSelectorFilterStage::BOTH;
    }
    APP_LOG_WARNING("Invalid IVFRABITQ_SELECTOR_FILTER_STAGE=%s, use auto instead.\n", env);
    return RabitqSelectorFilterStage::AUTO;
}

bool UseRabitqSimtDistance() { return faiss::ascend::SocUtils::GetInstance().IsAscendA5(); }

float CpuL2Sq(const float *a, const float *b, int dim)
{
    float sum = 0.0f;
    for (int j = 0; j < dim; ++j)
    {
        const float d = a[j] - b[j];
        sum += d * d;
    }
    return sum;
}

void CpuTopkProbeIds(const float *dists, int numLists, int k, std::vector<int64_t> &outIds)
{
    std::vector<std::pair<float, int>> pairs(static_cast<size_t>(numLists));
    for (int i = 0; i < numLists; ++i)
    {
        pairs[static_cast<size_t>(i)] = {dists[i], i};
    }
    const int topk = std::min(k, numLists);
    std::partial_sort(pairs.begin(), pairs.begin() + topk, pairs.end());
    outIds.resize(static_cast<size_t>(topk));
    for (int i = 0; i < topk; ++i)
    {
        outIds[static_cast<size_t>(i)] = pairs[static_cast<size_t>(i)].second;
    }
}

int CountProbeOverlap(const std::vector<int64_t> &a, const int64_t *b, int nprobe)
{
    std::unordered_set<int64_t> setA(a.begin(), a.end());
    int overlap = 0;
    for (int i = 0; i < nprobe; ++i)
    {
        if (setA.count(b[i]) != 0)
        {
            ++overlap;
        }
    }
    return overlap;
}

void VerifyL1DistAndProbes(int numLists, int dims, int nprobe, const float *npuDists, const float *rotateQuery,
                           const float *rotateCentroids, const int64_t *npuProbeIds)
{
    std::vector<float> cpuDists(static_cast<size_t>(numLists));
    for (int i = 0; i < numLists; ++i)
    {
        cpuDists[static_cast<size_t>(i)] =
            CpuL2Sq(rotateQuery, rotateCentroids + static_cast<size_t>(i) * static_cast<size_t>(dims), dims);
    }

    const int boundaryIds[] = {8191, 8192, 8193, numLists - 3, numLists - 2, numLists - 1};
    for (int id : boundaryIds)
    {
        if (id < 0 || id >= numLists)
        {
            continue;
        }
        const float cpuVal = cpuDists[static_cast<size_t>(id)];
        const float npuVal = npuDists[id];
        const float absErr = std::fabs(cpuVal - npuVal);
        fprintf(stderr, "[IVFRaBitQ] L1 dist golden id=%d cpu=%.6f npu=%.6f absErr=%.6f\n", id, cpuVal, npuVal, absErr);
    }

    std::vector<int64_t> cpuProbeIds;
    CpuTopkProbeIds(cpuDists.data(), numLists, nprobe, cpuProbeIds);
    const int overlap = CountProbeOverlap(cpuProbeIds, npuProbeIds, nprobe);
    int tile1Max = std::min(8192, numLists);
    int cpuTile2 = 0;
    for (int64_t pid : cpuProbeIds)
    {
        if (pid >= tile1Max)
        {
            ++cpuTile2;
        }
    }
    fprintf(stderr, "[IVFRaBitQ] L1 probe overlap q0: nprobe=%d overlap=%d jaccard=%.3f cpu_tile2=%d\n", nprobe,
            overlap, static_cast<double>(overlap) / static_cast<double>(nprobe), cpuTile2);
}

// The GROUPED window width, resolved from the device rather than configured. It has to match what the
// TopK kernel can actually drain in parallel, which is min(GetCPUNum(ctx), nq): a window wider than that
// just delays every query's finish, and a narrower one leaves threads idle. The min(nq) half is applied by
// BuildBlockSlotPlan, so only the AI CPU count is resolved here.
//
// ACL reports the device's AI CPU count, not the per-context count the kernel sees, so on a card shared by
// several index instances this reads high. That is safe in both directions -- blockSlots is an explicit
// bijection the kernel reads back, so the width only ever costs parallelism, never correctness -- and a
// too-wide window degenerates to the per-block round-robin that LEGACY already represents.
//
// Returns false when the device cannot answer (no device set on this thread yet, an ACL version without the
// attribute, a simulator), leaving `width` untouched so the caller keeps whatever it had. Reporting failure
// rather than silently substituting the constant is what lets the caller retry later: the index is often
// constructed before aclrtSetDevice runs, and a one-shot resolve would pin the fallback for the process's
// lifetime even after the device became available. The return code is checked rather than the value: a
// failed query leaves `aicpuNum` untouched, and trusting it would size every window at 0.
bool TryResolveTopkGroupSize(int64_t &width)
{
    int32_t deviceId = -1;
    if (aclrtGetDevice(&deviceId) != ACL_ERROR_NONE)
    {
        return false;
    }

    int64_t aicpuNum = 0;
    aclError ret = aclrtGetDeviceInfo(static_cast<uint32_t>(deviceId), ACL_DEV_ATTR_AICPU_CORE_NUM, &aicpuNum);
    if (ret != ACL_ERROR_NONE || aicpuNum <= 0)
    {
        APP_LOG_WARNING(
            "aclrtGetDeviceInfo(ACL_DEV_ATTR_AICPU_CORE_NUM) returned %d (value %ld) on device %d; "
            "keeping the TopK group window at %ld\n",
            static_cast<int>(ret), static_cast<long>(aicpuNum), deviceId, static_cast<long>(width));
        return false;
    }
    width = aicpuNum;
    return true;
}

int64_t GetLayoutModeEnv(const char *name, int64_t defVal)
{
    const char *raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0')
    {
        return defVal;
    }
    if (std::strcmp(raw, "legacy") == 0)
    {
        return aicpu::RABITQ_LAYOUT_LEGACY;
    }
    if (std::strcmp(raw, "group") == 0 || std::strcmp(raw, "grouped") == 0)
    {
        return aicpu::RABITQ_LAYOUT_GROUPED;
    }
    return defVal;
}

// Read a boolean env switch. Unset or empty keeps defaultOn; "0" is off and anything else is on. Shared by
// the two top-k path toggles so their ON/off reporting cannot drift from what was passed to the kernel in
// the attr slot.

// Read a boolean env switch. Unset or empty keeps defaultOn; exactly "0" is off and anything else is on
// ("00", "0x1", "0abc" are all ON -- leading zeros do not count). Shared by the two top-k path toggles so
// their ON/off reporting cannot drift from what was passed to the kernel in the attr slot. The comparison
// is exact rather than first-character because the docs say "0 = off, anything else = on", and a prefix
// test would silently disable the switch for values the docs describe as ON.
bool IsEnvSwitchOn(const char *name, bool defaultOn)
{
    const char *env = std::getenv(name);
    if (env == nullptr || env[0] == '\0')
    {
        return defaultOn;
    }
    return std::strcmp(env, "0") != 0;
}

// Reservoir chunk size B from env IVFRABITQ_TOPK_REFILL_CHUNK, returned as the log2 the kernel attr
// carries (0 = unset, use the kernel's default). Accepts the VALUE, not the exponent -- "4096", not "12" --
// because the value is what the comments, the logs and the cost model all talk about; making the operator
// convert in their head is how a run gets mislabelled.
//
// Rejects rather than clamps, in all three failure modes (unparseable, not a power of two, out of range).
// This knob exists to answer "does raising B help?", and that question is only answerable if the B that
// ran is the B that was asked for. Silently substituting a legal neighbour would produce a measurement
// attributed to the wrong input, which is worse than no measurement: it is a wrong one that looks right.
// On rejection we warn loudly and fall back to the default, so a typo costs a baseline run, not a crash.
int64_t GetRefillChunkLog2()
{
    const char *env = std::getenv("IVFRABITQ_TOPK_REFILL_CHUNK");
    if (env == nullptr || env[0] == '\0')
    {
        return 0;
    }
    char *end = nullptr;
    errno = 0;
    const long long value = std::strtoll(env, &end, 10);
    const bool parsed = (errno == 0 && end != env && *end == '\0');
    // Power of two, and strictly positive. value & (value - 1) is the standard test; it is only meaningful
    // once value > 0, hence the ordering.
    const bool isPow2 = parsed && value > 0 && (value & (value - 1)) == 0;
    int64_t log2Value = 0;
    if (isPow2)
    {
        while ((1LL << log2Value) < value)
        {
            ++log2Value;
        }
    }
    if (!isPow2 || log2Value < aicpu::TOPK_IVF_RABITQ_REFILL_LOG2_MIN ||
        log2Value > aicpu::TOPK_IVF_RABITQ_REFILL_LOG2_MAX)
    {
        APP_LOG_WARNING(
            "Invalid IVFRABITQ_TOPK_REFILL_CHUNK=%s: expected a power of two in [%lld, %lld]. "
            "Falling back to the default %lld.\n",
            env, 1LL << aicpu::TOPK_IVF_RABITQ_REFILL_LOG2_MIN, 1LL << aicpu::TOPK_IVF_RABITQ_REFILL_LOG2_MAX,
            static_cast<long long>(aicpu::TOPK_IVF_RABITQ_REFILL_DEFAULT));
        return 0;
    }
    return log2Value;
}

// Largest id in `indices`, or 0 for an empty range. Used to track the index-wide id ceiling that licenses
// the reservoir's uint32 candidate ids; see GlobalSnapshot::maxStoredId.
idx_t MaxId(const idx_t *indices, size_t numVecs)
{
    if (indices == nullptr || numVecs == 0)
    {
        return 0;
    }
    return *std::max_element(indices, indices + numVecs);
}

// Drains a writer's streams on every exit path. A write that bails out mid-tile must not leave work
// queued on the stream, because the device buffers that work targets belong to a list the writer is
// about to drop instead of publishing.
class StreamDrainGuard
{
   public:
    StreamDrainGuard(aclrtStream compute, aclrtStream aicpu) : compute_(compute), aicpu_(aicpu) {}

    ~StreamDrainGuard()
    {
        if (compute_ != nullptr)
        {
            (void)synchronizeStream(compute_);
        }
        if (aicpu_ != nullptr)
        {
            (void)synchronizeStream(aicpu_);
        }
    }

    StreamDrainGuard(const StreamDrainGuard &) = delete;
    StreamDrainGuard &operator=(const StreamDrainGuard &) = delete;

   private:
    aclrtStream compute_{nullptr};
    aclrtStream aicpu_{nullptr};
};
}  // namespace

// Decides which absolute grid slot each block goes to: the i-th block emitted owns slot i, and the slot is
// written back into `slots` at [query][i-th block of that query] so the kernel can find it again. `group` is
// how many consecutive queries stay in flight together -- group=1 emits one query's blocks before touching
// the next, which is exactly the query-major legacy order.
// Kept out of the anonymous namespace so the UT can assert the plan and fillDisOpInputDataByBlock agree; the
// bijection between the two is silent when broken and only shows up as quietly lower recall.
void BuildBlockSlotPlan(const std::vector<int64_t> &blockNumPerQ, size_t maxBlocksPerQ, int64_t group, int64_t *slots)
{
    const size_t batch = blockNumPerQ.size();
    const size_t window = std::min<size_t>(batch, group > 0 ? static_cast<size_t>(group) : 1);
    std::vector<int64_t> emitted(batch, 0);
    int64_t slot = 0;
    for (size_t winStart = 0; winStart < batch; winStart += window)
    {
        const size_t winEnd = std::min(batch, winStart + window);
        bool progressed = true;
        while (progressed)
        {
            progressed = false;
            for (size_t qIdx = winStart; qIdx < winEnd; ++qIdx)
            {
                if (emitted[qIdx] >= blockNumPerQ[qIdx])
                {
                    continue;
                }
                slots[qIdx * maxBlocksPerQ + static_cast<size_t>(emitted[qIdx])] = slot++;
                emitted[qIdx]++;
                progressed = true;
            }
        }
    }
}

const int IVF_RABITQ_BLOCK_SIZE = 16384 * 2;
constexpr size_t kMaxCachedMultiDistOps = 64;
constexpr size_t kMaxUnsupportedMultiDistShapes = 256;

// Kept out of the anonymous namespace so the UT can pin the capability gate, the 2GiB buffer bound and the
// query-splitting plan without needing to load device operators.
bool RabitqSingleLaunchEligible(bool singleLaunchEnabled, bool useSimt, MetricType metric, int quantBits)
{
    // Static single-launch models are baked for the non-SIMT 1-bit L2 kernel only.
    return singleLaunchEnabled && !useSimt && metric == MetricType::METRIC_L2 && quantBits == 1;
}

bool RabitqDistResultFits(size_t slots, size_t blockSlot)
{
    if (slots == 0 || blockSlot == 0)
    {
        return true;
    }
    if (blockSlot > std::numeric_limits<size_t>::max() / sizeof(float))
    {
        return false;
    }
    const size_t bytesPerSlot = blockSlot * sizeof(float);
    return slots <= (static_cast<size_t>(MEMCPY_S_THRESHOLD) - 1) / bytesPerSlot;
}

bool PlanRabitqBatchChunks(const std::vector<int64_t> &blockNumPlan, const std::vector<int> &searchBatchSizes,
                           const std::function<bool(size_t)> &chunkFits, std::vector<size_t> &chunks)
{
    chunks.clear();
    const size_t batch = blockNumPlan.size();
    if (batch == 0)
    {
        return true;
    }
    std::vector<size_t> supported;
    for (int batchSize : searchBatchSizes)
    {
        if (batchSize > 0 &&
            std::find(supported.begin(), supported.end(), static_cast<size_t>(batchSize)) == supported.end())
        {
            supported.push_back(static_cast<size_t>(batchSize));
        }
    }
    std::sort(supported.begin(), supported.end(), std::greater<size_t>());
    std::vector<size_t> prefix(batch + 1, 0);
    for (size_t i = 0; i < batch; ++i)
    {
        prefix[i + 1] = prefix[i] + static_cast<size_t>(std::max<int64_t>(0, blockNumPlan[i]));
    }
    const bool hasSingleton = std::find(supported.begin(), supported.end(), static_cast<size_t>(1)) != supported.end();
    size_t offset = 0;
    while (offset < batch)
    {
        const size_t remaining = batch - offset;
        size_t chosen = 0;
        for (size_t candidate : supported)
        {
            if (candidate > remaining)
            {
                continue;
            }
            if (chunkFits(prefix[offset + candidate] - prefix[offset]))
            {
                chosen = candidate;
                break;
            }
        }
        if (chosen == 0)
        {
            // Let a singleton recursive call resolve an exact-fit fallback or report the clear limit error.
            if (!hasSingleton)
            {
                return false;
            }
            chosen = 1;
        }
        chunks.push_back(chosen);
        offset += chosen;
    }
    return true;
}

namespace
{
bool ParseEnvLong(const char *name, long &out)
{
    const char *env = std::getenv(name);
    if (env == nullptr || env[0] == '\0')
    {
        return false;
    }
    errno = 0;
    char *end = nullptr;
    const long value = std::strtol(env, &end, 10);
    while (end != nullptr && (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n'))
    {
        ++end;
    }
    if (errno != 0 || end == nullptr || end == env || *end != '\0')
    {
        APP_LOG_WARNING("Invalid %s=%s; ignoring.\n", name, env);
        return false;
    }
    out = value;
    return true;
}

size_t GetRabitqBlockSlot()
{
    static const size_t slot = []()
    {
        size_t parsedSlot = static_cast<size_t>(IVF_RABITQ_BLOCK_SIZE);
        long value = 0;
        if (ParseEnvLong("IVFRABITQ_BLOCK_SLOT", value) && value >= 64)
        {
            parsedSlot = (static_cast<size_t>(value) + 63) / 64 * 64;
        }
        return parsedSlot;
    }();
    return slot;
}

size_t GetRabitqListChunkRows()
{
    static const size_t chunkRows = []()
    {
        long value = 0;
        if (!ParseEnvLong("IVFRABITQ_LIST_CHUNK_ROWS", value) || value <= 0)
        {
            return size_t{0};
        }
        return (static_cast<size_t>(value) + 63) / 64 * 64;
    }();
    return chunkRows;
}

bool DistIterDebugEnabled()
{
    static const bool enabled = []()
    {
        const char *env = std::getenv("IVFRABITQ_DBG_DIST_ITER");
        return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();
    return enabled;
}

bool SingleLaunchEnabled()
{
    static const bool enabled = []()
    {
        const char *env = std::getenv("IVFRABITQ_SINGLE_LAUNCH");
        return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();
    return enabled;
}

// 单发射 om 按这一档向上对齐。默认 480 行（A3 为 10 个 48 核波次）。同一档内的
// query 共用一个 om。0 恢复按波次精确对齐。补齐后仍是核数整数倍，空行 baseSize=0。
size_t SingleLaunchBucketRows(size_t rowWidth)
{
    static const long configuredBucket = []()
    {
        long value = 480;
        if (!ParseEnvLong("IVFRABITQ_SINGLE_LAUNCH_BUCKET", value))
        {
            return 480L;
        }
        return value;
    }();
    if (configuredBucket <= 0)
    {
        return rowWidth == 0 ? 1 : rowWidth;
    }
    size_t bucket = static_cast<size_t>(configuredBucket);
    if (rowWidth == 0)
    {
        return bucket;
    }
    if (bucket < rowWidth)
    {
        bucket = rowWidth;
    }
    return (bucket + rowWidth - 1) / rowWidth * rowWidth;
}

size_t SingleLaunchAlignedSlots(size_t minSlots, size_t rowWidth)
{
    if (!SingleLaunchEnabled() || rowWidth == 0 || minSlots == 0)
    {
        return minSlots;
    }
    const size_t bucket = SingleLaunchBucketRows(rowWidth);
    if (bucket <= rowWidth)
    {
        return minSlots;
    }
    return (minSlots + bucket - 1) / bucket * bucket;
}

bool BlockDescCacheEnabled()
{
    static const bool enabled = IsEnvSwitchOn("IVFRABITQ_BLOCK_DESC_CACHE", false);
    return enabled;
}

size_t PieceRows(size_t segLen)
{
    size_t piece = segLen;
    const size_t chunk = GetRabitqListChunkRows();
    const size_t slot = GetRabitqBlockSlot();
    if (chunk > 0 && chunk < piece)
    {
        piece = chunk;
    }
    if (slot < piece)
    {
        piece = slot;
    }
    return piece == 0 ? segLen : piece;
}

size_t BlocksInSegment(size_t segLen)
{
    if (segLen == 0)
    {
        return 0;
    }
    const size_t piece = PieceRows(segLen);
    if (piece >= segLen)
    {
        return 1;
    }
    return (segLen + piece - 1) / piece;
}
}  // namespace
// Tail allocation granularity, in vectors. A list grows its last segment in these steps instead of
// reserving a whole IVF_RABITQ_BLOCK_SIZE segment up front, so a sparse index stays small.
const size_t IVF_RABITQ_TAIL_GROWTH = IVF_RABITQ_BLOCK_SIZE / 8;
// How much device memory retired snapshots may pin before writes are rejected. A retired snapshot is
// only freed once the reader parked on it finishes, so a long-running search bounds how much a write
// burst can accumulate.
const size_t DEFAULT_RETIRED_MEMORY_HIGH_WATERMARK = 1024UL * 1024UL * 1024UL;
const int SCAN_BIT = 8;
const int LUT_NUM = std::pow(2, SCAN_BIT);

thread_local const IndexIVFRaBitQ::GlobalSnapshot *IndexIVFRaBitQ::searchSnapshot = nullptr;

IndexIVFRaBitQ::ExecutionContext::ExecutionContext(size_t memorySize) : memory(memorySize)
{
    ACL_REQUIRE_OK(aclrtCreateStream(&computeStream));
    auto ret = aclrtCreateStream(&aicpuStream);
    if (ret != ACL_ERROR_NONE)
    {
        (void)aclrtDestroyStream(computeStream);
        computeStream = nullptr;
        ASCEND_THROW_FMT("create aicpu stream failed, acl error %d", static_cast<int>(ret));
    }
}

IndexIVFRaBitQ::ExecutionContext::~ExecutionContext()
{
    if (computeStream != nullptr)
    {
        (void)synchronizeStream(computeStream);
        (void)aclrtDestroyStream(computeStream);
    }
    if (aicpuStream != nullptr)
    {
        (void)synchronizeStream(aicpuStream);
        (void)aclrtDestroyStream(aicpuStream);
    }
}

aclError IndexIVFRaBitQ::drainReaderStreams() const
{
    if (readerContext == nullptr)
    {
        return ACL_SUCCESS;
    }
    aclError ret = ACL_SUCCESS;
    for (int attempt = 0; attempt < 2; ++attempt)
    {
        auto computeRet = synchronizeStream(readerContext->computeStream);
        auto aicpuRet = synchronizeStream(readerContext->aicpuStream);
        ret = computeRet != ACL_SUCCESS ? computeRet : aicpuRet;
        if (ret == ACL_SUCCESS)
        {
            return ACL_SUCCESS;
        }
    }
    return ret;
}

IndexIVFRaBitQ::SnapshotGuard::SnapshotGuard(const IndexIVFRaBitQ &index) : index_(index), readerLock_(index.readerLock)
{
    // A previous failed drain may still have work using its snapshot. Recover before overwriting its
    // hazard or reusing reader scratch/filter buffers; a failed recovery leaves the old protection intact.
    if (index_.readerDrainError.load(std::memory_order_acquire) != ACL_SUCCESS ||
        index_.readerHazard.load(std::memory_order_acquire) != nullptr)
    {
        const auto ret = index_.drainReaderStreams();
        index_.readerDrainError.store(ret, std::memory_order_release);
        ASCEND_THROW_IF_NOT_FMT(ret == ACL_SUCCESS, "reader stream recovery failed %d; snapshot remains pinned", ret);
        index_.readerHazard.store(nullptr, std::memory_order_seq_cst);
    }
    // Re-read after publishing to the hazard slot: if the writer swapped currentSnapshot in between,
    // it may not have seen our store and could retire the snapshot we just claimed, so try again.
    do
    {
        snapshot_ = index_.currentSnapshot.load(std::memory_order_acquire);
        index_.readerHazard.store(snapshot_, std::memory_order_seq_cst);
    } while (snapshot_ != index_.currentSnapshot.load(std::memory_order_seq_cst));
}

aclError IndexIVFRaBitQ::SnapshotGuard::finish()
{
    if (finished_)
    {
        return index_.readerDrainError.load(std::memory_order_acquire);
    }
    finished_ = true;
    const auto ret = index_.drainReaderStreams();
    index_.readerDrainError.store(ret, std::memory_order_release);
    if (ret != ACL_SUCCESS)
    {
        APP_LOG_ERROR("Failed to drain reader streams: %d; snapshot stays pinned until recovery", ret);
        return ret;
    }
    index_.readerHazard.store(nullptr, std::memory_order_release);
    return ACL_SUCCESS;
}

IndexIVFRaBitQ::SnapshotGuard::~SnapshotGuard()
{
    // Explicit finish lets status-returning APIs propagate drain errors. Exception exits still retain
    // the hazard on failure; the next guard must recover the streams before it can take over the slot.
    (void)finish();
}

const IndexIVFRaBitQ::GlobalSnapshot &IndexIVFRaBitQ::SnapshotGuard::get() const
{
    ASCEND_THROW_IF_NOT(snapshot_ != nullptr);
    return *snapshot_;
}
IndexIVFRaBitQ::IndexIVFRaBitQ(int numList, int dim, int nprobes, const std::string &metricType, int64_t resourceSize,
                               int quantBits, size_t retiredMemoryHighWatermark)
    : IndexIVF(numList, dim * 4, dim, nprobes, resourceSize),
      retiredMemoryHighWatermark(retiredMemoryHighWatermark == 0 ? DEFAULT_RETIRED_MEMORY_HIGH_WATERMARK
                                                                 : retiredMemoryHighWatermark),
      blockSize(IVF_RABITQ_BLOCK_SIZE),
      quantBits_(quantBits)
{
    ASCEND_THROW_IF_NOT(dim % CUBE_ALIGN == 0);
    ASCEND_THROW_IF_NOT_MSG(quantBits_ == 1 || quantBits_ == 2 || quantBits_ == 4,
                            "RaBitQ quantBits must be 1, 2, or 4");
    ASCEND_THROW_IF_NOT_MSG(quantBits_ != 2 || dim <= 512,
                            "2-bit RaBitQ POC supports dimensions up to 512 (query LUT UB limit)");
    ASCEND_THROW_IF_NOT_MSG(quantBits_ != 4 || dim <= 256,
                            "4-bit RaBitQ POC supports dimensions up to 256 (query LUT UB limit)");
    ASCEND_THROW_IF_NOT_MSG(metricType == "L2" || metricType == "IP", "Unsupported metric type!");
    if (metricType == "L2")
    {
        metric = MetricType::METRIC_L2;
    }
    else
    {
        metric = MetricType::METRIC_INNER_PRODUCT;
    }
    isTrained = false;
    searchBatchSizes = {64, 32, 16, 8, 4, 2, 1};  // supported batch size
    if (const char *batchEnv = std::getenv("IVFRABITQ_SEARCH_BATCH"))
    {
        if (batchEnv[0] != '\0')
        {
            std::vector<int> overrides;
            const size_t envLen = std::strlen(batchEnv);
            bool valid = batchEnv[envLen - 1] != ',';
            std::stringstream batchSs(batchEnv);
            std::string token;
            while (valid && std::getline(batchSs, token, ','))
            {
                errno = 0;
                char *end = nullptr;
                const long value = std::strtol(token.c_str(), &end, 10);
                while (end != nullptr && (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n'))
                {
                    ++end;
                }
                if (errno != 0 || end == token.c_str() || *end != '\0' || value <= 0 || value > INT_MAX)
                {
                    valid = false;
                    break;
                }
                const int b = static_cast<int>(value);
                if (std::find(overrides.begin(), overrides.end(), b) == overrides.end())
                {
                    overrides.push_back(b);
                }
            }
            if (!valid || overrides.empty())
            {
                APP_LOG_WARNING("Invalid IVFRABITQ_SEARCH_BATCH=%s; using default batch sizes.\n", batchEnv);
            }
            else
            {
                for (int b : searchBatchSizes)
                {
                    if (std::find(overrides.begin(), overrides.end(), b) == overrides.end())
                    {
                        overrides.push_back(b);
                    }
                }
                searchBatchSizes = std::move(overrides);
            }
        }
    }
    listArena_ = std::make_shared<DeviceMemArena>();
    // The base ctor has already applied resourceSize, so this is the temp memory size actually in
    // effect (the configured default when resourceSize < 0).
    const size_t executionMemorySize = resources.getResourceSize();
    readerContext = std::make_unique<ExecutionContext>(executionMemorySize);
    writerContext = std::make_unique<ExecutionContext>(executionMemorySize);
    initListStorage();
    originCentroidsOnDevice = CREATE_UNIQUE_PTR(DeviceVector<float>, MemorySpace::DEVICE_HUGEPAGE);
    originCentroidsOnDevice->resize(numList * dims);
    centroidsOnDevice = CREATE_UNIQUE_PTR(DeviceVector<float>, MemorySpace::DEVICE_HUGEPAGE);
    centroidsOnDevice->resize(numList * dims);
    OrthogonalMatrixOnDevice = CREATE_UNIQUE_PTR(DeviceVector<float>, MemorySpace::DEVICE_HUGEPAGE);
    OrthogonalMatrixOnDevice->resize(dims * dims);
    CentroidL2OnDevice = CREATE_UNIQUE_PTR(DeviceVector<float>, MemorySpace::DEVICE_HUGEPAGE);
    CentroidL2OnDevice->resize(numList);
    LUTMatrixOnDevice = CREATE_UNIQUE_PTR(DeviceVector<float>, MemorySpace::DEVICE_HUGEPAGE);
    LUTMatrixOnDevice->resize(SCAN_BIT * LUT_NUM * quantBits_);
    CentroidLUTOnDevice = CREATE_UNIQUE_PTR(DeviceVector<float>, MemorySpace::DEVICE_HUGEPAGE);
    CentroidLUTOnDevice->resize(numList * getCodePartBytes() * LUT_NUM);
    uploadLUTMatrix();
    distResultOnDevice = CREATE_UNIQUE_PTR(DeviceVector<float>, MemorySpace::DEVICE_HUGEPAGE);
    distResultSpace = CORE_NUM * GetRabitqBlockSlot();
    ASCEND_THROW_IF_NOT_MSG(RabitqDistResultFits(static_cast<size_t>(CORE_NUM), GetRabitqBlockSlot()),
                            "IVFRABITQ_BLOCK_SLOT is too large for the 2GiB distance result buffer");
    distResultOnDevice->resize(distResultSpace);
    // The window is the device's AI CPU count: that is how many of a window's queries the TopK kernel can
    // actually drain in parallel, so widening it only delays every finish. See TryResolveTopkGroupSize.
    // The index is routinely constructed before this thread has a device set, so a failure here is normal
    // and not fatal: the constant stands in until the first search retries the query (see
    // EnsureTopkGroupSizeResolved).
    // LEGACY is kept only as the A/B baseline; it is the same fill order as group=1, so it needs no
    // separate path beyond the kernel's contiguous addressing shortcut.
    topkLayoutMode_ = GetLayoutModeEnv("IVFRABITQ_TOPK_LAYOUT", aicpu::RABITQ_LAYOUT_GROUPED);
    topkGroupSize_ = aicpu::TOPK_IVF_RABITQ_AICPU_NUM;
    topkGroupSizeResolved_ = TryResolveTopkGroupSize(topkGroupSize_);
    if (topkLayoutMode_ == aicpu::RABITQ_LAYOUT_LEGACY)
    {
        topkGroupSize_ = 1;
        // Nothing left to resolve: LEGACY emits one query's blocks at a time regardless of the AI CPU count.
        topkGroupSizeResolved_ = true;
    }
    auto ret = resetL1TopkOp();
    ASCEND_THROW_IF_NOT_MSG(ret == APP_ERR_OK, "resetL1TopkOp failed!");
    ret = resetL1DistOp();
    ASCEND_THROW_IF_NOT_MSG(ret == APP_ERR_OK, "resetL1DistOp failed!");
    ret = resetL2DistOp();
    ASCEND_THROW_IF_NOT_MSG(ret == APP_ERR_OK, "resetL2DistOp failed!");
    ret = resetL2TopkOp();
    ASCEND_THROW_IF_NOT_MSG(ret == APP_ERR_OK, "resetL2TopkOp failed!");
    ret = resetCenterRotateL2Op();
    ASCEND_THROW_IF_NOT_MSG(ret == APP_ERR_OK, "resetCenterRotateL2Op failed!");
    ret = resetCenterLUTOp();
    ASCEND_THROW_IF_NOT_MSG(ret == APP_ERR_OK, "resetCenterLUTOp failed!");
    ret = resetIndexRotateL2Op();
    ASCEND_THROW_IF_NOT_MSG(ret == APP_ERR_OK, "resetIndexRotateL2Op failed!");
    ret = resetIndexCodeAndPreComputeOp();
    ASCEND_THROW_IF_NOT_MSG(ret == APP_ERR_OK, "resetIndexCodeAndPreComputeOp failed!");
    ret = resetQueryRotateL2Op();
    ASCEND_THROW_IF_NOT_MSG(ret == APP_ERR_OK, "resetQueryRotateL2Op failed!");
    ret = resetQueryLUTOp();
    ASCEND_THROW_IF_NOT_MSG(ret == APP_ERR_OK, "resetQueryLUTOp failed!");
}

std::unique_ptr<IndexIVFRaBitQ::GlobalSnapshot> IndexIVFRaBitQ::makeEmptySnapshot() const
{
    ASCEND_THROW_IF_NOT_MSG(listArena_ != nullptr, "listArena_ is null");

    // Base IndexIVF's deviceListData/deviceListIndices stay unused: RaBitQ keeps codes, factors and ids
    // in the snapshot's lists instead.
    auto snapshot = std::make_unique<GlobalSnapshot>();
    const size_t codePartBytes = getCodePartBytes();
    snapshot->lists.resizeFill(static_cast<size_t>(numLists),
                               [&](size_t)
                               {
                                   return std::make_shared<const ListStorage>(static_cast<size_t>(blockSize),
                                                                              IVF_RABITQ_TAIL_GROWTH, codePartBytes,
                                                                              listArena_);
                               });
    return snapshot;
}

void IndexIVFRaBitQ::initListStorage()
{
    activeSnapshot = makeEmptySnapshot();
    currentSnapshot.store(activeSnapshot.get(), std::memory_order_release);
}

std::unique_ptr<IndexIVFRaBitQ::GlobalSnapshot> IndexIVFRaBitQ::cloneSnapshot(const GlobalSnapshot &base) const
{
    return std::make_unique<GlobalSnapshot>(base);
}

size_t IndexIVFRaBitQ::retainedBytes(const GlobalSnapshot &snapshot) const
{
    // Reclamation leaves at most the hazard-protected retired snapshot. Skip chunks still held by active:
    // their slots may each have use_count()==1 even though active reaches the same slot through the chunk.
    // In exclusive chunks, list and segment refcounts accurately identify the device allocations that
    // dropping this snapshot would free, including lists changed after this version was retired.
    size_t bytes = 0;
    snapshot.lists.forEachInUniqueChunks(
        [&](const auto &list)
        {
            if (list.use_count() == 1)
            {
                bytes += list->codes.uniquelyOwnedBytes() + list->indexL1.uniquelyOwnedBytes() +
                         list->indexL2.uniquelyOwnedBytes() + list->ids.uniquelyOwnedBytes();
            }
        });
    return bytes;
}

void IndexIVFRaBitQ::reclaimRetiredSnapshots()
{
    const GlobalSnapshot *protectedSnapshot = readerHazard.load(std::memory_order_seq_cst);
    for (auto it = retiredSnapshots.begin(); it != retiredSnapshots.end();)
    {
        if (it->snapshot.get() == protectedSnapshot)
        {
            ++it;
            continue;
        }
        it = retiredSnapshots.erase(it);
    }
    // Erasing another version can make previously shared lists/segments exclusive to the pinned version.
    // Measure after all erases, not when first encountering the hazard, or the watermark undercounts it.
    retiredBytes = 0;
    for (auto &retired : retiredSnapshots)
    {
        retired.bytes = retainedBytes(*retired.snapshot);
        retiredBytes += retired.bytes;
    }
}

void IndexIVFRaBitQ::publishSnapshot(std::unique_ptr<GlobalSnapshot> snapshot)
{
    ASCEND_THROW_IF_NOT(activeSnapshot != nullptr);
    ASCEND_THROW_IF_NOT(snapshot != nullptr);
    ASCEND_THROW_IF_NOT(activeSnapshot->publishVer != std::numeric_limits<uint64_t>::max());
    snapshot->publishVer = activeSnapshot->publishVer + 1;

    // Reserve before the swap so a bad_alloc cannot strand the snapshot readers are already on.
    retiredSnapshots.reserve(retiredSnapshots.size() + 1);
    std::unique_ptr<GlobalSnapshot> old = std::move(activeSnapshot);
    activeSnapshot = std::move(snapshot);
    // Join the hazard store, reader validation and reclamation scan in the same SC order: either
    // validation sees the replacement, or the scan sees the reader's hazard before reclaiming `old`.
    currentSnapshot.store(activeSnapshot.get(), std::memory_order_seq_cst);

    // Provisional zero: recount after the swap and after unprotected retired versions release ownership.
    retiredSnapshots.push_back({std::move(old), 0});
    this->ntotal = activeSnapshot->total;
    reclaimRetiredSnapshots();
}

APP_ERROR IndexIVFRaBitQ::checkRetiredMemory()
{
    const auto drainError = readerDrainError.load(std::memory_order_acquire);
    APPERR_RETURN_IF_NOT_FMT(drainError == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                             "reader stream drain failed %d; retry a read or reset to recover before writing",
                             drainError);
    reclaimRetiredSnapshots();
    APPERR_RETURN_IF_NOT_FMT(retiredBytes <= retiredMemoryHighWatermark, APP_ERR_ACL_BAD_ALLOC,
                             "retired snapshots hold %zu bytes, above the %zu watermark; a long-running search is "
                             "pinning superseded list segments",
                             retiredBytes, retiredMemoryHighWatermark);
    return APP_ERR_OK;
}

IndexIVFRaBitQ::~IndexIVFRaBitQ()
{
    std::unique_lock<std::shared_mutex> lock(indexLock);
    std::lock_guard<std::mutex> writeLock(writerLock);
    if (readerContext != nullptr)
    {
        (void)synchronizeStream(readerContext->computeStream);
        (void)synchronizeStream(readerContext->aicpuStream);
    }
    if (writerContext != nullptr)
    {
        (void)synchronizeStream(writerContext->computeStream);
        (void)synchronizeStream(writerContext->aicpuStream);
    }
    readerHazard.store(nullptr, std::memory_order_release);
    currentSnapshot.store(nullptr, std::memory_order_release);
    // Segments hold raw pointers into listArena_, so drop every snapshot before the arena member is
    // destroyed.
    retiredSnapshots.clear();
    activeSnapshot.reset();
}

APP_ERROR IndexIVFRaBitQ::reset()
{
    std::unique_lock<std::shared_mutex> lock(indexLock);
    std::lock_guard<std::mutex> writeLock(writerLock);

    // Prepare all host allocations before draining or changing recovery/publication state. Empty lists
    // have no segments, so they can share the arena across Reset() without retaining slab pointers.
    auto empty = makeEmptySnapshot();

    // No device work may still reference the segments about to be freed. A failed reset keeps the old
    // snapshots and hazard alive; only a confirmed drain can clear the recovery state.
    const auto readerRet = drainReaderStreams();
    readerDrainError.store(readerRet, std::memory_order_release);
    APPERR_RETURN_IF_NOT_FMT(readerRet == ACL_SUCCESS, APP_ERR_INNER_ERROR, "reader stream recovery failed %d",
                             readerRet);
    if (writerContext != nullptr)
    {
        APPERR_RETURN_IF(synchronizeStream(writerContext->computeStream) != ACL_SUCCESS, APP_ERR_INNER_ERROR);
        APPERR_RETURN_IF(synchronizeStream(writerContext->aicpuStream) != ACL_SUCCESS, APP_ERR_INNER_ERROR);
    }

    // Must precede the arena reset: the segments being dropped point into its slabs. indexLock is held
    // exclusively, so no reader can be parked on a retired snapshot here.
    readerHazard.store(nullptr, std::memory_order_seq_cst);
    currentSnapshot.store(nullptr, std::memory_order_release);
    retiredSnapshots.clear();
    retiredBytes = 0;
    activeSnapshot.reset();

    listArena_->Reset();
    activeSnapshot = std::move(empty);
    currentSnapshot.store(activeSnapshot.get(), std::memory_order_release);
    maxListLength = 0;
    this->ntotal = 0;

    // 聚类中心、正交矩阵、LUT 和质心 L2 是训练结果，reset 后 add 仍要使用，不能释放。
    if (distResultOnDevice != nullptr)
    {
        distResultOnDevice->clear();
        distResultSpace = 0;
    }
    ClearCachedFilterPayload();
    blockDescLists_.clear();
    ivfRaBitQL2DistMultiUnsupported.clear();
    return APP_ERR_OK;
}

void IndexIVFRaBitQ::InvalidateCachedFilterPayload() { filterCacheEpoch.fetch_add(1, std::memory_order_release); }

void IndexIVFRaBitQ::ClearCachedFilterPayload()
{
    InvalidateCachedFilterPayload();
    if (cachedFilterPayload != nullptr)
    {
        cachedFilterPayload->clear();
    }
    cachedFilterSrc = nullptr;
    cachedFilterBytes = 0;
    cachedFilterMode = 0;
    cachedFilterNegate = 0;
    cachedFilterAux0 = 0;
    cachedFilterAux1 = 0;
    cachedFilterGeneration = 0;
    if (cachedPrefixFilterPayload != nullptr)
    {
        cachedPrefixFilterPayload->clear();
    }
    cachedPrefixFilterSrc = nullptr;
    cachedPrefixFilterBytes = 0;
    cachedPrefixFilterGeneration = 0;
}

APP_ERROR IndexIVFRaBitQ::EnsureFilterPayloadOnDevice(const RabitqIdFilterHost *idFilter, int64_t &selPtr)
{
    selPtr = 0;
    APPERR_RETURN_IF(idFilter == nullptr, APP_ERR_OK);
    const size_t payloadBytes = idFilter->payloadBytes();
    APPERR_RETURN_IF(payloadBytes == 0, APP_ERR_OK);

    const void *src = idFilter->payloadSrc();
    APPERR_RETURN_IF_NOT_LOG(src != nullptr, APP_ERR_INVALID_PARAM, "id filter payload is empty");

    constexpr size_t kRoaringAlign = aicpu::RABITQ_ROARING_FROZEN_ALIGN;
    const bool needAlign = (idFilter->mode == aicpu::RABITQ_ID_FILTER_ROARING);
    const size_t allocBytes = needAlign ? (payloadBytes + kRoaringAlign) : payloadBytes;

    const uint64_t epoch = filterCacheEpoch.load(std::memory_order_acquire);
    const bool cacheHit = (cachedFilterPayload != nullptr) && (cachedFilterPayload->size() >= allocBytes) &&
                          (cachedFilterSrc == src) && (cachedFilterBytes == payloadBytes) &&
                          (cachedFilterMode == idFilter->mode) && (cachedFilterNegate == idFilter->negate) &&
                          (cachedFilterAux0 == idFilter->aux0) && (cachedFilterAux1 == idFilter->aux1) &&
                          (cachedFilterGeneration == idFilter->generation) && (cachedFilterEpoch == epoch);
    auto alignedSelPtr = [&]() -> int64_t
    {
        uint8_t *base = cachedFilterPayload->data();
        if (!needAlign)
        {
            return static_cast<int64_t>(reinterpret_cast<uintptr_t>(base));
        }
        const uintptr_t addr = reinterpret_cast<uintptr_t>(base);
        const size_t off = (kRoaringAlign - (addr % kRoaringAlign)) % kRoaringAlign;
        return static_cast<int64_t>(reinterpret_cast<uintptr_t>(base + off));
    };
    if (cacheHit)
    {
        selPtr = alignedSelPtr();
        return APP_ERR_OK;
    }

    if (cachedFilterPayload == nullptr)
    {
        cachedFilterPayload = std::make_unique<DeviceVector<uint8_t>>();
    }
    if (cachedFilterPayload->size() < allocBytes)
    {
        cachedFilterPayload->resize(allocBytes, true);
    }
    uint8_t *dst = cachedFilterPayload->data();
    if (needAlign)
    {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
        const size_t off = (kRoaringAlign - (addr % kRoaringAlign)) % kRoaringAlign;
        dst += off;
    }
    auto retCopy = aclrtMemcpy(dst, payloadBytes, src, payloadBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT(retCopy == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy id filter payload to device failed %d",
                             retCopy);

    cachedFilterSrc = src;
    cachedFilterBytes = payloadBytes;
    cachedFilterMode = idFilter->mode;
    cachedFilterNegate = idFilter->negate;
    cachedFilterAux0 = idFilter->aux0;
    cachedFilterAux1 = idFilter->aux1;
    cachedFilterGeneration = idFilter->generation;
    cachedFilterEpoch = epoch;
    selPtr = alignedSelPtr();
    return APP_ERR_OK;
}

APP_ERROR IndexIVFRaBitQ::EnsurePrefixFilterPayloadOnDevice(const RabitqIdFilterHost *idFilter, int64_t &selPtr)
{
    selPtr = 0;
    APPERR_RETURN_IF(idFilter == nullptr || idFilter->sortedPrefixPayload.empty(), APP_ERR_OK);

    const void *src = idFilter->sortedPrefixPayload.data();
    const size_t payloadBytes = idFilter->sortedPrefixPayload.size();
    const uint64_t epoch = filterCacheEpoch.load(std::memory_order_acquire);
    const bool cacheHit = (cachedPrefixFilterPayload != nullptr) &&
                          (cachedPrefixFilterPayload->size() >= payloadBytes) && (cachedPrefixFilterSrc == src) &&
                          (cachedPrefixFilterBytes == payloadBytes) &&
                          (cachedPrefixFilterGeneration == idFilter->generation) && (cachedPrefixFilterEpoch == epoch);
    if (cacheHit)
    {
        selPtr = static_cast<int64_t>(reinterpret_cast<uintptr_t>(cachedPrefixFilterPayload->data()));
        return APP_ERR_OK;
    }

    if (cachedPrefixFilterPayload == nullptr)
    {
        cachedPrefixFilterPayload = std::make_unique<DeviceVector<uint8_t>>();
    }
    if (cachedPrefixFilterPayload->size() < payloadBytes)
    {
        cachedPrefixFilterPayload->resize(payloadBytes, true);
    }
    auto retCopy =
        aclrtMemcpy(cachedPrefixFilterPayload->data(), payloadBytes, src, payloadBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT(retCopy == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                             "copy prefix id filter payload to device failed %d", retCopy);

    cachedPrefixFilterSrc = src;
    cachedPrefixFilterBytes = payloadBytes;
    cachedPrefixFilterGeneration = idFilter->generation;
    cachedPrefixFilterEpoch = epoch;
    selPtr = static_cast<int64_t>(reinterpret_cast<uintptr_t>(cachedPrefixFilterPayload->data()));
    return APP_ERR_OK;
}

// Grows the writer's private list clone. An unsuccessful write discards the unpublished snapshot,
// after StreamDrainGuard has drained work that targets its segments.
void IndexIVFRaBitQ::ensureListCapacity(ListStorage &list, size_t newLen, aclrtStream stream)
{
    list.codes.ensureCapacity(newLen, stream);
    list.indexL1.ensureCapacity(newLen, stream);
    list.indexL2.ensureCapacity(newLen, stream);
    list.ids.ensureCapacity(newLen, stream);
}

size_t IndexIVFRaBitQ::getListLength(int listId) const
{
    ASCEND_THROW_IF_NOT((listId < numLists) && (listId >= 0));

    // Shared with searchImpl: without it reset() could free the arena while the snapshot is read.
    std::shared_lock<std::shared_mutex> lock(indexLock);
    SnapshotGuard guard(*this);
    const auto len = guard.get().lists[listId]->listLen;
    const auto ret = guard.finish();
    ASCEND_THROW_IF_NOT_FMT(ret == ACL_SUCCESS, "reader stream drain failed %d; snapshot remains protected", ret);
    return len;
}

void IndexIVFRaBitQ::uploadLUTMatrix()
{
    APP_LOG_INFO("IndexIVFRaBitQ  create LUTMatrix started\n");
    const int lutColumns = LUT_NUM * quantBits_;
    std::vector<float> LUTMatrix(SCAN_BIT * lutColumns, 0);
    for (int i = 0; i < SCAN_BIT; i++)
    {
        int mask = (1 << i);
        for (int j = 0; j < LUT_NUM; j++)
        {
            if (j & mask)
            {
                // The matmul emits adjacent 256-entry tables for bit planes
                // ordered from MSB to LSB (e.g. 4-bit weights 8, 4, 2, 1).
                for (int plane = 0; plane < quantBits_; ++plane)
                {
                    LUTMatrix[i * lutColumns + plane * LUT_NUM + j] = static_cast<float>(1 << (quantBits_ - 1 - plane));
                }
            }
        }
    }

    auto ret = aclrtMemcpy(LUTMatrixOnDevice->data(), LUTMatrixOnDevice->size() * sizeof(float), LUTMatrix.data(),
                           LUTMatrix.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    ASCEND_THROW_IF_NOT_FMT(ret == ACL_SUCCESS, "Failed to aclrtMemcpy LUTMatrix, result is: %d\n", ret);
}

APP_ERROR IndexIVFRaBitQ::updateCoarseCenterImpl(std::vector<float> &centerData)
{
    APPERR_RETURN_IF_NOT_FMT(centerData.size() == static_cast<size_t>(dims) * static_cast<size_t>(numLists),
                             APP_ERR_INVALID_PARAM, "the centerData size is %zu, not dims(%d) * numLists(%d) %d",
                             centerData.size(), dims, numLists, dims * numLists);

    using coarseCenterVerify::IsVerifyEnabled;
    using coarseCenterVerify::LogHostSampleRows;
    using coarseCenterVerify::LogMemcpyAudit;
    using coarseCenterVerify::LogStageDone;
    using coarseCenterVerify::VerifyCentroidL2SamplesD2H;
    using coarseCenterVerify::VerifyFullD2H;
    using coarseCenterVerify::VerifySamplesD2H;

    const size_t centroidBytes = static_cast<size_t>(dims) * static_cast<size_t>(numLists) * sizeof(float);
    if (IsVerifyEnabled())
    {
        LogMemcpyAudit("enter", numLists, dims, dims * static_cast<int>(sizeof(float)),
                       centerData.size() * sizeof(float), originCentroidsOnDevice->size() * sizeof(float),
                       centroidBytes);
        LogHostSampleRows("enter", centerData, numLists, dims);
    }

    // Exclusive: this replaces the centroids every list is encoded against, which no snapshot covers.
    std::unique_lock<std::shared_mutex> lock(indexLock);
    std::lock_guard<std::mutex> writeLock(writerLock);
    auto &mem = writerContext->memory;
    auto stream = writerContext->computeStream;
    StreamDrainGuard drainGuard(stream, writerContext->aicpuStream);

    AscendTensor<float, DIMS_2> originCentroids(mem, {numLists, dims}, stream);
    // 聚类中心传到npu
    auto ret = aclrtMemcpy(originCentroids.data(), originCentroids.getSizeInBytes(), centerData.data(),
                           dims * numLists * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    ASCEND_THROW_IF_NOT_FMT(ret == ACL_SUCCESS, "Failed to aclrtMemcpy CoarseCenter, result is: %d\n", ret);
    VerifySamplesD2H("originCentroids_temp", centerData, originCentroids.data(), numLists, dims);

    ret = aclrtMemcpy(originCentroidsOnDevice->data(), originCentroidsOnDevice->size() * sizeof(float),
                      centerData.data(), dims * numLists * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    ASCEND_THROW_IF_NOT_FMT(ret == ACL_SUCCESS, "Failed to aclrtMemcpy CoarseCenter, result is: %d\n", ret);
    VerifySamplesD2H("originCentroidsOnDevice", centerData, originCentroidsOnDevice->data(), numLists, dims);

    // c = Pcr, ||cr||^2 预计算
    AscendTensor<int32_t, DIMS_1> vectorSizeVec(mem, {1}, stream);
    AscendTensor<float, DIMS_2> centroidsDev(centroidsOnDevice->data(), {numLists, dims});
    AscendTensor<float, DIMS_2> rotatematrixDev(OrthogonalMatrixOnDevice->data(), {dims, dims});
    AscendTensor<float, DIMS_1> centroidsl2(CentroidL2OnDevice->data(), {numLists});
    std::vector<int32_t> vectorSize(1, 0);
    vectorSize[0] = numLists;
    ret = aclrtMemcpy(vectorSizeVec.data(), sizeof(int32_t), vectorSize.data(), sizeof(int32_t),
                      ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy vectorSize to device failed %d", ret);
    runCenterRotateL2Op(originCentroids, vectorSizeVec, rotatematrixDev, centroidsDev, centroidsl2, stream);
    ret = synchronizeStream(stream);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "synchronizeStream default stream: %i\n", ret);
    VerifySamplesD2H("centroidsOnDevice_rotated", centerData, centroidsOnDevice->data(), numLists, dims, false);
    VerifyFullD2H("centroidsOnDevice_rotated_full", centerData, centroidsOnDevice->data(), numLists, dims, false);
    VerifyCentroidL2SamplesD2H("CentroidL2", CentroidL2OnDevice->data(), numLists);

    // <x, c> LUT预计算
    AscendTensor<float, DIMS_2> centroidsrotate(centroidsOnDevice->data(), {numLists * dims / SCAN_BIT, SCAN_BIT});
    AscendTensor<float, DIMS_2> lutmatrixDev(LUTMatrixOnDevice->data(), {SCAN_BIT, LUT_NUM * quantBits_});
    AscendTensor<float, DIMS_2> centroidslut(CentroidLUTOnDevice->data(),
                                             {numLists * dims / SCAN_BIT, LUT_NUM * quantBits_});
    runCenterLUTOp(centroidsrotate, lutmatrixDev, centroidslut, stream);
    ret = synchronizeStream(stream);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "synchronizeStream default stream: %i\n", ret);
    LogStageDone("LUT precompute");

    return APP_ERR_OK;
}

APP_ERROR IndexIVFRaBitQ::resetCenterRotateL2Op()
{
    auto CenterRotateL2OpReset = [&](std::unique_ptr<AscendOperator> &op)
    {
        AscendOpDesc desc("RotateAndL2AtFP32");
        std::vector<int64_t> codesShape({numLists, dims});
        std::vector<int64_t> sizeShape({1});
        std::vector<int64_t> matrixShape({dims, dims});

        std::vector<int64_t> rotateResultShape({numLists, dims});
        std::vector<int64_t> l2ResultShape({numLists});
        desc.addInputTensorDesc(ACL_FLOAT, codesShape.size(), codesShape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_INT32, sizeShape.size(), sizeShape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_FLOAT, matrixShape.size(), matrixShape.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_FLOAT, rotateResultShape.size(), rotateResultShape.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_FLOAT, l2ResultShape.size(), l2ResultShape.data(), ACL_FORMAT_ND);
        op.reset();
        op = CREATE_UNIQUE_PTR(AscendOperator, desc);
        return op->init();
    };

    ivfRaBitQRotateL2Ops = std::unique_ptr<AscendOperator>(nullptr);
    APPERR_RETURN_IF_NOT_LOG(CenterRotateL2OpReset(ivfRaBitQRotateL2Ops), APP_ERR_ACL_OP_LOAD_MODEL_FAILED,
                             "IVFRaBitQ Rotate L2 FP32 distance op init failed");
    return APP_ERR_OK;
}

void IndexIVFRaBitQ::runCenterRotateL2Op(AscendTensor<float, DIMS_2> &centroid,
                                         AscendTensor<int32_t, DIMS_1> &vectorSize, AscendTensor<float, DIMS_2> &matrix,
                                         AscendTensor<float, DIMS_2> &rotateCentroid,
                                         AscendTensor<float, DIMS_1> &centroidl2, aclrtStream stream)
{
    AscendOperator *op = ivfRaBitQRotateL2Ops.get();
    ASCEND_THROW_IF_NOT(op);
    std::shared_ptr<std::vector<const aclDataBuffer *>> topkOpInput(new std::vector<const aclDataBuffer *>(),
                                                                    CommonUtils::AclInputBufferDelete);
    topkOpInput->emplace_back(aclCreateDataBuffer(centroid.data(), centroid.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(vectorSize.data(), vectorSize.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(matrix.data(), matrix.getSizeInBytes()));

    std::shared_ptr<std::vector<aclDataBuffer *>> topkOpOutput(new std::vector<aclDataBuffer *>(),
                                                               CommonUtils::AclOutputBufferDelete);
    topkOpOutput->emplace_back(aclCreateDataBuffer(rotateCentroid.data(), rotateCentroid.getSizeInBytes()));
    topkOpOutput->emplace_back(aclCreateDataBuffer(centroidl2.data(), centroidl2.getSizeInBytes()));
    op->exec(*topkOpInput, *topkOpOutput, stream);
}

APP_ERROR IndexIVFRaBitQ::resetCenterLUTOp()
{
    auto CenterLUTOpReset = [&](std::unique_ptr<AscendOperator> &op)
    {
        AscendOpDesc desc("MatmulAtFP32");
        std::vector<int64_t> codesShape({numLists * dims / SCAN_BIT, SCAN_BIT});
        std::vector<int64_t> matrixShape({SCAN_BIT, LUT_NUM * quantBits_});

        std::vector<int64_t> lutResultShape({numLists * dims / SCAN_BIT, LUT_NUM * quantBits_});
        desc.addInputTensorDesc(ACL_FLOAT, codesShape.size(), codesShape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_FLOAT, matrixShape.size(), matrixShape.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_FLOAT, lutResultShape.size(), lutResultShape.data(), ACL_FORMAT_ND);
        op.reset();
        op = CREATE_UNIQUE_PTR(AscendOperator, desc);
        return op->init();
    };

    ivfCenterLUTOps = std::unique_ptr<AscendOperator>(nullptr);
    APPERR_RETURN_IF_NOT_LOG(CenterLUTOpReset(ivfCenterLUTOps), APP_ERR_ACL_OP_LOAD_MODEL_FAILED,
                             "IVFRaBitQ Center LUT FP32 op init failed");
    return APP_ERR_OK;
}

void IndexIVFRaBitQ::runCenterLUTOp(AscendTensor<float, DIMS_2> &centroid, AscendTensor<float, DIMS_2> &matrix,
                                    AscendTensor<float, DIMS_2> &centroidlut, aclrtStream stream)
{
    AscendOperator *op = ivfCenterLUTOps.get();
    ASCEND_THROW_IF_NOT(op);
    std::shared_ptr<std::vector<const aclDataBuffer *>> topkOpInput(new std::vector<const aclDataBuffer *>(),
                                                                    CommonUtils::AclInputBufferDelete);
    topkOpInput->emplace_back(aclCreateDataBuffer(centroid.data(), centroid.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(matrix.data(), matrix.getSizeInBytes()));

    std::shared_ptr<std::vector<aclDataBuffer *>> topkOpOutput(new std::vector<aclDataBuffer *>(),
                                                               CommonUtils::AclOutputBufferDelete);
    topkOpOutput->emplace_back(aclCreateDataBuffer(centroidlut.data(), centroidlut.getSizeInBytes()));
    op->exec(*topkOpInput, *topkOpOutput, stream);
}

IndexIVFRaBitQ::ListStorage &IndexIVFRaBitQ::listForWrite(GlobalSnapshot &next, const GlobalSnapshot &base, int listId)
{
    if (next.lists[listId] == base.lists[listId])
    {
        auto listCopy = std::make_shared<ListStorage>(*base.lists[listId]);
        ListStorage &list = *listCopy;
        next.lists.set(static_cast<size_t>(listId), std::move(listCopy));
        return list;
    }
    // Already cloned earlier in this batch, and next is unpublished, so no reader can see it yet.
    return const_cast<ListStorage &>(*next.lists[listId]);
}

APP_ERROR IndexIVFRaBitQ::applyListAdd(GlobalSnapshot &next, const GlobalSnapshot &base, const ListAddRequest &req,
                                       aclrtStream stream, size_t *baseSlotOut)
{
    const int listId = req.listId;
    const size_t numVecs = req.numVecs;
    APPERR_RETURN_IF_NOT_FMT(listId >= 0 && listId < numLists, APP_ERR_INVALID_PARAM,
                             "the listId is %d, out of numLists(%d)", listId, numLists);
    if (numVecs == 0)
    {
        if (baseSlotOut != nullptr)
        {
            *baseSlotOut = next.lists[listId]->listLen;
        }
        return APP_ERR_OK;
    }
    APPERR_RETURN_IF_NOT(req.codes != nullptr && req.indices != nullptr, APP_ERR_INVALID_PARAM);

    ListStorage &list = listForWrite(next, base, listId);
    const size_t oldLen = list.listLen;
    APPERR_RETURN_IF_NOT_FMT(oldLen <= UINT32_MAX && numVecs <= UINT32_MAX - oldLen, APP_ERR_INVALID_PARAM,
                             "list slots exceed Location representability: oldLen=%zu, numVecs=%zu", oldLen, numVecs);
    const size_t newLen = oldLen + numVecs;
    if (baseSlotOut != nullptr)
    {
        *baseSlotOut = oldLen;
    }
    if (MemDebugEnabled())
    {
        static std::atomic<uint64_t> addLogSeq{0};
        uint64_t seq = addLogSeq.fetch_add(1, std::memory_order_relaxed) + 1;
        size_t every = MemDebugEvery();
        if (every > 0 && (seq % every == 0 || numVecs >= 100000))
        {
            MemDebugPrintf("[MemDebug] IndexIVFRaBitQ::addVectors listId=%d numVecs=%zu prevLen=%zu\n", listId, numVecs,
                           oldLen);
            LogHbm("IndexIVFRaBitQ_addVectors_before", -1);
        }
    }

    auto &mem = writerContext->memory;
    ensureListCapacity(list, newLen, stream);
    AscendTensor<float, DIMS_2> rotatematrixDev(OrthogonalMatrixOnDevice->data(), {dims, dims});
    AscendTensor<float, DIMS_2> centroidDev(centroidsOnDevice->data() + listId * dims, {1, dims});
    AscendTensor<float, DIMS_1> centroidl2Dev(CentroidL2OnDevice->data() + listId, {1});
    AscendTensor<int32_t, DIMS_1> vectorSizeVec(mem, {1}, stream);
    AscendTensor<float, DIMS_2> indexOriginVec(mem, {blockSize, dims}, stream);
    AscendTensor<float, DIMS_2> indexRotateVec(mem, {blockSize, dims}, stream);
    AscendTensor<float, DIMS_1> indexL2Vec(mem, {blockSize}, stream);
    std::vector<int32_t> vectorSize(1, 0);
    size_t inputOffset = 0;
    // One iteration per segment the input spans: a tile never crosses a segment boundary, so every op
    // writes into a single contiguous allocation.
    while (inputOffset < numVecs)
    {
        const size_t slot = oldLen + inputOffset;
        const size_t count =
            std::min(numVecs - inputOffset, static_cast<size_t>(blockSize) - slot % static_cast<size_t>(blockSize));
        // 原始索引向量传到npu
        auto ret = aclrtMemcpy(indexOriginVec.data(), count * dims * sizeof(float), req.codes + inputOffset * dims,
                               count * dims * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy index to device failed %d", ret);
        vectorSize[0] = static_cast<int32_t>(count);
        ret = aclrtMemcpy(vectorSizeVec.data(), sizeof(int32_t), vectorSize.data(), sizeof(int32_t),
                          ACL_MEMCPY_HOST_TO_DEVICE);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy vectorSize to device failed %d", ret);
        AscendTensor<float, DIMS_1> indexesl2(list.indexL2.slot(slot), {blockSize});
        AscendTensor<float, DIMS_1> indexesl1(list.indexL1.slot(slot), {blockSize});
        // Row width is getCodePartBytes(), not (dims + 7) / 8: multi-bit quantisation stores quantBits_
        // planes per dimension, so the 1-bit formula would under-size every row by that factor.
        AscendTensor<uint8_t, DIMS_2> indexCodes(list.codes.slot(slot),
                                                 {blockSize, static_cast<int>(getCodePartBytes())});
        // o = Por, ||or||^2 预计算
        runIndexRotateL2Op(indexOriginVec, vectorSizeVec, rotatematrixDev, indexRotateVec, indexL2Vec, stream);
        ret = synchronizeStream(stream);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "synchronizeStream writer stream: %i\n", ret);
        runIndexCodeAndPreComputeOp(vectorSizeVec, indexRotateVec, indexL2Vec, centroidDev, centroidl2Dev, indexCodes,
                                    indexesl2, indexesl1, stream);
        ret = synchronizeStream(stream);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "synchronizeStream writer stream: %i\n", ret);
        ret = aclrtMemcpy(list.ids.slot(slot), count * sizeof(idx_t), req.indices + inputOffset, count * sizeof(idx_t),
                          ACL_MEMCPY_HOST_TO_DEVICE);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy ids to device failed %d", ret);
        inputOffset += count;
    }
    list.codes.commitLength(newLen);
    list.indexL1.commitLength(newLen);
    list.indexL2.commitLength(newLen);
    list.ids.commitLength(newLen);
    list.listLen = newLen;
    next.maxStoredId = std::max(next.maxStoredId, MaxId(req.indices, numVecs));
    if (MemDebugEnabled() && listArena_ != nullptr)
    {
        static std::atomic<uint64_t> afterAddLogSeq{0};
        uint64_t seq = afterAddLogSeq.fetch_add(1, std::memory_order_relaxed) + 1;
        size_t every = MemDebugEvery();
        if (every > 0 && (seq % every == 0 || numVecs >= 100000))
        {
            MemDebugPrintf(
                "[MemDebug] IndexIVFRaBitQ::addVectors done listId=%d numVecs=%zu listLen=%zu "
                "codeSegments=%zu codeBytes=%zu pooled=%d arenaRequested=%zu arenaAllocs=%zu "
                "arenaReserved=%zu slabs=%zu retiredBytes=%zu\n",
                listId, numVecs, newLen, list.codes.segmentCount(), list.codes.allocatedBytes(),
                static_cast<int>(listArena_->IsPooled()), listArena_->AllocatedBytes(), listArena_->AllocationCount(),
                listArena_->TotalReservedBytes(), listArena_->SlabCount(), retiredBytes);
            LogHbm("IndexIVFRaBitQ_addVectors_after", -1);
        }
    }
    return APP_ERR_OK;
}

APP_ERROR IndexIVFRaBitQ::addVectorsBatch(const ListAddRequest *reqs, size_t count, size_t *baseSlotsOut)
{
    APPERR_RETURN_IF(count == 0, APP_ERR_OK);
    APPERR_RETURN_IF_NOT(reqs != nullptr, APP_ERR_INVALID_PARAM);

    std::shared_lock<std::shared_mutex> lock(indexLock);
    std::lock_guard<std::mutex> writeLock(writerLock);
    APPERR_RETURN_IF_NOT(activeSnapshot != nullptr, APP_ERR_INNER_ERROR);
    auto memRet = checkRetiredMemory();
    APPERR_RETURN_IF(memRet != APP_ERR_OK, memRet);

    InvalidateCachedFilterPayload();
    const GlobalSnapshot &base = *activeSnapshot;
    auto nextSnapshot = cloneSnapshot(base);
    auto stream = writerContext->computeStream;
    StreamDrainGuard drainGuard(stream, writerContext->aicpuStream);

    size_t totalAdded = 0;
    size_t maxAddedListLen = 0;
    for (size_t i = 0; i < count; ++i)
    {
        size_t baseSlot = 0;
        // On failure nextSnapshot is discarded unpublished, so the lists it cloned are freed and the
        // active snapshot is left exactly as it was.
        auto ret = applyListAdd(*nextSnapshot, base, reqs[i], stream, &baseSlot);
        APPERR_RETURN_IF(ret != APP_ERR_OK, ret);
        if (baseSlotsOut != nullptr)
        {
            baseSlotsOut[i] = baseSlot;
        }
        totalAdded += reqs[i].numVecs;
        maxAddedListLen = std::max(maxAddedListLen, nextSnapshot->lists[reqs[i].listId]->listLen);
    }
    // An all-empty batch would otherwise retire the active snapshot to publish an identical one.
    APPERR_RETURN_IF(totalAdded == 0, APP_ERR_OK);

    nextSnapshot->total += totalAdded;
    publishSnapshot(std::move(nextSnapshot));
    maxListLength = utils::roundUp(std::max(maxListLength, static_cast<int>(maxAddedListLen)), CUBE_ALIGN);
    return APP_ERR_OK;
}

APP_ERROR IndexIVFRaBitQ::addVectors(int listId, size_t numVecs, const float *codes, const idx_t *indices,
                                     size_t *baseSlotOut)
{
    ListAddRequest req{listId, numVecs, codes, indices};
    return addVectorsBatch(&req, 1, baseSlotOut);
}

APP_ERROR IndexIVFRaBitQ::resetIndexRotateL2Op()
{
    auto IndexRotateL2OpReset = [&](std::unique_ptr<AscendOperator> &op)
    {
        AscendOpDesc desc("RotateAndL2AtFP32");
        std::vector<int64_t> codesShape({blockSize, dims});
        std::vector<int64_t> sizeShape({1});
        std::vector<int64_t> matrixShape({dims, dims});

        std::vector<int64_t> rotateResultShape({blockSize, dims});
        std::vector<int64_t> l2ResultShape({blockSize});
        desc.addInputTensorDesc(ACL_FLOAT, codesShape.size(), codesShape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_INT32, sizeShape.size(), sizeShape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_FLOAT, matrixShape.size(), matrixShape.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_FLOAT, rotateResultShape.size(), rotateResultShape.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_FLOAT, l2ResultShape.size(), l2ResultShape.data(), ACL_FORMAT_ND);
        op.reset();
        op = CREATE_UNIQUE_PTR(AscendOperator, desc);
        return op->init();
    };

    ivfRaBitQIndexRotateL2Ops = std::unique_ptr<AscendOperator>(nullptr);
    APPERR_RETURN_IF_NOT_LOG(IndexRotateL2OpReset(ivfRaBitQIndexRotateL2Ops), APP_ERR_ACL_OP_LOAD_MODEL_FAILED,
                             "IVFRaBitQ Rotate L2 FP32 distance op init failed");
    return APP_ERR_OK;
}

void IndexIVFRaBitQ::runIndexRotateL2Op(AscendTensor<float, DIMS_2> &index, AscendTensor<int32_t, DIMS_1> &vectorSize,
                                        AscendTensor<float, DIMS_2> &matrix, AscendTensor<float, DIMS_2> &rotateIndex,
                                        AscendTensor<float, DIMS_1> &indexl2, aclrtStream stream)
{
    AscendOperator *op = ivfRaBitQIndexRotateL2Ops.get();
    ASCEND_THROW_IF_NOT(op);
    std::shared_ptr<std::vector<const aclDataBuffer *>> topkOpInput(new std::vector<const aclDataBuffer *>(),
                                                                    CommonUtils::AclInputBufferDelete);
    topkOpInput->emplace_back(aclCreateDataBuffer(index.data(), index.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(vectorSize.data(), vectorSize.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(matrix.data(), matrix.getSizeInBytes()));

    std::shared_ptr<std::vector<aclDataBuffer *>> topkOpOutput(new std::vector<aclDataBuffer *>(),
                                                               CommonUtils::AclOutputBufferDelete);
    topkOpOutput->emplace_back(aclCreateDataBuffer(rotateIndex.data(), rotateIndex.getSizeInBytes()));
    topkOpOutput->emplace_back(aclCreateDataBuffer(indexl2.data(), indexl2.getSizeInBytes()));
    op->exec(*topkOpInput, *topkOpOutput, stream);
}

APP_ERROR IndexIVFRaBitQ::resetIndexCodeAndPreComputeOp()
{
    auto IndexCodeAndPreComputeOpReset = [&](std::unique_ptr<AscendOperator> &op)
    {
        AscendOpDesc desc("IndexCodeAndPrecompute");
        std::vector<int64_t> sizeShape({1});
        std::vector<int64_t> indexShape({blockSize, dims});
        std::vector<int64_t> indexl2Shape({blockSize});
        std::vector<int64_t> centroidShape({1, dims});
        std::vector<int64_t> centroidl2Shape({1});

        std::vector<int64_t> indexCodeShape({blockSize, static_cast<int64_t>(getCodePartBytes())});
        std::vector<int64_t> l2ResultShape({blockSize});
        std::vector<int64_t> l1ResultShape({blockSize});
        desc.addInputTensorDesc(ACL_INT32, sizeShape.size(), sizeShape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_FLOAT, indexShape.size(), indexShape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_FLOAT, indexl2Shape.size(), indexl2Shape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_FLOAT, centroidShape.size(), centroidShape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_FLOAT, centroidl2Shape.size(), centroidl2Shape.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_UINT8, indexCodeShape.size(), indexCodeShape.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_FLOAT, l2ResultShape.size(), l2ResultShape.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_FLOAT, l1ResultShape.size(), l1ResultShape.data(), ACL_FORMAT_ND);
        if (this->metric == MetricType::METRIC_L2)
        {
            aclopSetAttrInt(desc.opAttr, "metric_type", 0);
        }
        else if (this->metric == MetricType::METRIC_INNER_PRODUCT)
        {
            aclopSetAttrInt(desc.opAttr, "metric_type", 1);
        }
        aclopSetAttrInt(desc.opAttr, "quant_bits", quantBits_);

        op.reset();
        op = CREATE_UNIQUE_PTR(AscendOperator, desc);
        return op->init();
    };

    ivfRaBitQIndexCodeAndPreComputeOps = std::unique_ptr<AscendOperator>(nullptr);
    APPERR_RETURN_IF_NOT_LOG(IndexCodeAndPreComputeOpReset(ivfRaBitQIndexCodeAndPreComputeOps),
                             APP_ERR_ACL_OP_LOAD_MODEL_FAILED, "IVFRaBitQ Index PreCompute FP32 op init failed");
    return APP_ERR_OK;
}

void IndexIVFRaBitQ::runIndexCodeAndPreComputeOp(
    AscendTensor<int32_t, DIMS_1> &vectorSize, AscendTensor<float, DIMS_2> &index, AscendTensor<float, DIMS_1> &indexl2,
    AscendTensor<float, DIMS_2> &centroid, AscendTensor<float, DIMS_1> &centroidl2,
    AscendTensor<uint8_t, DIMS_2> &indexCodes, AscendTensor<float, DIMS_1> &l2Result,
    AscendTensor<float, DIMS_1> &l1Result, aclrtStream stream)
{
    AscendOperator *op = ivfRaBitQIndexCodeAndPreComputeOps.get();
    ASCEND_THROW_IF_NOT(op);
    std::shared_ptr<std::vector<const aclDataBuffer *>> topkOpInput(new std::vector<const aclDataBuffer *>(),
                                                                    CommonUtils::AclInputBufferDelete);
    topkOpInput->emplace_back(aclCreateDataBuffer(vectorSize.data(), vectorSize.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(index.data(), index.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(indexl2.data(), indexl2.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(centroid.data(), centroid.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(centroidl2.data(), centroidl2.getSizeInBytes()));

    std::shared_ptr<std::vector<aclDataBuffer *>> topkOpOutput(new std::vector<aclDataBuffer *>(),
                                                               CommonUtils::AclOutputBufferDelete);
    topkOpOutput->emplace_back(aclCreateDataBuffer(indexCodes.data(), indexCodes.getSizeInBytes()));
    topkOpOutput->emplace_back(aclCreateDataBuffer(l2Result.data(), l2Result.getSizeInBytes()));
    topkOpOutput->emplace_back(aclCreateDataBuffer(l1Result.data(), l1Result.getSizeInBytes()));
    op->exec(*topkOpInput, *topkOpOutput, stream);
}

APP_ERROR IndexIVFRaBitQ::resetQueryRotateL2Op()
{
    auto queryRotateL2OpReset = [&](std::unique_ptr<AscendOperator> &op, int batch)
    {
        AscendOpDesc desc("RotateAndL2AtFP32");
        std::vector<int64_t> queryShape({batch, dims});
        std::vector<int64_t> sizeShape({1});
        std::vector<int64_t> matrixShape({dims, dims});

        std::vector<int64_t> rotateResultShape({batch, dims});
        std::vector<int64_t> l2ResultShape({batch});
        desc.addInputTensorDesc(ACL_FLOAT, queryShape.size(), queryShape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_INT32, sizeShape.size(), sizeShape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_FLOAT, matrixShape.size(), matrixShape.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_FLOAT, rotateResultShape.size(), rotateResultShape.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_FLOAT, l2ResultShape.size(), l2ResultShape.data(), ACL_FORMAT_ND);
        op.reset();
        op = CREATE_UNIQUE_PTR(AscendOperator, desc);
        return op->init();
    };
    for (auto batch : searchBatchSizes)
    {
        queryRotateL2Ops[batch] = std::unique_ptr<AscendOperator>(nullptr);
        APPERR_RETURN_IF_NOT_LOG(queryRotateL2OpReset(queryRotateL2Ops[batch], batch), APP_ERR_ACL_OP_LOAD_MODEL_FAILED,
                                 "L1 distance op init failed");
    }
    return APP_ERR_OK;
}

void IndexIVFRaBitQ::runQueryRotateL2Op(int batch, AscendTensor<float, DIMS_2> &queries,
                                        AscendTensor<int32_t, DIMS_1> &vectorSize, AscendTensor<float, DIMS_2> &matrix,
                                        AscendTensor<float, DIMS_2> &rotateQueries,
                                        AscendTensor<float, DIMS_1> &queryl2, aclrtStream stream)
{
    AscendOperator *op = nullptr;
    if (queryRotateL2Ops.find(batch) != queryRotateL2Ops.end())
    {
        op = queryRotateL2Ops[batch].get();
    }
    ASCEND_THROW_IF_NOT(op);
    std::shared_ptr<std::vector<const aclDataBuffer *>> topkOpInput(new std::vector<const aclDataBuffer *>(),
                                                                    CommonUtils::AclInputBufferDelete);
    topkOpInput->emplace_back(aclCreateDataBuffer(queries.data(), queries.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(vectorSize.data(), vectorSize.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(matrix.data(), matrix.getSizeInBytes()));

    std::shared_ptr<std::vector<aclDataBuffer *>> topkOpOutput(new std::vector<aclDataBuffer *>(),
                                                               CommonUtils::AclOutputBufferDelete);
    topkOpOutput->emplace_back(aclCreateDataBuffer(rotateQueries.data(), rotateQueries.getSizeInBytes()));
    topkOpOutput->emplace_back(aclCreateDataBuffer(queryl2.data(), queryl2.getSizeInBytes()));
    op->exec(*topkOpInput, *topkOpOutput, stream);
}

APP_ERROR IndexIVFRaBitQ::resetQueryLUTOp()
{
    auto queryLUTOpReset = [&](std::unique_ptr<AscendOperator> &op, int batch)
    {
        AscendOpDesc desc("MatmulAtFP32");
        std::vector<int64_t> queryShape({batch * dims / SCAN_BIT, SCAN_BIT});
        std::vector<int64_t> matrixShape({SCAN_BIT, LUT_NUM * quantBits_});

        std::vector<int64_t> lutResultShape({batch * dims / SCAN_BIT, LUT_NUM * quantBits_});
        desc.addInputTensorDesc(ACL_FLOAT, queryShape.size(), queryShape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_FLOAT, matrixShape.size(), matrixShape.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_FLOAT, lutResultShape.size(), lutResultShape.data(), ACL_FORMAT_ND);
        op.reset();
        op = CREATE_UNIQUE_PTR(AscendOperator, desc);
        return op->init();
    };
    for (auto batch : searchBatchSizes)
    {
        queryLUTOps[batch] = std::unique_ptr<AscendOperator>(nullptr);
        APPERR_RETURN_IF_NOT_LOG(queryLUTOpReset(queryLUTOps[batch], batch), APP_ERR_ACL_OP_LOAD_MODEL_FAILED,
                                 "IVFRaBitQ Query LUT FP32 op init failed");
    }
    return APP_ERR_OK;
}

void IndexIVFRaBitQ::runQueryLUTOp(int batch, AscendTensor<float, DIMS_2> &queries, AscendTensor<float, DIMS_2> &matrix,
                                   AscendTensor<float, DIMS_2> &querieslut, aclrtStream stream)
{
    AscendOperator *op = nullptr;
    if (queryLUTOps.find(batch) != queryLUTOps.end())
    {
        op = queryLUTOps[batch].get();
    }
    ASCEND_THROW_IF_NOT(op);
    std::shared_ptr<std::vector<const aclDataBuffer *>> topkOpInput(new std::vector<const aclDataBuffer *>(),
                                                                    CommonUtils::AclInputBufferDelete);
    topkOpInput->emplace_back(aclCreateDataBuffer(queries.data(), queries.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(matrix.data(), matrix.getSizeInBytes()));

    std::shared_ptr<std::vector<aclDataBuffer *>> topkOpOutput(new std::vector<aclDataBuffer *>(),
                                                               CommonUtils::AclOutputBufferDelete);
    topkOpOutput->emplace_back(aclCreateDataBuffer(querieslut.data(), querieslut.getSizeInBytes()));
    op->exec(*topkOpInput, *topkOpOutput, stream);
}

APP_ERROR IndexIVFRaBitQ::resetL1TopkOp()
{
    auto topkCompOpReset = [&](std::unique_ptr<AscendOperator> &op, int64_t batch)
    {
        AscendOpDesc desc("TopkFlatFp32");
        std::vector<int64_t> shape0{1, batch, numLists};
        std::vector<int64_t> shape1{1, batch, numLists / IVF_RABITQ_BURST_LEN * 2};
        std::vector<int64_t> shape2{1, CORE_NUM, SIZE_ALIGN};
        std::vector<int64_t> shape3{1, CORE_NUM, FLAG_SIZE};
        std::vector<int64_t> shape4{aicpu::TOPK_FLAT_ATTR_IDX_COUNT};
        std::vector<int64_t> shape5{batch, 0};

        desc.addInputTensorDesc(ACL_FLOAT, shape0.size(), shape0.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_FLOAT, shape1.size(), shape1.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_UINT32, shape2.size(), shape2.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_UINT16, shape3.size(), shape3.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_INT64, shape4.size(), shape4.data(), ACL_FORMAT_ND);

        desc.addOutputTensorDesc(ACL_FLOAT, shape5.size(), shape5.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_INT64, shape5.size(), shape5.data(), ACL_FORMAT_ND);
        op.reset();
        op = CREATE_UNIQUE_PTR(AscendOperator, desc);
        return op->init();
    };

    for (auto batch : searchBatchSizes)
    {
        topkFp32[batch] = std::unique_ptr<AscendOperator>(nullptr);
        APPERR_RETURN_IF_NOT_LOG(topkCompOpReset(topkFp32[batch], batch), APP_ERR_ACL_OP_LOAD_MODEL_FAILED,
                                 "topk op init failed");
    }
    return APP_ERR_OK;
}

void IndexIVFRaBitQ::runL1TopkOp(AscendTensor<float, DIMS_2> &dists, AscendTensor<float, DIMS_2> &vmdists,
                                 AscendTensor<uint32_t, DIMS_2> &sizes, AscendTensor<uint16_t, DIMS_2> &flags,
                                 AscendTensor<int64_t, DIMS_1> &attrs, AscendTensor<float, DIMS_2> &outdists,
                                 AscendTensor<int64_t, DIMS_2> &outlabel, aclrtStream stream)
{
    AscendOperator *op = nullptr;
    int batch = dists.getSize(0);
    if (topkFp32.find(batch) != topkFp32.end())
    {
        op = topkFp32[batch].get();
    }
    ASCEND_THROW_IF_NOT(op);
    AscendTensor<float, DIMS_3> distsTopk(dists.data(), {1, batch, numLists});
    AscendTensor<float, DIMS_3> vmdistsTopk(vmdists.data(), {1, batch, numLists / IVF_RABITQ_BURST_LEN * 2});
    AscendTensor<uint32_t, DIMS_3> sizesTopk(sizes.data(), {1, CORE_NUM, SIZE_ALIGN});
    AscendTensor<uint16_t, DIMS_3> flagsTopk(flags.data(), {1, CORE_NUM, FLAG_SIZE});
    std::shared_ptr<std::vector<const aclDataBuffer *>> topkOpInput(new std::vector<const aclDataBuffer *>(),
                                                                    CommonUtils::AclInputBufferDelete);
    topkOpInput->emplace_back(aclCreateDataBuffer(distsTopk.data(), distsTopk.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(vmdistsTopk.data(), vmdistsTopk.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(sizesTopk.data(), sizesTopk.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(flagsTopk.data(), flagsTopk.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(attrs.data(), attrs.getSizeInBytes()));

    std::shared_ptr<std::vector<aclDataBuffer *>> topkOpOutput(new std::vector<aclDataBuffer *>(),
                                                               CommonUtils::AclOutputBufferDelete);
    topkOpOutput->emplace_back(aclCreateDataBuffer(outdists.data(), outdists.getSizeInBytes()));
    topkOpOutput->emplace_back(aclCreateDataBuffer(outlabel.data(), outlabel.getSizeInBytes()));

    op->exec(*topkOpInput, *topkOpOutput, stream);
}

APP_ERROR IndexIVFRaBitQ::resetL1DistOp()
{
    auto l1DisOpReset = [&](std::unique_ptr<AscendOperator> &op, int batch)
    {
        AscendOpDesc desc("DistanceFlatL2MinsAtFP32");
        std::vector<int64_t> queryShape({batch, dims});
        std::vector<int64_t> codesShape({numLists, dims});
        std::vector<int64_t> codesSqrSum({numLists});
        std::vector<int64_t> distResultShape({batch, numLists});
        std::vector<int64_t> minResultShape({batch, numLists / IVF_RABITQ_BURST_LEN * 2});
        std::vector<int64_t> flagShapeShape({CORE_NUM, 16});
        desc.addInputTensorDesc(ACL_FLOAT, queryShape.size(), queryShape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_FLOAT, codesShape.size(), codesShape.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_FLOAT, codesSqrSum.size(), codesSqrSum.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_FLOAT, distResultShape.size(), distResultShape.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_FLOAT, minResultShape.size(), minResultShape.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_UINT16, flagShapeShape.size(), flagShapeShape.data(), ACL_FORMAT_ND);
        op.reset();
        op = CREATE_UNIQUE_PTR(AscendOperator, desc);
        return op->init();
    };
    for (auto batch : searchBatchSizes)
    {
        l1DistFp32Ops[batch] = std::unique_ptr<AscendOperator>(nullptr);
        APPERR_RETURN_IF_NOT_LOG(l1DisOpReset(l1DistFp32Ops[batch], batch), APP_ERR_ACL_OP_LOAD_MODEL_FAILED,
                                 "L1 distance op init failed");
    }
    return APP_ERR_OK;
}

void IndexIVFRaBitQ::runL1DistOp(int batch, AscendTensor<float, DIMS_2> &queries,
                                 AscendTensor<float, DIMS_2> &centroidsDev, AscendTensor<float, DIMS_2> &dists,
                                 AscendTensor<float, DIMS_2> &vmdists, AscendTensor<uint16_t, DIMS_2> &opFlag,
                                 aclrtStream stream)
{
    AscendOperator *op = nullptr;
    if (l1DistFp32Ops.find(batch) != l1DistFp32Ops.end())
    {
        op = l1DistFp32Ops[batch].get();
    }
    ASCEND_THROW_IF_NOT(op);
    AscendTensor<float, DIMS_1> centroidsSqrSum(CentroidL2OnDevice->data(), {numLists});
    std::shared_ptr<std::vector<const aclDataBuffer *>> topkOpInput(new std::vector<const aclDataBuffer *>(),
                                                                    CommonUtils::AclInputBufferDelete);
    topkOpInput->emplace_back(aclCreateDataBuffer(queries.data(), queries.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(centroidsDev.data(), centroidsDev.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(centroidsSqrSum.data(), centroidsSqrSum.getSizeInBytes()));

    std::shared_ptr<std::vector<aclDataBuffer *>> topkOpOutput(new std::vector<aclDataBuffer *>(),
                                                               CommonUtils::AclOutputBufferDelete);
    topkOpOutput->emplace_back(aclCreateDataBuffer(dists.data(), dists.getSizeInBytes()));
    topkOpOutput->emplace_back(aclCreateDataBuffer(vmdists.data(), vmdists.getSizeInBytes()));
    topkOpOutput->emplace_back(aclCreateDataBuffer(opFlag.data(), opFlag.getSizeInBytes()));
    op->exec(*topkOpInput, *topkOpOutput, stream);
}

APP_ERROR IndexIVFRaBitQ::resetL2TopkOp()
{
    auto topkCompOpReset = [&](std::unique_ptr<AscendOperator> &op, int64_t batch)
    {
        AscendOpDesc desc("TopkIvfRabitqFp32");
        const int64_t blockSlot = static_cast<int64_t>(GetRabitqBlockSlot());
        std::vector<int64_t> shape0{0, blockSlot};
        std::vector<int64_t> shape1{0, (blockSlot + IVF_RABITQ_BURST_LEN - 1) / IVF_RABITQ_BURST_LEN * 2};
        std::vector<int64_t> shape2{0, 1};
        std::vector<int64_t> shape3{0, 1};
        std::vector<int64_t> shape4{batch};
        std::vector<int64_t> shape5{0, 32};
        std::vector<int64_t> shape6{aicpu::TOPK_IVF_RABITQ_ATTR_IDX_COUNT};
        std::vector<int64_t> shapeSlots{batch, 0};

        std::vector<int64_t> shape7{batch, 0};

        desc.addInputTensorDesc(ACL_FLOAT, shape0.size(), shape0.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_FLOAT, shape1.size(), shape1.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_INT64, shape2.size(), shape2.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_UINT32, shape3.size(), shape3.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_INT64, shape4.size(), shape4.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_UINT16, shape5.size(), shape5.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_INT64, shape6.size(), shape6.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_INT64, shapeSlots.size(), shapeSlots.data(), ACL_FORMAT_ND);

        desc.addOutputTensorDesc(ACL_FLOAT, shape7.size(), shape7.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_UINT64, shape7.size(), shape7.data(), ACL_FORMAT_ND);

        op.reset();
        op = CREATE_UNIQUE_PTR(AscendOperator, desc);
        return op->init();
    };

    for (auto batch : searchBatchSizes)
    {
        topkL2Fp32[batch] = std::unique_ptr<AscendOperator>(nullptr);
        APPERR_RETURN_IF_NOT_LOG(topkCompOpReset(topkL2Fp32[batch], batch), APP_ERR_ACL_OP_LOAD_MODEL_FAILED,
                                 "l2 topk op init failed");
    }

    return APP_ERR_OK;
}

void IndexIVFRaBitQ::runL2TopkOp(
    int batch, AscendTensor<float, DIMS_2, size_t> &distResult, AscendTensor<float, DIMS_2, size_t> &vmdistResult,
    AscendTensor<int64_t, DIMS_2, size_t> &ids, AscendTensor<uint32_t, DIMS_2, size_t> &sizes,
    AscendTensor<int64_t, DIMS_1, size_t> &blockNumPerQ, AscendTensor<uint16_t, DIMS_2, size_t> &flags,
    AscendTensor<int64_t, DIMS_1> &attrs, AscendTensor<int64_t, DIMS_2, size_t> &blockSlots,
    AscendTensor<float, DIMS_2, size_t> &outdists, AscendTensor<uint64_t, DIMS_2, size_t> &outlabel, aclrtStream stream)
{
    std::vector<const AscendTensorBase *> input{&distResult,   &vmdistResult, &ids,   &sizes,
                                                &blockNumPerQ, &flags,        &attrs, &blockSlots};
    std::vector<const AscendTensorBase *> output{&outdists, &outlabel};
    AscendOperator *op = nullptr;
    if (topkL2Fp32.find(batch) != topkL2Fp32.end())
    {
        op = topkL2Fp32[batch].get();
    }
    ASCEND_THROW_IF_NOT(op);
    std::shared_ptr<std::vector<const aclDataBuffer *>> topkOpInput(new std::vector<const aclDataBuffer *>(),
                                                                    CommonUtils::AclInputBufferDelete);
    for (auto tensor : input)
    {
        topkOpInput->emplace_back(aclCreateDataBuffer(tensor->getVoidData(), tensor->getSizeInBytes()));
    }
    std::shared_ptr<std::vector<aclDataBuffer *>> topkOpOutput(new std::vector<aclDataBuffer *>(),
                                                               CommonUtils::AclOutputBufferDelete);
    for (auto tensor : output)
    {
        topkOpOutput->emplace_back(aclCreateDataBuffer(tensor->getVoidData(), tensor->getSizeInBytes()));
    }
    op->exec(*topkOpInput, *topkOpOutput, stream);
}

bool IndexIVFRaBitQ::l2DisOpReset(std::unique_ptr<AscendOperator> &op, int64_t batch, int64_t rowSlots)
{
    AscendOpDesc desc;
    const int64_t rowDim = rowSlots >= 0 ? rowSlots : static_cast<int64_t>(CORE_NUM);
    const int64_t blockSlot = static_cast<int64_t>(GetRabitqBlockSlot());
    std::vector<int64_t> queryl2Shape({batch});
    std::vector<int64_t> querylutShape({batch * static_cast<int64_t>(getCodePartBytes()), LUT_NUM});
    std::vector<int64_t> centroidslutShape({numLists * static_cast<int64_t>(getCodePartBytes()), LUT_NUM});
    std::vector<int64_t> queryidShape({rowDim});
    std::vector<int64_t> centroidsidShape({rowDim});
    std::vector<int64_t> centroidsl2Shape({rowDim});
    std::vector<int64_t> codesShape({blockSlot, static_cast<int64_t>(getCodePartBytes())});
    std::vector<int64_t> offsetShape({rowDim});
    std::vector<int64_t> sizeShape({rowDim});
    std::vector<int64_t> indexl2Shape({blockSlot});
    std::vector<int64_t> indexl1Shape({blockSlot});
    std::vector<int64_t> indexesl2offsetShape({rowDim});
    std::vector<int64_t> indexesl1offsetShape({rowDim});
    std::vector<int64_t> idsShape({rowDim});
    std::vector<int64_t> distFilterAttrsShape({5});
    std::vector<int64_t> distResultShape({rowDim, blockSlot});
    std::vector<int64_t> mixResultShape({rowDim, (blockSlot + IVF_RABITQ_BURST_LEN - 1) / IVF_RABITQ_BURST_LEN * 2});
    std::vector<int64_t> flagShapeShape({rowDim, 32});
    const bool useSimt = UseRabitqSimtDistance();
    if (useSimt)
    {
        desc.setOpName("DistanceIVFRabitqL2FP32Simt");
    }
    else
    {
        desc.setOpName("DistanceIVFRabitqL2FP32");
    }
    desc.addInputTensorDesc(ACL_FLOAT, queryl2Shape.size(), queryl2Shape.data(), ACL_FORMAT_ND);
    desc.addInputTensorDesc(ACL_FLOAT, querylutShape.size(), querylutShape.data(), ACL_FORMAT_ND);
    desc.addInputTensorDesc(ACL_FLOAT, centroidslutShape.size(), centroidslutShape.data(), ACL_FORMAT_ND);
    desc.addInputTensorDesc(ACL_UINT32, queryidShape.size(), queryidShape.data(), ACL_FORMAT_ND);
    desc.addInputTensorDesc(ACL_UINT32, centroidsidShape.size(), centroidsidShape.data(), ACL_FORMAT_ND);
    desc.addInputTensorDesc(ACL_FLOAT, centroidsl2Shape.size(), centroidsl2Shape.data(), ACL_FORMAT_ND);
    desc.addInputTensorDesc(ACL_UINT8, codesShape.size(), codesShape.data(), ACL_FORMAT_ND);
    desc.addInputTensorDesc(ACL_UINT64, offsetShape.size(), offsetShape.data(), ACL_FORMAT_ND);
    desc.addInputTensorDesc(ACL_UINT32, sizeShape.size(), sizeShape.data(), ACL_FORMAT_ND);
    desc.addInputTensorDesc(ACL_FLOAT, indexl2Shape.size(), indexl2Shape.data(), ACL_FORMAT_ND);
    desc.addInputTensorDesc(ACL_FLOAT, indexl1Shape.size(), indexl1Shape.data(), ACL_FORMAT_ND);
    desc.addInputTensorDesc(ACL_UINT64, indexesl2offsetShape.size(), indexesl2offsetShape.data(), ACL_FORMAT_ND);
    desc.addInputTensorDesc(ACL_UINT64, indexesl1offsetShape.size(), indexesl1offsetShape.data(), ACL_FORMAT_ND);
    desc.addInputTensorDesc(ACL_INT64, idsShape.size(), idsShape.data(), ACL_FORMAT_ND);
    desc.addInputTensorDesc(ACL_INT64, distFilterAttrsShape.size(), distFilterAttrsShape.data(), ACL_FORMAT_ND);
    desc.addOutputTensorDesc(ACL_FLOAT, distResultShape.size(), distResultShape.data(), ACL_FORMAT_ND);
    desc.addOutputTensorDesc(ACL_FLOAT, mixResultShape.size(), mixResultShape.data(), ACL_FORMAT_ND);
    desc.addOutputTensorDesc(ACL_UINT16, flagShapeShape.size(), flagShapeShape.data(), ACL_FORMAT_ND);
    if (this->metric == MetricType::METRIC_L2)
    {
        aclopSetAttrInt(desc.opAttr, "metric_type", 0);
    }
    else if (this->metric == MetricType::METRIC_INNER_PRODUCT)
    {
        aclopSetAttrInt(desc.opAttr, "metric_type", 1);
    }
    if (!useSimt || quantBits_ != 1)
    {
        aclopSetAttrInt(desc.opAttr, "quant_bits", quantBits_);
    }
    op.reset();
    op = CREATE_UNIQUE_PTR(AscendOperator, desc);
    return op->init();
}

APP_ERROR IndexIVFRaBitQ::resetL2DistOp()
{
    for (auto batch : searchBatchSizes)
    {
        ivfRaBitQL2DistOps[batch] = std::unique_ptr<AscendOperator>(nullptr);
        APPERR_RETURN_IF_NOT_LOG(l2DisOpReset(ivfRaBitQL2DistOps[batch], batch), APP_ERR_ACL_OP_LOAD_MODEL_FAILED,
                                 "l2 dist op init failed");
    }
    return APP_ERR_OK;
}

void IndexIVFRaBitQ::runL2DistOp(
    AscendTensor<float, DIMS_1> &queryL2Vec, AscendTensor<float, DIMS_2> &subQuerylut,
    AscendTensor<float, DIMS_2, size_t> &centroidslut, AscendTensor<uint32_t, DIMS_1, size_t> &subQueryid,
    AscendTensor<uint32_t, DIMS_1, size_t> &subCentroidsid, AscendTensor<float, DIMS_1, size_t> &subCentroidsl2,
    AscendTensor<uint8_t, DIMS_2, size_t> &codeVec, AscendTensor<uint64_t, DIMS_1, size_t> &subOffset,
    AscendTensor<uint32_t, DIMS_1, size_t> &subBaseSize, AscendTensor<float, DIMS_1, size_t> &indexl2,
    AscendTensor<float, DIMS_1, size_t> &indexl1, AscendTensor<uint64_t, DIMS_1, size_t> &subIndexl2Offset,
    AscendTensor<uint64_t, DIMS_1, size_t> &subIndexl1Offset, AscendTensor<int64_t, DIMS_1, size_t> &subIds,
    AscendTensor<int64_t, DIMS_1> &distFilterAttrs, AscendTensor<float, DIMS_2, size_t> &subDis,
    AscendTensor<float, DIMS_2, size_t> &subVcMaxDis, AscendTensor<uint16_t, DIMS_2, size_t> &subOpFlag,
    aclrtStream stream, AscendOperator *explicitOp)
{
    // subQuerylut keeps the physical matmul shape [batch*d/8, 256*bits].
    // The distance op reinterprets the same bytes as [batch*codeBytes, 256].
    int batch = static_cast<int>(subQuerylut.getSize(0) / (dims / SCAN_BIT));

    AscendOperator *op = explicitOp;
    if (op == nullptr && ivfRaBitQL2DistOps.find(batch) != ivfRaBitQL2DistOps.end())
    {
        op = ivfRaBitQL2DistOps[batch].get();
    }
    ASCEND_THROW_IF_NOT(op);
    std::shared_ptr<std::vector<const aclDataBuffer *>> topkOpInput(new std::vector<const aclDataBuffer *>(),
                                                                    CommonUtils::AclInputBufferDelete);
    topkOpInput->emplace_back(aclCreateDataBuffer(queryL2Vec.data(), queryL2Vec.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(subQuerylut.data(), subQuerylut.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(centroidslut.data(), centroidslut.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(subQueryid.data(), subQueryid.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(subCentroidsid.data(), subCentroidsid.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(subCentroidsl2.data(), subCentroidsl2.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(codeVec.data(), codeVec.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(subOffset.data(), subOffset.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(subBaseSize.data(), subBaseSize.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(indexl2.data(), indexl2.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(indexl1.data(), indexl1.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(subIndexl2Offset.data(), subIndexl2Offset.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(subIndexl1Offset.data(), subIndexl1Offset.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(subIds.data(), subIds.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(distFilterAttrs.data(), distFilterAttrs.getSizeInBytes()));

    std::shared_ptr<std::vector<aclDataBuffer *>> topkOpOutput(new std::vector<aclDataBuffer *>(),
                                                               CommonUtils::AclOutputBufferDelete);
    topkOpOutput->emplace_back(aclCreateDataBuffer(subDis.data(), subDis.getSizeInBytes()));
    topkOpOutput->emplace_back(aclCreateDataBuffer(subVcMaxDis.data(), subVcMaxDis.getSizeInBytes()));
    topkOpOutput->emplace_back(aclCreateDataBuffer(subOpFlag.data(), subOpFlag.getSizeInBytes()));
    op->exec(*topkOpInput, *topkOpOutput, stream);
}

void IndexIVFRaBitQ::ensureBlockDescCache() const
{
    if (!BlockDescCacheEnabled() || searchSnapshot == nullptr)
    {
        return;
    }
    const size_t listCount = static_cast<size_t>(numLists);
    if (blockDescLists_.size() != listCount)
    {
        blockDescLists_.clear();
        blockDescLists_.resize(listCount);
    }
}

const IndexIVFRaBitQ::CachedListDesc &IndexIVFRaBitQ::cachedListDesc(int64_t listId) const
{
    ASCEND_THROW_IF_NOT_MSG(searchSnapshot != nullptr, "cachedListDesc called outside a search");
    ensureBlockDescCache();
    const size_t idx = static_cast<size_t>(listId);
    ASCEND_THROW_IF_NOT(idx < blockDescLists_.size());
    CachedListDesc &entry = blockDescLists_[idx];
    const ListStorage &list = *searchSnapshot->lists[idx];
    if (entry.ver == searchSnapshot->publishVer && entry.source == &list)
    {
        return entry;
    }
    std::vector<CachedBlockDesc> &blocks = entry.blocks;
    blocks.clear();
    const size_t codeBytes = getCodePartBytes();
    const size_t segs = list.codes.segmentCount();
    for (size_t segIdx = 0; segIdx < segs; ++segIdx)
    {
        const size_t segLen = list.codes.segmentLength(segIdx);
        const size_t piece = PieceRows(segLen);
        auto *codeBase = reinterpret_cast<uint8_t *>(list.codes.segmentData(segIdx));
        auto *l2Base = reinterpret_cast<uint8_t *>(list.indexL2.segmentData(segIdx));
        auto *l1Base = reinterpret_cast<uint8_t *>(list.indexL1.segmentData(segIdx));
        auto *idBase = reinterpret_cast<uint8_t *>(list.ids.segmentData(segIdx));
        for (size_t row = 0; row < segLen; row += piece)
        {
            const size_t rows = std::min(piece, segLen - row);
            CachedBlockDesc desc;
            desc.baseSize = static_cast<uint32_t>(rows);
            desc.ids = reinterpret_cast<int64_t>(idBase + row * sizeof(int64_t));
            desc.codes = reinterpret_cast<uint64_t>(codeBase + row * codeBytes);
            desc.indexL2 = reinterpret_cast<uint64_t>(l2Base + row * sizeof(float));
            desc.indexL1 = reinterpret_cast<uint64_t>(l1Base + row * sizeof(float));
            blocks.push_back(desc);
        }
    }
    entry.ver = searchSnapshot->publishVer;
    entry.source = &list;
    return entry;
}

size_t IndexIVFRaBitQ::cachedBlocksForList(int64_t listId) const { return cachedListDesc(listId).blocks.size(); }

void IndexIVFRaBitQ::fillDisOpInputDataByBlock(
    size_t batch, size_t coreNum, AscendTensor<uint32_t, DIMS_2, size_t> &queryidHostVec,
    AscendTensor<uint32_t, DIMS_2, size_t> &centroidsidHostVec, AscendTensor<float, DIMS_2, size_t> &centroidsl2HostVec,
    AscendTensor<uint32_t, DIMS_2, size_t> &baseSizeHostVec, AscendTensor<uint64_t, DIMS_2, size_t> &offsetHostVec,
    AscendTensor<uint64_t, DIMS_2, size_t> &indexl2OffsetHostVec,
    AscendTensor<uint64_t, DIMS_2, size_t> &indexl1OffsetHostVec, AscendTensor<int64_t, DIMS_2, size_t> &idsHostVec,
    AscendTensor<int64_t, DIMS_1, size_t> &blockNumPerQHostVec, AscendTensor<int64_t, DIMS_2> &l1TopNprobeIndicesHost,
    AscendTensor<float, DIMS_2> &l1TopNprobeDistsHost, const int64_t *slotPlan, size_t maxBlocksPerQ)
{
    ASCEND_THROW_IF_NOT_MSG(searchSnapshot != nullptr, "fillDisOpInputDataByBlock called outside a search");
    const bool useDescCache = BlockDescCacheEnabled();
    if (useDescCache)
    {
        ensureBlockDescCache();
    }
    const size_t codeBytes = getCodePartBytes();
    for (size_t qIdx = 0; qIdx < batch; qIdx++)
    {
        int64_t blockNumPerQ = 0;
        size_t emitted = 0;
        // Bound by the actual probe width of this request, not the member nprobe: a request may override it,
        // and the slot plan was built against the same width.
        for (size_t tIdx = 0; tIdx < static_cast<size_t>(l1TopNprobeIndicesHost.getSize(1)); tIdx++)
        {
            int64_t listId = l1TopNprobeIndicesHost[qIdx][tIdx].value();
            float centerl2 = l1TopNprobeDistsHost[qIdx][tIdx].value();
            if (useDescCache)
            {
                const CachedListDesc &range = cachedListDesc(listId);
                const std::vector<CachedBlockDesc> &blocks = range.blocks;
                blockNumPerQ += static_cast<int64_t>(blocks.size());
                for (size_t pieceIdx = 0; pieceIdx < blocks.size(); ++pieceIdx)
                {
                    const CachedBlockDesc &desc = blocks[pieceIdx];
                    const int64_t slot = slotPlan[qIdx * maxBlocksPerQ + emitted];
                    const size_t iter = static_cast<size_t>(slot) / coreNum;
                    const size_t cIdx = static_cast<size_t>(slot) % coreNum;
                    emitted++;
                    queryidHostVec[iter][cIdx].value(qIdx);
                    centroidsidHostVec[iter][cIdx].value(listId);
                    centroidsl2HostVec[iter][cIdx].value(centerl2);
                    baseSizeHostVec[iter][cIdx].value(desc.baseSize);
                    idsHostVec[iter][cIdx].value(desc.ids);
                    offsetHostVec[iter][cIdx].value(desc.codes);
                    indexl2OffsetHostVec[iter][cIdx].value(desc.indexL2);
                    indexl1OffsetHostVec[iter][cIdx].value(desc.indexL1);
                }
            }
            else
            {
                const auto &list = *searchSnapshot->lists[listId];
                const size_t segCount = list.codes.segmentCount();
                for (size_t segIdx = 0; segIdx < segCount; segIdx++)
                {
                    const size_t segLen = list.codes.segmentLength(segIdx);
                    const size_t piece = PieceRows(segLen);
                    auto *codeBase = reinterpret_cast<uint8_t *>(list.codes.segmentData(segIdx));
                    auto *l2Base = reinterpret_cast<uint8_t *>(list.indexL2.segmentData(segIdx));
                    auto *l1Base = reinterpret_cast<uint8_t *>(list.indexL1.segmentData(segIdx));
                    auto *idBase = reinterpret_cast<uint8_t *>(list.ids.segmentData(segIdx));
                    for (size_t row = 0; row < segLen; row += piece)
                    {
                        const size_t rows = std::min(piece, segLen - row);
                        const int64_t slot = slotPlan[qIdx * maxBlocksPerQ + emitted];
                        const size_t iter = static_cast<size_t>(slot) / coreNum;
                        const size_t cIdx = static_cast<size_t>(slot) % coreNum;
                        emitted++;
                        blockNumPerQ++;
                        queryidHostVec[iter][cIdx].value(qIdx);
                        centroidsidHostVec[iter][cIdx].value(listId);
                        centroidsl2HostVec[iter][cIdx].value(centerl2);
                        baseSizeHostVec[iter][cIdx].value(static_cast<uint32_t>(rows));
                        idsHostVec[iter][cIdx].value(reinterpret_cast<int64_t>(idBase + row * sizeof(int64_t)));
                        offsetHostVec[iter][cIdx].value(reinterpret_cast<uint64_t>(codeBase + row * codeBytes));
                        indexl2OffsetHostVec[iter][cIdx].value(
                            reinterpret_cast<uint64_t>(l2Base + row * sizeof(float)));
                        indexl1OffsetHostVec[iter][cIdx].value(
                            reinterpret_cast<uint64_t>(l1Base + row * sizeof(float)));
                    }
                }
            }
        }
        blockNumPerQHostVec[qIdx].value(blockNumPerQ);
    }
}

// Retries the device query that the constructor could not answer. An index is commonly built before the
// calling thread has run aclrtSetDevice, and resolving only once would pin the compile-time fallback for
// the life of the process even after a device became available. Once resolved the flag latches, so the
// steady-state search path costs one bool test; a device that never answers retries once per call, which
// is two ACL queries against a search that stages thousands of blocks.
void IndexIVFRaBitQ::EnsureTopkGroupSizeResolved()
{
    if (topkGroupSizeResolved_)
    {
        return;
    }
    if (TryResolveTopkGroupSize(topkGroupSize_))
    {
        topkGroupSizeResolved_ = true;
        APP_LOG_INFO("TopK group window resolved to %ld after the device became available\n",
                     static_cast<long>(topkGroupSize_));
    }
}

APP_ERROR IndexIVFRaBitQ::fillDisOpInputData(
    int k, size_t batch, size_t totalBlockNum, size_t coreNum, AscendTensor<uint64_t, DIMS_2, size_t> &offset,
    AscendTensor<uint64_t, DIMS_2, size_t> &indexl2offset, AscendTensor<uint64_t, DIMS_2, size_t> &indexl1offset,
    AscendTensor<uint32_t, DIMS_2, size_t> &queryid, AscendTensor<uint32_t, DIMS_2, size_t> &centroidsid,
    AscendTensor<float, DIMS_2, size_t> &centroidsl2, AscendTensor<uint32_t, DIMS_2, size_t> &baseSize,
    AscendTensor<int64_t, DIMS_2, size_t> &ids, AscendTensor<int64_t, DIMS_1, size_t> &blockNumPerQ,
    AscendTensor<int64_t, DIMS_2, size_t> &blockSlots, AscendTensor<int64_t, DIMS_1> &attrs,
    AscendTensor<int64_t, DIMS_2> &l1TopNprobeIndicesHost, AscendTensor<float, DIMS_2> &l1TopNprobeDistsHost,
    const std::vector<int64_t> &blockNumPlan, size_t maxBlocksPerQ, aicpu::RabitqIdFilterMode selMode, int64_t selPtr,
    int64_t selAux0, int64_t selAux1, int64_t selNegate)
{
    VALUE_UNUSED(totalBlockNum);
    const size_t iterNum = static_cast<size_t>(offset.getSize(0));
    std::vector<uint64_t> offsetHost(iterNum * coreNum, 0);
    AscendTensor<uint64_t, DIMS_2, size_t> offsetHostVec(offsetHost.data(), {iterNum, coreNum});
    std::vector<uint64_t> indexl2OffsetHost(iterNum * coreNum, 0);
    AscendTensor<uint64_t, DIMS_2, size_t> indexl2OffsetHostVec(indexl2OffsetHost.data(), {iterNum, coreNum});
    std::vector<uint64_t> indexl1OffsetHost(iterNum * coreNum, 0);
    AscendTensor<uint64_t, DIMS_2, size_t> indexl1OffsetHostVec(indexl1OffsetHost.data(), {iterNum, coreNum});
    std::vector<uint32_t> queryidHost(iterNum * coreNum, 0);
    AscendTensor<uint32_t, DIMS_2, size_t> queryidHostVec(queryidHost.data(), {iterNum, coreNum});
    std::vector<uint32_t> centroidsidHost(iterNum * coreNum, 0);
    AscendTensor<uint32_t, DIMS_2, size_t> centroidsidHostVec(centroidsidHost.data(), {iterNum, coreNum});
    std::vector<float> centroidsl2Host(iterNum * coreNum, 0);
    AscendTensor<float, DIMS_2, size_t> centroidsl2HostVec(centroidsl2Host.data(), {iterNum, coreNum});
    std::vector<uint32_t> baseSizeHost(iterNum * coreNum, 0);
    AscendTensor<uint32_t, DIMS_2, size_t> baseSizeHostVec(baseSizeHost.data(), {iterNum, coreNum});
    std::vector<int64_t> idsHost(iterNum * coreNum, 0);
    AscendTensor<int64_t, DIMS_2, size_t> idsHostVec(idsHost.data(), {iterNum, coreNum});
    std::vector<int64_t> blockNumPerQHost(batch, 0);
    AscendTensor<int64_t, DIMS_1, size_t> blockNumPerQHostVec(blockNumPerQHost.data(), {batch});

    // -1 marks a slot a query does not own: rows are sized to the widest query, so shorter queries leave a
    // tail. The kernel stops at blocknums[q] and never reads it, but a plain 0 there would alias grid slot 0.
    std::vector<int64_t> blockSlotsHost(batch * maxBlocksPerQ, -1);
    EnsureTopkGroupSizeResolved();
    BuildBlockSlotPlan(blockNumPlan, maxBlocksPerQ, topkGroupSize_, blockSlotsHost.data());

    fillDisOpInputDataByBlock(batch, coreNum, queryidHostVec, centroidsidHostVec, centroidsl2HostVec, baseSizeHostVec,
                              offsetHostVec, indexl2OffsetHostVec, indexl1OffsetHostVec, idsHostVec,
                              blockNumPerQHostVec, l1TopNprobeIndicesHost, l1TopNprobeDistsHost, blockSlotsHost.data(),
                              maxBlocksPerQ);
    auto ret = aclrtMemcpy(offset.data(), offset.getSizeInBytes(), offsetHostVec.data(), offsetHostVec.getSizeInBytes(),
                           ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy offset to device failed %d", ret);
    ret = aclrtMemcpy(indexl2offset.data(), indexl2offset.getSizeInBytes(), indexl2OffsetHostVec.data(),
                      indexl2OffsetHostVec.getSizeInBytes(), ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy indexl2offset to device failed %d", ret);
    ret = aclrtMemcpy(indexl1offset.data(), indexl1offset.getSizeInBytes(), indexl1OffsetHostVec.data(),
                      indexl1OffsetHostVec.getSizeInBytes(), ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy indexl1offset to device failed %d", ret);
    ret = aclrtMemcpy(queryid.data(), queryid.getSizeInBytes(), queryidHostVec.data(), queryidHostVec.getSizeInBytes(),
                      ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy queryid to device failed %d", ret);
    ret = aclrtMemcpy(centroidsid.data(), centroidsid.getSizeInBytes(), centroidsidHostVec.data(),
                      centroidsidHostVec.getSizeInBytes(), ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy centroidsid to device failed %d", ret);
    ret = aclrtMemcpy(centroidsl2.data(), centroidsl2.getSizeInBytes(), centroidsl2HostVec.data(),
                      centroidsl2HostVec.getSizeInBytes(), ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy centroidsl2 to device failed %d", ret);
    ret = aclrtMemcpy(baseSize.data(), baseSize.getSizeInBytes(), baseSizeHostVec.data(),
                      baseSizeHostVec.getSizeInBytes(), ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy basesize to device failed %d", ret);
    ret = aclrtMemcpy(ids.data(), ids.getSizeInBytes(), idsHostVec.data(), idsHostVec.getSizeInBytes(),
                      ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy ids to device failed %d", ret);
    ret = aclrtMemcpy(blockNumPerQ.data(), blockNumPerQ.getSizeInBytes(), blockNumPerQHostVec.data(),
                      blockNumPerQHostVec.getSizeInBytes(), ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy blockNumPerQ to device failed %d", ret);
    ret = aclrtMemcpy(blockSlots.data(), blockSlots.getSizeInBytes(), blockSlotsHost.data(),
                      blockSlotsHost.size() * sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy blockSlots to device failed %d", ret);

    fillL2TopkOpInputData(k, batch, coreNum, attrs, selMode, selPtr, selAux0, selAux1, selNegate);
    return APP_ERR_OK;
}

APP_ERROR IndexIVFRaBitQ::fillL2TopkOpInputData(int k, size_t batch, size_t coreNum,
                                                AscendTensor<int64_t, DIMS_1> &attrs, aicpu::RabitqIdFilterMode selMode,
                                                int64_t selPtr, int64_t selAux0, int64_t selAux1, int64_t selNegate)
{
    std::vector<int64_t> attrsVec(aicpu::TOPK_IVF_RABITQ_ATTR_IDX_COUNT, 0);
    if (this->metric == MetricType::METRIC_L2)
    {
        attrsVec[aicpu::TOPK_IVF_RABITQ_ATTR_ASC_IDX] = 1;
    }
    else if (this->metric == MetricType::METRIC_INNER_PRODUCT)
    {
        attrsVec[aicpu::TOPK_IVF_RABITQ_ATTR_ASC_IDX] = 0;
    }
    attrsVec[aicpu::TOPK_IVF_RABITQ_ATTR_K_IDX] = k;
    attrsVec[aicpu::TOPK_IVF_RABITQ_ATTR_BURST_LEN_IDX] = IVF_RABITQ_BURST_LEN;
    attrsVec[aicpu::TOPK_IVF_RABITQ_ATTR_BLOCK_NUM_IDX] = 0;
    // QUERY_NUM carries batch in its low bits plus the optional-path toggles in high bits. The kernel has
    // never read this slot (nq comes from the tensor shapes), but keeping batch in the low bits means the
    // slot still reads correctly as batch for anyone who starts using it. The envs are read HERE, on the
    // host: AICPU kernels run in a separate device-side execution environment and do not inherit the host's
    // environ, so std::getenv inside the kernel always returns null. Both toggles exist so the two top-k
    // variants can be A/B'd WITHIN one deployment: measuring across redeploys has a noise floor (die
    // asymmetry drift, warm-up) of the same order as the effect itself.
    int64_t queryNumAttr = static_cast<int64_t>(batch);
    // Reservoir: opt-OUT (default on). "=0" restores the historical k-heap, which is the control arm.
    //
    // Gated additionally on every stored id fitting in uint32. The kernel's reservoir stores each candidate
    // as {float dist; uint32_t id} -- 8B with no padding, against 16B for an int64 id -- which halves the
    // buffer and the cache lines a refill walks. The gate is on this snapshot's maxStoredId, the maximum of
    // the ids committed through both ingest paths, and NOT on ntotal: ntotal is a count, the ids are caller
    // labels, and nothing in addVectors/addEncodedVectors ties the two together. A caller passing sparse or
    // otherwise non-ordinal labels keeps ntotal small while pushing ids past 2^32, and gating on ntotal
    // would hand those to a path that truncates them to their low 32 bits -- returning a wrong label that
    // still looks like a legal one, with no error anywhere.
    // The check belongs on the host because the kernel cannot make it: each ComputeQuery call sees only its
    // own block's baseSize, never the index-wide id range.
    // Past the bound we fall back to the k-heap path, which keeps full-width ids -- the reservoir is a
    // performance option, so declining it is always safe, whereas truncating would silently return wrong
    // labels.
    ASCEND_THROW_IF_NOT_MSG(searchSnapshot != nullptr, "fillL2TopkOpInputData called outside a search");
    const bool idsFitUint32 = (searchSnapshot->maxStoredId <= static_cast<idx_t>(UINT32_MAX));
    if (IsEnvSwitchOn("IVFRABITQ_TOPK_RESERVOIR", true) && idsFitUint32)
    {
        queryNumAttr |= aicpu::TOPK_IVF_RABITQ_RESERVOIR_FLAG;
    }
    // Packed introsort in Reorder: opt-OUT (default on). "=0" restores the in-place heap drain, which is
    // the control arm rather than the treatment.
    if (IsEnvSwitchOn("IVFRABITQ_TOPK_PACKED_SORT", true))
    {
        queryNumAttr |= aicpu::TOPK_IVF_RABITQ_PACKED_SORT_FLAG;
    }
    // Reservoir chunk size B, as log2 in bits 36-39. Only meaningful on the reservoir path, but it is set
    // unconditionally: the kernel ignores it when the reservoir is off, and making the two envs interact
    // here would mean IVFRABITQ_TOPK_REFILL_CHUNK silently did nothing depending on another variable's
    // value. 0 (env unset or rejected) leaves the bits clear, which the kernel reads as "use the default".
    queryNumAttr |= (GetRefillChunkLog2() & aicpu::TOPK_IVF_RABITQ_REFILL_LOG2_MASK)
                    << aicpu::TOPK_IVF_RABITQ_REFILL_LOG2_SHIFT;
    attrsVec[aicpu::TOPK_IVF_RABITQ_ATTR_QUERY_NUM_IDX] = queryNumAttr;
    attrsVec[aicpu::TOPK_IVF_RABITQ_ATTR_CORE_NUM_IDX] = static_cast<int64_t>(coreNum);
    attrsVec[aicpu::TOPK_IVF_RABITQ_ATTR_SEL_MODE_IDX] = static_cast<int64_t>(selMode);
    attrsVec[aicpu::TOPK_IVF_RABITQ_ATTR_SEL_PTR_IDX] = selPtr;
    attrsVec[aicpu::TOPK_IVF_RABITQ_ATTR_SEL_AUX0_IDX] = selAux0;
    attrsVec[aicpu::TOPK_IVF_RABITQ_ATTR_SEL_AUX1_IDX] = selAux1;
    attrsVec[aicpu::TOPK_IVF_RABITQ_ATTR_SEL_NEGATE_IDX] = selNegate;
    attrsVec[aicpu::TOPK_IVF_RABITQ_ATTR_LAYOUT_MODE_IDX] = topkLayoutMode_;
    auto ret = aclrtMemcpy(attrs.data(), attrs.getSizeInBytes(), attrsVec.data(), attrsVec.size() * sizeof(int64_t),
                           ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy attrs to device failed %d", ret);
    return APP_ERR_OK;
}

APP_ERROR IndexIVFRaBitQ::fillL1TopkOpInputData(AscendTensor<int64_t, DIMS_1> &attrsInput, int probeK)
{
    std::vector<int64_t> attrs(aicpu::TOPK_FLAT_ATTR_IDX_COUNT);
    attrs[aicpu::TOPK_FLAT_ATTR_ASC_IDX] = 1;
    attrs[aicpu::TOPK_FLAT_ATTR_K_IDX] = probeK;
    attrs[aicpu::TOPK_FLAT_ATTR_BURST_LEN_IDX] = IVF_RABITQ_BURST_LEN;
    attrs[aicpu::TOPK_FLAT_ATTR_BLOCK_NUM_IDX] = 1;
    attrs[aicpu::TOPK_FLAT_ATTR_PAGE_IDX] = 0;
    attrs[aicpu::TOPK_FLAT_ATTR_PAGE_NUM_IDX] = 1;
    attrs[aicpu::TOPK_FLAT_ATTR_PAGE_SIZE_IDX] = 0;
    attrs[aicpu::TOPK_FLAT_ATTR_QUICK_HEAP] = 1;
    attrs[aicpu::TOPK_FLAT_ATTR_BLOCK_SIZE] = numLists;
    auto ret = aclrtMemcpy(attrsInput.data(), attrsInput.getSizeInBytes(), attrs.data(), attrs.size() * sizeof(int64_t),
                           ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_LOG(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Failed to copy attr to device");
    return APP_ERR_OK;
}

bool IndexIVFRaBitQ::SingleLaunchEligible() const
{
    return RabitqSingleLaunchEligible(SingleLaunchEnabled(), UseRabitqSimtDistance(), metric, quantBits_);
}

void IndexIVFRaBitQ::callL2DistanceOp(
    size_t batch, size_t totalBlockNum, size_t coreNum, size_t vcMaxLen, AscendTensor<float, DIMS_1> &queryL2Vec,
    AscendTensor<float, DIMS_2> &queryLutVec, AscendTensor<float, DIMS_2, size_t> &centroidsLutVec,
    AscendTensor<uint32_t, DIMS_2, size_t> &queryid, AscendTensor<uint32_t, DIMS_2, size_t> &centroidsid,
    AscendTensor<float, DIMS_2, size_t> &centroidsl2, AscendTensor<uint64_t, DIMS_2, size_t> &offset,
    AscendTensor<uint32_t, DIMS_2, size_t> &baseSize, AscendTensor<uint64_t, DIMS_2, size_t> &indexl2offset,
    AscendTensor<uint64_t, DIMS_2, size_t> &indexl1offset, AscendTensor<uint16_t, DIMS_2, size_t> &opFlag,
    AscendTensor<float, DIMS_2, size_t> &disVec, AscendTensor<float, DIMS_2, size_t> &vcMaxDisVec,
    AscendTensor<uint8_t, DIMS_2, size_t> &codeVec, AscendTensor<float, DIMS_1, size_t> &Indexl2,
    AscendTensor<float, DIMS_1, size_t> &Indexl1, AscendTensor<int64_t, DIMS_2, size_t> &ids,
    AscendTensor<int64_t, DIMS_1> &distFilterAttrs, aclrtStream &stream, AscendOperator *multiOp, size_t totalSlots)
{
    const size_t ivfRabitqBlockSize = GetRabitqBlockSlot();
    const size_t waveIters = (totalBlockNum + coreNum - 1) / coreNum;
    const size_t iterNum = waveIters;
    if (multiOp != nullptr)
    {
        aclrtEvent dbgS = nullptr;
        aclrtEvent dbgE = nullptr;
        bool dbgReady = false;
        const bool dbg = DistIterDebugEnabled();
        if (dbg)
        {
            const aclError createS = aclrtCreateEvent(&dbgS);
            const aclError createE = aclrtCreateEvent(&dbgE);
            dbgReady = createS == ACL_SUCCESS && createE == ACL_SUCCESS;
            if (!dbgReady)
            {
                APP_LOG_WARNING("IVFRABITQ_DBG_DIST_ITER: failed to create events (%d, %d).\n", createS, createE);
                if (dbgS != nullptr)
                {
                    (void)aclrtDestroyEvent(dbgS);
                    dbgS = nullptr;
                }
                if (dbgE != nullptr)
                {
                    (void)aclrtDestroyEvent(dbgE);
                    dbgE = nullptr;
                }
            }
            else
            {
                const aclError rec = aclrtRecordEvent(dbgS, stream);
                if (rec != ACL_SUCCESS)
                {
                    APP_LOG_WARNING("IVFRABITQ_DBG_DIST_ITER: failed to record start event (%d).\n", rec);
                    dbgReady = false;
                    (void)aclrtDestroyEvent(dbgS);
                    (void)aclrtDestroyEvent(dbgE);
                    dbgS = nullptr;
                    dbgE = nullptr;
                }
            }
        }
        AscendTensor<uint32_t, DIMS_1, size_t> subQueryid(queryid[0].data(), {totalSlots});
        AscendTensor<uint32_t, DIMS_1, size_t> subCentroidsid(centroidsid[0].data(), {totalSlots});
        AscendTensor<float, DIMS_1, size_t> subCentroidsl2(centroidsl2[0].data(), {totalSlots});
        AscendTensor<uint64_t, DIMS_1, size_t> subOffset(offset[0].data(), {totalSlots});
        AscendTensor<uint32_t, DIMS_1, size_t> subBaseSize(baseSize[0].data(), {totalSlots});
        AscendTensor<uint64_t, DIMS_1, size_t> subIndexl2Offset(indexl2offset[0].data(), {totalSlots});
        AscendTensor<uint64_t, DIMS_1, size_t> subIndexl1Offset(indexl1offset[0].data(), {totalSlots});
        AscendTensor<int64_t, DIMS_1, size_t> subIds(ids[0].data(), {totalSlots});
        AscendTensor<uint16_t, DIMS_2, size_t> subOpFlag(opFlag[0].data(), {totalSlots, 32});
        AscendTensor<float, DIMS_2, size_t> subDis(disVec[0].data(), {totalSlots, ivfRabitqBlockSize});
        AscendTensor<float, DIMS_2, size_t> subVcMaxDis(vcMaxDisVec[0].data(), {totalSlots, vcMaxLen});
        runL2DistOp(queryL2Vec, queryLutVec, centroidsLutVec, subQueryid, subCentroidsid, subCentroidsl2, codeVec,
                    subOffset, subBaseSize, Indexl2, Indexl1, subIndexl2Offset, subIndexl1Offset, subIds,
                    distFilterAttrs, subDis, subVcMaxDis, subOpFlag, stream, multiOp);
        if (dbgReady)
        {
            const aclError recEnd = aclrtRecordEvent(dbgE, stream);
            const aclError sync = recEnd == ACL_SUCCESS ? aclrtSynchronizeStream(stream) : recEnd;
            float ms = 0.0f;
            const aclError elapsed = sync == ACL_SUCCESS ? aclrtEventElapsedTime(&ms, dbgS, dbgE) : sync;
            if (elapsed == ACL_SUCCESS)
            {
                std::fprintf(stderr,
                             "[DISTITER] batch=%zu totalBlock=%zu iters=1(single) totalSlots=%zu total=%.3fms\n", batch,
                             totalBlockNum, totalSlots, static_cast<double>(ms));
            }
            else
            {
                APP_LOG_WARNING("IVFRABITQ_DBG_DIST_ITER: failed to measure single launch (%d).\n", elapsed);
            }
            (void)aclrtDestroyEvent(dbgS);
            (void)aclrtDestroyEvent(dbgE);
        }
        return;
    }
    for (size_t iter = 0; iter < iterNum; iter++)
    {
        AscendTensor<uint32_t, DIMS_1, size_t> subQueryid(queryid[iter].data(), {coreNum});
        AscendTensor<uint32_t, DIMS_1, size_t> subCentroidsid(centroidsid[iter].data(), {coreNum});
        AscendTensor<float, DIMS_1, size_t> subCentroidsl2(centroidsl2[iter].data(), {coreNum});
        AscendTensor<uint64_t, DIMS_1, size_t> subOffset(offset[iter].data(), {coreNum});
        AscendTensor<uint32_t, DIMS_1, size_t> subBaseSize(baseSize[iter].data(), {coreNum});
        AscendTensor<uint64_t, DIMS_1, size_t> subIndexl2Offset(indexl2offset[iter].data(), {coreNum});
        AscendTensor<uint64_t, DIMS_1, size_t> subIndexl1Offset(indexl1offset[iter].data(), {coreNum});
        AscendTensor<int64_t, DIMS_1, size_t> subIds(ids[iter].data(), {coreNum});
        AscendTensor<uint16_t, DIMS_2, size_t> subOpFlag(opFlag[iter].data(), {coreNum, 32});
        AscendTensor<float, DIMS_2, size_t> subDis(disVec[iter].data(), {coreNum, ivfRabitqBlockSize});
        AscendTensor<float, DIMS_2, size_t> subVcMaxDis(vcMaxDisVec[iter].data(), {coreNum, vcMaxLen});

        runL2DistOp(queryL2Vec, queryLutVec, centroidsLutVec, subQueryid, subCentroidsid, subCentroidsl2, codeVec,
                    subOffset, subBaseSize, Indexl2, Indexl1, subIndexl2Offset, subIndexl1Offset, subIds,
                    distFilterAttrs, subDis, subVcMaxDis, subOpFlag, stream, nullptr);
    }
    if (DistIterDebugEnabled())
    {
        std::fprintf(stderr, "[DISTITER] batch=%zu totalBlock=%zu iters=%zu totalSlots=%zu\n", batch, totalBlockNum,
                     iterNum, iterNum * coreNum);
    }
}

AscendOperator *IndexIVFRaBitQ::getOrCreateMultiDistOp(int64_t batch, int64_t rowSlots)
{
    if (!SingleLaunchEligible())
    {
        return nullptr;
    }
    const auto key = std::make_pair(batch, rowSlots);
    auto found = ivfRaBitQL2DistOpsMulti.find(key);
    if (found != ivfRaBitQL2DistOpsMulti.end())
    {
        return found->second.get();
    }
    if (ivfRaBitQL2DistMultiUnsupported.find(key) != ivfRaBitQL2DistMultiUnsupported.end())
    {
        return nullptr;
    }
    std::unique_ptr<AscendOperator> op;
    if (!l2DisOpReset(op, batch, rowSlots))
    {
        if (ivfRaBitQL2DistMultiUnsupported.size() >= kMaxUnsupportedMultiDistShapes)
        {
            ivfRaBitQL2DistMultiUnsupported.erase(ivfRaBitQL2DistMultiUnsupported.begin());
        }
        ivfRaBitQL2DistMultiUnsupported.insert(key);
        APP_LOG_WARNING("single-launch om missing for (batch=%ld,rowSlots=%ld); fallback to multi-wave.\n",
                        static_cast<long>(batch), static_cast<long>(rowSlots));
        return nullptr;
    }
    AscendOperator *raw = op.get();
    if (ivfRaBitQL2DistOpsMulti.size() >= kMaxCachedMultiDistOps)
    {
        ivfRaBitQL2DistOpsMulti.erase(ivfRaBitQL2DistOpsMulti.begin());
    }
    ivfRaBitQL2DistOpsMulti.emplace(key, std::move(op));
    return raw;
}

size_t IndexIVFRaBitQ::getMaxListNum(size_t batch, AscendTensor<int64_t, DIMS_2> &l1TopNprobeIndicesHost, int k,
                                     float *distances, idx_t *labels) const
{
    size_t maxLen = 0;
    ASCEND_THROW_IF_NOT_MSG(searchSnapshot != nullptr, "getMaxListNum called outside a search");
    for (size_t qIdx = 0; qIdx < batch; qIdx++)
    {
        for (size_t probId = 0; probId < static_cast<size_t>(l1TopNprobeIndicesHost.getSize(1)); probId++)
        {
            int64_t listId = l1TopNprobeIndicesHost[qIdx][probId].value();
            size_t listNum = searchSnapshot->lists[listId]->listLen;
            maxLen = maxLen > listNum ? maxLen : listNum;
        }
    }
    size_t topk = static_cast<size_t>(k);
    if (maxLen == 0)
    {
        for (size_t i = 0; i < batch; i++)
        {
            for (size_t j = 0; j < topk; j++)
            {
                distances[i * topk + j] = std::numeric_limits<float>::min();
                labels[i * topk + j] = -1;  // 使用-1表示无效ID
            }
        }
    }
    return maxLen;
}

size_t IndexIVFRaBitQ::blocksForList(const ListStorage &list) const
{
    size_t blocks = 0;
    const size_t segs = list.codes.segmentCount();
    for (size_t seg = 0; seg < segs; ++seg)
    {
        blocks += BlocksInSegment(list.codes.segmentLength(seg));
    }
    return blocks;
}

size_t IndexIVFRaBitQ::selectSafePrimaryBatch(size_t n, int probeK) const
{
    constexpr double kSafety = 1.25;
    constexpr size_t kLimit = static_cast<size_t>(1.8 * 1024 * 1024 * 1024);
    const size_t coreNum = static_cast<size_t>(CORE_NUM);
    const size_t blockSlots = GetRabitqBlockSlot();
    for (int batch : searchBatchSizes)
    {
        if (static_cast<size_t>(batch) > n)
        {
            continue;
        }
        const double estBlocks = static_cast<double>(batch) * std::max(1, probeK) * kSafety;
        const size_t iterNum = (static_cast<size_t>(estBlocks) + coreNum - 1) / coreNum;
        const size_t waveSlots = iterNum * coreNum;
        const size_t slots = SingleLaunchEligible() ? SingleLaunchAlignedSlots(waveSlots, coreNum) : waveSlots;
        if (RabitqDistResultFits(slots, blockSlots) && slots * blockSlots * sizeof(float) < kLimit)
        {
            return static_cast<size_t>(batch);
        }
    }
    return 1;
}

size_t IndexIVFRaBitQ::getBlockNumPerQ(size_t batch, AscendTensor<int64_t, DIMS_2> &l1TopNprobeIndicesHost,
                                       std::vector<int64_t> &blockNumPerQ) const
{
    ASCEND_THROW_IF_NOT_MSG(searchSnapshot != nullptr, "getBlockNumPerQ called outside a search");
    blockNumPerQ.assign(batch, 0);
    size_t maxBlocksPerQ = 0;
    const bool useDescCache = BlockDescCacheEnabled();
    for (size_t qIdx = 0; qIdx < batch; qIdx++)
    {
        int64_t blockNum = 0;
        // Must use the same probe width as the emit loop in fillDisOpInputDataByBlock, which is this
        // request's width and not the member nprobe: a narrower plan would truncate blockSlots rows.
        for (size_t probId = 0; probId < static_cast<size_t>(l1TopNprobeIndicesHost.getSize(1)); probId++)
        {
            int64_t listId = l1TopNprobeIndicesHost[qIdx][probId].value();
            blockNum += static_cast<int64_t>(useDescCache ? cachedBlocksForList(listId)
                                                          : blocksForList(*searchSnapshot->lists.at(listId)));
        }
        blockNumPerQ[qIdx] = blockNum;
        maxBlocksPerQ = std::max(maxBlocksPerQ, static_cast<size_t>(blockNum));
    }
    // A zero-width tensor has no valid device allocation, and a batch where every query probes only empty
    // lists is already short-circuited by searchImplL2 -- keep at least one column so the shape is legal.
    return std::max<size_t>(maxBlocksPerQ, 1);
}

APP_ERROR IndexIVFRaBitQ::resizeDistResult(size_t iterNum, size_t coreNum, size_t ivfRabitqBlockSize)
{
    APPERR_RETURN_IF_NOT_FMT(coreNum != 0 && iterNum <= std::numeric_limits<size_t>::max() / coreNum,
                             APP_ERR_INVALID_PARAM, "distance result shape overflows size_t: iterNum=%zu coreNum=%zu",
                             iterNum, coreNum);
    const size_t slots = iterNum * coreNum;
    APPERR_RETURN_IF_NOT_FMT(RabitqDistResultFits(slots, ivfRabitqBlockSize), APP_ERR_INVALID_PARAM,
                             "distance result exceeds 2GiB limit: iterNum=%zu coreNum=%zu blockSlot=%zu", iterNum,
                             coreNum, ivfRabitqBlockSize);
    const size_t disSpace = slots * ivfRabitqBlockSize;
    if (disSpace > this->distResultSpace)
    {
        distResultOnDevice->resize(disSpace);
        this->distResultSpace = disSpace;
    }
    return APP_ERR_OK;
}

namespace
{
struct PhaseClock
{
    struct Acc
    {
        double l1Total = 0;
        double l2Fill = 0;
        double l2Dist = 0;
        double l2Topk = 0;
        double l2D2h = 0;
        double batchTotal = 0;
        uint64_t batches = 0;
        uint64_t queries = 0;
    };

    static bool Enabled()
    {
        static const bool on = []()
        {
            const char *env = std::getenv("IVFRABITQ_PHASE_TIMERS");
            return env != nullptr && env[0] != '\0' && env[0] != '0';
        }();
        return on;
    }

    static Acc &Get()
    {
        static thread_local Acc acc;
        return acc;
    }

    static void Dump()
    {
        if (!Enabled())
        {
            return;
        }
        const Acc &acc = Get();
        const double total = acc.batchTotal;
        std::fprintf(stderr, "[IVFRABITQ_PHASE] batches=%llu queries=%llu batch_total=%.3f ms\n",
                     static_cast<unsigned long long>(acc.batches), static_cast<unsigned long long>(acc.queries), total);
        auto line = [&](const char *name, double value)
        {
            const double pct = total > 0.0 ? 100.0 * value / total : 0.0;
            const double perQuery = acc.queries > 0 ? 1000.0 * value / static_cast<double>(acc.queries) : 0.0;
            std::fprintf(stderr, "[IVFRABITQ_PHASE]   %-10s %10.3f ms %6.2f%% %9.3f us/query\n", name, value, pct,
                         perQuery);
        };
        line("l1_total", acc.l1Total);
        line("l2_fill", acc.l2Fill);
        line("l2_dist", acc.l2Dist);
        line("l2_topk", acc.l2Topk);
        line("l2_d2h", acc.l2D2h);
    }

    struct Span
    {
        double *slot{nullptr};
        std::chrono::steady_clock::time_point start{};
        explicit Span(double *slotIn)
        {
            if (Enabled())
            {
                slot = slotIn;
                start = std::chrono::steady_clock::now();
            }
        }
        Span(const Span &) = delete;
        Span &operator=(const Span &) = delete;
        Span(Span &&) = delete;
        Span &operator=(Span &&) = delete;
        ~Span()
        {
            if (slot == nullptr)
            {
                return;
            }
            *slot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        }
    };
};
}  // namespace

APP_ERROR IndexIVFRaBitQ::searchImplL2(AscendTensor<float, DIMS_2> &queries, AscendTensor<float, DIMS_1> &queryL2,
                                       AscendTensor<float, DIMS_2> &queriesLut,
                                       AscendTensor<int64_t, DIMS_2> &l1TopNprobeIndicesHost,
                                       AscendTensor<float, DIMS_2> &l1TopNprobeDistsHost, int k, float *distances,
                                       idx_t *labels, const RabitqIdFilterHost *idFilter)
{
    auto &mem = readerContext->memory;
    auto stream = readerContext->computeStream;
    auto streamAicpu = readerContext->aicpuStream;
    size_t batch = static_cast<size_t>(queries.getSize(0));
    size_t coreNum = static_cast<size_t>(CORE_NUM);
    size_t ivfRabitqBlockSize = GetRabitqBlockSlot();
    std::vector<int64_t> blockNumPlan;
    size_t maxBlocksPerQ = getBlockNumPerQ(batch, l1TopNprobeIndicesHost, blockNumPlan);
    size_t totalBlockNum = 0;
    for (int64_t blockNum : blockNumPlan)
    {
        totalBlockNum += static_cast<size_t>(std::max<int64_t>(0, blockNum));
    }
    if (totalBlockNum == 0)
    {
        APP_LOG_WARNING("all nprobe cluster is empty by L1 search !!!\n");
        const size_t topk = static_cast<size_t>(k);
        for (size_t i = 0; i < batch; i++)
        {
            for (size_t j = 0; j < topk; j++)
            {
                distances[i * topk + j] = std::numeric_limits<float>::min();
                labels[i * topk + j] = -1;  // 使用-1表示无效ID
            }
        }
        return APP_ERR_OK;
    }

    const size_t waveIters = (totalBlockNum + coreNum - 1) / coreNum;
    const size_t waveSlots = waveIters * coreNum;
    size_t iterNum = waveIters;
    AscendOperator *multiOp = nullptr;
    if (SingleLaunchEligible())
    {
        const size_t alignedSlots = SingleLaunchAlignedSlots(waveSlots, coreNum);
        if (RabitqDistResultFits(alignedSlots, ivfRabitqBlockSize))
        {
            multiOp = getOrCreateMultiDistOp(static_cast<int64_t>(batch), static_cast<int64_t>(alignedSlots));
        }
        if (multiOp != nullptr)
        {
            iterNum = alignedSlots / coreNum;
        }
    }
    const size_t totalSlots = iterNum * coreNum;
    if (!RabitqDistResultFits(totalSlots, ivfRabitqBlockSize))
    {
        if (batch <= 1)
        {
            APPERR_RETURN_IF_NOT_FMT(false, APP_ERR_INVALID_PARAM,
                                     "IVFRaBitQ distance result exceeds 2GiB: batch=%zu totalBlocks=%zu slots=%zu "
                                     "blockSlot=%zu; reduce nprobe or batch",
                                     batch, totalBlockNum, totalSlots, ivfRabitqBlockSize);
        }
        const auto chunkFits = [&](size_t blocks) -> bool
        {
            const size_t iters = (blocks + coreNum - 1) / coreNum;
            const size_t slots = iters * coreNum;
            return RabitqDistResultFits(slots, ivfRabitqBlockSize);
        };
        std::vector<size_t> chunks;
        APPERR_RETURN_IF_NOT_FMT(PlanRabitqBatchChunks(blockNumPlan, searchBatchSizes, chunkFits, chunks),
                                 APP_ERR_INVALID_PARAM, "cannot split batch=%zu into supported search batch sizes",
                                 batch);
        const size_t probeWidth = static_cast<size_t>(l1TopNprobeIndicesHost.getSize(1));
        const size_t lutColumns = static_cast<size_t>(LUT_NUM * quantBits_);
        const size_t lutRowsPerQuery = static_cast<size_t>(dims) / SCAN_BIT;
        size_t rowOffset = 0;
        for (size_t chunk : chunks)
        {
            AscendTensor<float, DIMS_2> subQueries(queries.data() + rowOffset * static_cast<size_t>(dims),
                                                   {static_cast<int>(chunk), dims});
            AscendTensor<float, DIMS_1> subQueryL2(queryL2.data() + rowOffset, {static_cast<int>(chunk)});
            AscendTensor<float, DIMS_2> subQueriesLut(
                queriesLut.data() + rowOffset * lutRowsPerQuery * lutColumns,
                {static_cast<int>(chunk * lutRowsPerQuery), static_cast<int>(lutColumns)});
            AscendTensor<int64_t, DIMS_2> subL1Indices(l1TopNprobeIndicesHost.data() + rowOffset * probeWidth,
                                                       {static_cast<int>(chunk), static_cast<int>(probeWidth)});
            AscendTensor<float, DIMS_2> subL1Dists(l1TopNprobeDistsHost.data() + rowOffset * probeWidth,
                                                   {static_cast<int>(chunk), static_cast<int>(probeWidth)});
            const APP_ERROR ret = searchImplL2(subQueries, subQueryL2, subQueriesLut, subL1Indices, subL1Dists, k,
                                               distances + rowOffset * static_cast<size_t>(k),
                                               labels + rowOffset * static_cast<size_t>(k), idFilter);
            APPERR_RETURN_IF_NOT_FMT(ret == APP_ERR_OK, ret, "ivfrabitq split L2 search failed at offset %zu: %d",
                                     rowOffset, ret);
            rowOffset += chunk;
        }
        return APP_ERR_OK;
    }

    AscendTensor<uint16_t, DIMS_2, size_t> opFlag(mem, {iterNum, coreNum * 32}, stream);
    (void)opFlag.zero();
    AscendTensor<uint64_t, DIMS_2, size_t> offset(mem, {iterNum, coreNum}, stream);
    AscendTensor<uint64_t, DIMS_2, size_t> indexl2offset(mem, {iterNum, coreNum}, stream);
    AscendTensor<uint64_t, DIMS_2, size_t> indexl1offset(mem, {iterNum, coreNum}, stream);
    AscendTensor<uint32_t, DIMS_2, size_t> queryid(mem, {iterNum, coreNum}, stream);
    AscendTensor<uint32_t, DIMS_2, size_t> centroidsid(mem, {iterNum, coreNum}, stream);
    AscendTensor<float, DIMS_2, size_t> centroidsl2(mem, {iterNum, coreNum}, stream);
    AscendTensor<uint32_t, DIMS_2, size_t> baseSize(mem, {iterNum, coreNum}, stream);
    AscendTensor<float, DIMS_2, size_t> centroidsLutVec(
        CentroidLUTOnDevice->data(),
        {static_cast<size_t>(numLists) * getCodePartBytes(), static_cast<size_t>(LUT_NUM)});
    // Base pointers are nullptr: the kernel only computes base + offset and never dereferences base, so
    // each per-segment offset carries the segment's absolute device address (see fillDisOpInputDataByBlock).
    AscendTensor<uint8_t, DIMS_2, size_t> codeVec(nullptr, {ivfRabitqBlockSize, getCodePartBytes()});
    AscendTensor<float, DIMS_1, size_t> Indexl2(nullptr, {ivfRabitqBlockSize});
    AscendTensor<float, DIMS_1, size_t> Indexl1(nullptr, {ivfRabitqBlockSize});
    size_t vcMaxLen = static_cast<size_t>((ivfRabitqBlockSize + IVF_RABITQ_BURST_LEN - 1) / IVF_RABITQ_BURST_LEN * 2);
    const APP_ERROR resizeRet = resizeDistResult(iterNum, coreNum, ivfRabitqBlockSize);
    APPERR_RETURN_IF_NOT_FMT(resizeRet == APP_ERR_OK, resizeRet, "resize distance result failed %d", resizeRet);
    AscendTensor<float, DIMS_2, size_t> disVec(distResultOnDevice->data(), {iterNum, coreNum * ivfRabitqBlockSize});
    AscendTensor<int64_t, DIMS_2, size_t> ids(mem, {iterNum, coreNum}, stream);
    AscendTensor<int64_t, DIMS_1, size_t> blocknumPerQ(mem, {batch}, stream);
    AscendTensor<float, DIMS_2, size_t> vcMaxDisVec(mem, {iterNum, coreNum * vcMaxLen}, stream);
    AscendTensor<int64_t, DIMS_1> attrs(mem, {aicpu::TOPK_IVF_RABITQ_ATTR_IDX_COUNT}, stream);
    AscendTensor<int64_t, DIMS_1> distFilterAttrs(mem, {5}, stream);

    aicpu::RabitqIdFilterMode filterMode = aicpu::RABITQ_ID_FILTER_NONE;
    int64_t filterAux0 = 0;
    int64_t filterAux1 = 0;
    int64_t filterNegate = 0;
    int64_t requestedDistSelMode = aicpu::RABITQ_ID_FILTER_NONE;
    if (idFilter != nullptr && idFilter->mode != aicpu::RABITQ_ID_FILTER_NONE)
    {
        filterMode = static_cast<aicpu::RabitqIdFilterMode>(idFilter->mode);
        filterAux0 = idFilter->aux0;
        filterAux1 = idFilter->aux1;
        filterNegate = idFilter->negate;
        if (idFilter->mode == aicpu::RABITQ_ID_FILTER_BITMAP)
        {
            requestedDistSelMode = aicpu::RABITQ_ID_FILTER_BITMAP;
        }
        else if (idFilter->mode == aicpu::RABITQ_ID_FILTER_RANGE)
        {
            requestedDistSelMode = aicpu::RABITQ_ID_FILTER_RANGE;
        }
        else if (idFilter->mode == aicpu::RABITQ_ID_FILTER_SORTED && !idFilter->sortedPrefixPayload.empty())
        {
            requestedDistSelMode = aicpu::RABITQ_ID_FILTER_SORTED_PREFIX;
        }
    }

    const bool hasFilter = (filterMode != aicpu::RABITQ_ID_FILTER_NONE);
    const bool canUseL2Prefilter = hasFilter && requestedDistSelMode != aicpu::RABITQ_ID_FILTER_NONE &&
                                   !faiss::ascend::SocUtils::GetInstance().IsAscend310P() && !UseRabitqSimtDistance();
    const RabitqSelectorFilterStage filterStage = GetRabitqSelectorFilterStage();
    APPERR_RETURN_IF_NOT_LOG(filterStage != RabitqSelectorFilterStage::PRE || !hasFilter || canUseL2Prefilter,
                             APP_ERR_INVALID_PARAM,
                             "IVFRABITQ_SELECTOR_FILTER_STAGE=pre requires an L2 prefilter path, which is not "
                             "supported on 310P/SIMT");

    bool useTopkFilter = false;
    bool useDistFilter = false;
    switch (filterStage)
    {
        case RabitqSelectorFilterStage::PRE:
            useDistFilter = canUseL2Prefilter;
            break;
        case RabitqSelectorFilterStage::POST:
            useTopkFilter = hasFilter;
            break;
        case RabitqSelectorFilterStage::BOTH:
            useDistFilter = canUseL2Prefilter;
            useTopkFilter = hasFilter;
            break;
        case RabitqSelectorFilterStage::AUTO:
        default:
            useDistFilter = canUseL2Prefilter;
            useTopkFilter = hasFilter && !useDistFilter;
            break;
    }

    aicpu::RabitqIdFilterMode topkSelMode = aicpu::RABITQ_ID_FILTER_NONE;
    int64_t topkSelPtr = 0;
    int64_t topkSelAux0 = 0;
    int64_t topkSelAux1 = 0;
    int64_t topkSelNegate = 0;
    int64_t distSelMode = aicpu::RABITQ_ID_FILTER_NONE;
    int64_t distSelPtr = 0;
    int64_t distSelAux0 = 0;
    int64_t distSelAux1 = 0;
    int64_t distSelNegate = 0;

    if (useTopkFilter)
    {
        topkSelMode = filterMode;
        topkSelAux0 = filterAux0;
        topkSelAux1 = filterAux1;
        topkSelNegate = filterNegate;
        if (topkSelMode == aicpu::RABITQ_ID_FILTER_SORTED || topkSelMode == aicpu::RABITQ_ID_FILTER_BITMAP ||
            topkSelMode == aicpu::RABITQ_ID_FILTER_ROARING)
        {
            auto retFilter = EnsureFilterPayloadOnDevice(idFilter, topkSelPtr);
            APPERR_RETURN_IF_NOT_FMT(retFilter == APP_ERR_OK, retFilter, "ensure id filter payload on device failed %d",
                                     retFilter);
        }
    }

    if (useDistFilter)
    {
        distSelMode = requestedDistSelMode;
        distSelNegate = filterNegate;
        distSelAux0 = filterAux0;
        distSelAux1 = filterAux1;
        if (distSelMode == aicpu::RABITQ_ID_FILTER_BITMAP)
        {
            if (topkSelPtr != 0)
            {
                distSelPtr = topkSelPtr;
            }
            else
            {
                auto retFilter = EnsureFilterPayloadOnDevice(idFilter, distSelPtr);
                APPERR_RETURN_IF_NOT_FMT(retFilter == APP_ERR_OK, retFilter,
                                         "ensure id filter payload on device failed %d", retFilter);
            }
        }
        else if (distSelMode == aicpu::RABITQ_ID_FILTER_SORTED_PREFIX)
        {
            auto retPrefixFilter = EnsurePrefixFilterPayloadOnDevice(idFilter, distSelPtr);
            APPERR_RETURN_IF_NOT_FMT(retPrefixFilter == APP_ERR_OK, retPrefixFilter,
                                     "ensure prefix id filter payload on device failed %d", retPrefixFilter);
        }
    }
    std::vector<int64_t> distFilterAttrHost(5, 0);
    if (distSelMode != aicpu::RABITQ_ID_FILTER_NONE)
    {
        distFilterAttrHost[0] = distSelMode;
        distFilterAttrHost[1] = distSelPtr;
        distFilterAttrHost[2] = distSelAux0;
        distFilterAttrHost[3] = distSelAux1;
        distFilterAttrHost[4] = distSelNegate;
    }
    auto retCopyDistFilterAttrs =
        aclrtMemcpy(distFilterAttrs.data(), distFilterAttrs.getSizeInBytes(), distFilterAttrHost.data(),
                    distFilterAttrHost.size() * sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT(retCopyDistFilterAttrs == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                             "copy dist filter attrs to device failed %d", retCopyDistFilterAttrs);

    AscendTensor<int64_t, DIMS_2, size_t> blockSlots(mem, {batch, maxBlocksPerQ}, stream);
    {
        PhaseClock::Span fillSpan(&PhaseClock::Get().l2Fill);
        fillDisOpInputData(k, batch, totalBlockNum, coreNum, offset, indexl2offset, indexl1offset, queryid, centroidsid,
                           centroidsl2, baseSize, ids, blocknumPerQ, blockSlots, attrs, l1TopNprobeIndicesHost,
                           l1TopNprobeDistsHost, blockNumPlan, maxBlocksPerQ, topkSelMode, topkSelPtr, topkSelAux0,
                           topkSelAux1, topkSelNegate);
        auto ret = synchronizeStream(stream);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "synchronizeStream default stream: %i\n",
                                 ret);
    }
    AscendTensor<float, DIMS_2, size_t> outDist(mem, {batch, static_cast<size_t>(k)}, stream);
    AscendTensor<idx_t, DIMS_2, size_t> outLabel(mem, {batch, static_cast<size_t>(k)}, stream);
    {
        {
            PhaseClock::Span topkSpan(&PhaseClock::Get().l2Topk);
            runL2TopkOp(batch, disVec, vcMaxDisVec, ids, baseSize, blocknumPerQ, opFlag, attrs, blockSlots, outDist,
                        outLabel, streamAicpu);
        }
        {
            PhaseClock::Span distSpan(&PhaseClock::Get().l2Dist);
            callL2DistanceOp(batch, totalBlockNum, coreNum, vcMaxLen, queryL2, queriesLut, centroidsLutVec, queryid,
                             centroidsid, centroidsl2, offset, baseSize, indexl2offset, indexl1offset, opFlag, disVec,
                             vcMaxDisVec, codeVec, Indexl2, Indexl1, ids, distFilterAttrs, stream, multiOp, totalSlots);
            auto ret = synchronizeStream(stream);
            APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "synchronizeStream default stream: %i\n",
                                     ret);
        }
        {
            PhaseClock::Span topkSyncSpan(&PhaseClock::Get().l2Topk);
            auto ret = synchronizeStream(streamAicpu);
            APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "sync aicpu stream failed %d", ret);
        }
    }
    {
        PhaseClock::Span d2hSpan(&PhaseClock::Get().l2D2h);
        auto ret = aclrtMemcpy(distances, batch * k * sizeof(float), outDist.data(), outDist.getSizeInBytes(),
                               ACL_MEMCPY_DEVICE_TO_HOST);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy distances to host failed %d", ret);
        ret = aclrtMemcpy(labels, batch * k * sizeof(idx_t), outLabel.data(), outLabel.getSizeInBytes(),
                          ACL_MEMCPY_DEVICE_TO_HOST);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy outLabel to host failed %d", ret);
    }
    return APP_ERR_OK;
}

APP_ERROR IndexIVFRaBitQ::searchImplL1(AscendTensor<float, DIMS_2> &queries, AscendTensor<float, DIMS_2> &rotateQueries,
                                       AscendTensor<float, DIMS_1> &queryL2, AscendTensor<float, DIMS_2> &queriesLut,
                                       AscendTensor<int64_t, DIMS_2> &l1TopNprobeIndicesHost,
                                       AscendTensor<float, DIMS_2> &l1TopNprobeDistsHost, int probeK)
{
    PhaseClock::Span l1Span(&PhaseClock::Get().l1Total);
    auto &mem = readerContext->memory;
    auto stream = readerContext->computeStream;
    int n = queries.getSize(0);
    AscendTensor<float, DIMS_2> rotatematrixDev(OrthogonalMatrixOnDevice->data(), {dims, dims});
    AscendTensor<int32_t, DIMS_1> vectorSizeVec(mem, {1}, stream);
    std::vector<int32_t> vectorSize(1, 0);
    vectorSize[0] = n;
    auto ret = aclrtMemcpy(vectorSizeVec.data(), sizeof(int32_t), vectorSize.data(), sizeof(int32_t),
                           ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy vectorSize to device failed %d", ret);
    runQueryRotateL2Op(n, queries, vectorSizeVec, rotatematrixDev, rotateQueries, queryL2, stream);

    auto streamAicpu = readerContext->aicpuStream;
    // L1 dist op output: dists / vmdists / opFlag
    AscendTensor<float, DIMS_2> dists(mem, {n, numLists}, stream);
    int minDistSize = numLists / IVF_RABITQ_BURST_LEN * 2;
    AscendTensor<float, DIMS_2> vmdists(mem, {n, minDistSize}, stream);
    AscendTensor<uint32_t, DIMS_2> opSize(mem, {CORE_NUM, SIZE_ALIGN}, stream);
    opSize[0][0] = numLists;
    AscendTensor<uint16_t, DIMS_2> opFlag(mem, {CORE_NUM, FLAG_SIZE}, stream);
    opFlag.zero();
    AscendTensor<int64_t, DIMS_1> attrsInput(mem, {aicpu::TOPK_FLAT_ATTR_IDX_COUNT}, stream);
    fillL1TopkOpInputData(attrsInput, probeK);
    AscendTensor<float, DIMS_2> l1TopNprobeDists(mem, {n, probeK}, stream);
    AscendTensor<int64_t, DIMS_2> l1TopNprobeIndices(mem, {n, probeK}, stream);
    ret = synchronizeStream(stream);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "synchronizeStream default stream: %i\n", ret);
    // run l1 distance calculation
    AscendTensor<float, DIMS_2> centroidsDev(centroidsOnDevice->data(), {numLists, dims});
    runL1TopkOp(dists, vmdists, opSize, opFlag, attrsInput, l1TopNprobeDists, l1TopNprobeIndices, streamAicpu);
    runL1DistOp(n, rotateQueries, centroidsDev, dists, vmdists, opFlag, stream);
    ret = synchronizeStream(stream);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "synchronizeStream default stream: %i\n", ret);
    ret = synchronizeStream(streamAicpu);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "synchronizeStream aicpu stream failed: %i\n",
                             ret);
    ret = aclrtMemcpy(l1TopNprobeIndicesHost.data(), l1TopNprobeIndicesHost.getSizeInBytes(), l1TopNprobeIndices.data(),
                      l1TopNprobeIndices.getSizeInBytes(), ACL_MEMCPY_DEVICE_TO_HOST);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Mem operator error %d", ret);
    ret = aclrtMemcpy(l1TopNprobeDistsHost.data(), l1TopNprobeDistsHost.getSizeInBytes(), l1TopNprobeDists.data(),
                      l1TopNprobeDists.getSizeInBytes(), ACL_MEMCPY_DEVICE_TO_HOST);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Mem operator error %d", ret);

    const char *debugEnv = std::getenv("IVFRABITQ_DEBUG_L1_PROBE");
    const bool l1ProbeDebug = debugEnv != nullptr && debugEnv[0] != '\0' && debugEnv[0] != '0';
    const bool l1DistVerify = []()
    {
        const char *verifyEnv = std::getenv("IVFRABITQ_VERIFY_L1_DIST");
        return verifyEnv != nullptr && verifyEnv[0] != '\0' && verifyEnv[0] != '0';
    }();
    const bool probeStatsOnly = l1ProbeDebug && debugEnv != nullptr && std::strcmp(debugEnv, "stats") == 0;
    const bool probeFull = l1ProbeDebug && debugEnv != nullptr && std::strcmp(debugEnv, "full") == 0;

    auto dumpProbeStats = [&]()
    {
        const int tile1Max = std::min(8192, numLists);
        int inTile1 = 0;
        int inTile2 = 0;
        int minId = numLists;
        int maxId = 0;
        for (int t = 0; t < probeK; ++t)
        {
            const int64_t id = l1TopNprobeIndicesHost[0][t].value();
            if (id < tile1Max)
            {
                ++inTile1;
            }
            else
            {
                ++inTile2;
            }
            minId = std::min(minId, static_cast<int>(id));
            maxId = std::max(maxId, static_cast<int>(id));
        }
        fprintf(stderr, "[IVFRaBitQ] L1 probe stats q0: nprobe=%d in[0,%d)=%d in[%d,%d)=%d min=%d max=%d\n", probeK,
                tile1Max, inTile1, tile1Max, numLists, inTile2, minId, maxId);
    };

    if (l1ProbeDebug)
    {
        const int probeDump = std::min(probeK, 8);
        fprintf(stderr, "[IVFRaBitQ] L1 probes nlist=%d n=%d first %d probes q0:", numLists, n, probeDump);
        for (int t = 0; t < probeDump; ++t)
        {
            fprintf(stderr, " %ld", static_cast<long>(l1TopNprobeIndicesHost[0][t].value()));
        }
        fprintf(stderr, "\n");
    }

    if (probeStatsOnly)
    {
        dumpProbeStats();
    }

    if (l1DistVerify || probeFull)
    {
        const size_t distRowBytes = static_cast<size_t>(numLists) * sizeof(float);
        std::vector<float> npuDists(static_cast<size_t>(numLists));
        std::vector<float> rotateQuery(static_cast<size_t>(dims));
        std::vector<float> rotateCentroids(static_cast<size_t>(numLists) * static_cast<size_t>(dims));
        ret = aclrtMemcpy(npuDists.data(), distRowBytes, dists.data(), distRowBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "L1 verify dist D2H failed %d", ret);
        ret = aclrtMemcpy(rotateQuery.data(), rotateQuery.size() * sizeof(float), rotateQueries.data(),
                          static_cast<size_t>(dims) * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "L1 verify query D2H failed %d", ret);
        ret = aclrtMemcpy(rotateCentroids.data(), rotateCentroids.size() * sizeof(float), centroidsDev.data(),
                          centroidsDev.getSizeInBytes(), ACL_MEMCPY_DEVICE_TO_HOST);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "L1 verify centroids D2H failed %d", ret);

        std::vector<int64_t> npuProbeIds(static_cast<size_t>(probeK));
        for (int t = 0; t < probeK; ++t)
        {
            npuProbeIds[static_cast<size_t>(t)] = l1TopNprobeIndicesHost[0][t].value();
        }
        VerifyL1DistAndProbes(numLists, dims, probeK, npuDists.data(), rotateQuery.data(), rotateCentroids.data(),
                              npuProbeIds.data());

        if (probeFull)
        {
            dumpProbeStats();
        }
    }

    // <x, q> LUT预计算
    AscendTensor<float, DIMS_2> queriesfastscan(rotateQueries.data(), {n * dims / SCAN_BIT, SCAN_BIT});
    AscendTensor<float, DIMS_2> lutmatrixDev(LUTMatrixOnDevice->data(), {SCAN_BIT, LUT_NUM * quantBits_});
    runQueryLUTOp(n, queriesfastscan, lutmatrixDev, queriesLut, stream);
    ret = synchronizeStream(stream);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "synchronizeStream default stream: %i\n", ret);

    return APP_ERR_OK;
}

APP_ERROR IndexIVFRaBitQ::searchWithBatch(int n, const float *x, int k, float *distances, idx_t *labels,
                                          const float *srcIndexes, const RabitqIdFilterHost *idFilter, int searchNprobe)
{
    PhaseClock::Span batchSpan(&PhaseClock::Get().batchTotal);
    if (PhaseClock::Enabled())
    {
        PhaseClock::Acc &acc = PhaseClock::Get();
        acc.batches += 1;
        acc.queries += static_cast<uint64_t>(n);
    }
    auto &mem = readerContext->memory;
    auto stream = readerContext->computeStream;
    const int probeK = searchNprobe > 0 ? searchNprobe : nprobe;
    AscendTensor<float, DIMS_2> queries(mem, {n, dims}, stream);
    AscendTensor<float, DIMS_2> rotateQueries(mem, {n, dims}, stream);
    AscendTensor<float, DIMS_1> queryL2(mem, {n}, stream);
    AscendTensor<float, DIMS_2> queriesLut(mem, {n * dims / SCAN_BIT, LUT_NUM * quantBits_}, stream);
    auto ret =
        aclrtMemcpy(queries.data(), queries.getSizeInBytes(), x, n * dims * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy query error %d", ret);
    std::vector<int64_t> l1TopNprobeIndicesVec(n * probeK, 0);
    AscendTensor<int64_t, DIMS_2> l1TopNprobeIndicesHost(l1TopNprobeIndicesVec.data(), {n, probeK});
    std::vector<float> l1TopNprobeDistsVec(n * probeK, 0);
    AscendTensor<float, DIMS_2> l1TopNprobeDistsHost(l1TopNprobeDistsVec.data(), {n, probeK});

    ret =
        searchImplL1(queries, rotateQueries, queryL2, queriesLut, l1TopNprobeIndicesHost, l1TopNprobeDistsHost, probeK);
    APPERR_RETURN_IF_NOT_FMT(ret == APP_ERR_OK, ret, "ivfrabitq L1 search failed! %d", ret);

    if (srcIndexes == nullptr)
    {
        ret = searchImplL2(rotateQueries, queryL2, queriesLut, l1TopNprobeIndicesHost, l1TopNprobeDistsHost, k,
                           distances, labels, idFilter);
        APPERR_RETURN_IF_NOT_FMT(ret == APP_ERR_OK, ret, "ivfrabitq L2 search failed! %d", ret);
        return APP_ERR_OK;
    }
    const size_t resultCount = static_cast<size_t>(n) * static_cast<size_t>(k);
    std::vector<float> topkdist(resultCount, 0);
    std::vector<idx_t> topklabel(resultCount, 0);
    ret = searchImplL2(rotateQueries, queryL2, queriesLut, l1TopNprobeIndicesHost, l1TopNprobeDistsHost, k,
                       topkdist.data(), topklabel.data(), idFilter);
    APPERR_RETURN_IF_NOT_FMT(ret == APP_ERR_OK, ret, "ivfrabitq L2 search failed! %d", ret);
    refine(n, x, k, distances, labels, topkdist.data(), topklabel.data(), srcIndexes);
    return APP_ERR_OK;
}

size_t IndexIVFRaBitQ::getCodeSize() const
{
    size_t codePartBytes = getCodePartBytes();  // 压缩码部分
    size_t factorBytes = 2 * sizeof(float);     // L2因子 + L1因子，各4字节
    return codePartBytes + factorBytes;
}

APP_ERROR IndexIVFRaBitQ::getListIds(int listId, std::vector<int64_t> &ids) const
{
    APPERR_RETURN_IF_NOT_FMT(listId >= 0 && listId < numLists, APP_ERR_INVALID_PARAM, "listId %d out of range [0, %d)",
                             listId, numLists);
    // Shared with searchImpl: without it reset() could free the arena while the snapshot is read.
    std::shared_lock<std::shared_mutex> lock(indexLock);
    SnapshotGuard guard(*this);
    const auto &list = *guard.get().lists[listId];
    size_t len = list.listLen;
    ids.resize(len);
    if (len == 0)
    {
        const auto ret = guard.finish();
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "reader stream drain failed %d", ret);
        return APP_ERR_OK;
    }

    size_t copied = 0;
    for (size_t segmentId = 0; segmentId < list.ids.segmentCount(); ++segmentId)
    {
        // Clamp to what the destination can still take. The buffer is sized from listLen, while the loop
        // walks segmentLength(), and the two only agree once a write has committed its new length; bounding
        // the copy here means a disagreement costs a short read rather than a heap overflow.
        size_t count = std::min(list.ids.segmentLength(segmentId), len - copied);
        if (count == 0)
        {
            break;
        }
        size_t bytes = count * sizeof(idx_t);
        auto ret =
            aclrtMemcpy(ids.data() + copied, bytes, list.ids.segmentData(segmentId), bytes, ACL_MEMCPY_DEVICE_TO_HOST);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "aclrtMemcpy failed for list %d IDs, ret=%d",
                                 listId, ret);
        copied += count;
    }
    APPERR_RETURN_IF_NOT_FMT(copied == len, APP_ERR_INNER_ERROR, "copied %zu ids, expected %zu", copied, len);
    const auto drainRet = guard.finish();
    APPERR_RETURN_IF_NOT_FMT(drainRet == ACL_SUCCESS, APP_ERR_INNER_ERROR, "reader stream drain failed %d", drainRet);
    return APP_ERR_OK;
}

APP_ERROR IndexIVFRaBitQ::getListRawCodes(int listId, std::vector<uint8_t> &rawCodes) const
{
    APPERR_RETURN_IF_NOT_FMT(listId >= 0 && listId < numLists, APP_ERR_INVALID_PARAM, "listId %d out of range [0, %d)",
                             listId, numLists);

    // Shared with searchImpl: without it reset() could free the arena while the snapshot is read.
    std::shared_lock<std::shared_mutex> lock(indexLock);
    SnapshotGuard guard(*this);
    const auto &list = *guard.get().lists[listId];
    size_t numVecs = list.listLen;
    size_t codeSizePerVec = getCodeSize();
    size_t totalBytes = numVecs * codeSizePerVec;
    rawCodes.resize(totalBytes);

    if (numVecs == 0)
    {
        const auto ret = guard.finish();
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "reader stream drain failed %d", ret);
        return APP_ERR_OK;
    }

    // No stream sync needed: a writer drains its stream before publishing, so every segment reachable
    // through this snapshot is already fully written.

    // 布局：[所有压缩码][所有 L2 因子][所有 L1 因子]
    size_t codePartBytesPerVec = getCodePartBytes();
    size_t codePartTotal = numVecs * codePartBytesPerVec;
    size_t l2Offset = codePartTotal;
    size_t l1Offset = l2Offset + numVecs * sizeof(float);

    size_t copied = 0;
    size_t vectorOffset = 0;
    for (size_t segmentId = 0; segmentId < list.codes.segmentCount(); ++segmentId)
    {
        // Clamp to the vectors still expected. rawCodes is sized from listLen while the loop walks
        // segmentLength(), and the three destination regions are packed back to back, so an unclamped
        // count would not just overrun the buffer -- it would also write the L2/L1 regions past their
        // own extents. Bounding it here turns any disagreement into a short read caught by the check
        // below, instead of silent heap corruption.
        size_t count = std::min(list.codes.segmentLength(segmentId), numVecs - vectorOffset);
        if (count == 0)
        {
            break;
        }
        size_t codeBytes = count * codePartBytesPerVec;
        size_t factorBytes = count * sizeof(float);
        auto ret = aclrtMemcpy(rawCodes.data() + copied, codeBytes, list.codes.segmentData(segmentId), codeBytes,
                               ACL_MEMCPY_DEVICE_TO_HOST);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                                 "aclrtMemcpy failed for list %d codes, ret=%d", listId, ret);
        ret = aclrtMemcpy(rawCodes.data() + l2Offset + vectorOffset * sizeof(float), factorBytes,
                          list.indexL2.segmentData(segmentId), factorBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                                 "aclrtMemcpy failed for L2 factors of list %d, ret=%d", listId, ret);
        ret = aclrtMemcpy(rawCodes.data() + l1Offset + vectorOffset * sizeof(float), factorBytes,
                          list.indexL1.segmentData(segmentId), factorBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                                 "aclrtMemcpy failed for L1 factors of list %d, ret=%d", listId, ret);
        copied += codeBytes;
        vectorOffset += count;
    }
    APPERR_RETURN_IF_NOT_FMT(copied == codePartTotal, APP_ERR_INNER_ERROR,
                             "Copied %zu bytes, expected %zu for code part", copied, codePartTotal);

    const auto drainRet = guard.finish();
    APPERR_RETURN_IF_NOT_FMT(drainRet == ACL_SUCCESS, APP_ERR_INNER_ERROR, "reader stream drain failed %d", drainRet);
    return APP_ERR_OK;
}

APP_ERROR IndexIVFRaBitQ::getCentroids(std::vector<float> &centroids) const
{
    size_t sz = numLists * dims;
    centroids.resize(sz);

    if (!originCentroidsOnDevice || originCentroidsOnDevice->size() < sz)
    {
        return APP_ERR_INNER_ERROR;
    }

    auto ret = aclrtMemcpy(centroids.data(), sz * sizeof(float), originCentroidsOnDevice->data(), sz * sizeof(float),
                           ACL_MEMCPY_DEVICE_TO_HOST);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "aclrtMemcpy failed for centroids, ret=%d", ret);
    return APP_ERR_OK;
}

APP_ERROR IndexIVFRaBitQ::applyListAddEncoded(GlobalSnapshot &next, const GlobalSnapshot &base,
                                              const ListEncodedAddRequest &req, aclrtStream stream, size_t *baseSlotOut)
{
    const int listId = req.listId;
    const size_t numVecs = req.numVecs;
    APPERR_RETURN_IF_NOT_FMT(listId >= 0 && listId < numLists, APP_ERR_INVALID_PARAM,
                             "the listId is %d, out of numLists(%d)", listId, numLists);
    if (numVecs == 0)
    {
        if (baseSlotOut != nullptr)
        {
            *baseSlotOut = next.lists[listId]->listLen;
        }
        return APP_ERR_OK;
    }
    APPERR_RETURN_IF_NOT(req.encodedCodes != nullptr && req.indices != nullptr, APP_ERR_INVALID_PARAM);

    ListStorage &list = listForWrite(next, base, listId);
    const size_t oldLen = list.listLen;
    APPERR_RETURN_IF_NOT_FMT(oldLen <= UINT32_MAX && numVecs <= UINT32_MAX - oldLen, APP_ERR_INVALID_PARAM,
                             "list slots exceed Location representability: oldLen=%zu, numVecs=%zu", oldLen, numVecs);
    const size_t newLen = oldLen + numVecs;
    if (baseSlotOut != nullptr)
    {
        *baseSlotOut = oldLen;
    }

    ensureListCapacity(list, newLen, stream);

    size_t codePartBytes = getCodePartBytes();  // 压缩码部分字节数
    size_t factorBytes = sizeof(float);         // 每个因子字节数

    // 输入布局：[所有压缩码][所有 L2 因子][所有 L1 因子]
    const uint8_t *allCodesPtr = req.encodedCodes;
    const uint8_t *allL2Ptr = req.encodedCodes + numVecs * codePartBytes;
    const uint8_t *allL1Ptr = allL2Ptr + numVecs * factorBytes;

    size_t inputOffset = 0;
    while (inputOffset < numVecs)
    {
        const size_t slot = oldLen + inputOffset;
        const size_t count =
            std::min(numVecs - inputOffset, static_cast<size_t>(blockSize) - slot % static_cast<size_t>(blockSize));
        size_t tileCodeBytes = count * codePartBytes;
        size_t tileFactorBytes = count * factorBytes;

        auto ret = aclrtMemcpy(list.codes.slot(slot), tileCodeBytes, allCodesPtr + inputOffset * codePartBytes,
                               tileCodeBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy codes failed for list %d, ret=%d",
                                 listId, ret);

        ret = aclrtMemcpy(list.indexL2.slot(slot), tileFactorBytes, allL2Ptr + inputOffset * factorBytes,
                          tileFactorBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy L2 factors failed for list %d, ret=%d",
                                 listId, ret);

        ret = aclrtMemcpy(list.indexL1.slot(slot), tileFactorBytes, allL1Ptr + inputOffset * factorBytes,
                          tileFactorBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy L1 factors failed for list %d, ret=%d",
                                 listId, ret);

        ret = aclrtMemcpy(list.ids.slot(slot), count * sizeof(idx_t), req.indices + inputOffset, count * sizeof(idx_t),
                          ACL_MEMCPY_HOST_TO_DEVICE);
        APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "copy ids failed for list %d, ret=%d", listId,
                                 ret);

        inputOffset += count;
    }

    list.codes.commitLength(newLen);
    list.indexL1.commitLength(newLen);
    list.indexL2.commitLength(newLen);
    list.ids.commitLength(newLen);
    list.listLen = newLen;
    next.maxStoredId = std::max(next.maxStoredId, MaxId(req.indices, numVecs));
    return APP_ERR_OK;
}

APP_ERROR IndexIVFRaBitQ::addEncodedVectorsBatch(const ListEncodedAddRequest *reqs, size_t count, size_t *baseSlotsOut)
{
    APPERR_RETURN_IF(count == 0, APP_ERR_OK);
    APPERR_RETURN_IF_NOT(reqs != nullptr, APP_ERR_INVALID_PARAM);

    std::shared_lock<std::shared_mutex> lock(indexLock);
    std::lock_guard<std::mutex> writeLock(writerLock);
    APPERR_RETURN_IF_NOT(activeSnapshot != nullptr, APP_ERR_INNER_ERROR);
    auto memRet = checkRetiredMemory();
    APPERR_RETURN_IF(memRet != APP_ERR_OK, memRet);

    InvalidateCachedFilterPayload();
    const GlobalSnapshot &base = *activeSnapshot;
    auto nextSnapshot = cloneSnapshot(base);
    auto stream = writerContext->computeStream;
    StreamDrainGuard drainGuard(stream, writerContext->aicpuStream);

    size_t totalAdded = 0;
    size_t maxAddedListLen = 0;
    for (size_t i = 0; i < count; ++i)
    {
        size_t baseSlot = 0;
        auto ret = applyListAddEncoded(*nextSnapshot, base, reqs[i], stream, &baseSlot);
        APPERR_RETURN_IF(ret != APP_ERR_OK, ret);
        if (baseSlotsOut != nullptr)
        {
            baseSlotsOut[i] = baseSlot;
        }
        totalAdded += reqs[i].numVecs;
        maxAddedListLen = std::max(maxAddedListLen, nextSnapshot->lists[reqs[i].listId]->listLen);
    }
    APPERR_RETURN_IF(totalAdded == 0, APP_ERR_OK);

    // One sync for the whole batch: the copies above are queued on the one writer stream, and nothing
    // is published until they have all landed.
    auto ret = synchronizeStream(stream);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                             "synchronizeStream failed after addEncodedVectors, ret=%d", ret);

    nextSnapshot->total += totalAdded;
    publishSnapshot(std::move(nextSnapshot));
    maxListLength = utils::roundUp(std::max(maxListLength, static_cast<int>(maxAddedListLen)), CUBE_ALIGN);
    return APP_ERR_OK;
}

APP_ERROR IndexIVFRaBitQ::addEncodedVectors(int listId, size_t numVecs, const uint8_t *encodedCodes,
                                            const idx_t *indices, size_t *baseSlotOut)
{
    ListEncodedAddRequest req{listId, numVecs, encodedCodes, indices};
    return addEncodedVectorsBatch(&req, 1, baseSlotOut);
}

template <typename T, typename C>
void UpdateHeap(float *dists, T *label, int64_t len, int64_t index, C &&cmp)
{
    int64_t l = 0;
    int64_t r = 0;
    int64_t m = 0;
    while (true)
    {
        l = 2 * index + 1;  // 2 * index + 1 to find left subnode
        r = 2 * index + 2;  // 2 * index + 2 to find right subnode
        m = index;
        if (l < len && cmp(dists[l], dists[m]))
        {
            m = l;
        }
        if (r < len && cmp(dists[r], dists[m]))
        {
            m = r;
        }
        if (m != index)
        {
            std::swap(dists[m], dists[index]);
            std::swap(label[m], label[index]);
            index = m;
        }
        else
        {
            break;
        }
    }
}

float fvec_L2sqr(const float *x, const float *y, size_t d)
{
    size_t i;
    float res = 0;
    for (i = 0; i < d; i++)
    {
        const float tmp = x[i] - y[i];
        res += tmp * tmp;
    }
    return res;
}

static void computeRefineScores(float *__restrict dis, const float *x, const float *y, const idx_t *__restrict ids,
                                size_t d, size_t nx, size_t ny, bool innerProduct)
{
#pragma omp parallel for
    for (size_t j = 0; j < nx; j++)
    {
        const idx_t *__restrict idsj = ids + j * ny;
        const float *xj = x + j * d;
        float *__restrict disj = dis + j * ny;
        for (size_t i = 0; i < ny; i++)
        {
            if (idsj[i] < 0)
            {
                disj[i] = innerProduct ? -INFINITY : INFINITY;
            }
            else
            {
                const float *base = y + d * idsj[i];
                disj[i] = innerProduct ? std::inner_product(xj, xj + d, base, 0.0f) : fvec_L2sqr(xj, base, d);
            }
        }
    }
}

void IndexIVFRaBitQ::refine(int n, const float *x, int k, float *distances, idx_t *labels, float *topkdist,
                            idx_t *topklabel, const float *srcIndexes)
{
    const bool innerProduct = metric == MetricType::METRIC_INNER_PRODUCT;
    computeRefineScores(topkdist, x, srcIndexes, topklabel, dims, n, k, innerProduct);

    const size_t resultCount = static_cast<size_t>(n) * static_cast<size_t>(k);
    std::fill_n(labels, resultCount, -1);
    std::fill_n(distances, resultCount, innerProduct ? -INFINITY : INFINITY);
    auto cmp = [innerProduct](float a, float b) { return innerProduct ? a < b : a > b; };
#pragma omp parallel for
    for (int64_t i = 0; i < n; ++i)
    {
        const idx_t offset = i * k;
        float *outdists = distances + offset;
        float *srcdist = topkdist + offset;
        idx_t *outlabels = labels + offset;
        idx_t *srclabel = topklabel + offset;
        for (int64_t j = 0; j < k; ++j)
        {
            if (cmp(outdists[0], srcdist[j]))
            {
                outdists[0] = srcdist[j];
                outlabels[0] = srclabel[j];
                UpdateHeap(outdists, outlabels, k, 0, cmp);
            }
        }
        for (int64_t j = k - 1; j >= 1; --j)
        {
            std::swap(outdists[0], outdists[j]);
            std::swap(outlabels[0], outlabels[j]);
            UpdateHeap(outdists, outlabels, j, 0, cmp);
        }
    }
}

APP_ERROR IndexIVFRaBitQ::searchImpl(int n, const float *x, int k, float *distances, idx_t *labels,
                                     const float *srcIndexes, const RabitqIdFilterHost *idFilter, int searchNprobe)
{
    // One snapshot for the whole request, including every batch below, so results cannot mix list
    // contents from before and after a concurrent write.
    std::shared_lock<std::shared_mutex> lock(indexLock);
    SnapshotGuard guard(*this);
    searchSnapshot = &guard.get();
    // The thread_local must not outlive the guard: the next search on this thread would otherwise see
    // a snapshot it is not holding a hazard on.
    struct SearchSnapshotReset
    {
        ~SearchSnapshotReset() { searchSnapshot = nullptr; }
    } snapshotReset;

    auto searchPinnedSnapshot = [&]() -> APP_ERROR
    {
        APP_ERROR ret = APP_ERR_OK;
        if (n == 1 || searchBatchSizes.empty())
        {
            return searchWithBatch(n, x, k, distances, labels, srcIndexes, idFilter, searchNprobe);
        }
        const int probeK = searchNprobe > 0 ? searchNprobe : nprobe;
        const size_t safePrimary = selectSafePrimaryBatch(static_cast<size_t>(n), probeK);
        std::vector<int> effectiveBatchSizes;
        if (safePrimary > 1)
        {
            effectiveBatchSizes.push_back(static_cast<int>(safePrimary));
            for (int b : searchBatchSizes)
            {
                if (static_cast<size_t>(b) != safePrimary)
                {
                    effectiveBatchSizes.push_back(b);
                }
            }
        }
        else
        {
            // Keep the configured order so a fallback of 1 does not turn the whole batch into single-query calls.
            effectiveBatchSizes = searchBatchSizes;
        }
        size_t size = effectiveBatchSizes.size();
        int64_t searched = 0;
        for (size_t i = 0; i < size; i++)
        {
            int64_t batchSize = effectiveBatchSizes[i];
            if ((n - searched) >= batchSize)
            {
                int64_t page = (n - searched) / batchSize;
                for (int64_t j = 0; j < page; j++)
                {
                    ret = searchWithBatch(batchSize, x + searched * dims, k, distances + searched * k,
                                          labels + searched * k, srcIndexes, idFilter, searchNprobe);
                    APPERR_RETURN_IF(ret, ret);
                    searched += batchSize;
                }
            }
        }
        for (int64_t i = searched; i < n; i++)
        {
            ret = searchWithBatch(1, x + i * dims, k, distances + i * k, labels + i * k, srcIndexes, idFilter,
                                  searchNprobe);
            APPERR_RETURN_IF(ret, ret);
        }
        return APP_ERR_OK;
    };
    const auto ret = searchPinnedSnapshot();
    const auto drainRet = guard.finish();
    APPERR_RETURN_IF_NOT_FMT(drainRet == ACL_SUCCESS, APP_ERR_INNER_ERROR,
                             "reader stream drain failed %d; snapshot remains protected", drainRet);
    PhaseClock::Dump();
    return ret;
}

APP_ERROR IndexIVFRaBitQ::compactList(const ListStorage &oldList, ListStorage &newList,
                                      std::vector<size_t> &deletedSlots, aclrtStream stream, int listId,
                                      std::vector<MovedSlot> *movedOut)
{
    std::sort(deletedSlots.begin(), deletedSlots.end());
    const size_t beforeUnique = deletedSlots.size();
    deletedSlots.erase(std::unique(deletedSlots.begin(), deletedSlots.end()), deletedSlots.end());
    if (deletedSlots.size() != beforeUnique)
    {
        APP_LOG_WARNING("duplicate slots in delete request for list %d: %zu entries deduped to %zu\n", listId,
                        beforeUnique, deletedSlots.size());
    }
    if (deletedSlots.empty())
    {
        return APP_ERR_OK;
    }
    const size_t oldLen = oldList.listLen;
    APPERR_RETURN_IF_NOT(deletedSlots.size() <= oldLen, APP_ERR_INNER_ERROR);
    APPERR_RETURN_IF_NOT(deletedSlots.back() < oldLen, APP_ERR_INNER_ERROR);
    const size_t newLen = oldLen - deletedSlots.size();

    // Deleted slots below newLen are holes to fill; surviving slots at or above newLen are the sources
    // that move into them. Both sets have the same size, so this is a pairwise move, not a shift.
    std::unordered_set<size_t> deletedLookup(deletedSlots.begin(), deletedSlots.end());
    std::vector<size_t> holes;
    for (size_t slot : deletedSlots)
    {
        if (slot < newLen)
        {
            holes.push_back(slot);
        }
    }
    std::vector<size_t> sources;
    for (size_t slot = newLen; slot < oldLen; ++slot)
    {
        if (deletedLookup.find(slot) == deletedLookup.end())
        {
            sources.push_back(slot);
        }
    }
    if (holes.size() != sources.size())
    {
        APP_LOG_WARNING("holes/sources mismatch for list %d: holes=%zu sources=%zu (listLen=%zu newLen=%zu)\n", listId,
                        holes.size(), sources.size(), oldLen, newLen);
    }
    APPERR_RETURN_IF_NOT(holes.size() == sources.size(), APP_ERR_INNER_ERROR);

    // Unlike an append, compaction overwrites slots below the old length, which a reader on the
    // previous snapshot is still scanning. Every segment that receives a move must therefore be cloned
    // before it is touched, and the tail segment too because it is the one that gets truncated.
    std::unordered_set<size_t> targetSegments;
    for (size_t slot : holes)
    {
        targetSegments.insert(slot / static_cast<size_t>(blockSize));
    }
    if (newLen != 0)
    {
        targetSegments.insert((newLen - 1) / static_cast<size_t>(blockSize));
    }
    // Clone each segment at its existing allocated size. Rounding up to blockSize here would undo the
    // tail-growth saving that keeps a sparse list from reserving a whole segment.
    const size_t oldSegments = oldList.codes.segmentCount();
    const size_t tailCapacity = oldList.codes.capacity() - (oldSegments - 1) * static_cast<size_t>(blockSize);
    for (size_t segmentId : targetSegments)
    {
        const size_t capacity = segmentId + 1 < oldSegments ? static_cast<size_t>(blockSize) : tailCapacity;
        newList.codes.adoptClonedSegment(segmentId, oldList.codes, capacity, stream);
        newList.indexL1.adoptClonedSegment(segmentId, oldList.indexL1, capacity, stream);
        newList.indexL2.adoptClonedSegment(segmentId, oldList.indexL2, capacity, stream);
        newList.ids.adoptClonedSegment(segmentId, oldList.ids, capacity, stream);
    }

    // Read the ids being relocated off the source slots before any copy runs. oldList is immutable
    // here, so this is independent of the moves below, and doing it up front keeps the synchronous
    // readback out of the middle of the async copy stream.
    if (movedOut != nullptr)
    {
        for (size_t i = 0; i < sources.size(); ++i)
        {
            idx_t movedId = 0;
            auto ret = aclrtMemcpy(&movedId, sizeof(movedId), oldList.ids.slot(sources[i]), sizeof(movedId),
                                   ACL_MEMCPY_DEVICE_TO_HOST);
            APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "read moved id failed %d", ret);
            movedOut->push_back({movedId, listId, holes[i]});
        }
    }

    const size_t codeBytes = oldList.codes.elementsPerSlot() * sizeof(uint8_t);
    for (size_t i = 0; i < holes.size(); ++i)
    {
        auto copy = [stream](void *dst, size_t dstBytes, const void *src, size_t bytes)
        {
            auto ret = aclrtMemcpyAsync(dst, dstBytes, src, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
            ASCEND_THROW_IF_NOT_FMT(ret == ACL_SUCCESS, "compact copy failed %d", ret);
        };
        copy(newList.codes.slot(holes[i]), codeBytes, oldList.codes.slot(sources[i]), codeBytes);
        copy(newList.indexL1.slot(holes[i]), sizeof(float), oldList.indexL1.slot(sources[i]), sizeof(float));
        copy(newList.indexL2.slot(holes[i]), sizeof(float), oldList.indexL2.slot(sources[i]), sizeof(float));
        copy(newList.ids.slot(holes[i]), sizeof(idx_t), oldList.ids.slot(sources[i]), sizeof(idx_t));
    }

    const size_t segmentCount = utils::divUp(newLen, static_cast<size_t>(blockSize));
    newList.codes.resizeSegments(segmentCount);
    newList.indexL1.resizeSegments(segmentCount);
    newList.indexL2.resizeSegments(segmentCount);
    newList.ids.resizeSegments(segmentCount);
    newList.codes.commitLength(newLen);
    newList.indexL1.commitLength(newLen);
    newList.indexL2.commitLength(newLen);
    newList.ids.commitLength(newLen);
    newList.listLen = newLen;
    return APP_ERR_OK;
}

// Collect the slots of `list` whose id satisfies `isDeleted`, scanning one segment at a time.
template <typename Pred>
static void CollectDeletedSlots(const IndexIVFRaBitQ::ListStorage &list, size_t blockSize, Pred &&isDeleted,
                                std::vector<size_t> &deletedSlots)
{
    std::vector<idx_t> segIds;
    size_t scanned = 0;
    for (size_t segId = 0; segId < list.ids.segmentCount(); ++segId)
    {
        // Clamped to listLen: the buffer below is sized from `count` so it cannot overflow, but an
        // uncommitted growth leaves sum(segmentLength) above listLen, and scanning those slots would feed
        // never-written memory to the predicate and queue bogus slots for deletion.
        const size_t count = std::min(list.ids.segmentLength(segId), list.listLen - scanned);
        if (count == 0)
        {
            // Either an empty segment or listLen is already fully accounted for; nothing follows either way
            // because segments are walked in slot order.
            break;
        }
        scanned += count;
        segIds.resize(count);
        auto ret = aclrtMemcpy(segIds.data(), count * sizeof(idx_t), list.ids.segmentData(segId), count * sizeof(idx_t),
                               ACL_MEMCPY_DEVICE_TO_HOST);
        ASCEND_THROW_IF_NOT_FMT(ret == ACL_SUCCESS, "Memcpy error %d", ret);
        for (size_t j = 0; j < count; ++j)
        {
            if (isDeleted(segIds[j]))
            {
                deletedSlots.push_back(segId * blockSize + j);
            }
        }
    }
}

APP_ERROR IndexIVFRaBitQ::removeIdsInternal(const std::unordered_map<int, std::vector<size_t>> &perListDeletes,
                                            std::vector<MovedSlot> *movedOut, size_t *removed,
                                            const MoveValidator &validateMoves)
{
    if (removed != nullptr)
    {
        *removed = 0;
    }
    APPERR_RETURN_IF(perListDeletes.empty(), APP_ERR_OK);

    std::shared_lock<std::shared_mutex> lock(indexLock);
    std::lock_guard<std::mutex> writeLock(writerLock);
    APPERR_RETURN_IF_NOT(activeSnapshot != nullptr, APP_ERR_INNER_ERROR);
    auto memRet = checkRetiredMemory();
    APPERR_RETURN_IF(memRet != APP_ERR_OK, memRet);

    InvalidateCachedFilterPayload();
    const GlobalSnapshot &base = *activeSnapshot;
    auto nextSnapshot = cloneSnapshot(base);
    auto stream = writerContext->computeStream;
    StreamDrainGuard drainGuard(stream, writerContext->aicpuStream);

    // Serial over lists: the previous parallel-for is gone because all writers now share one writer
    // stream and one snapshot under construction. Only the lists the caller named are visited, so a
    // delete no longer walks all numLists reading every id back off the device.
    size_t removeCntAll = 0;
    std::vector<MovedSlot> preparedMoves;
    const bool needMoves = movedOut != nullptr || static_cast<bool>(validateMoves);
    if (needMoves)
    {
        size_t maxMoves = 0;
        for (const auto &perList : perListDeletes) maxMoves += perList.second.size();
        preparedMoves.reserve(maxMoves);
    }
    for (const auto &perList : perListDeletes)
    {
        const int listId = perList.first;
        if (listId < 0 || listId >= numLists)
        {
            return APP_ERR_INVALID_PARAM;
        }
        const auto &oldList = *base.lists[listId];
        // compactList sorts and dedupes in place, so this copy is what ends up being the real count.
        std::vector<size_t> deletedSlots = perList.second;
        if (deletedSlots.empty())
        {
            continue;
        }
        auto listCopy = std::make_shared<ListStorage>(oldList);
        auto ret = compactList(oldList, *listCopy, deletedSlots, stream, listId, needMoves ? &preparedMoves : nullptr);
        APPERR_RETURN_IF(ret != APP_ERR_OK, ret);
        nextSnapshot->lists.set(static_cast<size_t>(listId), std::move(listCopy));
        removeCntAll += deletedSlots.size();
    }
    if (removeCntAll == 0)
    {
        return APP_ERR_OK;
    }

    auto ret = synchronizeStream(stream);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "synchronizeStream after remove failed %d", ret);
    if (validateMoves) validateMoves(preparedMoves);  // Rejection is still before publication/output mutation.
    nextSnapshot->total -= removeCntAll;
    publishSnapshot(std::move(nextSnapshot));
    if (movedOut != nullptr) movedOut->swap(preparedMoves);  // Failed transactions never expose candidate moves.
    if (removed != nullptr)
    {
        *removed = removeCntAll;
    }
    return APP_ERR_OK;
}

size_t IndexIVFRaBitQ::removeIds(const ascend::IDSelector &sel)
{
    // The selector can only be evaluated against ids actually stored, so this cold path reads the ids
    // back off the device to locate them. The host-driven path passes slots directly and skips it.
    std::unordered_map<int, std::vector<size_t>> perListDeletes;
    {
        // Released before removeIdsInternal, which acquires both locks itself. Holding either across
        // the call would deadlock on writerLock and risk it on a writer-preferring shared_mutex.
        std::shared_lock<std::shared_mutex> lock(indexLock);
        SnapshotGuard guard(*this);
        const auto &lists = guard.get().lists;
        for (int listId = 0; listId < numLists; ++listId)
        {
            std::vector<size_t> deletedSlots;
            CollectDeletedSlots(
                *lists[listId], static_cast<size_t>(blockSize), [&sel](idx_t vecId) { return sel.is_member(vecId); },
                deletedSlots);
            if (!deletedSlots.empty())
            {
                perListDeletes.emplace(listId, std::move(deletedSlots));
            }
        }
        const auto drainRet = guard.finish();
        ASCEND_THROW_IF_NOT_FMT(drainRet == ACL_SUCCESS, "reader stream drain failed %d; snapshot remains protected",
                                drainRet);
    }

    size_t removed = 0;
    auto ret = removeIdsInternal(perListDeletes, nullptr, &removed);
    ASCEND_THROW_IF_NOT_FMT(ret == APP_ERR_OK, "removeIds failed %d", ret);
    return removed;
}

APP_ERROR IndexIVFRaBitQ::removeIds(size_t numVecs, const idx_t *indices, const int *listIds, const size_t *slots,
                                    std::vector<MovedSlot> *movedOut, const MoveValidator &validateMoves)
{
    APPERR_RETURN_IF(numVecs == 0, APP_ERR_OK);
    APPERR_RETURN_IF_NOT(indices != nullptr && listIds != nullptr && slots != nullptr, APP_ERR_INVALID_PARAM);
    // The slot alone identifies the vector; the ids of the ones tail backfill relocates are read off
    // the device in compactList. indices stays in the signature so the call site reads as a delete by
    // id and so the ids are to hand if this ever needs to verify them against the device.
    VALUE_UNUSED(indices);
    std::unordered_map<int, std::vector<size_t>> perListDeletes;
    for (size_t i = 0; i < numVecs; ++i)
    {
        perListDeletes[listIds[i]].push_back(slots[i]);
    }
    return removeIdsInternal(perListDeletes, movedOut, nullptr, validateMoves);
}

APP_ERROR IndexIVFRaBitQ::searchImpl(int n, const float16_t *x, int k, float16_t *distances, idx_t *labels)
{
    VALUE_UNUSED(n);
    VALUE_UNUSED(x);
    VALUE_UNUSED(k);
    VALUE_UNUSED(distances);
    VALUE_UNUSED(labels);
    return APP_ERR_OK;
}

APP_ERROR IndexIVFRaBitQ::searchImpl(AscendTensor<float16_t, DIMS_2> &queries, int k,
                                     AscendTensor<float16_t, DIMS_2> &outDistance,
                                     AscendTensor<idx_t, DIMS_2> &outIndices)
{
    VALUE_UNUSED(queries);
    VALUE_UNUSED(k);
    VALUE_UNUSED(outDistance);
    VALUE_UNUSED(outIndices);
    return APP_ERR_OK;
}

APP_ERROR IndexIVFRaBitQ::searchPaged(size_t pageId, size_t pageNum, AscendTensor<float16_t, DIMS_2> &queries,
                                      AscendTensor<float16_t, DIMS_2> &maxDistances,
                                      AscendTensor<int64_t, DIMS_2> &maxIndices)
{
    VALUE_UNUSED(pageId);
    VALUE_UNUSED(pageNum);
    VALUE_UNUSED(queries);
    VALUE_UNUSED(maxDistances);
    VALUE_UNUSED(maxIndices);
    return APP_ERR_OK;
}

}  // namespace ascend
