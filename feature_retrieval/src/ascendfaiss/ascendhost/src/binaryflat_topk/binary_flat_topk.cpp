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

#include "BinaryFlatTopK.h"
#include "faiss/impl/FaissAssert.h"

#ifdef ENABLE_BINARYFLAT_DEVICE_TOPK
#include <aclnnop/aclnn_topk.h>

#include <array>
#include <memory>

#include "aclrtlaunch_binary_flat_topk_gather.h"
#include "aclrtlaunch_binary_flat_topk_labels.h"
#include "aclrtlaunch_binary_flat_topk_merge.h"
#include "aclrtlaunch_binary_flat_topk_prepare.h"

namespace BinaryFlatTopK
{
bool IsAvailable() { return true; }
namespace
{
void Check(int status, const char *operation)
{
    if (status != 0)
    {
        const char *detail = aclGetRecentErrMsg();
        FAISS_THROW_FMT("%s status=%d %s", operation, status, detail ? detail : "");
    }
}

struct StreamCompletion
{
    aclrtStream stream;
    bool complete{false};

    ~StreamCompletion()
    {
        if (!complete)
        {
            // Runs before executors, workspace and tensor views are released on failure.
            aclrtSynchronizeStream(stream);
        }
    }
};

struct ExecutorDeleter
{
    void operator()(aclOpExecutor *executor) const { aclDestroyAclOpExecutor(executor); }
};
using Executor = std::unique_ptr<aclOpExecutor, ExecutorDeleter>;

struct TensorViews
{
    std::array<aclTensor *, 6> items{};
    size_t count{0};

    ~TensorViews()
    {
        for (auto tensor : items)
        {
            if (tensor != nullptr)
            {
                aclDestroyTensor(tensor);
            }
        }
    }

    void Add(aclTensor *tensor)
    {
        if (count >= items.size())
        {
            // Add takes ownership, including when the caller exceeds the view budget.
            aclDestroyTensor(tensor);
            FAISS_THROW_MSG("BinaryFlatTopK tensor view capacity exceeded");
        }
        items[count++] = tensor;
    }
};
}  // namespace

void Select(void *dist, void *pairs, void *outScores, void *outLabels, void *scratch, uint32_t batch, uint32_t total,
            uint32_t k, uint64_t pageOffset, aclrtStream stream, uint32_t coreCount)
{
    if (batch == 0 || batch > MAX_BATCH || total == 0 || total > MAX_PAGE || k == 0 || k > MAX_K || coreCount == 0)
    {
        FAISS_THROW_MSG("Unsupported BinaryFlatTopK shape");
    }

    const uint32_t width = Width(total);
    const uint32_t selected = Selected(total, k);
    const uint32_t candidateWidth = CandidateWidth(total, k);
    auto next = static_cast<uint8_t *>(scratch);
    auto allocate = [&](size_t bytes)
    {
        auto result = next;
        next += Align(bytes);
        return result;
    };
    auto summaries = allocate(batch * width * sizeof(uint16_t));
    auto groupScores = allocate(batch * selected * sizeof(uint16_t));
    auto groups = allocate(batch * selected * sizeof(int64_t));
    auto candidates = allocate(batch * candidateWidth * sizeof(uint16_t));
    auto ranks = allocate(batch * k * sizeof(int64_t));
    auto currentScores = allocate(batch * k * sizeof(uint16_t));
    auto currentLabels = allocate(batch * k * sizeof(int64_t));
    if (pageOffset == 0)
    {
        currentScores = static_cast<uint8_t *>(outScores);
        currentLabels = static_cast<uint8_t *>(outLabels);
    }
    void *workspace = next;

    TensorViews views;
    auto view = [&](void *data, int64_t columns, aclDataType type)
    {
        const int64_t shape[] = {batch, columns};
        const int64_t strides[] = {columns, 1};
        auto tensor = aclCreateTensor(shape, 2, type, strides, 0, ACL_FORMAT_ND, shape, 2, data);
        if (tensor == nullptr)
        {
            FAISS_THROW_MSG("BinaryFlatTopK aclCreateTensor failed");
        }
        views.Add(tensor);
        return tensor;
    };
    auto summariesView = view(summaries, width, ACL_FLOAT16);
    auto groupScoresView = view(groupScores, selected, ACL_FLOAT16);
    auto groupsView = view(groups, selected, ACL_INT64);
    auto candidatesView = view(candidates, candidateWidth, ACL_FLOAT16);
    auto scoresView = view(currentScores, k, ACL_FLOAT16);
    auto ranksView = view(ranks, k, ACL_INT64);

    // Repeatable executors remain caller-owned even after the second-stage call.
    // Declare workspace first so executors are destroyed before their workspace.
    std::unique_ptr<void, decltype(&aclrtFree)> expandedWorkspace(nullptr, aclrtFree);
    Executor summaryOwner, candidateOwner;
    uint64_t summaryBytes = 0, candidateBytes = 0;
    aclOpExecutor *summaryExecutor = nullptr, *candidateExecutor = nullptr;
    Check(aclnnTopkGetWorkspaceSize(summariesView, selected, -1, true, true, groupScoresView, groupsView, &summaryBytes,
                                    &summaryExecutor),
          "BinaryFlatTopK summary workspace");
    summaryOwner.reset(summaryExecutor);
    Check(aclSetAclOpExecutorRepeatable(summaryExecutor), "BinaryFlatTopK summary executor ownership");
    Check(aclnnTopkGetWorkspaceSize(candidatesView, k, -1, true, true, scoresView, ranksView, &candidateBytes,
                                    &candidateExecutor),
          "BinaryFlatTopK candidate workspace");
    candidateOwner.reset(candidateExecutor);
    Check(aclSetAclOpExecutorRepeatable(candidateExecutor), "BinaryFlatTopK candidate executor ownership");
    const uint64_t required = std::max(summaryBytes, candidateBytes);
    if (required > WORKSPACE)
    {
        void *memory = nullptr;
        Check(aclrtMalloc(&memory, required, ACL_MEM_MALLOC_NORMAL_ONLY), "BinaryFlatTopK workspace allocation");
        expandedWorkspace.reset(memory);
        workspace = memory;
    }

    StreamCompletion completion{stream};
    // K selected burst maxima provide K candidates no worse than any omitted burst.
    Check(aclrtlaunch_binary_flat_topk_prepare(coreCount, stream, dist, pairs, summaries, batch, total, width),
          "BinaryFlatTopK prepare");
    Check(aclnnTopk(workspace, summaryBytes, summaryExecutor, stream), "BinaryFlatTopK summary TopK");
    Check(aclrtlaunch_binary_flat_topk_gather(coreCount, stream, dist, groups, candidates, batch, total, selected,
                                              candidateWidth),
          "BinaryFlatTopK gather");
    Check(aclnnTopk(workspace, candidateBytes, candidateExecutor, stream), "BinaryFlatTopK candidate TopK");
    Check(aclrtlaunch_binary_flat_topk_labels(coreCount, stream, groups, ranks, currentScores, currentLabels, batch,
                                              total, selected, k, pageOffset),
          "BinaryFlatTopK labels");
    if (pageOffset != 0)
    {
        Check(aclrtlaunch_binary_flat_topk_merge(coreCount, stream, currentScores, currentLabels, outScores, outLabels,
                                                 batch, k),
              "BinaryFlatTopK merge");
    }
    Check(aclrtSynchronizeStream(stream), "BinaryFlatTopK synchronize");
    completion.complete = true;
}
}  // namespace BinaryFlatTopK
#else
namespace BinaryFlatTopK
{
bool IsAvailable() { return false; }
void Select(void *, void *, void *, void *, void *, uint32_t, uint32_t, uint32_t, uint64_t, aclrtStream, uint32_t)
{
    FAISS_THROW_MSG("BinaryFlat device TopK is disabled in this build");
}
}  // namespace BinaryFlatTopK
#endif
