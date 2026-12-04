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

#ifndef ASCENDHOST_INDEXFLAT_L2_AICPU_INCLUDED
#define ASCENDHOST_INDEXFLAT_L2_AICPU_INCLUDED

#include "IndexFlatAicpuBase.h"
#include "ascenddaemon/utils/AscendTensor.h"

namespace ascend {
class IndexFlatL2Aicpu : public IndexFlatAicpuBase {
public:
    IndexFlatL2Aicpu(int dim, int64_t resourceSize = -1);

    APP_ERROR init() override;

    APP_ERROR reset() override;

    APP_ERROR addVectors(AscendTensor<float16_t, DIMS_2> &rawData) override;

protected:
    IndexTypeIdx distIndexType() const override { return IndexTypeIdx::ITI_FLAT_L2; }
    IndexTypeIdx topkMultisearchIndexType() const override { return IndexTypeIdx::ITI_FLAT_L2_TOPK_MULTISEARCH; }
    std::string getDistOpName(int) const override { return distOpName; }

    APP_ERROR searchImpl(AscendTensor<float16_t, DIMS_2> &queries, int k, AscendTensor<float16_t, DIMS_2> &outDistance,
        AscendTensor<idx_t, DIMS_2> &outIndices) override;

    APP_ERROR searchImpl(std::vector<Index *> indexes, int n, int batchSize, const float16_t *x, int k,
        float16_t *distances, idx_t *labels) override;

    APP_ERROR searchPaged(size_t pageId, size_t pageNum, AscendTensor<float16_t, DIMS_2> &queries,
        AscendTensor<float16_t, DIMS_2> &maxDistances, AscendTensor<int64_t, DIMS_2> &maxIndices) override;

    APP_ERROR searchPagedWith950(size_t pageId, size_t pageNum, AscendTensor<float16_t, DIMS_2> &queries,
        AscendTensor<float16_t, DIMS_2> &maxDistances, AscendTensor<int64_t, DIMS_2> &maxIndices);

private:
    APP_ERROR resetDistCompOp(int numLists);

    void moveVectorForward(idx_t srcIdx, idx_t dstIdx) override;
    void releaseUnusageSpace(int oldTotal, int remove) override;

    size_t calcNormBaseSize(idx_t totalNum) const;

    APP_ERROR computeNormHostBuffer(AscendTensor<float16_t, DIMS_2> &rawData);

    APP_ERROR tryToSychResultAdvanced(int &hasCopiedCount, int &indexDoneCount, int indexId, int n, int batchSize,
        int k, float16_t *distances, idx_t *labels, AscendTensor<float16_t, DIMS_3, size_t> &minDistances,
        AscendTensor<idx_t, DIMS_3, size_t> &minIndices);

    std::string distOpName;
    bool isNeedCleanMinDist{ false };
};
} // namespace ascend

#endif // ASCENDHOST_INDEXFLAT_L2_AICPU_INCLUDED
