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

#ifndef ASCENDHOST_INDEXFLAT_IP_AICPU_INCLUDED
#define ASCENDHOST_INDEXFLAT_IP_AICPU_INCLUDED

#include "IndexFlatAicpuBase.h"
#include "ascenddaemon/utils/AscendTensor.h"

namespace ascend {
class IndexFlatIPAicpu : public IndexFlatAicpuBase {
public:
    IndexFlatIPAicpu(int dim, int64_t resourceSize = -1);

    APP_ERROR init() override;

    APP_ERROR addVectors(AscendTensor<float16_t, DIMS_2> &rawData) override;

protected:
    IndexTypeIdx distIndexType() const override { return IndexTypeIdx::ITI_FLAT_IP; }
    IndexTypeIdx topkMultisearchIndexType() const override { return IndexTypeIdx::ITI_FLAT_IP_TOPK_MULTISEARCH; }
    std::string getDistOpName(int batch) const override;

    APP_ERROR searchImpl(AscendTensor<float16_t, DIMS_2> &queries, int k, AscendTensor<float16_t, DIMS_2> &outDistance,
        AscendTensor<idx_t, DIMS_2> &outIndices) override;

    APP_ERROR searchImpl(std::vector<Index *> indexes, int n, int batchSize, const float16_t *x, int k,
        float16_t *distances, idx_t *labels) override;

    // 避免子类同名重载遮蔽基类的 DIMS_3,size_t 版本
    using IndexFlatAicpuBase::runTopkCompute;

    void runTopkCompute(AscendTensor<float16_t, DIMS_3> &dists, AscendTensor<float16_t, DIMS_3> &maxdists,
        AscendTensor<uint32_t, DIMS_3> &sizes, AscendTensor<uint16_t, DIMS_3> &flags,
        AscendTensor<int64_t, DIMS_1> &attrs, AscendTensor<float16_t, DIMS_2> &outdists,
        AscendTensor<int64_t, DIMS_2> &outlabel, aclrtStream stream);

    APP_ERROR resetDistCompOp(int numLists);

    APP_ERROR searchPaged(size_t pageId, size_t pageNum, AscendTensor<float16_t, DIMS_2> &queries,
        AscendTensor<float16_t, DIMS_2> &maxDistances, AscendTensor<int64_t, DIMS_2> &maxIndices) override;
};
} // namespace ascend

#endif // ASCENDHOST_INDEXFLAT_IP_AICPU_INCLUDED
