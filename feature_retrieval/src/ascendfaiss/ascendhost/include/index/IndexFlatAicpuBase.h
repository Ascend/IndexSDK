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

#ifndef ASCENDHOST_INDEXFLAT_AICPU_BASE_INCLUDED
#define ASCENDHOST_INDEXFLAT_AICPU_BASE_INCLUDED

#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "acl/acl.h"
#include "acl/acl_op_compiler.h"
#include "ascenddaemon/impl/IndexFlat.h"
#include "ascenddaemon/utils/AscendOperator.h"
#include "ascenddaemon/utils/AscendTensor.h"
#include "ascenddaemon/utils/DistComputeOpsManager.h"

namespace ascend {
// 多路检索（multisearch）topk 算子的参数，IP/L2 共用。
// IP 为最大内积检索（取最大值），L2 为最小距离检索（取最小值），此处统一命名为 best*。
struct topkMultisearchParams {
    inline topkMultisearchParams(int batch, AscendTensor<float16_t, DIMS_3, size_t> *distResult,
        AscendTensor<float16_t, DIMS_3, size_t> *bestDistResult, AscendTensor<uint32_t, DIMS_3> *opSize,
        AscendTensor<uint16_t, DIMS_3> *flag, AscendTensor<int64_t, DIMS_1> *attrsInputs,
        AscendTensor<uint32_t, DIMS_1> *indexOffset, AscendTensor<uint32_t, DIMS_1> *labelOffset,
        AscendTensor<uint16_t, DIMS_1> *reorderFlag, AscendTensor<float16_t, DIMS_3, size_t> *bestDistances,
        AscendTensor<idx_t, DIMS_3, size_t> *bestIndices)
        : batch(batch), distResult(distResult), bestDistResult(bestDistResult), opSize(opSize), flag(flag),
          attrsInputs(attrsInputs), indexOffset(indexOffset), labelOffset(labelOffset), reorderFlag(reorderFlag),
          bestDistances(bestDistances), bestIndices(bestIndices)
    {
    }
    int batch;
    AscendTensor<float16_t, DIMS_3, size_t> *distResult;
    AscendTensor<float16_t, DIMS_3, size_t> *bestDistResult;
    AscendTensor<uint32_t, DIMS_3> *opSize;
    AscendTensor<uint16_t, DIMS_3> *flag;
    AscendTensor<int64_t, DIMS_1> *attrsInputs;
    AscendTensor<uint32_t, DIMS_1> *indexOffset;
    AscendTensor<uint32_t, DIMS_1> *labelOffset;
    AscendTensor<uint16_t, DIMS_1> *reorderFlag;
    AscendTensor<float16_t, DIMS_3, size_t> *bestDistances;
    AscendTensor<idx_t, DIMS_3, size_t> *bestIndices;
};

// IndexFlatIPAicpu 与 IndexFlatL2Aicpu 的公共基类：
// 抽取二者逐字相同的算子注册、描述表构建与 topk/dist 在线算子样板，
// 方向（IP/L2）相关的差异通过下列钩子由子类提供，IP/L2 特有逻辑（norm、删除、950 通道）仍在子类中。
class IndexFlatAicpuBase : public IndexFlat {
public:
    IndexFlatAicpuBase(int dim, int64_t resourceSize = -1) : IndexFlat(dim, resourceSize) {}

    ~IndexFlatAicpuBase() override;

protected:
    // opSize offset
    static constexpr int IDX_ACTUAL_NUM = 0;
    static constexpr int IDX_COMP_OFFSET = 1; // mask offset of code block
    static constexpr int IDX_MASK_LEN = 2;    // mask len of each query
    static constexpr int IDX_USE_MASK = 3;    // use mask flag
    static constexpr int PAGE_BLOCKS = 32;

    // 方向相关差异由子类实现
    virtual IndexTypeIdx distIndexType() const = 0;
    virtual IndexTypeIdx topkMultisearchIndexType() const = 0;
    virtual std::string getDistOpName(int batch) const = 0;

    // flagNum 为 topk/dist 描述表维度，取值随方向与芯片分支不同，
    // 由子类在 init() 中经此接口设定，避免依赖跨类隐式约定导致漏赋值时描述表维度静默变为 0。
    void setFlagNum(int value) { flagNum = value; }

    APP_ERROR resetTopkCompOp();
    APP_ERROR resetTopkOffline();
    APP_ERROR resetMultisearchTopkCompOp();

    void runTopkCompute(AscendTensor<float16_t, DIMS_3, size_t> &dists,
        AscendTensor<float16_t, DIMS_3, size_t> &maxdists, AscendTensor<uint32_t, DIMS_3> &sizes,
        AscendTensor<uint16_t, DIMS_3> &flags, AscendTensor<int64_t, DIMS_1> &attrs,
        AscendTensor<float16_t, DIMS_2> &outdists, AscendTensor<int64_t, DIMS_2> &outlabel, aclrtStream stream);

    void runMultisearchTopkOnline(topkMultisearchParams &opParams, const std::vector<const AscendTensorBase *> &input,
        const std::vector<const AscendTensorBase *> &output, aclrtStream streamAicpu);
    void calculateTopkMultisearch(topkMultisearchParams &opParams, aclrtStream streamAicpu);

    void runDistCompute(int batch, const std::vector<const AscendTensorBase *> &input,
        const std::vector<const AscendTensorBase *> &output, aclrtStream stream);

    APP_ERROR resetDistOnlineOp(int batch, std::vector<std::pair<aclDataType, std::vector<int64_t>>> &input,
        std::vector<std::pair<aclDataType, std::vector<int64_t>>> &output);

    APP_ERROR resetDistCompOpDispatch(int batch, std::vector<std::pair<aclDataType, std::vector<int64_t>>> &input,
        std::vector<std::pair<aclDataType, std::vector<int64_t>>> &output);

    APP_ERROR initResult(AscendTensor<float16_t, DIMS_3, size_t> &distances,
        AscendTensor<idx_t, DIMS_3, size_t> &indices, float16_t distInitValue) const;

    // aicpu op for topk computation
    std::map<int, std::unique_ptr<::ascend::AscendOperator>> topkComputeOps;
    int flagNum{ 0 };
    std::unordered_map<int, std::vector<aclTensorDesc *>> disOpInputDesc;
    std::unordered_map<int, std::vector<aclTensorDesc *>> disOpOutputDesc;
};

} // namespace ascend

#endif // ASCENDHOST_INDEXFLAT_AICPU_BASE_INCLUDED
