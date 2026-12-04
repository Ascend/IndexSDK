/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * IndexSDK is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#include "index/IndexFlatAicpuBase.h"

#include <limits>

#include "ascenddaemon/utils/DistComputeOpsManager.h"
#include "common/utils/CommonUtils.h"
#include "ops/cpukernel/impl/utils/kernel_shared_def.h"

namespace ascend {
IndexFlatAicpuBase::~IndexFlatAicpuBase()
{
    for (auto &pair : disOpInputDesc) {
        std::vector<aclTensorDesc *> &inputDesc = pair.second;
        for (auto item : inputDesc) {
            aclDestroyTensorDesc(item);
        }
    }
    for (auto &pair : disOpOutputDesc) {
        std::vector<aclTensorDesc *> &outputDesc = pair.second;
        for (auto item : outputDesc) {
            aclDestroyTensorDesc(item);
        }
    }
}

APP_ERROR IndexFlatAicpuBase::resetTopkCompOp()
{
    if (isUseOnlineOp()) {
        return resetTopkOnline();
    } else {
        return resetTopkOffline();
    }
}

APP_ERROR IndexFlatAicpuBase::resetTopkOffline()
{
    auto topkCompOpReset = [&](std::unique_ptr<AscendOperator> &op, int64_t batch) {
        AscendOpDesc desc("TopkFlat");
        int burstLen = BURST_LEN_HIGH;
        auto curBurstsOfBlock = GetBurstsOfBlock(batch, this->blockSize, burstLen);
        std::vector<int64_t> shape0{ 0, batch, this->blockSize };
        std::vector<int64_t> shape1{ 0, batch, curBurstsOfBlock };
        std::vector<int64_t> shape2{ 0, CORE_NUM, SIZE_ALIGN };
        std::vector<int64_t> shape3{ 0, flagNum, FLAG_SIZE };
        std::vector<int64_t> shape4{ aicpu::TOPK_FLAT_ATTR_IDX_COUNT };
        std::vector<int64_t> shape5{ batch, 0 };

        desc.addInputTensorDesc(ACL_FLOAT16, shape0.size(), shape0.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_FLOAT16, shape1.size(), shape1.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_UINT32, shape2.size(), shape2.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_UINT16, shape3.size(), shape3.data(), ACL_FORMAT_ND);
        desc.addInputTensorDesc(ACL_INT64, shape4.size(), shape4.data(), ACL_FORMAT_ND);

        desc.addOutputTensorDesc(ACL_FLOAT16, shape5.size(), shape5.data(), ACL_FORMAT_ND);
        desc.addOutputTensorDesc(ACL_INT64, shape5.size(), shape5.data(), ACL_FORMAT_ND);
        op.reset();
        op = CREATE_UNIQUE_PTR(AscendOperator, desc);
        return op->init();
    };

    for (auto batch : searchBatchSizes) {
        topkComputeOps[batch] = std::unique_ptr<AscendOperator>(nullptr);
        APPERR_RETURN_IF_NOT_LOG(
            topkCompOpReset(topkComputeOps[batch], batch), APP_ERR_ACL_OP_LOAD_MODEL_FAILED, "topk op init failed");
    }
    return APP_ERR_OK;
}

APP_ERROR IndexFlatAicpuBase::resetMultisearchTopkCompOp()
{
    if (isUseOnlineOp()) {
        return resetOnlineMultisearchTopk();
    } else {
        return resetOfflineMultisearchTopk(topkMultisearchIndexType(), flagNum);
    }
}

void IndexFlatAicpuBase::runTopkCompute(AscendTensor<float16_t, DIMS_3, size_t> &dists,
    AscendTensor<float16_t, DIMS_3, size_t> &maxdists, AscendTensor<uint32_t, DIMS_3> &sizes,
    AscendTensor<uint16_t, DIMS_3> &flags, AscendTensor<int64_t, DIMS_1> &attrs,
    AscendTensor<float16_t, DIMS_2> &outdists, AscendTensor<int64_t, DIMS_2> &outlabel, aclrtStream stream)
{
    int batch = static_cast<int>(dists.getSize(1));
    std::shared_ptr<std::vector<const aclDataBuffer *>> topkOpInput(
        new std::vector<const aclDataBuffer *>(), CommonUtils::AclInputBufferDelete);
    topkOpInput->emplace_back(aclCreateDataBuffer(dists.data(), dists.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(maxdists.data(), maxdists.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(sizes.data(), sizes.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(flags.data(), flags.getSizeInBytes()));
    topkOpInput->emplace_back(aclCreateDataBuffer(attrs.data(), attrs.getSizeInBytes()));

    std::shared_ptr<std::vector<aclDataBuffer *>> topkOpOutput(
        new std::vector<aclDataBuffer *>(), CommonUtils::AclOutputBufferDelete);
    topkOpOutput->emplace_back(aclCreateDataBuffer(outdists.data(), outdists.getSizeInBytes()));
    topkOpOutput->emplace_back(aclCreateDataBuffer(outlabel.data(), outlabel.getSizeInBytes()));

    if (!isUseOnlineOp()) {
        AscendOperator *op = nullptr;
        if (topkComputeOps.find(batch) != topkComputeOps.end()) {
            op = topkComputeOps[batch].get();
        }
        ASCEND_THROW_IF_NOT(op);
        op->exec(*topkOpInput, *topkOpOutput, stream);
    } else {
        topkOpParams params(dists, maxdists, sizes, flags, attrs, outdists, outlabel);
        auto ret = runTopkOnlineOp(batch, flagNum, params, stream);
        ASCEND_THROW_IF_NOT_FMT(ret == APP_ERR_OK, "run online TopkFlat operator failed: %i\n", ret);
    }
}

void IndexFlatAicpuBase::runMultisearchTopkOnline(topkMultisearchParams &opParams,
    const std::vector<const AscendTensorBase *> &input, const std::vector<const AscendTensorBase *> &output,
    aclrtStream streamAicpu)
{
    AscendOpDesc desc("TopkMultisearch");
    int burstLen = BURST_LEN_HIGH;
    int batch = opParams.batch;
    auto curBurstsOfBlock = GetBurstsOfBlock(batch, this->blockSize, burstLen);
    std::vector<int64_t> shape0{ static_cast<int64_t>(opParams.distResult->getSize(0)), batch, this->blockSize };
    std::vector<int64_t> shape1{ static_cast<int64_t>(opParams.bestDistResult->getSize(0)), batch, curBurstsOfBlock };
    std::vector<int64_t> shape2{ static_cast<int64_t>(opParams.opSize->getSize(0)), CORE_NUM, SIZE_ALIGN };
    std::vector<int64_t> shape3{ static_cast<int64_t>(opParams.flag->getSize(0)), flagNum, FLAG_SIZE };
    std::vector<int64_t> shape4{ aicpu::TOPK_MULTISEARCH_ATTR_IDX_COUNT };
    std::vector<int64_t> shape5{ static_cast<int64_t>(opParams.indexOffset->getSize(0)) };
    std::vector<int64_t> shape6{ static_cast<int64_t>(opParams.labelOffset->getSize(0)) };
    std::vector<int64_t> shape7{ static_cast<int64_t>(opParams.reorderFlag->getSize(0)) };
    std::vector<int64_t> shape8{ static_cast<int64_t>(opParams.bestDistances->getSize(0)), batch,
        static_cast<int64_t>(opParams.bestDistances->getSize(2)) };
    std::vector<int64_t> shape9{ static_cast<int64_t>(opParams.bestIndices->getSize(0)), batch,
        static_cast<int64_t>(opParams.bestIndices->getSize(2)) };
    desc.addInputTensorDesc(ACL_FLOAT16, shape0.size(), shape0.data(), ACL_FORMAT_ND);
    desc.addInputTensorDesc(ACL_FLOAT16, shape1.size(), shape1.data(), ACL_FORMAT_ND);
    desc.addInputTensorDesc(ACL_UINT32, shape2.size(), shape2.data(), ACL_FORMAT_ND);
    desc.addInputTensorDesc(ACL_UINT16, shape3.size(), shape3.data(), ACL_FORMAT_ND);
    desc.addInputTensorDesc(ACL_INT64, shape4.size(), shape4.data(), ACL_FORMAT_ND);
    desc.addInputTensorDesc(ACL_UINT32, shape5.size(), shape5.data(), ACL_FORMAT_ND);
    desc.addInputTensorDesc(ACL_UINT32, shape6.size(), shape6.data(), ACL_FORMAT_ND);
    desc.addInputTensorDesc(ACL_UINT16, shape7.size(), shape7.data(), ACL_FORMAT_ND);
    desc.addOutputTensorDesc(ACL_FLOAT16, shape8.size(), shape8.data(), ACL_FORMAT_ND);
    desc.addOutputTensorDesc(ACL_INT64, shape9.size(), shape9.data(), ACL_FORMAT_ND);
    std::vector<aclDataBuffer *> topkOpInput;
    for (auto &data : input) {
        topkOpInput.emplace_back(aclCreateDataBuffer(data->getVoidData(), data->getSizeInBytes()));
    }
    std::vector<aclDataBuffer *> topkOpOutput;
    for (auto &data : output) {
        topkOpOutput.emplace_back(aclCreateDataBuffer(data->getVoidData(), data->getSizeInBytes()));
    }
    aclopAttr *opAttr = aclopCreateAttr();
    auto ret = aclopExecuteV2("TopkMultisearch", desc.inputDesc.size(),
        const_cast<aclTensorDesc **>(desc.inputDesc.data()), topkOpInput.data(), desc.outputDesc.size(),
        const_cast<aclTensorDesc **>(desc.outputDesc.data()), topkOpOutput.data(), opAttr, streamAicpu);
    aclopDestroyAttr(opAttr);
    for (auto item : topkOpInput) {
        aclDestroyDataBuffer(item);
    }
    for (auto item : topkOpOutput) {
        aclDestroyDataBuffer(item);
    }
    ASCEND_THROW_IF_NOT_FMT(ret == APP_ERR_OK, "run online TopkMultisearch operator failed: %i\n", ret);
}

void IndexFlatAicpuBase::calculateTopkMultisearch(topkMultisearchParams &opParams, aclrtStream streamAicpu)
{
    std::vector<const AscendTensorBase *> input{ opParams.distResult, opParams.bestDistResult, opParams.opSize,
        opParams.flag, opParams.attrsInputs, opParams.indexOffset, opParams.labelOffset, opParams.reorderFlag };
    std::vector<const AscendTensorBase *> output{ opParams.bestDistances, opParams.bestIndices };
    if (isUseOnlineOp()) {
        runMultisearchTopkOnline(opParams, input, output, streamAicpu);
    } else {
        runMultisearchTopkCompute(opParams.batch, input, output, streamAicpu);
    }
}

void IndexFlatAicpuBase::runDistCompute(int batch, const std::vector<const AscendTensorBase *> &input,
    const std::vector<const AscendTensorBase *> &output, aclrtStream stream)
{
    if (!isUseOnlineOp()) {
        IndexTypeIdx indexType = distIndexType();
        std::vector<int> keys({ batch, dims });
        OpsMngKey opsKey(keys);
        auto ret = DistComputeOpsManager::getInstance().runOp(indexType, opsKey, input, output, stream);
        ASCEND_THROW_IF_NOT_FMT(
            ret == APP_ERR_OK, "run offline operator failed: %s: %i\n", getDistOpName(batch).c_str(), ret);
    } else {
        std::vector<aclTensorDesc *> inputDesc = disOpInputDesc.at(batch);
        std::vector<aclTensorDesc *> outputDesc = disOpOutputDesc.at(batch);
        std::vector<aclDataBuffer *> distOpInput;
        for (auto &data : input) {
            distOpInput.emplace_back(aclCreateDataBuffer(data->getVoidData(), data->getSizeInBytes()));
        }
        std::vector<aclDataBuffer *> distOpOutput;
        for (auto &data : output) {
            distOpOutput.emplace_back(aclCreateDataBuffer(data->getVoidData(), data->getSizeInBytes()));
        }
        std::string opName = getDistOpName(batch);
        const char *opType = opName.c_str();
        aclopAttr *opAttr = aclopCreateAttr();
        auto ret = aclopExecuteV2(opType, inputDesc.size(), const_cast<aclTensorDesc **>(inputDesc.data()),
            distOpInput.data(), outputDesc.size(), const_cast<aclTensorDesc **>(outputDesc.data()), distOpOutput.data(),
            opAttr, stream);
        aclopDestroyAttr(opAttr);
        for (auto item : distOpInput) {
            aclDestroyDataBuffer(item);
        }
        for (auto item : distOpOutput) {
            aclDestroyDataBuffer(item);
        }
        ASCEND_THROW_IF_NOT_FMT(ret == APP_ERR_OK, "run online operator failed: %s: %i\n", opName.c_str(), ret);
    }
}

APP_ERROR IndexFlatAicpuBase::resetDistOnlineOp(int batch,
    std::vector<std::pair<aclDataType, std::vector<int64_t>>> &input,
    std::vector<std::pair<aclDataType, std::vector<int64_t>>> &output)
{
    // 重复 reset 时先销毁并清空旧描述表，避免 desc 累积导致编译描述表失配与内存泄漏
    for (auto *desc : disOpInputDesc[batch]) {
        aclDestroyTensorDesc(desc);
    }
    disOpInputDesc[batch].clear();
    for (auto *desc : disOpOutputDesc[batch]) {
        aclDestroyTensorDesc(desc);
    }
    disOpOutputDesc[batch].clear();

    // 在线转换算子
    std::string opName = getDistOpName(batch);
    const char *opType = opName.c_str();
    int numInputs = static_cast<int>(input.size());
    for (int i = 0; i < numInputs; i++) {
        aclTensorDesc *desc =
            aclCreateTensorDesc(input[i].first, input[i].second.size(), input[i].second.data(), ACL_FORMAT_ND);
        if (desc == nullptr) {
            return APP_ERR_INNER_ERROR;
        }
        disOpInputDesc[batch].emplace_back(desc);
    }
    int numOutputs = static_cast<int>(output.size());
    for (int i = 0; i < numOutputs; i++) {
        aclTensorDesc *desc =
            aclCreateTensorDesc(output[i].first, output[i].second.size(), output[i].second.data(), ACL_FORMAT_ND);
        if (desc == nullptr) {
            return APP_ERR_INNER_ERROR;
        }
        disOpOutputDesc[batch].emplace_back(desc);
    }
    aclopAttr *opAttr = aclopCreateAttr();
    auto ret = aclSetCompileopt(ACL_OP_JIT_COMPILE, "enable");
    if (ret != APP_ERR_OK) {
        aclopDestroyAttr(opAttr);
        APPERR_RETURN_IF_NOT_FMT(ret == APP_ERR_OK, ret, "enable jit compile fail opName:%s, %i\n", opType, ret);
    }
    ret = aclopCompile(opType, numInputs, disOpInputDesc[batch].data(), numOutputs, disOpOutputDesc[batch].data(),
        opAttr, ACL_ENGINE_SYS, ACL_COMPILE_SYS, nullptr);
    aclopDestroyAttr(opAttr);
    APPERR_RETURN_IF_NOT_FMT(ret == APP_ERR_OK, ret, "op init failed: %s: %i", opType, ret);
    return APP_ERR_OK;
}

APP_ERROR IndexFlatAicpuBase::resetDistCompOpDispatch(int batch,
    std::vector<std::pair<aclDataType, std::vector<int64_t>>> &input,
    std::vector<std::pair<aclDataType, std::vector<int64_t>>> &output)
{
    if (isUseOnlineOp()) {
        auto ret = resetDistOnlineOp(batch, input, output);
        APPERR_RETURN_IF_NOT_FMT(APP_ERR_OK == ret, APP_ERR_ACL_OP_LOAD_MODEL_FAILED,
            "compile distance op init failed:%i, batch: %d\n", ret, batch);
    } else {
        std::vector<int> keys({ batch, dims });
        OpsMngKey opsKey(keys);
        auto ret =
            DistComputeOpsManager::getInstance().resetOp(getDistOpName(batch), distIndexType(), opsKey, input, output);
        APPERR_RETURN_IF_NOT_FMT(ret == APP_ERR_OK, ret, "op init failed: %s: %i", getDistOpName(batch).c_str(), ret);
    }
    return APP_ERR_OK;
}

APP_ERROR IndexFlatAicpuBase::initResult(AscendTensor<float16_t, DIMS_3, size_t> &distances,
    AscendTensor<idx_t, DIMS_3, size_t> &indices, float16_t distInitValue) const
{
    std::vector<float16_t> distancesInit(distances.getSizeInBytes() / sizeof(float16_t), distInitValue);
    std::vector<idx_t> indicesInit(indices.getSizeInBytes() / sizeof(idx_t), std::numeric_limits<idx_t>::max());

    auto ret = aclrtMemcpy(distances.data(), distances.getSizeInBytes(), distancesInit.data(),
        distancesInit.size() * sizeof(float16_t), ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Mem operator error %d", ret);
    ret = aclrtMemcpy(indices.data(), indices.getSizeInBytes(), indicesInit.data(), indicesInit.size() * sizeof(idx_t),
        ACL_MEMCPY_HOST_TO_DEVICE);
    APPERR_RETURN_IF_NOT_FMT(ret == ACL_SUCCESS, APP_ERR_INNER_ERROR, "Mem operator error %d", ret);

    return APP_ERR_OK;
}

} // namespace ascend
