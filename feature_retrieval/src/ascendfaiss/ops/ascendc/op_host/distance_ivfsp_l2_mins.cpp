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
 * MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 * -------------------------------------------------------------------------
 */

#include <limits>
#include <string>

#include "distance_ivfsp_l2_mins_tiling.h"
#include "op_host_common.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace
{
constexpr uint32_t INPUT_QUERY_INDEX = 0;
constexpr uint32_t INPUT_CODEBOOK_INDEX = 1;
constexpr uint32_t INPUT_CODE_INDEX = 2;
constexpr uint32_t INPUT_SIZE_INDEX = 6;
constexpr uint32_t INPUT_CODEBOOK_OFFSET_INDEX = 7;
constexpr uint32_t INPUT_BASE_OFFSET_INDEX = 8;
constexpr uint32_t INPUT_PRENORM_OFFSET_INDEX = 9;
constexpr uint32_t OUTPUT_DISTANCE_INDEX = 0;
constexpr uint32_t OUTPUT_MIN_INDEX = 1;
constexpr uint32_t OUTPUT_FLAG_INDEX = 2;
constexpr uint32_t DIM0 = 0;
constexpr uint32_t DIM1 = 1;
constexpr uint32_t FLAG_SIZE = 16;
constexpr uint32_t BURST_LEN = 64;
constexpr uint32_t SINGLE_QUERY_CORE_LIMIT = 48;
constexpr uint32_t BATCH_QUERY_CORE_LIMIT = 48;
constexpr uint32_t ALIGN_16 = 16;
constexpr uint32_t MAX_LOW_DIM = 128;
constexpr uint32_t MAX_QUERY_NUM = 256;
constexpr uint32_t MAX_FLAG_CORE_NUM = 48;

bool IsPositiveUint32(int64_t value)
{
    return value > 0 && static_cast<uint64_t>(value) <= std::numeric_limits<uint32_t>::max();
}

uint32_t Min(uint32_t lhs, uint32_t rhs) { return lhs < rhs ? lhs : rhs; }

bool SameShape(const gert::Shape &lhs, const gert::Shape &rhs)
{
    if (lhs.GetDimNum() != rhs.GetDimNum())
    {
        return false;
    }
    for (size_t i = 0; i < lhs.GetDimNum(); ++i)
    {
        if (lhs.GetDim(i) != rhs.GetDim(i))
        {
            return false;
        }
    }
    return true;
}
}  // namespace

namespace optiling
{
static ge::graphStatus TilingFunc(gert::TilingContext *context, bool masked)
{
    if (context == nullptr || context->GetRawTilingData() == nullptr || context->GetPlatformInfo() == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const uint32_t maskOrDiffIndex = masked ? 3 : 4;
    const uint32_t preNormIndex = masked ? 4 : 3;
    auto queryPtr = context->GetInputShape(INPUT_QUERY_INDEX);
    auto codebookPtr = context->GetInputShape(INPUT_CODEBOOK_INDEX);
    auto codePtr = context->GetInputShape(INPUT_CODE_INDEX);
    auto maskOrDiffPtr = context->GetInputShape(maskOrDiffIndex);
    auto preNormPtr = context->GetInputShape(preNormIndex);
    auto minOrDmPtr = context->GetInputShape(5);
    auto sizePtr = context->GetInputShape(INPUT_SIZE_INDEX);
    auto codebookOffsetPtr = context->GetInputShape(INPUT_CODEBOOK_OFFSET_INDEX);
    auto baseOffsetPtr = context->GetInputShape(INPUT_BASE_OFFSET_INDEX);
    auto preNormOffsetPtr = context->GetInputShape(INPUT_PRENORM_OFFSET_INDEX);
    auto distPtr = context->GetOutputShape(OUTPUT_DISTANCE_INDEX);
    auto minPtr = context->GetOutputShape(OUTPUT_MIN_INDEX);
    auto flagPtr = context->GetOutputShape(OUTPUT_FLAG_INDEX);
    if (queryPtr == nullptr || codebookPtr == nullptr || codePtr == nullptr || maskOrDiffPtr == nullptr ||
        preNormPtr == nullptr || minOrDmPtr == nullptr || sizePtr == nullptr || codebookOffsetPtr == nullptr ||
        baseOffsetPtr == nullptr || preNormOffsetPtr == nullptr || distPtr == nullptr || minPtr == nullptr ||
        flagPtr == nullptr)
    {
        return ge::GRAPH_FAILED;
    }

    auto query = queryPtr->GetStorageShape();
    auto codebook = codebookPtr->GetStorageShape();
    auto code = codePtr->GetStorageShape();
    auto maskOrDiff = maskOrDiffPtr->GetStorageShape();
    auto preNorm = preNormPtr->GetStorageShape();
    auto minOrDm = minOrDmPtr->GetStorageShape();
    auto size = sizePtr->GetStorageShape();
    auto codebookOffset = codebookOffsetPtr->GetStorageShape();
    auto baseOffset = baseOffsetPtr->GetStorageShape();
    auto preNormOffset = preNormOffsetPtr->GetStorageShape();
    auto dist = distPtr->GetStorageShape();
    auto minResult = minPtr->GetStorageShape();
    auto flag = flagPtr->GetStorageShape();
    bool isBatched = dist.GetDimNum() == 3;
    bool auxShapesValid = masked ? (maskOrDiff.GetDimNum() == (isBatched ? 3 : 2) && minOrDm.GetDimNum() == 2)
                                 : (maskOrDiff.GetDimNum() == 1 && minOrDm.GetDimNum() == 1);
    if (preNorm.GetDimNum() != 1 || query.GetDimNum() != 2 || code.GetDimNum() != 1 || !auxShapesValid ||
        (size.GetDimNum() != 1 && size.GetDimNum() != 2) || !SameShape(codebookOffset, size) ||
        !SameShape(baseOffset, size) || !SameShape(preNormOffset, size) ||
        (dist.GetDimNum() != 2 && dist.GetDimNum() != 3) || minResult.GetDimNum() != dist.GetDimNum() ||
        flag.GetDimNum() != (isBatched ? 3 : 2))
    {
        return ge::GRAPH_FAILED;
    }

    const int64_t queryNumDim = query.GetDim(DIM0);
    const int64_t searchListSizeDim = preNorm.GetDim(DIM0);
    const int64_t dimValue = query.GetDim(DIM1);
    const int64_t lowDimValue = masked ? minOrDm.GetDim(DIM1) : maskOrDiff.GetDim(DIM0);
    const int64_t handleBatchDim = size.GetDim(size.GetDimNum() - 1);
    const int64_t flagCoreNumDim = flag.GetDim(isBatched ? 1 : 0);
    const int64_t flagSizeDim = flag.GetDim(isBatched ? 2 : 1);
    if (!IsPositiveUint32(queryNumDim) || queryNumDim > MAX_QUERY_NUM || !IsPositiveUint32(searchListSizeDim) ||
        !IsPositiveUint32(dimValue) || !IsPositiveUint32(lowDimValue) || !IsPositiveUint32(handleBatchDim) ||
        !IsPositiveUint32(flagCoreNumDim) || flagCoreNumDim > MAX_FLAG_CORE_NUM || flagSizeDim != FLAG_SIZE)
    {
        return ge::GRAPH_FAILED;
    }
    const int64_t minResultSizeValue = (searchListSizeDim + BURST_LEN - 1) / BURST_LEN * 2;
    if (!IsPositiveUint32(minResultSizeValue))
    {
        return ge::GRAPH_FAILED;
    }
    const bool useProjection = codebook.GetDimNum() == 2;
    const int64_t projectionStrideValue = useProjection ? codebook.GetDim(DIM1) : 0;
    const bool codebookValid = useProjection
                                   ? (codebook.GetDim(DIM0) == queryNumDim && IsPositiveUint32(projectionStrideValue) &&
                                      projectionStrideValue >= lowDimValue && projectionStrideValue % lowDimValue == 0)
                                   : (codebook.GetDimNum() == 4 && codebook.GetDim(1) == dimValue / ALIGN_16 &&
                                      codebook.GetDim(2) == ALIGN_16 && codebook.GetDim(3) == ALIGN_16);
    bool outputsValid =
        isBatched ? (size.GetDimNum() == 2 && size.GetDim(DIM0) == queryNumDim && dist.GetDim(DIM0) == queryNumDim &&
                     dist.GetDim(DIM1) == handleBatchDim && dist.GetDim(2) == searchListSizeDim &&
                     minResult.GetDim(DIM0) == queryNumDim && minResult.GetDim(DIM1) == handleBatchDim &&
                     minResult.GetDim(2) == minResultSizeValue && flag.GetDim(DIM0) == queryNumDim)
                  : (dist.GetDim(DIM0) == handleBatchDim && dist.GetDim(DIM1) == searchListSizeDim &&
                     minResult.GetDim(DIM0) == handleBatchDim && minResult.GetDim(DIM1) == minResultSizeValue);
    if (masked)
    {
        outputsValid =
            outputsValid &&
            (isBatched ? (maskOrDiff.GetDim(DIM0) == queryNumDim && maskOrDiff.GetDim(DIM1) == handleBatchDim)
                       : (maskOrDiff.GetDim(DIM0) == handleBatchDim));
    }
    const bool auxValuesValid =
        masked ? (minOrDm.GetDim(DIM0) == 2 && maskOrDiff.GetDim(maskOrDiff.GetDimNum() - 1) == searchListSizeDim / 8)
               : (minOrDm.GetDim(DIM0) == lowDimValue && handleBatchDim % ALIGN_16 == 0);
    const uint64_t codeElementNum = static_cast<uint64_t>(searchListSizeDim) * lowDimValue;
    if (!codebookValid || !outputsValid || !auxValuesValid || dimValue % ALIGN_16 != 0 || lowDimValue % ALIGN_16 != 0 ||
        lowDimValue > MAX_LOW_DIM || searchListSizeDim % ALIGN_16 != 0 ||
        codeElementNum > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        code.GetDim(DIM0) != static_cast<int64_t>(codeElementNum))
    {
        return ge::GRAPH_FAILED;
    }
    const uint32_t queryNum = static_cast<uint32_t>(queryNumDim);
    const uint32_t searchListSize = static_cast<uint32_t>(searchListSizeDim);
    const uint32_t dim = static_cast<uint32_t>(dimValue);
    const uint32_t lowDim = static_cast<uint32_t>(lowDimValue);
    const uint32_t handleBatch = static_cast<uint32_t>(handleBatchDim);
    const uint32_t minResultSize = static_cast<uint32_t>(minResultSizeValue);
    const uint32_t flagCoreNum = static_cast<uint32_t>(flagCoreNumDim);
    if (flagCoreNumDim != Utils::GetFlagCoreNum(context->GetAttrs()))
    {
        ERROR_LOG("flag output shape disagrees with flag_core_num.");
        return ge::GRAPH_FAILED;
    }

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = platform.GetCoreNumAiv();
    if (coreNum == 0)
    {
        coreNum = platform.GetCoreNumAic();
    }
    if (coreNum == 0)
    {
        return ge::GRAPH_FAILED;
    }
    coreNum = Min(coreNum, queryNum > 1 ? BATCH_QUERY_CORE_LIMIT : SINGLE_QUERY_CORE_LIMIT);
    uint32_t blockNum = Min(coreNum, flagCoreNum);
    context->SetBlockDim(blockNum);

    DistanceIVFSPL2MinsTilingData tiling;
    tiling.set_queryNum(queryNum);
    tiling.set_handleBatch(handleBatch);
    tiling.set_searchListSize(searchListSize);
    tiling.set_minResultSize(minResultSize);
    tiling.set_dim(dim);
    tiling.set_lowDim(lowDim);
    tiling.set_codeNum(searchListSize);
    tiling.set_useMask(masked ? 1 : 0);
    tiling.set_useProjection(useProjection ? 1 : 0);
    tiling.set_projectionStride(useProjection ? static_cast<uint32_t>(projectionStrideValue) : 0);
    tiling.set_blockNum(blockNum);
    tiling.set_flagCoreNum(flagCoreNum);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingUnmasked(gert::TilingContext *context) { return TilingFunc(context, false); }

static ge::graphStatus TilingMasked(gert::TilingContext *context) { return TilingFunc(context, true); }
}  // namespace optiling

namespace ge
{
static graphStatus InferShapeImpl(gert::InferShapeContext *context, uint32_t preNormIndex)
{
    if (context == nullptr)
    {
        return GRAPH_FAILED;
    }
    const gert::Shape *query = context->GetInputShape(INPUT_QUERY_INDEX);
    const gert::Shape *preNorm = context->GetInputShape(preNormIndex);
    const gert::Shape *size = context->GetInputShape(INPUT_SIZE_INDEX);
    gert::Shape *dist = context->GetOutputShape(OUTPUT_DISTANCE_INDEX);
    gert::Shape *minResult = context->GetOutputShape(OUTPUT_MIN_INDEX);
    gert::Shape *flag = context->GetOutputShape(OUTPUT_FLAG_INDEX);
    if (query == nullptr || preNorm == nullptr || size == nullptr || dist == nullptr || minResult == nullptr ||
        flag == nullptr || query->GetDimNum() != 2 || (size->GetDimNum() != 1 && size->GetDimNum() != 2))
    {
        return GRAPH_FAILED;
    }
    int64_t queryNum = query->GetDim(DIM0);
    int64_t searchListSize = preNorm->GetDim(DIM0);
    int64_t handleBatch = size->GetDim(size->GetDimNum() - 1);
    if (!IsPositiveUint32(queryNum) || queryNum > MAX_QUERY_NUM || !IsPositiveUint32(searchListSize) ||
        !IsPositiveUint32(handleBatch))
    {
        return GRAPH_FAILED;
    }
    int64_t minResultSize = (searchListSize + BURST_LEN - 1) / BURST_LEN * 2;
    const int64_t flagCoreNum = Utils::GetFlagCoreNum(context->GetAttrs());
    if (flagCoreNum == 0)
    {
        return GRAPH_FAILED;
    }
    if (queryNum > 1)
    {
        dist->SetDimNum(3);
        dist->SetDim(DIM0, queryNum);
        dist->SetDim(DIM1, handleBatch);
        dist->SetDim(2, searchListSize);
        minResult->SetDimNum(3);
        minResult->SetDim(DIM0, queryNum);
        minResult->SetDim(DIM1, handleBatch);
        minResult->SetDim(2, minResultSize);
        flag->SetDimNum(3);
        flag->SetDim(DIM0, queryNum);
        flag->SetDim(DIM1, flagCoreNum);
        flag->SetDim(2, FLAG_SIZE);
    }
    else
    {
        dist->SetDimNum(2);
        dist->SetDim(DIM0, handleBatch);
        dist->SetDim(DIM1, searchListSize);
        minResult->SetDimNum(2);
        minResult->SetDim(DIM0, handleBatch);
        minResult->SetDim(DIM1, minResultSize);
        flag->SetDimNum(2);
        flag->SetDim(DIM0, flagCoreNum);
        flag->SetDim(DIM1, FLAG_SIZE);
    }
    return GRAPH_SUCCESS;
}

static graphStatus InferShapeUnmasked(gert::InferShapeContext *context) { return InferShapeImpl(context, 3); }

static graphStatus InferShapeMasked(gert::InferShapeContext *context) { return InferShapeImpl(context, 4); }

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr)
    {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(OUTPUT_DISTANCE_INDEX, ge::DT_FLOAT16);
    context->SetOutputDataType(OUTPUT_MIN_INDEX, ge::DT_FLOAT16);
    context->SetOutputDataType(OUTPUT_FLAG_INDEX, ge::DT_UINT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops
{
static void AddL2Outputs(OpDef &op)
{
    Utils::AddRequiredOutput(op, "y0", ge::DT_FLOAT16, true);
    Utils::AddRequiredOutput(op, "y1", ge::DT_FLOAT16, true);
    Utils::AddRequiredOutput(op, "y2", ge::DT_UINT16, true);
}

class DistanceIVFSpIntL2Mins : public OpDef
{
   public:
    explicit DistanceIVFSpIntL2Mins(const char *name) : OpDef(name)
    {
        const ge::DataType types[] = {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UINT8,  ge::DT_FLOAT,  ge::DT_FLOAT16,
                                      ge::DT_FLOAT16, ge::DT_UINT32,  ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64};
        for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); ++i)
        {
            std::string inputName = "x" + std::to_string(i);
            Utils::AddRequiredInput(*this, inputName.c_str(), types[i], true);
        }
        AddL2Outputs(*this);
        this->Attr("flag_core_num").AttrType(OPTIONAL).Int(Utils::DEFAULT_FLAG_CORE_NUM);
        this->SetInferShape(ge::InferShapeUnmasked).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingUnmasked);
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

class DistanceMaskedIVFSpIntL2Mins : public OpDef
{
   public:
    explicit DistanceMaskedIVFSpIntL2Mins(const char *name) : OpDef(name)
    {
        const ge::DataType types[] = {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UINT8,  ge::DT_UINT8,  ge::DT_FLOAT,
                                      ge::DT_FLOAT16, ge::DT_UINT32,  ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64};
        for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); ++i)
        {
            std::string inputName = "x" + std::to_string(i);
            Utils::AddRequiredInput(*this, inputName.c_str(), types[i], true);
        }
        AddL2Outputs(*this);
        this->Attr("flag_core_num").AttrType(OPTIONAL).Int(Utils::DEFAULT_FLAG_CORE_NUM);
        this->SetInferShape(ge::InferShapeMasked).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingMasked);
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(DistanceIVFSpIntL2Mins);
OP_ADD(DistanceMaskedIVFSpIntL2Mins);
}  // namespace ops
