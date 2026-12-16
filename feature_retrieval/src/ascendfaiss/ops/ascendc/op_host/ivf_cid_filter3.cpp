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

#include <limits>

#include "ivf_cid_filter3_tiling.h"
#include "op_host_common.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

namespace
{
constexpr uint32_t INPUT_CID_INDEX = 0;
constexpr uint32_t INPUT_CID_VAL_INDEX = 1;
constexpr uint32_t INPUT_TS_INDEX = 2;
constexpr uint32_t INPUT_OFFSET_INDEX = 3;
constexpr uint32_t INPUT_ACTUAL_NUM_INDEX = 4;
constexpr uint32_t INPUT_CID_MASK_INDEX = 5;
constexpr uint32_t INPUT_TS_FILTER_INDEX = 6;
constexpr uint32_t INPUT_AND_INDEX = 7;
constexpr uint32_t INPUT_MUL_INDEX = 8;
constexpr uint32_t OUTPUT_RESULT_INDEX = 0;
constexpr uint32_t OUTPUT_FLAG_INDEX = 1;
constexpr uint32_t DIM0 = 0;
constexpr uint32_t DIM1 = 1;
constexpr uint32_t DIM2 = 2;
constexpr uint32_t FLAG_CORE_DIM = 0;
constexpr uint32_t FLAG_SIZE_DIM = 1;
constexpr uint32_t FLAG_SIZE = 16;
constexpr uint32_t BITS_PER_UINT16 = 16;
constexpr uint32_t CODE_ALIGNMENT = 128;
constexpr uint32_t OFFSET_ROWS = 3;
constexpr uint32_t ID_BLOCKS = 4;
constexpr uint32_t MASK_SIZE = 64;
constexpr uint32_t MAX_FILTER_CORE_NUM = 32;
constexpr uint32_t MAX_FLAG_CORE_NUM = 48;
constexpr uint32_t MAX_QUERY_NUM = 256;
constexpr uint32_t TS_FILTER_SLOTS = 8;

bool IsPositiveUint32(int64_t value)
{
    return value > 0 && static_cast<uint64_t>(value) <= std::numeric_limits<uint32_t>::max();
}

uint32_t Min(uint32_t lhs, uint32_t rhs) { return lhs < rhs ? lhs : rhs; }
}  // namespace

namespace optiling
{
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr || context->GetRawTilingData() == nullptr || context->GetPlatformInfo() == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    auto resultShapePtr = context->GetOutputShape(OUTPUT_RESULT_INDEX);
    auto flagShapePtr = context->GetOutputShape(OUTPUT_FLAG_INDEX);
    auto cidShapePtr = context->GetInputShape(INPUT_CID_INDEX);
    auto cidValShapePtr = context->GetInputShape(INPUT_CID_VAL_INDEX);
    auto tsShapePtr = context->GetInputShape(INPUT_TS_INDEX);
    auto offsetShapePtr = context->GetInputShape(INPUT_OFFSET_INDEX);
    auto actualNumShapePtr = context->GetInputShape(INPUT_ACTUAL_NUM_INDEX);
    auto cidMaskShapePtr = context->GetInputShape(INPUT_CID_MASK_INDEX);
    auto tsFilterShapePtr = context->GetInputShape(INPUT_TS_FILTER_INDEX);
    auto andShapePtr = context->GetInputShape(INPUT_AND_INDEX);
    auto mulShapePtr = context->GetInputShape(INPUT_MUL_INDEX);
    if (resultShapePtr == nullptr || flagShapePtr == nullptr || cidShapePtr == nullptr || cidValShapePtr == nullptr ||
        tsShapePtr == nullptr || offsetShapePtr == nullptr || actualNumShapePtr == nullptr ||
        cidMaskShapePtr == nullptr || tsFilterShapePtr == nullptr || andShapePtr == nullptr || mulShapePtr == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    auto resultShape = resultShapePtr->GetStorageShape();
    auto flagShape = flagShapePtr->GetStorageShape();
    auto cidShape = cidShapePtr->GetStorageShape();
    auto cidValShape = cidValShapePtr->GetStorageShape();
    auto tsShape = tsShapePtr->GetStorageShape();
    auto offsetShape = offsetShapePtr->GetStorageShape();
    auto actualNumShape = actualNumShapePtr->GetStorageShape();
    auto cidMaskShape = cidMaskShapePtr->GetStorageShape();
    auto tsFilterShape = tsFilterShapePtr->GetStorageShape();
    auto andShape = andShapePtr->GetStorageShape();
    auto mulShape = mulShapePtr->GetStorageShape();
    bool batched = cidMaskShape.GetDimNum() == 3;
    if (resultShape.GetDimNum() != 2 || flagShape.GetDimNum() != 2 || cidShape.GetDimNum() != 1 ||
        cidValShape.GetDimNum() != 1 || tsShape.GetDimNum() != 1 || offsetShape.GetDimNum() != 2 ||
        actualNumShape.GetDimNum() != 1 || (cidMaskShape.GetDimNum() != 2 && !batched) ||
        tsFilterShape.GetDimNum() != (batched ? 2 : 1) || andShape.GetDimNum() != 2 || mulShape.GetDimNum() != 2)
    {
        return ge::GRAPH_FAILED;
    }
    const int64_t handleBatchDim = resultShape.GetDim(DIM0);
    const int64_t queryNumDim = batched ? cidMaskShape.GetDim(DIM0) : 1;
    const int64_t resultStrideDim = resultShape.GetDim(DIM1);
    const int64_t codeNumDim = cidShape.GetDim(DIM0);
    const int64_t flagCoreNumDim = flagShape.GetDim(FLAG_CORE_DIM);
    const int64_t flagSizeDim = flagShape.GetDim(FLAG_SIZE_DIM);
    if (!IsPositiveUint32(handleBatchDim) || !IsPositiveUint32(queryNumDim) || queryNumDim > MAX_QUERY_NUM ||
        !IsPositiveUint32(resultStrideDim) || !IsPositiveUint32(codeNumDim) || !IsPositiveUint32(flagCoreNumDim) ||
        flagCoreNumDim > MAX_FLAG_CORE_NUM || flagSizeDim != FLAG_SIZE || handleBatchDim % queryNumDim != 0)
    {
        return ge::GRAPH_FAILED;
    }
    const uint64_t resultElemNumValue = static_cast<uint64_t>(handleBatchDim) * resultStrideDim;
    if (resultElemNumValue > std::numeric_limits<uint32_t>::max() || codeNumDim % CODE_ALIGNMENT != 0 ||
        resultStrideDim * BITS_PER_UINT16 != codeNumDim || cidValShape.GetDim(DIM0) != codeNumDim ||
        tsShape.GetDim(DIM0) != codeNumDim || offsetShape.GetDim(DIM0) != OFFSET_ROWS ||
        offsetShape.GetDim(DIM1) != handleBatchDim || actualNumShape.GetDim(DIM0) != handleBatchDim ||
        (batched ? (cidMaskShape.GetDim(DIM1) != ID_BLOCKS || cidMaskShape.GetDim(DIM2) != MASK_SIZE ||
                    tsFilterShape.GetDim(DIM0) != queryNumDim || tsFilterShape.GetDim(DIM1) != TS_FILTER_SLOTS)
                 : (cidMaskShape.GetDim(DIM0) != ID_BLOCKS || cidMaskShape.GetDim(DIM1) != MASK_SIZE ||
                    tsFilterShape.GetDim(DIM0) != TS_FILTER_SLOTS)) ||
        andShape.GetDim(DIM0) != ID_BLOCKS || mulShape.GetDim(DIM0) != ID_BLOCKS)
    {
        return ge::GRAPH_FAILED;
    }
    const uint32_t handleBatch = static_cast<uint32_t>(handleBatchDim);
    const uint32_t queryNum = static_cast<uint32_t>(queryNumDim);
    const uint32_t listsPerQuery = handleBatch / queryNum;
    const uint32_t resultStride = static_cast<uint32_t>(resultStrideDim);
    const uint32_t codeNum = static_cast<uint32_t>(codeNumDim);
    const uint32_t resultElemNum = static_cast<uint32_t>(resultElemNumValue);
    const uint32_t flagCoreNum = static_cast<uint32_t>(flagCoreNumDim);
    if (flagCoreNumDim != Utils::GetFlagCoreNum(context->GetAttrs()))
    {
        ERROR_LOG("flag output shape disagrees with flag_core_num.");
        return ge::GRAPH_FAILED;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0)
    {
        coreNum = ascendcPlatform.GetCoreNumAic();
    }
    if (coreNum == 0)
    {
        return ge::GRAPH_FAILED;
    }
    uint32_t blockNum = Min(Min(coreNum, flagCoreNum), MAX_FILTER_CORE_NUM);
    context->SetBlockDim(blockNum);

    IvfCidFilter3TilingData tiling;
    tiling.set_resultElemNum(resultElemNum);
    tiling.set_handleBatch(handleBatch);
    tiling.set_resultStride(resultStride);
    tiling.set_codeNum(codeNum);
    tiling.set_queryNum(queryNum);
    tiling.set_listsPerQuery(listsPerQuery);
    tiling.set_blockNum(blockNum);
    tiling.set_flagCoreNum(flagCoreNum);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge
{
static graphStatus InferShape(gert::InferShapeContext *context)
{
    if (context == nullptr)
    {
        return GRAPH_FAILED;
    }
    const gert::Shape *cidShape = context->GetInputShape(INPUT_CID_INDEX);
    const gert::Shape *offsetShape = context->GetInputShape(INPUT_OFFSET_INDEX);
    gert::Shape *resultShape = context->GetOutputShape(OUTPUT_RESULT_INDEX);
    gert::Shape *flagShape = context->GetOutputShape(OUTPUT_FLAG_INDEX);
    if (cidShape == nullptr || offsetShape == nullptr || resultShape == nullptr || flagShape == nullptr ||
        cidShape->GetDimNum() != 1 || offsetShape->GetDimNum() != 2)
    {
        return GRAPH_FAILED;
    }
    const int64_t codeNum = cidShape->GetDim(DIM0);
    const int64_t handleBatch = offsetShape->GetDim(DIM1);
    if (!IsPositiveUint32(codeNum) || codeNum % BITS_PER_UINT16 != 0 || !IsPositiveUint32(handleBatch))
    {
        return GRAPH_FAILED;
    }

    resultShape->SetDimNum(2);
    resultShape->SetDim(DIM0, handleBatch);
    resultShape->SetDim(DIM1, codeNum / BITS_PER_UINT16);
    // Generated models seed the SoC-specific core count; the helper supplies
    // the default only when InferShape has no usable output shape yet.
    return Utils::SetFlagShape(*flagShape, context->GetAttrs());
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr)
    {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(OUTPUT_RESULT_INDEX, ge::DT_UINT16);
    context->SetOutputDataType(OUTPUT_FLAG_INDEX, ge::DT_UINT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops
{
class IvfCidFilter3 : public OpDef
{
   public:
    explicit IvfCidFilter3(const char *name) : OpDef(name)
    {
        Utils::AddRequiredInput(*this, "x0", ge::DT_UINT8, true);
        Utils::AddRequiredInput(*this, "x1", ge::DT_INT32, true);
        Utils::AddRequiredInput(*this, "x2", ge::DT_INT32, true);
        Utils::AddRequiredInput(*this, "x3", ge::DT_UINT64, true);
        Utils::AddRequiredInput(*this, "x4", ge::DT_UINT32, true);
        Utils::AddRequiredInput(*this, "x5", ge::DT_INT32, true);
        Utils::AddRequiredInput(*this, "x6", ge::DT_INT32, true);
        Utils::AddRequiredInput(*this, "x7", ge::DT_UINT16, true);
        Utils::AddRequiredInput(*this, "x8", ge::DT_FLOAT16, true);
        Utils::AddRequiredOutput(*this, "y0", ge::DT_UINT16, true);
        Utils::AddRequiredOutput(*this, "y1", ge::DT_UINT16, true);
        this->Attr("flag_core_num").AttrType(OPTIONAL).Int(Utils::DEFAULT_FLAG_CORE_NUM);
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(IvfCidFilter3);
}  // namespace ops
