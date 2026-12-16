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

#include "fp_to_fp16_tiling.h"
#include "op_host_common.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

namespace
{
constexpr uint32_t INPUT_QUERY_INDEX = 0;
constexpr uint32_t OUTPUT_QUERY_INDEX = 0;
constexpr uint32_t OUTPUT_FLAG_INDEX = 1;
constexpr uint32_t QUERY_NUM_DIM = 0;
constexpr uint32_t DIM_DIM = 1;
constexpr uint32_t FLAG_CORE_DIM = 0;
constexpr uint32_t FLAG_SIZE_DIM = 1;
constexpr uint32_t FLAG_SIZE = 16;
constexpr uint32_t DIM_ALIGN = 32;

}  // namespace

namespace optiling
{
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr || context->GetRawTilingData() == nullptr || context->GetPlatformInfo() == nullptr)
    {
        return ge::GRAPH_FAILED;
    }

    auto queryShapePtr = context->GetInputShape(INPUT_QUERY_INDEX);
    auto outputShapePtr = context->GetOutputShape(OUTPUT_QUERY_INDEX);
    auto flagShapePtr = context->GetOutputShape(OUTPUT_FLAG_INDEX);
    if (queryShapePtr == nullptr || outputShapePtr == nullptr || flagShapePtr == nullptr)
    {
        return ge::GRAPH_FAILED;
    }

    auto queryShape = queryShapePtr->GetStorageShape();
    auto outputShape = outputShapePtr->GetStorageShape();
    auto flagShape = flagShapePtr->GetStorageShape();
    if (queryShape.GetDimNum() != 2 || outputShape.GetDimNum() != 2 || flagShape.GetDimNum() != 2)
    {
        ERROR_LOG("FpToFp16 expects input/output shapes [query_num, dim] and flag shape [core_num, 16].");
        return ge::GRAPH_FAILED;
    }

    const int64_t queryNumDim = queryShape.GetDim(QUERY_NUM_DIM);
    const int64_t dimValue = queryShape.GetDim(DIM_DIM);
    const int64_t flagCoreNumDim = flagShape.GetDim(FLAG_CORE_DIM);
    const int64_t flagSizeDim = flagShape.GetDim(FLAG_SIZE_DIM);
    if (!Utils::IsPositiveUint32(queryNumDim) || !Utils::IsPositiveUint32(dimValue) ||
        !Utils::IsPositiveUint32(flagCoreNumDim) || flagCoreNumDim > Utils::DEFAULT_FLAG_CORE_NUM ||
        flagSizeDim != FLAG_SIZE || dimValue % DIM_ALIGN != 0)
    {
        ERROR_LOG("FpToFp16 invalid shape: query_num=%ld dim=%ld flag_core=%ld flag_size=%ld.", queryNumDim, dimValue,
                  flagCoreNumDim, flagSizeDim);
        return ge::GRAPH_FAILED;
    }
    if (outputShape.GetDim(QUERY_NUM_DIM) != queryShape.GetDim(QUERY_NUM_DIM) ||
        outputShape.GetDim(DIM_DIM) != queryShape.GetDim(DIM_DIM))
    {
        ERROR_LOG("FpToFp16 output query shape must equal input query shape.");
        return ge::GRAPH_FAILED;
    }
    const uint32_t queryNum = static_cast<uint32_t>(queryNumDim);
    const uint32_t dim = static_cast<uint32_t>(dimValue);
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
        return ge::GRAPH_FAILED;
    }
    uint32_t blockNum = Utils::Min(coreNum, flagCoreNum);
    context->SetBlockDim(blockNum);

    FpToFp16TilingData tiling;
    tiling.set_queryNum(queryNum);
    tiling.set_dim(dim);
    tiling.set_blockNum(blockNum);
    tiling.set_flagCoreNum(flagCoreNum);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge
{
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    if (context == nullptr)
    {
        return GRAPH_FAILED;
    }
    const gert::Shape *queryShape = context->GetInputShape(INPUT_QUERY_INDEX);
    gert::Shape *outputShape = context->GetOutputShape(OUTPUT_QUERY_INDEX);
    gert::Shape *flagShape = context->GetOutputShape(OUTPUT_FLAG_INDEX);
    if (queryShape == nullptr || outputShape == nullptr || flagShape == nullptr || queryShape->GetDimNum() != 2)
    {
        return GRAPH_FAILED;
    }

    *outputShape = *queryShape;
    return Utils::SetFlagShape(*flagShape, context->GetAttrs());
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr)
    {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(OUTPUT_QUERY_INDEX, ge::DT_FLOAT16);
    context->SetOutputDataType(OUTPUT_FLAG_INDEX, ge::DT_UINT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops
{
class FpToFp16 : public OpDef
{
   public:
    explicit FpToFp16(const char *name) : OpDef(name)
    {
        Utils::AddRequiredInput(*this, "x0", ge::DT_FLOAT, true);
        Utils::AddRequiredOutput(*this, "y0", ge::DT_FLOAT16, true);
        Utils::AddRequiredOutput(*this, "y1", ge::DT_UINT16, true);

        this->Attr("flag_core_num").AttrType(OPTIONAL).Int(Utils::DEFAULT_FLAG_CORE_NUM);
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(FpToFp16);
}  // namespace ops
