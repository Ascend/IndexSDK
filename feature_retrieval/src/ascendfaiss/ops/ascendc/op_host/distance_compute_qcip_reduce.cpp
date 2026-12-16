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

#include "distance_compute_qcip_reduce_tiling.h"
#include "op_host_common.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace
{
constexpr uint32_t INPUT_PARTIAL_INDEX = 0;
constexpr uint32_t INPUT_PRECOMPUTED_INDEX = 1;
constexpr uint32_t OUTPUT_DISTANCE_INDEX = 0;
constexpr uint32_t OUTPUT_FLAG_INDEX = 1;
constexpr uint32_t DIM0 = 0;
constexpr uint32_t DIM1 = 1;
constexpr uint32_t FLAG_CORE_DIM = 0;
constexpr uint32_t FLAG_SIZE_DIM = 1;
constexpr uint32_t FLAG_SIZE = 16;
constexpr uint32_t ALIGN_16 = 16;
constexpr uint32_t MAX_DIM2 = 128;
constexpr uint32_t MAX_QUERY_NUM = 1024;
constexpr uint32_t MAX_CENTROID_NUM = 16384;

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

    auto partialShapePtr = context->GetInputShape(INPUT_PARTIAL_INDEX);
    auto precomputedShapePtr = context->GetInputShape(INPUT_PRECOMPUTED_INDEX);
    auto distanceShapePtr = context->GetOutputShape(OUTPUT_DISTANCE_INDEX);
    auto flagShapePtr = context->GetOutputShape(OUTPUT_FLAG_INDEX);
    if (partialShapePtr == nullptr || precomputedShapePtr == nullptr || distanceShapePtr == nullptr ||
        flagShapePtr == nullptr)
    {
        return ge::GRAPH_FAILED;
    }

    auto partialShape = partialShapePtr->GetStorageShape();
    auto precomputedShape = precomputedShapePtr->GetStorageShape();
    auto distanceShape = distanceShapePtr->GetStorageShape();
    auto flagShape = flagShapePtr->GetStorageShape();
    if (partialShape.GetDimNum() != 2 || precomputedShape.GetDimNum() != 1 || distanceShape.GetDimNum() != 2 ||
        flagShape.GetDimNum() != 2)
    {
        return ge::GRAPH_FAILED;
    }

    const int64_t queryNumDim = partialShape.GetDim(DIM0);
    const int64_t partialColsDim = partialShape.GetDim(DIM1);
    const int64_t centroidNumDim = precomputedShape.GetDim(DIM0);
    const int64_t flagCoreNumDim = flagShape.GetDim(FLAG_CORE_DIM);
    const int64_t flagSizeDim = flagShape.GetDim(FLAG_SIZE_DIM);
    if (!IsPositiveUint32(queryNumDim) || queryNumDim > MAX_QUERY_NUM || !IsPositiveUint32(partialColsDim) ||
        !IsPositiveUint32(centroidNumDim) || centroidNumDim > MAX_CENTROID_NUM || !IsPositiveUint32(flagCoreNumDim) ||
        flagCoreNumDim > Utils::DEFAULT_FLAG_CORE_NUM || partialColsDim % centroidNumDim != 0 ||
        centroidNumDim % ALIGN_16 != 0 || flagSizeDim != FLAG_SIZE ||
        distanceShape.GetDim(DIM0) != partialShape.GetDim(DIM0) ||
        distanceShape.GetDim(DIM1) != precomputedShape.GetDim(DIM0))
    {
        return ge::GRAPH_FAILED;
    }

    const int64_t dim2Value = partialColsDim / centroidNumDim;
    if (!IsPositiveUint32(dim2Value) || dim2Value % ALIGN_16 != 0 || dim2Value > MAX_DIM2)
    {
        return ge::GRAPH_FAILED;
    }
    const uint32_t queryNum = static_cast<uint32_t>(queryNumDim);
    const uint32_t centroidNum = static_cast<uint32_t>(centroidNumDim);
    const uint32_t flagCoreNum = static_cast<uint32_t>(flagCoreNumDim);
    if (flagCoreNumDim != Utils::GetFlagCoreNum(context->GetAttrs()))
    {
        ERROR_LOG("flag output shape disagrees with flag_core_num.");
        return ge::GRAPH_FAILED;
    }
    const uint32_t dim2 = static_cast<uint32_t>(dim2Value);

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
    uint32_t blockNum = Min(coreNum, flagCoreNum);
    context->SetBlockDim(blockNum);

    DistanceComputeQCIPReduceTilingData tiling;
    tiling.set_queryNum(queryNum);
    tiling.set_centroidNum(centroidNum);
    tiling.set_dim2(dim2);
    tiling.set_blockNum(blockNum);
    tiling.set_flagCoreNum(flagCoreNum);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0;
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
    const gert::Shape *partialShape = context->GetInputShape(INPUT_PARTIAL_INDEX);
    const gert::Shape *precomputedShape = context->GetInputShape(INPUT_PRECOMPUTED_INDEX);
    gert::Shape *distanceShape = context->GetOutputShape(OUTPUT_DISTANCE_INDEX);
    gert::Shape *flagShape = context->GetOutputShape(OUTPUT_FLAG_INDEX);
    if (partialShape == nullptr || precomputedShape == nullptr || distanceShape == nullptr || flagShape == nullptr ||
        partialShape->GetDimNum() != 2 || precomputedShape->GetDimNum() != 1)
    {
        return GRAPH_FAILED;
    }
    distanceShape->SetDimNum(2);
    distanceShape->SetDim(DIM0, partialShape->GetDim(DIM0));
    distanceShape->SetDim(DIM1, precomputedShape->GetDim(DIM0));
    return Utils::SetFlagShape(*flagShape, context->GetAttrs());
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr)
    {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(OUTPUT_DISTANCE_INDEX, ge::DT_FLOAT16);
    context->SetOutputDataType(OUTPUT_FLAG_INDEX, ge::DT_UINT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops
{
class DistanceComputeQCIPReduce : public OpDef
{
   public:
    explicit DistanceComputeQCIPReduce(const char *name) : OpDef(name)
    {
        this->Input("partial").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("precomputed").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("distance").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("flag").ParamType(REQUIRED).DataType({ge::DT_UINT16}).Format({ge::FORMAT_ND});
        this->Attr("flag_core_num").AttrType(OPTIONAL).Int(Utils::DEFAULT_FLAG_CORE_NUM);
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(DistanceComputeQCIPReduce);
}  // namespace ops
