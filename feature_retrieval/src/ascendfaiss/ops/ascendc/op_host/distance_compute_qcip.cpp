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

#include "distance_compute_qcip_tiling.h"
#include "op_host_common.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

using namespace matmul_tiling;

namespace
{
constexpr uint32_t INPUT_QUERY_INDEX = 0;
constexpr uint32_t INPUT_CENTROID_INDEX = 1;
constexpr uint32_t OUTPUT_INNER_PRODUCT_INDEX = 0;
constexpr uint32_t DIM0 = 0;
constexpr uint32_t DIM1 = 1;
constexpr uint32_t ALIGN_16 = 16;
constexpr uint32_t QUERY_TILE_LIMIT = 128;
constexpr uint32_t CENTROID_TILE = 512;
constexpr uint32_t MAX_QUERY_NUM = 1024;

bool IsPositiveUint32(int64_t value)
{
    return value > 0 && static_cast<uint64_t>(value) <= std::numeric_limits<uint32_t>::max();
}

uint32_t Min(uint32_t lhs, uint32_t rhs) { return lhs < rhs ? lhs : rhs; }

uint32_t RoundUp(uint32_t value, uint32_t alignment) { return (value + alignment - 1) / alignment * alignment; }

}  // namespace

namespace optiling
{
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr || context->GetRawTilingData() == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    auto queryShapePtr = context->GetInputShape(INPUT_QUERY_INDEX);
    auto centroidShapePtr = context->GetInputShape(INPUT_CENTROID_INDEX);
    auto outputShapePtr = context->GetOutputShape(OUTPUT_INNER_PRODUCT_INDEX);
    if (queryShapePtr == nullptr || centroidShapePtr == nullptr || outputShapePtr == nullptr)
    {
        return ge::GRAPH_FAILED;
    }

    auto queryShape = queryShapePtr->GetStorageShape();
    auto centroidShape = centroidShapePtr->GetStorageShape();
    auto outputShape = outputShapePtr->GetStorageShape();
    if (queryShape.GetDimNum() != 2 || centroidShape.GetDimNum() != 2 || outputShape.GetDimNum() != 2)
    {
        return ge::GRAPH_FAILED;
    }

    const int64_t queryNumDim = queryShape.GetDim(DIM0);
    const int64_t dimValue = queryShape.GetDim(DIM1);
    const int64_t centroidNumDim = centroidShape.GetDim(DIM0);
    if (!IsPositiveUint32(queryNumDim) || queryNumDim > MAX_QUERY_NUM || !IsPositiveUint32(dimValue) ||
        !IsPositiveUint32(centroidNumDim) ||
        static_cast<uint64_t>(queryNumDim) * static_cast<uint64_t>(centroidNumDim) >
            std::numeric_limits<uint32_t>::max() ||
        dimValue % ALIGN_16 != 0 || centroidNumDim % ALIGN_16 != 0 ||
        centroidShape.GetDim(DIM1) != queryShape.GetDim(DIM1) || outputShape.GetDim(DIM0) != queryShape.GetDim(DIM0) ||
        outputShape.GetDim(DIM1) != centroidShape.GetDim(DIM0))
    {
        return ge::GRAPH_FAILED;
    }
    const uint32_t queryNum = static_cast<uint32_t>(queryNumDim);
    const uint32_t dim = static_cast<uint32_t>(dimValue);
    const uint32_t centroidNum = static_cast<uint32_t>(centroidNumDim);

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = platform.GetCoreNumAic();
    if (coreNum == 0)
    {
        return ge::GRAPH_FAILED;
    }
    uint32_t queryTile = RoundUp(Min(queryNum, QUERY_TILE_LIMIT), ALIGN_16);

    MatmulApiTiling cubeTiling(platform);
    cubeTiling.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
    cubeTiling.SetBType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16, true);
    cubeTiling.SetCType(TPosition::VECCALC, CubeFormat::ND, DataType::DT_FLOAT16);
    cubeTiling.SetShape(queryTile, CENTROID_TILE, dim);
    cubeTiling.SetOrgShape(queryTile, CENTROID_TILE, dim);
    cubeTiling.SetBufferSpace(-1, -1, -1);

    DistanceComputeQCIPTilingData tiling;
    if (cubeTiling.GetTiling(tiling.cubeTilingData) == -1)
    {
        return ge::GRAPH_FAILED;
    }
    tiling.set_queryNum(queryNum);
    tiling.set_centroidNum(centroidNum);
    tiling.set_dim(dim);
    tiling.set_coreNum(coreNum);
    context->SetBlockDim(coreNum);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = platform.GetLibApiWorkSpaceSize();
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
    const gert::Shape *queryShape = context->GetInputShape(INPUT_QUERY_INDEX);
    const gert::Shape *centroidShape = context->GetInputShape(INPUT_CENTROID_INDEX);
    gert::Shape *outputShape = context->GetOutputShape(OUTPUT_INNER_PRODUCT_INDEX);
    if (queryShape == nullptr || centroidShape == nullptr || outputShape == nullptr || queryShape->GetDimNum() != 2 ||
        centroidShape->GetDimNum() != 2)
    {
        return GRAPH_FAILED;
    }
    outputShape->SetDimNum(2);
    outputShape->SetDim(DIM0, queryShape->GetDim(DIM0));
    outputShape->SetDim(DIM1, centroidShape->GetDim(DIM0));
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr)
    {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(OUTPUT_INNER_PRODUCT_INDEX, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops
{
class DistanceComputeQCIP : public OpDef
{
   public:
    explicit DistanceComputeQCIP(const char *name) : OpDef(name)
    {
        Utils::AddRequiredInput(*this, "query", ge::DT_FLOAT16);
        Utils::AddRequiredInput(*this, "centroid", ge::DT_FLOAT16);
        Utils::AddRequiredOutput(*this, "innerProduct", ge::DT_FLOAT16);
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(DistanceComputeQCIP);
}  // namespace ops
