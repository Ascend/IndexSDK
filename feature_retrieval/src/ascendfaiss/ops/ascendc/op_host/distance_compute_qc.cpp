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

#include "distance_compute_qc_tiling.h"
#include "op_host_common.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace
{
constexpr uint32_t INPUT_QUERY_INDEX = 0;
constexpr uint32_t INPUT_COARSE_INDEX = 1;
constexpr uint32_t INPUT_PRECOMPUTED_INDEX = 2;
constexpr uint32_t OUTPUT_DISTANCE_INDEX = 0;
constexpr uint32_t OUTPUT_FLAG_INDEX = 1;
constexpr uint32_t DIM0 = 0;
constexpr uint32_t DIM1 = 1;
constexpr uint32_t DIM2 = 2;
constexpr uint32_t DIM3 = 3;
constexpr uint32_t FLAG_CORE_DIM = 0;
constexpr uint32_t FLAG_SIZE_DIM = 1;
constexpr uint32_t FLAG_SIZE = 16;
constexpr uint32_t ALIGN_16 = 16;
constexpr uint32_t REDUCE_BLOCK = 64;
constexpr uint32_t MAX_NLIST = 16384;
constexpr uint32_t COARSE_LAYOUT_SHAPED = 0;
constexpr uint32_t COARSE_LAYOUT_RAW = 1;
constexpr uint32_t GROUPS_PER_TILE = 16;
constexpr uint32_t QUERY_TILE = 16;
constexpr uint32_t MAX_NONZERO_NUM = 128;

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
    auto coarseShapePtr = context->GetInputShape(INPUT_COARSE_INDEX);
    auto precomputedShapePtr = context->GetInputShape(INPUT_PRECOMPUTED_INDEX);
    auto outputShapePtr = context->GetOutputShape(OUTPUT_DISTANCE_INDEX);
    auto flagShapePtr = context->GetOutputShape(OUTPUT_FLAG_INDEX);
    if (queryShapePtr == nullptr || coarseShapePtr == nullptr || precomputedShapePtr == nullptr ||
        outputShapePtr == nullptr || flagShapePtr == nullptr)
    {
        return ge::GRAPH_FAILED;
    }

    auto queryShape = queryShapePtr->GetStorageShape();
    auto coarseShape = coarseShapePtr->GetStorageShape();
    auto precomputedShape = precomputedShapePtr->GetStorageShape();
    auto outputShape = outputShapePtr->GetStorageShape();
    auto flagShape = flagShapePtr->GetStorageShape();
    if (queryShape.GetDimNum() != 2 || (coarseShape.GetDimNum() != 4 && coarseShape.GetDimNum() != 2) ||
        precomputedShape.GetDimNum() != 1 || outputShape.GetDimNum() != 2 || flagShape.GetDimNum() != 2)
    {
        ERROR_LOG(
            "DistanceComputeQC expects query [n, dim], coarse [dim2*nlist, dim] or "
            "[dim2*nlist/16, dim/16, 16, 16], "
            "precomputed [nlist], distance [n, nlist], flag [core, 16].");
        return ge::GRAPH_FAILED;
    }

    const int64_t queryNumDim = queryShape.GetDim(DIM0);
    const int64_t dimValue = queryShape.GetDim(DIM1);
    const int64_t coarseCentroidNumDim = precomputedShape.GetDim(DIM0);
    const int64_t flagCoreNumDim = flagShape.GetDim(FLAG_CORE_DIM);
    const int64_t flagSizeDim = flagShape.GetDim(FLAG_SIZE_DIM);
    if (!Utils::IsPositiveUint32(queryNumDim) || !Utils::IsPositiveUint32(dimValue) ||
        !Utils::IsPositiveUint32(coarseCentroidNumDim) || !Utils::IsPositiveUint32(flagCoreNumDim) ||
        flagCoreNumDim > Utils::DEFAULT_FLAG_CORE_NUM || dimValue % REDUCE_BLOCK != 0 ||
        coarseCentroidNumDim % ALIGN_16 != 0 || coarseCentroidNumDim > MAX_NLIST || flagSizeDim != FLAG_SIZE ||
        outputShape.GetDim(DIM0) != queryShape.GetDim(DIM0) ||
        outputShape.GetDim(DIM1) != precomputedShape.GetDim(DIM0))
    {
        ERROR_LOG("DistanceComputeQC invalid shape: query_num=%ld dim=%ld nlist=%ld flag_core=%ld flag=%ld.",
                  queryNumDim, dimValue, coarseCentroidNumDim, flagCoreNumDim, flagSizeDim);
        return ge::GRAPH_FAILED;
    }
    const uint32_t queryNum = static_cast<uint32_t>(queryNumDim);
    const uint32_t dim = static_cast<uint32_t>(dimValue);
    const uint32_t coarseCentroidNum = static_cast<uint32_t>(coarseCentroidNumDim);
    const uint32_t flagCoreNum = static_cast<uint32_t>(flagCoreNumDim);
    if (flagCoreNumDim != Utils::GetFlagCoreNum(context->GetAttrs()))
    {
        ERROR_LOG("flag output shape disagrees with flag_core_num.");
        return ge::GRAPH_FAILED;
    }

    uint32_t dim2 = 0;
    uint32_t coarseLayout = COARSE_LAYOUT_SHAPED;
    if (coarseShape.GetDimNum() == 2)
    {
        const int64_t coarseRows = coarseShape.GetDim(DIM0);
        if (!Utils::IsPositiveUint32(coarseRows) || coarseShape.GetDim(DIM1) != dimValue ||
            coarseRows % coarseCentroidNumDim != 0)
        {
            ERROR_LOG("DistanceComputeQC invalid raw coarse shape: rows=%ld dim=%ld nlist=%ld query_dim=%ld.",
                      coarseRows, coarseShape.GetDim(DIM1), coarseCentroidNumDim, dimValue);
            return ge::GRAPH_FAILED;
        }
        dim2 = static_cast<uint32_t>(coarseRows / coarseCentroidNumDim);
        coarseLayout = COARSE_LAYOUT_RAW;
    }
    else
    {
        const int64_t coarseOuter = coarseShape.GetDim(DIM0);
        const int64_t dimBlocks = coarseShape.GetDim(DIM1);
        if (!Utils::IsPositiveUint32(coarseOuter) || !Utils::IsPositiveUint32(dimBlocks) ||
            dimBlocks * ALIGN_16 != dimValue || coarseShape.GetDim(DIM2) != ALIGN_16 ||
            coarseShape.GetDim(DIM3) != ALIGN_16 || (coarseOuter * ALIGN_16) % coarseCentroidNumDim != 0)
        {
            ERROR_LOG("DistanceComputeQC invalid shaped coarse shape: outer=%ld dim_blocks=%ld nlist=%ld dim=%ld.",
                      coarseOuter, dimBlocks, coarseCentroidNumDim, dimValue);
            return ge::GRAPH_FAILED;
        }
        const int64_t dim2Value = coarseOuter * ALIGN_16 / coarseCentroidNumDim;
        if (!Utils::IsPositiveUint32(dim2Value))
        {
            ERROR_LOG("DistanceComputeQC dim2 exceeds tiling range: dim2=%ld.", dim2Value);
            return ge::GRAPH_FAILED;
        }
        dim2 = static_cast<uint32_t>(dim2Value);
    }
    if (dim2 == 0 || dim2 > MAX_NONZERO_NUM || dim2 % ALIGN_16 != 0)
    {
        ERROR_LOG("DistanceComputeQC invalid dim2=%u.", dim2);
        return ge::GRAPH_FAILED;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAic();
    if (coreNum == 0)
    {
        return ge::GRAPH_FAILED;
    }
    uint32_t blockNum = Utils::Min(Utils::Min(coreNum, flagCoreNum), coarseCentroidNum / GROUPS_PER_TILE);
    context->SetBlockDim(blockNum);

    DistanceComputeQCTilingData tiling;
    using namespace matmul_tiling;
    MatmulApiTiling cubeTiling(ascendcPlatform);
    cubeTiling.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
    cubeTiling.SetBType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16, true);
    cubeTiling.SetCType(TPosition::VECCALC, CubeFormat::ND, DataType::DT_FLOAT16);
    cubeTiling.SetShape(QUERY_TILE, GROUPS_PER_TILE * dim2, dim);
    cubeTiling.SetOrgShape(QUERY_TILE, GROUPS_PER_TILE * dim2, dim);
    cubeTiling.SetBufferSpace(-1, -1, -1);
    if (cubeTiling.GetTiling(tiling.cubeTilingData) == -1)
    {
        return ge::GRAPH_FAILED;
    }
    tiling.set_queryNum(queryNum);
    tiling.set_dim(dim);
    tiling.set_coarseCentroidNum(coarseCentroidNum);
    tiling.set_dim2(dim2);
    tiling.set_blockNum(blockNum);
    tiling.set_flagCoreNum(flagCoreNum);
    tiling.set_coarseLayout(coarseLayout);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const size_t packedWorkspace = coarseLayout == COARSE_LAYOUT_SHAPED
                                       ? static_cast<size_t>(blockNum) * GROUPS_PER_TILE * dim2 * dim * sizeof(uint16_t)
                                       : 0;
    workspace[0] = ascendcPlatform.GetLibApiWorkSpaceSize() + packedWorkspace;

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
    const gert::Shape *precomputedShape = context->GetInputShape(INPUT_PRECOMPUTED_INDEX);
    gert::Shape *outputShape = context->GetOutputShape(OUTPUT_DISTANCE_INDEX);
    gert::Shape *flagShape = context->GetOutputShape(OUTPUT_FLAG_INDEX);
    if (queryShape == nullptr || precomputedShape == nullptr || outputShape == nullptr || flagShape == nullptr ||
        queryShape->GetDimNum() != 2 || precomputedShape->GetDimNum() != 1)
    {
        return GRAPH_FAILED;
    }

    outputShape->SetDimNum(2);
    outputShape->SetDim(DIM0, queryShape->GetDim(DIM0));
    outputShape->SetDim(DIM1, precomputedShape->GetDim(DIM0));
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
class DistanceComputeQC : public OpDef
{
   public:
    explicit DistanceComputeQC(const char *name) : OpDef(name)
    {
        Utils::AddRequiredInput(*this, "x0", ge::DT_FLOAT16, true);
        Utils::AddRequiredInput(*this, "x1", ge::DT_FLOAT16, true);
        Utils::AddRequiredInput(*this, "x2", ge::DT_FLOAT16, true);
        Utils::AddRequiredOutput(*this, "y0", ge::DT_FLOAT16, true);
        Utils::AddRequiredOutput(*this, "y1", ge::DT_UINT16, true);

        this->Attr("flag_core_num").AttrType(OPTIONAL).Int(Utils::DEFAULT_FLAG_CORE_NUM);
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(DistanceComputeQC);
}  // namespace ops
