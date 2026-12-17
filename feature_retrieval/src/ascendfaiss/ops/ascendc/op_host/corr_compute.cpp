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

#include "corr_compute_tiling.h"
#include "op_host_common.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

using namespace matmul_tiling;

namespace
{
constexpr uint32_t INPUT_CODE_INDEX = 0;
constexpr uint32_t INPUT_ACTUAL_INDEX = 1;
constexpr uint32_t OUTPUT_CORR_INDEX = 0;
constexpr uint32_t OUTPUT_FLAG_INDEX = 1;
constexpr uint32_t DIM0 = 0;
constexpr uint32_t DIM1 = 1;
constexpr uint32_t DIM2 = 2;
constexpr uint32_t DIM3 = 3;
constexpr uint32_t ALIGN_16 = 16;
constexpr uint32_t FLAG_SIZE = 16;
}  // namespace

namespace optiling
{
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr || context->GetRawTilingData() == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    auto codeShapePtr = context->GetInputShape(INPUT_CODE_INDEX);
    auto actualShapePtr = context->GetInputShape(INPUT_ACTUAL_INDEX);
    auto corrShapePtr = context->GetOutputShape(OUTPUT_CORR_INDEX);
    auto flagShapePtr = context->GetOutputShape(OUTPUT_FLAG_INDEX);
    if (codeShapePtr == nullptr || actualShapePtr == nullptr || corrShapePtr == nullptr || flagShapePtr == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    auto codeShape = codeShapePtr->GetStorageShape();
    auto actualShape = actualShapePtr->GetStorageShape();
    auto corrShape = corrShapePtr->GetStorageShape();
    auto flagShape = flagShapePtr->GetStorageShape();
    if (codeShape.GetDimNum() != 4 || actualShape.GetDimNum() != 1 || corrShape.GetDimNum() != 2 ||
        flagShape.GetDimNum() != 2)
    {
        return ge::GRAPH_FAILED;
    }

    const int64_t dimValue = codeShape.GetDim(DIM2);
    const int64_t codeGroupNum = codeShape.GetDim(DIM1);
    const int64_t codeGroupSize = codeShape.GetDim(DIM3);
    const int64_t flagCoreNumValue = flagShape.GetDim(DIM0);
    if (codeShape.GetDim(DIM0) != 1 || !Utils::IsPositiveUint32(dimValue) || !Utils::IsPositiveUint32(codeGroupNum) ||
        codeGroupSize != ALIGN_16 || !Utils::IsPositiveUint32(flagCoreNumValue) ||
        flagCoreNumValue > Utils::DEFAULT_FLAG_CORE_NUM || dimValue % ALIGN_16 != 0 ||
        corrShape.GetDim(DIM0) != dimValue || corrShape.GetDim(DIM1) != dimValue ||
        actualShape.GetDim(DIM0) != flagCoreNumValue || flagShape.GetDim(DIM1) != FLAG_SIZE)
    {
        return ge::GRAPH_FAILED;
    }
    const int64_t maxCodeNumValue = codeGroupNum * codeGroupSize;
    if (!Utils::IsPositiveUint32(maxCodeNumValue))
    {
        return ge::GRAPH_FAILED;
    }
    const uint32_t dim = static_cast<uint32_t>(dimValue);
    const uint32_t maxCodeNum = static_cast<uint32_t>(maxCodeNumValue);
    const uint32_t flagCoreNum = static_cast<uint32_t>(flagCoreNumValue);

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    if (platform.GetCoreNumAic() == 0)
    {
        return ge::GRAPH_FAILED;
    }
    constexpr uint32_t blockNum = 1;
    MultiCoreMatmulTiling cubeTiling(platform);
    cubeTiling.SetDim(blockNum);
    cubeTiling.SetAType(TPosition::GM, CubeFormat::NZ, matmul_tiling::DataType::DT_FLOAT16);
    cubeTiling.SetBType(TPosition::GM, CubeFormat::NZ, matmul_tiling::DataType::DT_FLOAT16, true);
    cubeTiling.SetCType(TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
    cubeTiling.SetShape(dim, dim, maxCodeNum);
    cubeTiling.SetOrgShape(dim, dim, maxCodeNum);
    cubeTiling.SetFixSplit(-1, -1, -1);
    cubeTiling.SetBias(false);
    cubeTiling.SetBufferSpace(-1, -1, -1);

    CorrComputeTilingData tiling;
    if (cubeTiling.GetTiling(tiling.cubeTilingData) == -1)
    {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(blockNum);
    tiling.set_dim(dim);
    tiling.set_maxCodeNum(maxCodeNum);
    tiling.set_blockNum(blockNum);
    tiling.set_flagCoreNum(flagCoreNum);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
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
    const gert::Shape *codeShape = context->GetInputShape(INPUT_CODE_INDEX);
    gert::Shape *corrShape = context->GetOutputShape(OUTPUT_CORR_INDEX);
    gert::Shape *flagShape = context->GetOutputShape(OUTPUT_FLAG_INDEX);
    if (codeShape == nullptr || corrShape == nullptr || flagShape == nullptr || codeShape->GetDimNum() != 4)
    {
        return GRAPH_FAILED;
    }
    corrShape->SetDimNum(2);
    corrShape->SetDim(DIM0, codeShape->GetDim(DIM2));
    corrShape->SetDim(DIM1, codeShape->GetDim(DIM2));
    const gert::Shape *actualShape = context->GetInputShape(INPUT_ACTUAL_INDEX);
    if (actualShape == nullptr || actualShape->GetDimNum() != 1 || actualShape->GetDim(DIM0) <= 0 ||
        actualShape->GetDim(DIM0) > Utils::DEFAULT_FLAG_CORE_NUM)
    {
        ERROR_LOG("CorrCompute actual_num must have shape [core_num] with core_num in [1, %ld].",
                  Utils::DEFAULT_FLAG_CORE_NUM);
        return GRAPH_FAILED;
    }
    const int64_t flagCoreNum = actualShape->GetDim(DIM0);
    flagShape->SetDimNum(2);
    flagShape->SetDim(DIM0, flagCoreNum);
    flagShape->SetDim(DIM1, FLAG_SIZE);
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr)
    {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(OUTPUT_CORR_INDEX, ge::DT_FLOAT16);
    context->SetOutputDataType(OUTPUT_FLAG_INDEX, ge::DT_UINT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops
{
class CorrCompute : public OpDef
{
   public:
    explicit CorrCompute(const char *name) : OpDef(name)
    {
        this->Input("x0").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("x1").ParamType(REQUIRED).DataType({ge::DT_UINT64}).Format({ge::FORMAT_ND});
        this->Output("y0").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("y1").ParamType(REQUIRED).DataType({ge::DT_UINT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(CorrCompute);
}  // namespace ops
