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

#include "ascendc_distance_binary_flat_hamming_with_mask_tiling.h"
#include "ascendc_distance_flat_hamming_host_common.h"
#include "op_host_common.h"

namespace optiling
{
constexpr int32_t MASK_INPUT_INDEX = 3;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    AscendcDistanceBinaryFlatHammingWithMaskTilingData tiling;
    if (HammingTiling::Fill(context, tiling, MASK_INPUT_INDEX, true) != ge::GRAPH_SUCCESS)
    {
        return ge::GRAPH_FAILED;
    }
    return HammingTiling::Save(context, tiling, true);
}
}  // namespace optiling

namespace ge
{
static graphStatus InferShape(gert::InferShapeContext *context)
{
    return optiling::HammingTiling::InferShape(context, 1, 2);
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    return DataTypeCheck(context, {DT_UINT8, DT_UINT8, DT_UINT32, DT_UINT8, DT_UINT8},
                         {DT_FLOAT16, DT_FLOAT16, DT_UINT16});
}
}  // namespace ge

namespace ops
{
class AscendcDistanceBinaryFlatHammingWithMask : public OpDef
{
   public:
    explicit AscendcDistanceBinaryFlatHammingWithMask(const char *name) : OpDef(name)
    {
        this->Input("queries")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("shaped")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("actualSize")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("mask")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("base_mask")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("dist")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("maxDist")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("flag")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(AscendcDistanceBinaryFlatHammingWithMask);
}  // namespace ops
