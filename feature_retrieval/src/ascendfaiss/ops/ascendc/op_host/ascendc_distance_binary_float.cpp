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

#include "ascendc_distance_binary_float_tiling.h"
#include "ascendc_distance_flat_hamming_host_common.h"
#include "op_host_common.h"

namespace optiling
{
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    AscendcDistanceBinaryFloatTilingData tiling;
    if (HammingTiling::Fill(context, tiling, -1, false) != ge::GRAPH_SUCCESS)
    {
        return ge::GRAPH_FAILED;
    }
    return HammingTiling::Save(context, tiling, false);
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
    return DataTypeCheck(context, {DT_FLOAT16, DT_UINT8, DT_UINT32}, {DT_FLOAT16, DT_FLOAT16, DT_UINT16});
}
}  // namespace ge

namespace ops
{
class AscendcDistanceBinaryFloat : public OpDef
{
   public:
    explicit AscendcDistanceBinaryFloat(const char *name) : OpDef(name)
    {
        this->Input("queries")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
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

OP_ADD(AscendcDistanceBinaryFloat);
}  // namespace ops
