/*
 * -------------------------------------------------------------------------
 * This file is part of the IndexSDK project.
 * Copyright (c) 2025 Huawei Technologies Co.,Ltd.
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

#ifndef ASCENDC_OP_HOST_OP_HOST_COMMON_H
#define ASCENDC_OP_HOST_OP_HOST_COMMON_H

#include <limits>

#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace Utils
{
constexpr uint32_t CUBE_ALIGN = 16;
constexpr uint32_t KB = 1024;
// A2/A3 flag tensor ABI. Register flag_core_num before any other attribute.
constexpr size_t FLAG_CORE_NUM_ATTR_INDEX = 0;
constexpr int64_t MAX_FLAG_CORE_NUM = 48;
constexpr int64_t DEFAULT_FLAG_CORE_NUM = MAX_FLAG_CORE_NUM;

#define ERROR_LOG(fmt, args...) fprintf(stderr, "[ERROR] " fmt "\n", ##args)

inline bool IsPositiveUint32(int64_t value)
{
    return value > 0 && static_cast<uint64_t>(value) <= std::numeric_limits<uint32_t>::max();
}

template <typename T>
constexpr auto Min(T a, T b) -> decltype(a)
{
    return a < b ? a : b;
}

template <typename T>
constexpr auto Max(T a, T b) -> decltype(a)
{
    return a > b ? a : b;
}

template <typename U, typename V>
constexpr auto DivUp(U a, V b) -> decltype(a + b)
{
    return ((a + b - 1) / b);
}

template <typename U, typename V>
constexpr auto RoundUp(U a, V b) -> decltype(a + b)
{
    return DivUp(a, b) * b;
}

inline void AddRequiredInput(ops::OpDef &op, const char *name, ge::DataType type, bool unknownShape = false)
{
    if (unknownShape)
    {
        op.Input(name)
            .ParamType(ops::REQUIRED)
            .DataType({type})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        return;
    }
    op.Input(name).ParamType(ops::REQUIRED).DataType({type}).Format({ge::FORMAT_ND});
}

inline void AddRequiredOutput(ops::OpDef &op, const char *name, ge::DataType type, bool unknownShape = false)
{
    if (unknownShape)
    {
        op.Output(name)
            .ParamType(ops::REQUIRED)
            .DataType({type})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        return;
    }
    op.Output(name).ParamType(ops::REQUIRED).DataType({type}).Format({ge::FORMAT_ND});
}

inline int64_t GetFlagCoreNum(const gert::RuntimeAttrs *attrs)
{
    if (attrs == nullptr || attrs->GetAttrNum() == 0)
    {
        return DEFAULT_FLAG_CORE_NUM;
    }
    // flag_core_num is the first registered attribute for these IVFSP operators.
    const int64_t *coreNum = attrs->GetInt(FLAG_CORE_NUM_ATTR_INDEX);
    if (coreNum == nullptr || *coreNum <= 0 || *coreNum > MAX_FLAG_CORE_NUM)
    {
        ERROR_LOG("flag_core_num must be the first attribute and in [1, %ld].", MAX_FLAG_CORE_NUM);
        return 0;
    }
    return *coreNum;
}

inline ge::graphStatus SetFlagShape(gert::Shape &shape, const gert::RuntimeAttrs *attrs)
{
    const int64_t cores = GetFlagCoreNum(attrs);
    if (cores == 0)
    {
        return ge::GRAPH_FAILED;
    }
    shape.SetDimNum(2);
    shape.SetDim(0, cores);
    shape.SetDim(1, 16);
    return ge::GRAPH_SUCCESS;
}
}  // namespace Utils

namespace ge
{
ge::graphStatus ShapeCheck(gert::InferShapeContext *context, const std::vector<size_t> &inputDimShape,
                           const std::vector<size_t> &outputDimShape);

ge::graphStatus DataTypeCheck(gert::InferDataTypeContext *context, const std::vector<ge::DataType> &inputDataType,
                              const std::vector<ge::DataType> &outputDataType);
}  // namespace ge
#endif  // ASCENDC_OP_HOST_OP_HOST_COMMON_H
