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

#ifndef ASCENDC_DISTANCE_FLAT_HAMMING_HOST_COMMON_H
#define ASCENDC_DISTANCE_FLAT_HAMMING_HOST_COMMON_H

#include "op_host_common.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"

namespace optiling
{
namespace HammingTiling
{
constexpr uint32_t QUERY_TILE = 128;
constexpr uint32_t EXPANDED_CODE_TILE_ELEMENTS = 65536;
constexpr uint32_t PACKED_QUERY_TILE = 128;
constexpr uint32_t PACKED_CODE_TILE_ELEMENTS = 65536;
constexpr uint32_t BITS_PER_BYTE = 8;
constexpr uint32_t REQUIRED_CHUNK_BYTES = 32;
constexpr uint32_t BURST_LEN = 128;
constexpr uint32_t FLAG_SIZE = 16;
constexpr uint32_t MAX_QUERY_NUM = 256;
// Must match ACTUAL_NUM_SIZE in the host: each core reserves eight uint32 slots.
constexpr uint32_t ACTUAL_SIZE_WIDTH = 8;

inline bool ValidateShapes(const gert::Shape *query, const gert::Shape *shaped, const gert::Shape *actual)
{
    if (query == nullptr || shaped == nullptr || actual == nullptr || query->GetDimNum() != 2 ||
        shaped->GetDimNum() != 4 || actual->GetDimNum() != 2 || (*query)[0] <= 0 || (*query)[0] > MAX_QUERY_NUM ||
        (*shaped)[0] <= 0 || (*shaped)[1] <= 0 || (*shaped)[2] <= 0 || (*shaped)[3] <= 0 || (*actual)[0] <= 0 ||
        (*actual)[1] != ACTUAL_SIZE_WIDTH)
    {
        ERROR_LOG("BinaryFlat expects query[1..256, width], positive packed dimensions and actualSize[cores, 8]");
        return false;
    }
    // Bound the product before multiplying, also for shape inference on invalid input.
    if ((*shaped)[0] > UINT32_MAX / (*shaped)[2] || (*shaped)[0] * (*shaped)[2] % BURST_LEN != 0)
    {
        ERROR_LOG("BinaryFlat packed capacity must fit uint32 and align to 128-code TopK bursts");
        return false;
    }
    return true;
}

inline ge::graphStatus InferShape(gert::InferShapeContext *context, size_t shapedInputIndex,
                                  size_t actualSizeInputIndex)
{
    if (context == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape *queryShape = context->GetInputShape(0);
    const gert::Shape *shapedShape = context->GetInputShape(shapedInputIndex);
    const gert::Shape *actualSizeShape = context->GetInputShape(actualSizeInputIndex);
    if (!ValidateShapes(queryShape, shapedShape, actualSizeShape))
    {
        return ge::GRAPH_FAILED;
    }

    int64_t queryNum = queryShape->GetDim(0);
    int64_t codeNum = shapedShape->GetDim(0) * shapedShape->GetDim(2);
    int64_t coreNum = actualSizeShape->GetDim(0);
    gert::Shape *distShape = context->GetOutputShape(0);
    gert::Shape *maxDistShape = context->GetOutputShape(1);
    gert::Shape *flagShape = context->GetOutputShape(2);
    if (distShape == nullptr || maxDistShape == nullptr || flagShape == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    *distShape = gert::Shape({queryNum, codeNum});
    *maxDistShape = gert::Shape({queryNum, codeNum / BURST_LEN * 2});
    *flagShape = gert::Shape({coreNum, FLAG_SIZE});
    return ge::GRAPH_SUCCESS;
}

template <typename TilingData>
ge::graphStatus Fill(gert::TilingContext *context, TilingData &tiling, int32_t maskInputIndex, bool packedQuery)
{
    if (context == nullptr || context->GetInputTensor(0) == nullptr || context->GetInputTensor(1) == nullptr ||
        context->GetInputTensor(2) == nullptr || context->GetPlatformInfo() == nullptr)
    {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &queryShape = context->GetInputTensor(0)->GetStorageShape();
    const gert::Shape &shapedShape = context->GetInputTensor(1)->GetStorageShape();
    const gert::Shape &actualSizeShape = context->GetInputTensor(2)->GetStorageShape();
    if (!ValidateShapes(&queryShape, &shapedShape, &actualSizeShape))
    {
        return ge::GRAPH_FAILED;
    }

    uint32_t queryNum = static_cast<uint32_t>(queryShape[0]);
    uint32_t shapedGroupRows = static_cast<uint32_t>(shapedShape[2]);
    uint32_t shapedChunkBytes = static_cast<uint32_t>(shapedShape[3]);
    uint64_t dimValue = static_cast<uint64_t>(shapedShape[1]) * shapedChunkBytes * BITS_PER_BYTE;
    if (dimValue != 256U && dimValue != 512U && dimValue != 1024U)
    {
        return ge::GRAPH_FAILED;
    }
    uint32_t dim = static_cast<uint32_t>(dimValue);
    uint32_t codeBytes = dim / BITS_PER_BYTE;
    int64_t queryWidth = queryShape[1];
    uint32_t expectedQueryWidth = packedQuery ? codeBytes : dim;
    bool invalidPackedShape =
        shapedGroupRows == 0 || shapedChunkBytes != REQUIRED_CHUNK_BYTES || codeBytes % shapedChunkBytes != 0;
    if (queryWidth != expectedQueryWidth || invalidPackedShape)
    {
        return ge::GRAPH_FAILED;
    }

    uint32_t codeNum = static_cast<uint32_t>(shapedShape[0] * shapedShape[2]);
    uint32_t maskRows = 0;
    if (maskInputIndex >= 0)
    {
        if (context->GetInputTensor(maskInputIndex) == nullptr)
        {
            return ge::GRAPH_FAILED;
        }
        const gert::Shape &maskShape = context->GetInputTensor(maskInputIndex)->GetStorageShape();
        if (maskShape.GetDimNum() != 2)
        {
            return ge::GRAPH_FAILED;
        }
        maskRows = static_cast<uint32_t>(maskShape[0]);
        if ((maskRows != 1 && maskRows != queryNum) || maskShape[1] != codeNum / BITS_PER_BYTE)
        {
            return ge::GRAPH_FAILED;
        }
        if (context->GetInputTensor(maskInputIndex + 1) == nullptr)
        {
            return ge::GRAPH_FAILED;
        }
        const gert::Shape &baseMaskShape = context->GetInputTensor(maskInputIndex + 1)->GetStorageShape();
        if (baseMaskShape.GetDimNum() != 2 || baseMaskShape[0] != 1 || baseMaskShape[1] != codeNum / BITS_PER_BYTE)
        {
            return ge::GRAPH_FAILED;
        }
    }

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aicNum = platform.GetCoreNumAic();
    uint32_t aivNum = platform.GetCoreNumAiv();
    if (aicNum == 0 || aivNum == 0 || actualSizeShape[0] != aivNum)
    {
        return ge::GRAPH_FAILED;
    }

    // Bound the query tile independently of the larger shared expansion/score buffer.
    uint32_t floatQueryTile = std::min(QUERY_TILE, (EXPANDED_CODE_TILE_ELEMENTS / 2U) / dim);
    uint32_t maxQueryTile = packedQuery ? PACKED_QUERY_TILE : floatQueryTile;
    uint32_t queryTile = queryNum < maxQueryTile ? queryNum : maxQueryTile;
    queryTile = (queryTile + 15U) / 16U * 16U;
    uint32_t packedCodeTileScale = dim == 1024U ? 16U : (dim == 512U ? 4U : 1U);
    uint32_t codeTileElements =
        packedQuery ? PACKED_CODE_TILE_ELEMENTS * packedCodeTileScale : EXPANDED_CODE_TILE_ELEMENTS;
    uint32_t codeTile = codeTileElements / dim;
    if (packedQuery && dim <= 512U && queryNum <= 32U)
    {
        codeTile = 1024U;
    }

    // Float scores reuse expandedBuf, whose capacity is max(codeTile, queryTile) * dim half-precision elements.
    // The worst score tile must fit even if a future tuning change increases either tile.
    if (!packedQuery &&
        static_cast<uint64_t>(queryTile) * codeTile > static_cast<uint64_t>(std::max(codeTile, queryTile)) * dim)
    {
        ERROR_LOG("BinaryFloat score tile exceeds the shared expansion buffer");
        return ge::GRAPH_FAILED;
    }

    tiling.set_queryNum(queryNum);
    tiling.set_codeNum(codeNum);
    tiling.set_dim(dim);
    tiling.set_codeBytes(codeBytes);
    tiling.set_shapedGroupRows(shapedGroupRows);
    tiling.set_shapedChunkBytes(shapedChunkBytes);
    tiling.set_maskRows(maskRows);
    tiling.set_vecCoreNum(aivNum);
    tiling.set_queryTile(queryTile);
    tiling.set_codeTile(codeTile);

    using namespace matmul_tiling;
    MatmulApiTiling cubeTiling(platform);
    tiling.cubeTilingData.set_usedCoreNum(1);
    if (packedQuery)
    {
        cubeTiling.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_INT4);
        cubeTiling.SetBType(TPosition::GM, CubeFormat::ND, DataType::DT_INT4, true);
        cubeTiling.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_INT32);
    }
    else
    {
        cubeTiling.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
        cubeTiling.SetBType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16, true);
        cubeTiling.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
    }
    cubeTiling.SetShape(queryTile, codeTile, dim);
    cubeTiling.SetOrgShape(queryTile, codeTile, dim);
    cubeTiling.SetBufferSpace(-1, -1, -1);
    if (cubeTiling.GetTiling(tiling.cubeTilingData) == -1)
    {
        return ge::GRAPH_FAILED;
    }
    // Mixed AIC/AIV kernels launch by AIC count; workspace and ready flags are
    // sized by the platform AIV count, not by the raw SetBlockDim value.
    context->SetBlockDim(aicNum);
    return ge::GRAPH_SUCCESS;
}

template <typename TilingData>
ge::graphStatus Save(gert::TilingContext *context, TilingData &tiling, bool packedQuery)
{
    if (context == nullptr || context->GetRawTilingData() == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    size_t inputBytes = packedQuery ? sizeof(int8_t) : sizeof(uint16_t);
    // Packed queries use two INT4 elements per byte; float queries use one FP16 per element.
    size_t inputPacking = packedQuery ? 2U : 1U;
    size_t outputBytes = packedQuery ? sizeof(int32_t) : sizeof(uint16_t);
    size_t perCoreWorkspace =
        static_cast<size_t>(tiling.get_codeTile()) * tiling.get_dim() * inputBytes / inputPacking +
        static_cast<size_t>(tiling.get_queryNum()) * tiling.get_dim() * inputBytes / inputPacking +
        static_cast<size_t>(tiling.get_queryTile()) * tiling.get_codeTile() * outputBytes;
    size_t userWorkspaceSize = static_cast<size_t>(platform.GetCoreNumAiv()) * perCoreWorkspace;
    workspace[0] = platform.GetLibApiWorkSpaceSize() + userWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
}  // namespace HammingTiling
}  // namespace optiling

#endif
