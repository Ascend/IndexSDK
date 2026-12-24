/* Copyright (c) 2026 Huawei Technologies Co.,Ltd. Licensed under Mulan PSL v2. */
// Merge accumulated global candidates with one section's local Top-K.
#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "bm25_merge_sections_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace
{
#ifdef INDEXSDK_BM25_A2_A3
constexpr uint32_t kThreads = 1;  // One query per AIV, without SIMT lanes.
#else
constexpr uint32_t kThreads = 32;
#endif

bool Decode(const gert::Shape* const (&inputs)[5], uint32_t& queries, uint32_t& k)
{
    if (inputs[0] == nullptr || inputs[0]->GetDimNum() != 2 || inputs[4] == nullptr || inputs[4]->GetDimNum() != 1 ||
        inputs[4]->GetDim(0) != 2)
        return false;
    const auto inputQueries = inputs[0]->GetDim(0);
    const auto inputK = inputs[0]->GetDim(1);
    if (inputQueries < 1 || inputQueries > 10000 || inputK < 1 || inputK > 32) return false;
    for (size_t i = 1; i < 4; ++i)
        if (inputs[i] == nullptr || inputs[i]->GetDimNum() != 2 || inputs[i]->GetDim(0) != inputQueries ||
            inputs[i]->GetDim(1) != inputK)
            return false;
    queries = static_cast<uint32_t>(inputQueries);
    k = static_cast<uint32_t>(inputK);
    return true;
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const gert::Shape* inputs[5];
    for (size_t i = 0; i < 5; ++i) inputs[i] = context->GetInputShape(i);
    uint32_t queries = 0, k = 0;
    auto* scores = context->GetOutputShape(0);
    auto* ids = context->GetOutputShape(1);
    if (!Decode(inputs, queries, k) || scores == nullptr || ids == nullptr) return ge::GRAPH_FAILED;
    *scores = gert::Shape({queries, k});
    *ids = *scores;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling(gert::TilingContext* context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr || context->GetRawTilingData() == nullptr)
        return ge::GRAPH_FAILED;
    const gert::Shape* inputs[5];
    for (size_t i = 0; i < 5; ++i)
    {
        const auto* input = context->GetInputShape(i);
        if (input == nullptr) return ge::GRAPH_FAILED;
        inputs[i] = &input->GetStorageShape();
    }
    uint32_t queries = 0, k = 0;
    if (!Decode(inputs, queries, k)) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < 2; ++i)
    {
        const auto* output = context->GetOutputShape(i);
        if (output == nullptr || output->GetStorageShape().GetDimNum() != 2 ||
            output->GetStorageShape().GetDim(0) != queries || output->GetStorageShape().GetDim(1) != k)
            return ge::GRAPH_FAILED;
    }
    const auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t cores = platform.GetCoreNumAiv();
    const uint32_t blocks = std::min(cores, (queries + kThreads - 1) / kThreads);
    auto* workspace = context->GetWorkspaceSizes(1);
    auto* tiling = context->GetRawTilingData();
    optiling::Bm25MergeSectionsTilingData data;
    if (blocks == 0 || workspace == nullptr || tiling->GetData() == nullptr ||
        data.GetDataSize() > tiling->GetCapacity())
        return ge::GRAPH_FAILED;
    data.set_queryCount(queries);
    data.set_k(k);
    data.set_blockNum(blocks);
    workspace[0] = platform.GetLibApiWorkSpaceSize();
    context->SetBlockDim(blocks);
    data.SaveToBuffer(tiling->GetData(), tiling->GetCapacity());
    tiling->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
}  // namespace

namespace ops
{
class Bm25MergeSections : public OpDef
{
   public:
    explicit Bm25MergeSections(const char* name) : OpDef(name)
    {
        this->Input("left_scores").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("left_ids").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("right_scores").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("right_ids").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("right_range").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Output("top_scores").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("top_ids").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->SetInferShape(InferShape).SetInferDataType(InferDataType);
        this->AICore().SetTiling(Tiling);
#ifdef INDEXSDK_BM25_A2_A3
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
#else
        this->AICore().AddConfig("ascend950");
#endif
    }
};
OP_ADD(Bm25MergeSections);
}  // namespace ops
