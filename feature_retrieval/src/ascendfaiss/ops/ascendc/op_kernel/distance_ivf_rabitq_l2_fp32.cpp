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

#include <cstdint>
#include <limits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

namespace kernels
{
constexpr float IVFRABITQ_MAX_FLOAT = std::numeric_limits<float>::max();
constexpr float IVFRABITQ_MIN_FLOAT = std::numeric_limits<float>::lowest();
constexpr int32_t METRIC_L2 = 0;
constexpr int32_t METRIC_INNER_PRODUCT = 1;
constexpr int64_t RABITQ_ID_FILTER_RANGE = 1;
constexpr int64_t RABITQ_ID_FILTER_SORTED_PREFIX = 4;
constexpr int64_t RABITQ_ID_FILTER_BITMAP = 3;
constexpr int64_t RABITQ_SORTED_PREFIX_MAGIC = 0x5242515052465831;
constexpr int32_t RABITQ_PAYLOAD_MAGIC_IDX = 0;
constexpr int32_t RABITQ_PAYLOAD_SORTED_COUNT_IDX = 1;
constexpr int32_t RABITQ_PAYLOAD_SORTED_OFFSET_IDX = 2;
constexpr int32_t RABITQ_PAYLOAD_PREFIX_SHIFT_IDX = 4;
constexpr int32_t RABITQ_PAYLOAD_PREFIX_BUCKET_COUNT_IDX = 5;
constexpr int32_t RABITQ_PAYLOAD_PREFIX_OFFSET_IDX = 6;

template <typename T>
class DistanceIVFRabitqL2FP32
{
   public:
    TPipe *pipe_;
    DistanceIVFRabitqL2FP32TilingData tiling_;

   public:
    __aicore__ inline DistanceIVFRabitqL2FP32(TPipe *pipe_in) { pipe_ = pipe_in; };
    __aicore__ inline void Init(GM_ADDR queryl2, GM_ADDR querylut, GM_ADDR centroidslut, GM_ADDR queryid,
                                GM_ADDR centroidsid, GM_ADDR centroidsl2, GM_ADDR base, GM_ADDR offset,
                                GM_ADDR actual_size, GM_ADDR indexl2, GM_ADDR indexl1, GM_ADDR indexl2offset,
                                GM_ADDR indexl1offset, GM_ADDR ids, GM_ADDR filter_attrs, GM_ADDR result,
                                GM_ADDR min_result, GM_ADDR flag, GM_ADDR usrWorkspace,
                                const DistanceIVFRabitqL2FP32TilingData *tiling_data)
    {
        this->blockIdx = get_block_idx();
        tiling_ = *tiling_data;
        this->dimLength = tiling_.dimLength;  // 这个dimLength应该是原向量的dim
        this->codeBlockLength = tiling_.codeBlockLength;
        this->lutDimLength = tiling_.lutDimLength;  // lut的维度 值应该固定256
        this->lutLength = tiling_.lutLength;        // bytes per encoded vector
        this->quantBits = tiling_.quantBits;
        // host 侧 TilingFunc 已校验 {1,2,4}，此处兜底防止异常 tiling 导致
        // rowStep=0 死循环或负数下标
        if (this->quantBits != 1 && this->quantBits != 2 && this->quantBits != 4)
        {
            this->quantBits = 1;
        }

        this->lutTileNum = tiling_.lutTileNum;
        this->lutTileLength = tiling_.lutTileLength;          // 每次处理多少lut
        this->lastLutTileLength = tiling_.lastLutTileLength;  // 最后一次处理多少lut

        this->metric = tiling_.metricType;
        if (this->metric == METRIC_L2)
        {
            this->reduceCmpInitValue = IVFRABITQ_MAX_FLOAT;
        }
        else
        {
            this->reduceCmpInitValue = IVFRABITQ_MIN_FLOAT;
        }

        this->maskNum = this->dimLength / this->mask;
        this->multiplier =
            this->quantBits == 1 ? static_cast<T>(2) / sqrt(static_cast<T>(this->dimLength)) : static_cast<T>(1);

        queryl2Base_ = (__gm__ T *)queryl2;
        querylutBase_ = (__gm__ T *)querylut;
        centroidslutBase_ = (__gm__ T *)centroidslut;
        baseRaw_ = (__gm__ uint8_t *)base;
        indexl1Raw_ = (__gm__ uint8_t *)indexl1;
        indexl2Raw_ = (__gm__ uint8_t *)indexl2;
        resultBase_ = (__gm__ T *)result;
        minResultBase_ = (__gm__ T *)min_result;
        flagBase_ = (__gm__ uint16_t *)flag;

        queryid_gm_.SetGlobalBuffer((__gm__ uint32_t *)queryid);
        centroidsid_gm_.SetGlobalBuffer((__gm__ uint32_t *)centroidsid);
        centroidsl2_gm_.SetGlobalBuffer((__gm__ T *)centroidsl2);
        offset_gm_.SetGlobalBuffer((__gm__ uint64_t *)offset);
        actual_size_gm_.SetGlobalBuffer((__gm__ uint32_t *)actual_size);
        indexl1_offset_gm_.SetGlobalBuffer((__gm__ uint64_t *)indexl1offset);
        indexl2_offset_gm_.SetGlobalBuffer((__gm__ uint64_t *)indexl2offset);
        ids_ptr_gm_.SetGlobalBuffer((__gm__ int64_t *)ids);
        filter_attrs_gm_.SetGlobalBuffer((__gm__ int64_t *)filter_attrs);
        this->filterMode = filter_attrs_gm_.GetValue(0);
        this->filterAux0 = filter_attrs_gm_.GetValue(2);
        this->filterAux1 = filter_attrs_gm_.GetValue(3);
        this->filterNegate = filter_attrs_gm_.GetValue(4);
        uint64_t bitmapAddr = static_cast<uint64_t>(filter_attrs_gm_.GetValue(1));
        this->enableBitmapFilter = (this->filterMode == RABITQ_ID_FILTER_BITMAP && bitmapAddr != 0);
        this->enableRangeFilter = (this->filterMode == RABITQ_ID_FILTER_RANGE);
        this->enablePrefixFilter = (this->filterMode == RABITQ_ID_FILTER_SORTED_PREFIX && bitmapAddr != 0);
        if (this->enableBitmapFilter)
        {
            bitmap_gm_.SetGlobalBuffer((__gm__ uint8_t *)bitmapAddr);
        }
        if (this->enablePrefixFilter)
        {
            prefix_payload_gm_.SetGlobalBuffer((__gm__ int64_t *)bitmapAddr);
            if (prefix_payload_gm_.GetValue(RABITQ_PAYLOAD_MAGIC_IDX) == RABITQ_SORTED_PREFIX_MAGIC)
            {
                this->prefixSortedCount = prefix_payload_gm_.GetValue(RABITQ_PAYLOAD_SORTED_COUNT_IDX);
                this->prefixShift = prefix_payload_gm_.GetValue(RABITQ_PAYLOAD_PREFIX_SHIFT_IDX);
                this->prefixBucketCount = prefix_payload_gm_.GetValue(RABITQ_PAYLOAD_PREFIX_BUCKET_COUNT_IDX);
                uint64_t sortedOffset =
                    static_cast<uint64_t>(prefix_payload_gm_.GetValue(RABITQ_PAYLOAD_SORTED_OFFSET_IDX));
                uint64_t prefixOffset =
                    static_cast<uint64_t>(prefix_payload_gm_.GetValue(RABITQ_PAYLOAD_PREFIX_OFFSET_IDX));
                prefix_sorted_gm_.SetGlobalBuffer((__gm__ int64_t *)(bitmapAddr + sortedOffset));
                prefix_offsets_gm_.SetGlobalBuffer((__gm__ uint32_t *)(bitmapAddr + prefixOffset));
            }
            else
            {
                this->enablePrefixFilter = false;
            }
        }

        this->burstMaskNum = (this->codeBlockLength + this->mask - 1) / this->mask;
        burst_mask_gm_.SetGlobalBuffer(
            (__gm__ uint64_t *)(usrWorkspace + static_cast<uint64_t>(this->blockIdx) *
                                                   static_cast<uint64_t>(this->burstMaskNum) * sizeof(uint64_t)));
        this->codeTileLength = tiling_.codeTileLength;
        this->distTileLength = tiling_.distTileLength;
    }

    __aicore__ inline void BindRow(int32_t activeRow)
    {
        uint32_t cur_queryid = queryid_gm_.GetValue(activeRow);
        queryl2_gm_.SetGlobalBuffer(queryl2Base_);
        cur_queryl2 = queryl2_gm_.GetValue(cur_queryid);
        cur_queryl2 = cur_queryl2 * (-1);
        const uint64_t lutStride = static_cast<uint64_t>(this->lutLength) * static_cast<uint64_t>(this->lutDimLength);
        const uint32_t lutBufferSize = static_cast<uint32_t>(lutStride);
        querylut_gm_.SetGlobalBuffer(querylutBase_ + lutStride * static_cast<uint64_t>(cur_queryid), lutBufferSize);

        uint32_t cur_centroidsid = centroidsid_gm_.GetValue(activeRow);
        cur_centroidsl2 = centroidsl2_gm_.GetValue(activeRow);
        cur_centroidslut_gm_.SetGlobalBuffer(centroidslutBase_ + lutStride * static_cast<uint64_t>(cur_centroidsid),
                                             lutBufferSize);

        uint64_t code_offset = offset_gm_.GetValue(activeRow);
        this->actualSizeVal = actual_size_gm_.GetValue(activeRow);
        code_gm_.SetGlobalBuffer(baseRaw_ + code_offset);

        uint64_t l1Offset = indexl1_offset_gm_.GetValue(activeRow);
        uint64_t l2Offset = indexl2_offset_gm_.GetValue(activeRow);
        indexl1_gm_.SetGlobalBuffer((__gm__ T *)(indexl1Raw_ + l1Offset));
        indexl2_gm_.SetGlobalBuffer((__gm__ T *)(indexl2Raw_ + l2Offset));

        uint64_t idsAddr = static_cast<uint64_t>(ids_ptr_gm_.GetValue(activeRow));
        ids_gm_.SetGlobalBuffer((__gm__ int64_t *)idsAddr);

        result_gm_.SetGlobalBuffer(resultBase_ +
                                   static_cast<uint64_t>(activeRow) * static_cast<uint64_t>(this->codeBlockLength));
        min_res_gm_.SetGlobalBuffer(minResultBase_ +
                                    static_cast<uint64_t>((this->codeBlockLength + this->mask - 1) / this->mask * 2) *
                                        static_cast<uint64_t>(activeRow));
        flag_gm_.SetGlobalBuffer(flagBase_ + static_cast<uint64_t>(activeRow) * 32);

        this->codeTileNum = (actualSizeVal + this->codeTileLength - 1) / this->codeTileLength;
        this->lastCodeTileLength = actualSizeVal % this->codeTileLength;
        if (this->lastCodeTileLength == 0)
        {
            this->lastCodeTileLength = this->codeTileLength;
        }
        this->distTileNum = (actualSizeVal + this->distTileLength - 1) / this->distTileLength;
        this->lastDistTileLength = actualSizeVal % this->distTileLength;
        if (this->lastDistTileLength == 0)
        {
            this->lastDistTileLength = this->distTileLength;
        }
        this->sumQuery = 0;
    }

    __aicore__ inline void InitPhaseABuffers()
    {
        if (phaseARegistered_)
        {
            pipe_->Reset();
        }
        phaseARegistered_ = true;
        pipe_->InitBuffer(in_querylut_que, 1, RoundUp(this->lutLength * this->lutDimLength * sizeof(T), 64));
        pipe_->InitBuffer(codes_in_que, 1, RoundUp(this->lutLength * this->codeTileLength, 64));
        pipe_->InitBuffer(codes_half_que, 1, RoundUp(this->lutLength * this->codeTileLength * sizeof(half), 64));
        pipe_->InitBuffer(codes_int32_que, 1, RoundUp(this->lutLength * this->codeTileLength * sizeof(int32_t), 64));
        pipe_->InitBuffer(idx_calc_que, 1, RoundUp(this->lutLength * sizeof(int32_t), 64));
        pipe_->InitBuffer(select_out_que, 1, RoundUp(this->lutLength * this->codeTileLength * sizeof(T), 64));
        pipe_->InitBuffer(ip_out_que, 1, RoundUp(this->codeTileLength * sizeof(T), 64));
        pipe_->InitBuffer(burst_mask_buf_, RoundUp(this->burstMaskNum * sizeof(uint64_t), 32));
    }

    __aicore__ inline int32_t RoundUp(int32_t length, int32_t align) { return (length + align - 1) / align * align; }

    __aicore__ inline void SecondInit()
    {
        pipe_->Reset();
        pipe_->InitBuffer(in_mat_res_que, 1, RoundUp(this->distTileLength * sizeof(T), 64));
        pipe_->InitBuffer(in_indexl1_que, 1, RoundUp(this->distTileLength * sizeof(T), 64));
        pipe_->InitBuffer(in_indexl2_que, 1, RoundUp(this->distTileLength * sizeof(T), 64));
        pipe_->InitBuffer(dist_result_que, 1, RoundUp(this->distTileLength * sizeof(T), 32));
        pipe_->InitBuffer(min_result_que, 1, RoundUp(this->distTileLength * this->mask * sizeof(T), 32));
        pipe_->InitBuffer(bitmap_valid_buf_, RoundUp(this->distTileLength * sizeof(uint8_t), 32));
    }

    __aicore__ inline void ProcessOneList()
    {
        if (this->codeTileNum > 0)
        {
            QuerySubtractCentroid();
            PipeBarrier<PIPE_ALL>();
            LookUpTableAndSum();
            PipeBarrier<PIPE_ALL>();
            SecondInit();
            DistCompute();
        }
        PipeBarrier<PIPE_ALL>();
        AscendC::InitGlobalMemory(flag_gm_, static_cast<uint64_t>(32), (uint16_t)1);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ProcessRow(int32_t activeRow)
    {
        // Single-launch alignment pads rows with baseSize=0. They own no work and TopK never reads their
        // slots, so avoid resetting/re-initialising the whole pipe for each padded row while still
        // publishing the flag a real row would have written.
        this->actualSizeVal = actual_size_gm_.GetValue(activeRow);
        if (this->actualSizeVal > 0)
        {
            InitPhaseABuffers();
            BindRow(activeRow);
            ProcessOneList();
            return;
        }
        flag_gm_.SetGlobalBuffer(flagBase_ + static_cast<uint64_t>(activeRow) * 32);
        PipeBarrier<PIPE_ALL>();
        AscendC::InitGlobalMemory(flag_gm_, static_cast<uint64_t>(32), (uint16_t)1);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Process()
    {
        const int32_t blockDim = GetBlockNum();
        if (blockDim <= 0)
        {
            return;
        }
        for (int32_t activeRow = this->blockIdx; activeRow < tiling_.rowTotal; activeRow += blockDim)
        {
            ProcessRow(activeRow);
        }
    }

   private:
    __aicore__ inline void QuerySubtractCentroid()
    {  // 计算q-c
        CopyInForQueryLUT();
        LocalTensor<T> querylutLocal = in_querylut_que.DeQue<T>();
        for (int32_t i = 0; i < this->lutTileNum; i++)
        {
            int32_t computeLutLength = (i == this->lutTileNum - 1) ? this->lastLutTileLength : this->lutTileLength;
            CopyInForCentroidsLUT(i, computeLutLength);
            LocalTensor<T> centroidslutLocal = select_out_que.DeQue<T>();
            Sub(querylutLocal[i * this->lutDimLength * this->lutTileLength],
                querylutLocal[i * this->lutDimLength * this->lutTileLength], centroidslutLocal,
                computeLutLength * this->lutDimLength);
            select_out_que.FreeTensor(centroidslutLocal);
        }
        PipeBarrier<PIPE_V>();
        // The last bit-plane has unit weight, so its 0xff LUT entry is the
        // sum of q-c for each group. Use it to subtract the unsigned-code
        // midpoint after all weighted bit planes have been accumulated.
        const int32_t firstRow = this->quantBits == 1 ? 0 : this->quantBits - 1;
        const int32_t rowStep = this->quantBits;
        for (int i = firstRow; i < this->lutLength; i += rowStep)
        {
            this->sumQuery += querylutLocal.GetValue(i * this->lutDimLength + this->lutDimLength - 1);
        }
        const T centerOffset = static_cast<T>((1 << this->quantBits) - 1) / static_cast<T>(2);
        this->sumQuery *=
            this->quantBits == 1 ? static_cast<T>(-1) / sqrt(static_cast<T>(this->dimLength)) : -centerOffset;
        PipeBarrier<PIPE_ALL>();
        in_querylut_que.EnQue(querylutLocal);  // 将q-c结果放入in_querylut_que
    }

    __aicore__ inline void CopyInForQueryLUT()
    {
        LocalTensor<T> querylutLocal = in_querylut_que.AllocTensor<T>();
        DataCopy(querylutLocal, querylut_gm_, this->lutLength * this->lutDimLength);
        in_querylut_que.EnQue(querylutLocal);
    }

    __aicore__ inline void CopyInForCentroidsLUT(int32_t progress, int32_t copyLength)
    {
        LocalTensor<T> centroidslutLocal = select_out_que.AllocTensor<T>();
        DataCopy(centroidslutLocal, cur_centroidslut_gm_[progress * this->lutDimLength * this->lutTileLength],
                 copyLength * this->lutDimLength);
        select_out_que.EnQue(centroidslutLocal);
    }

    __aicore__ inline void LookUpTableAndSum()
    {
        BuildAllBurstMasks();
        LocalTensor<T> querylutLocal = in_querylut_que.DeQue<T>();
        LocalTensor<int32_t> idxLocal = idx_calc_que.AllocTensor<int32_t>();
        CreateVecIndex(idxLocal, 0, this->lutLength);
        PipeBarrier<PIPE_V>();
        ShiftLeft(idxLocal, idxLocal, 8,
                  this->lutLength);  // 每行 LUT 为 2^8 个，因此每行的偏移值需要左移 8
        PipeBarrier<PIPE_V>();
        for (int32_t i = 0; i < this->codeTileNum; i++)
        {
            int32_t copyLength = this->codeTileLength;
            if (i == this->codeTileNum - 1)
            {
                copyLength = this->lastCodeTileLength;
            }
            if (!HasStoredMaskAny(i * this->codeTileLength, copyLength))
            {
                continue;
            }
            CopyInForCode(i, copyLength);
            SelectAndReduceSum(i, copyLength, querylutLocal, idxLocal);
        }
        PipeBarrier<PIPE_ALL>();
        in_querylut_que.FreeTensor(querylutLocal);
        idx_calc_que.FreeTensor(idxLocal);
    }

    __aicore__ inline void CopyInForCode(int32_t progress, int32_t copyLength)
    {
        LocalTensor<uint8_t> codesLocal = codes_in_que.AllocTensor<uint8_t>();

        uint8_t paddingBytes = RoundUp(this->lutLength * copyLength, 32) - this->lutLength * copyLength;
        DataCopyPadExtParams<uint8_t> padParams{true, 0, paddingBytes, 0};
        DataCopyExtParams copyParams1{1, (uint32_t)(this->lutLength * copyLength * sizeof(uint8_t)), 0, 0, 0};
        DataCopyPad(codesLocal, code_gm_[this->lutLength * progress * this->codeTileLength], copyParams1, padParams);
        codes_in_que.EnQue(codesLocal);
    }

    __aicore__ inline void SelectAndReduceSum(int32_t progress, int32_t copyLength, LocalTensor<T> vecsLocal,
                                              LocalTensor<int32_t> idxLocal)
    {
        LocalTensor<uint8_t> codesLocal = codes_in_que.DeQue<uint8_t>();
        LocalTensor<half> codesHalfLocal = codes_half_que.AllocTensor<half>();
        LocalTensor<int32_t> codesInt32Local = codes_int32_que.AllocTensor<int32_t>();
        uint32_t codeSize = this->lutLength * copyLength;
        Cast(codesHalfLocal, codesLocal, RoundMode::CAST_NONE, codeSize);
        PipeBarrier<PIPE_V>();
        Cast(codesInt32Local, codesHalfLocal, RoundMode::CAST_ROUND, codeSize);
        PipeBarrier<PIPE_V>();
        codes_in_que.FreeTensor(codesLocal);
        codes_half_que.FreeTensor(codesHalfLocal);
        uint32_t addNum = this->lutLength;
        int32_t addTileNum = (addNum + 63) / 64;
        uint8_t repeatStride = addNum / 8;
        for (int32_t k = 0; k < addTileNum; k++)
        {
            uint64_t maskLen = 64;
            if (k == addTileNum - 1)
            {
                maskLen = addNum % 64;
                if (maskLen == 0)
                {
                    maskLen = 64;
                }
            }
            for (int32_t i = 0; i < copyLength; i += 255)
            {
                int32_t len = copyLength - i;
                if (len > 255) len = 255;
                Add(codesInt32Local[i * this->lutLength + k * 64], idxLocal[k * 64],
                    codesInt32Local[i * this->lutLength + k * 64], maskLen, len,
                    {1, 1, 1, repeatStride, 0, repeatStride});
            }
        }
        PipeBarrier<PIPE_V>();
        ShiftLeft(codesInt32Local, codesInt32Local, 2,
                  codeSize);  // sizeof(float) = 2^2，因此字节偏移需要左移 2
        PipeBarrier<PIPE_V>();
        GatherReduceStore(progress, copyLength, vecsLocal, codesInt32Local);
    }

    __aicore__ inline void GatherReduceStore(int32_t progress, int32_t copyLength, LocalTensor<T> vecsLocal,
                                             LocalTensor<int32_t> codesInt32Local)
    {
        LocalTensor<T> selResultLocal = select_out_que.AllocTensor<T>();
        LocalTensor<T> ipResultLocal = ip_out_que.AllocTensor<T>();
        uint32_t codeSize = this->lutLength * copyLength;
        uint32_t addNum = this->lutLength;
        uint8_t repeatStride = addNum / 8;
        Gather(selResultLocal, vecsLocal, codesInt32Local.ReinterpretCast<uint32_t>(), (uint32_t)0, codeSize);
        PipeBarrier<PIPE_V>();

        codes_int32_que.FreeTensor(codesInt32Local);
        if (this->lutLength > 64)
        {
            LocalTensor<uint8_t> tmpLocal = codes_int32_que.AllocTensor<uint8_t>();
            uint32_t shape[] = {static_cast<uint32_t>(this->codeTileLength), static_cast<uint32_t>(this->lutLength)};
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(ipResultLocal, selResultLocal, tmpLocal,
                                                                          shape, true);
            PipeBarrier<PIPE_V>();
            codes_int32_que.FreeTensor(tmpLocal);
        }
        else
        {
            for (int32_t i = 0; i < copyLength; i += 255)
            {
                int32_t len = copyLength - i;
                if (len > 255) len = 255;
                WholeReduceSum<T>(ipResultLocal[i], selResultLocal[this->lutLength * i], this->lutLength, len, 1, 1,
                                  repeatStride);
            }
            PipeBarrier<PIPE_V>();
        }
        ip_out_que.EnQue(ipResultLocal);
        ipResultLocal = ip_out_que.DeQue<T>();
        DataCopyExtParams copyParams{1, (uint32_t)(copyLength * sizeof(T)), 0, 0, 0};
        DataCopyPad(result_gm_[progress * this->codeTileLength], ipResultLocal, copyParams);
        ip_out_que.FreeTensor(ipResultLocal);
        select_out_que.FreeTensor(selResultLocal);
    }

    __aicore__ inline void DistCompute()
    {
        LocalTensor<T> minResultLocal = min_result_que.AllocTensor<T>();
        LocalTensor<uint8_t> bitmapValidLocal = bitmap_valid_buf_.Get<uint8_t>();
        Duplicate(minResultLocal, this->reduceCmpInitValue, this->distTileLength * this->mask);
        this->minNum = 0;
        for (int32_t i = 0; i < this->distTileNum; i++)
        {
            int32_t copyLength = (i == this->distTileNum - 1) ? this->lastDistTileLength : this->distTileLength;
            bool anySelected = LoadBurstMaskValidity(i * this->distTileLength, copyLength, bitmapValidLocal);
            if (anySelected)
            {
                CopyInForMatResAndIndexL1(i, copyLength);  // 拷贝内积结果和L1因子
            }
            Compute(i, copyLength, minResultLocal, anySelected, bitmapValidLocal);
            CopyOutForDistRes(i, copyLength);
        }
        PipeBarrier<PIPE_ALL>();
        min_result_que.FreeTensor(minResultLocal);
    }

    __aicore__ inline void CopyInForMatResAndIndexL1(int32_t progress, int32_t copyLength)
    {
        LocalTensor<T> matResLocal = in_mat_res_que.AllocTensor<T>();
        LocalTensor<T> indexL1Local = in_indexl1_que.AllocTensor<T>();

        DataCopyExtParams copyParams{1, (uint32_t)(copyLength * sizeof(T)), 0, 0, 0};
        uint8_t paddingNum = (RoundUp(copyLength * sizeof(T), 32) - copyLength * sizeof(T)) / 4;
        DataCopyPadExtParams<T> padParams{true, 0, paddingNum, 0};

        DataCopyPad(matResLocal, result_gm_[progress * this->distTileLength], copyParams, padParams);
        DataCopyPad(indexL1Local, indexl1_gm_[progress * this->distTileLength], copyParams, padParams);
        in_mat_res_que.EnQue(matResLocal);
        in_indexl1_que.EnQue(indexL1Local);
    }

    __aicore__ inline void CopyInForIndexL2(int32_t progress, int32_t copyLength)
    {
        LocalTensor<T> indexL2Local = in_indexl2_que.AllocTensor<T>();
        DataCopyExtParams copyParams{1, (uint32_t)(copyLength * sizeof(T)), 0, 0, 0};
        uint8_t paddingNum = (RoundUp(copyLength * sizeof(T), 32) - copyLength * sizeof(T)) / 4;
        DataCopyPadExtParams<T> padParams{true, 0, paddingNum, 0};
        DataCopyPad(indexL2Local, indexl2_gm_[progress * this->distTileLength], copyParams, padParams);
        in_indexl2_que.EnQue(indexL2Local);
    }

    __aicore__ inline void Compute(int32_t progress, int32_t copyLength, LocalTensor<T> minResultLocal,
                                   bool anySelected, LocalTensor<uint8_t> bitmapValidLocal)
    {
        LocalTensor<T> distResultLocal = dist_result_que.AllocTensor<T>();
        if (!anySelected)
        {
            Duplicate(distResultLocal, this->reduceCmpInitValue, copyLength);
            ComputeMinResult(progress, minResultLocal);
            dist_result_que.EnQue(distResultLocal);
            return;
        }
        LocalTensor<T> ipResLocal = in_mat_res_que.DeQue<T>();
        LocalTensor<T> indexL1Local = in_indexl1_que.DeQue<T>();

        // dist l2: ||o - q||^2 = ||o - c||^2 + ||q - c||^2 - 2 <q - c, o - c>
        Muls(ipResLocal, ipResLocal, this->multiplier, copyLength);
        PipeBarrier<PIPE_V>();
        Adds(ipResLocal, ipResLocal, this->sumQuery, copyLength);
        PipeBarrier<PIPE_V>();
        Mul(ipResLocal, ipResLocal, indexL1Local, copyLength);  // 复用ipResLocal保存临时结果
        CopyInForIndexL2(progress, copyLength);
        PipeBarrier<PIPE_V>();
        LocalTensor<T> indexL2Local = in_indexl2_que.DeQue<T>();  // 拷贝L2距离
        Sub(distResultLocal, indexL2Local, ipResLocal, copyLength);
        PipeBarrier<PIPE_V>();
        Adds(distResultLocal, distResultLocal, cur_centroidsl2, copyLength);
        PipeBarrier<PIPE_V>();
        if (this->metric == METRIC_INNER_PRODUCT)
        {  // dist ip: - 2 <q, o> = ||o - q||^2 - ||q||^2 - ||o||^2
            PipeBarrier<PIPE_V>();
            Adds(distResultLocal, distResultLocal, this->cur_queryl2, copyLength);
            PipeBarrier<PIPE_V>();
            Muls(distResultLocal, distResultLocal, static_cast<float>(-0.5), copyLength);
            PipeBarrier<PIPE_V>();
        }
        ApplyBitmapFilter(copyLength, distResultLocal, bitmapValidLocal);

        int copyNum = copyLength / this->mask;
        int lastCodesLength = copyLength % this->mask;
        for (int32_t i = 0; i < copyNum; i += 255)
        {
            int32_t num = copyNum - i;
            if (num > 255) num = 255;
            Copy(minResultLocal[(progress % this->mask) * this->distTileLength + i * this->mask],
                 distResultLocal[i * this->mask], this->mask, num, {1, 1, 8, 8});
        }
        if (lastCodesLength != 0)
        {
            Copy(minResultLocal[(progress % this->mask) * this->distTileLength + (copyLength - lastCodesLength)],
                 distResultLocal[copyLength - lastCodesLength], lastCodesLength, 1, {1, 1, 8, 8});
        }

        ComputeMinResult(progress, minResultLocal);

        dist_result_que.EnQue(distResultLocal);  // 结果入队
        in_mat_res_que.FreeTensor(ipResLocal);
        in_indexl1_que.FreeTensor(indexL1Local);
        in_indexl2_que.FreeTensor(indexL2Local);
    }

    __aicore__ inline bool IsSelectedByFilter(int32_t localIdx)
    {
        bool selected = true;
        if (this->enablePrefixFilter)
        {
            int64_t id = ids_gm_.GetValue(localIdx);
            selected = PrefixContains(id);
        }
        else if (this->enableBitmapFilter)
        {
            int64_t id = ids_gm_.GetValue(localIdx);
            selected = false;
            if (id >= 0 && id < this->filterAux0)
            {
                uint8_t val = bitmap_gm_.GetValue(static_cast<uint64_t>(id) >> 3);
                selected = (val & (static_cast<uint8_t>(1U) << (static_cast<uint32_t>(id) & 7U))) != 0;
            }
        }
        else if (this->enableRangeFilter)
        {
            int64_t id = ids_gm_.GetValue(localIdx);
            selected = id >= this->filterAux0 && id < this->filterAux1;
        }
        return (this->filterNegate != 0) ? !selected : selected;
    }

    __aicore__ inline bool PrefixContains(int64_t id)
    {
        if (id < 0 || this->prefixSortedCount <= 0 || this->prefixBucketCount <= 0)
        {
            return false;
        }
        uint64_t prefix = static_cast<uint64_t>(id) >> static_cast<uint64_t>(this->prefixShift);
        if (prefix >= static_cast<uint64_t>(this->prefixBucketCount))
        {
            return false;
        }
        uint32_t begin = prefix_offsets_gm_.GetValue(prefix);
        uint32_t end = prefix_offsets_gm_.GetValue(prefix + 1);
        if (begin > end || static_cast<int64_t>(end) > this->prefixSortedCount)
        {
            return false;
        }
        for (uint32_t i = begin; i < end; ++i)
        {
            int64_t cur = prefix_sorted_gm_.GetValue(i);
            if (cur == id)
            {
                return true;
            }
            if (cur > id)
            {
                return false;
            }
        }
        return false;
    }

    __aicore__ inline void BuildAllBurstMasks()
    {
        if (!IsPrefilterEnabled())
        {
            return;
        }
        LocalTensor<uint64_t> burstMaskLocal = burst_mask_buf_.Get<uint64_t>();
        int32_t activeMaskNum = (static_cast<int32_t>(this->actualSizeVal) + this->mask - 1) / this->mask;
        for (int32_t burstIdx = 0; burstIdx < activeMaskNum; ++burstIdx)
        {
            int32_t start = burstIdx * this->mask;
            int32_t length = static_cast<int32_t>(this->actualSizeVal) - start;
            if (length > this->mask)
            {
                length = this->mask;
            }
            uint64_t maskValue = 0;
            for (int32_t lane = 0; lane < length; ++lane)
            {
                if (IsSelectedByFilter(start + lane))
                {
                    maskValue |= (static_cast<uint64_t>(1) << static_cast<uint32_t>(lane));
                }
            }
            burstMaskLocal.SetValue(burstIdx, maskValue);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams copyParams{1, (uint32_t)(activeMaskNum * sizeof(uint64_t)), 0, 0, 0};
        DataCopyPad(burst_mask_gm_, burstMaskLocal, copyParams);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline bool HasStoredMaskAny(int32_t start, int32_t length)
    {
        if (!IsPrefilterEnabled())
        {
            return true;
        }
        int32_t end = start + length;
        int32_t firstBurst = start / this->mask;
        int32_t lastBurst = (end - 1) / this->mask;
        for (int32_t burstIdx = firstBurst; burstIdx <= lastBurst; ++burstIdx)
        {
            uint64_t maskValue = burst_mask_gm_.GetValue(burstIdx);
            int32_t beginLane = (burstIdx == firstBurst) ? (start % this->mask) : 0;
            int32_t endLane = (burstIdx == lastBurst) ? ((end - 1) % this->mask + 1) : this->mask;
            for (int32_t lane = beginLane; lane < endLane; ++lane)
            {
                if ((maskValue & (static_cast<uint64_t>(1) << static_cast<uint32_t>(lane))) != 0)
                {
                    return true;
                }
            }
        }
        return false;
    }

    __aicore__ inline bool LoadBurstMaskValidity(int32_t start, int32_t length, LocalTensor<uint8_t> bitmapValidLocal)
    {
        if (!IsPrefilterEnabled())
        {
            return true;
        }
        bool anySelected = false;
        int32_t end = start + length;
        int32_t firstBurst = start / this->mask;
        int32_t lastBurst = (end - 1) / this->mask;
        int32_t localOffset = 0;
        for (int32_t burstIdx = firstBurst; burstIdx <= lastBurst; ++burstIdx)
        {
            uint64_t maskValue = burst_mask_gm_.GetValue(burstIdx);
            int32_t beginLane = (burstIdx == firstBurst) ? (start % this->mask) : 0;
            int32_t endLane = (burstIdx == lastBurst) ? ((end - 1) % this->mask + 1) : this->mask;
            for (int32_t lane = beginLane; lane < endLane; ++lane)
            {
                uint8_t selected =
                    ((maskValue & (static_cast<uint64_t>(1) << static_cast<uint32_t>(lane))) != 0) ? 1 : 0;
                bitmapValidLocal.SetValue(localOffset, selected);
                anySelected = anySelected || (selected != 0);
                ++localOffset;
            }
        }
        return anySelected;
    }

    __aicore__ inline void ApplyBitmapFilter(int32_t length, LocalTensor<T> distResultLocal,
                                             LocalTensor<uint8_t> bitmapValidLocal)
    {
        if (!IsPrefilterEnabled())
        {
            return;
        }
        for (int32_t i = 0; i < length; ++i)
        {
            if (bitmapValidLocal.GetValue(i) == 0)
            {
                distResultLocal.SetValue(i, this->reduceCmpInitValue);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline bool IsPrefilterEnabled()
    {
        return this->enableBitmapFilter || this->enablePrefixFilter || this->enableRangeFilter;
    }

    __aicore__ inline void ComputeMinResult(int32_t progress, LocalTensor<T> minResultLocal)
    {
        if (progress == this->distTileNum - 1)
        {
            int32_t minLength =
                (this->actualSizeVal - this->minNum * this->mask * this->distTileLength + this->mask - 1) / this->mask;
            PipeBarrier<PIPE_V>();
            for (int32_t i = 0; i < minLength; i += 255)
            {
                int32_t len = minLength - i;
                if (len > 255) len = 255;
                if (this->metric == METRIC_L2)
                {
                    WholeReduceMin(minResultLocal[i * 2], minResultLocal[i * this->mask], this->mask, len, 1, 1, 8);
                }
                else
                {
                    WholeReduceMax(minResultLocal[i * 2], minResultLocal[i * this->mask], this->mask, len, 1, 1, 8);
                }
            }
            min_result_que.EnQue(minResultLocal);
            PipeBarrier<PIPE_V>();
            CopyOutMin(progress, minLength);
        }
        else if ((progress + 1) % this->mask == 0)
        {  // 当progress为63时，才会进入，需要运行64次才会进行一次计算操作
            int32_t minLength = this->distTileLength;
            PipeBarrier<PIPE_V>();
            // minResultLocal现在有this->mask * this->distTileLength 个float元素，
            // WholeReduceMin执行的操作：每隔8个dataBlock（8*32B）迭代一次，计算出一个最小值，迭代this->tileLength次。
            // 每次迭代的元素个数是 64个float(8*32B=4B*64)，每次迭代的参与计算的元素个数为this->mask(64)。
            // 每64个数取一个最小值和其索引，得到this->tileLength个数和对应的索引
            for (int32_t i = 0; i < minLength; i += 255)
            {
                int32_t len = minLength - i;
                if (len > 255) len = 255;
                if (this->metric == METRIC_L2)
                {
                    WholeReduceMin(minResultLocal[i * 2], minResultLocal[i * this->mask], this->mask, len, 1, 1, 8);
                }
                else
                {
                    WholeReduceMax(minResultLocal[i * 2], minResultLocal[i * this->mask], this->mask, len, 1, 1, 8);
                }
            }
            min_result_que.EnQue(minResultLocal);
            PipeBarrier<PIPE_V>();
            CopyOutMin(progress, minLength);
            PipeBarrier<PIPE_ALL>();
            Duplicate(minResultLocal, this->reduceCmpInitValue, this->distTileLength * this->mask);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void CopyOutForDistRes(int32_t progress, int32_t copyLength)
    {
        LocalTensor<T> distResultLocal = dist_result_que.DeQue<T>();
        DataCopyExtParams copyParams{1, (uint32_t)(copyLength * sizeof(T)), 0, 0, 0};
        DataCopyPad(result_gm_[progress * this->distTileLength], distResultLocal, copyParams);
        dist_result_que.FreeTensor(distResultLocal);
    }

    __aicore__ inline void CopyOutMin(int32_t progress, int32_t minLength)
    {
        LocalTensor<T> minResultLocal = min_result_que.DeQue<T>();
        int32_t minOffset = (this->codeBlockLength + this->mask - 1) / this->mask;
        DataCopyExtParams copyParams{1, (uint32_t)(minLength * 2 * sizeof(T)), 0, 0, 0};
        DataCopyPad(min_res_gm_[this->minNum * this->distTileLength * 2], minResultLocal, copyParams);
        this->minNum = this->minNum + 1;
    }

   private:
    TQue<QuePosition::VECIN, 1> in_querylut_que;
    TQue<QuePosition::VECIN, 1> codes_in_que;
    TQue<QuePosition::VECIN, 1> select_out_que;
    TQue<QuePosition::VECCALC, 1> codes_half_que, codes_int32_que, idx_calc_que;
    TQue<QuePosition::VECOUT, 1> ip_out_que;
    TBuf<TPosition::VECCALC> burst_mask_buf_;
    TBuf<TPosition::VECCALC> bitmap_valid_buf_;

    TQue<QuePosition::VECIN, 1> in_mat_res_que, in_indexl1_que, in_indexl2_que;
    TQue<QuePosition::VECOUT, 1> dist_result_que, min_result_que;

    GlobalTensor<T> queryl2_gm_;
    GlobalTensor<T> querylut_gm_;
    GlobalTensor<T> cur_centroidslut_gm_;
    GlobalTensor<uint32_t> queryid_gm_;
    GlobalTensor<uint32_t> centroidsid_gm_;
    GlobalTensor<T> centroidsl2_gm_;

    GlobalTensor<uint8_t> code_gm_;
    GlobalTensor<uint64_t> offset_gm_;
    GlobalTensor<uint32_t> actual_size_gm_;

    GlobalTensor<T> indexl1_gm_;
    GlobalTensor<uint64_t> indexl1_offset_gm_;
    GlobalTensor<T> indexl2_gm_;
    GlobalTensor<uint64_t> indexl2_offset_gm_;

    GlobalTensor<int64_t> ids_ptr_gm_;
    GlobalTensor<int64_t> ids_gm_;
    GlobalTensor<int64_t> filter_attrs_gm_;
    GlobalTensor<uint8_t> bitmap_gm_;
    GlobalTensor<int64_t> prefix_payload_gm_;
    GlobalTensor<int64_t> prefix_sorted_gm_;
    GlobalTensor<uint32_t> prefix_offsets_gm_;
    GlobalTensor<uint64_t> burst_mask_gm_;

    GlobalTensor<T> result_gm_;
    GlobalTensor<T> min_res_gm_;
    GlobalTensor<uint16_t> flag_gm_;

    int32_t blockIdx;
    __gm__ T *queryl2Base_ = nullptr;
    __gm__ T *querylutBase_ = nullptr;
    __gm__ T *centroidslutBase_ = nullptr;
    __gm__ uint8_t *baseRaw_ = nullptr;
    __gm__ uint8_t *indexl1Raw_ = nullptr;
    __gm__ uint8_t *indexl2Raw_ = nullptr;
    __gm__ T *resultBase_ = nullptr;
    __gm__ T *minResultBase_ = nullptr;
    __gm__ uint16_t *flagBase_ = nullptr;
    bool phaseARegistered_ = false;
    uint32_t actualSizeVal;
    int32_t lutLength;
    int32_t lutDimLength;

    int32_t lutTileLength;
    int32_t lutTileNum;
    int32_t lastLutTileLength;

    int32_t codeTileNum;
    int32_t codeTileLength;
    int32_t lastCodeTileLength;

    int32_t distTileNum;
    int32_t distTileLength;
    int32_t lastDistTileLength;

    int32_t dimLength;
    int32_t codeBlockLength;
    int32_t minNum;

    int32_t metric;
    int32_t quantBits;
    int64_t filterMode = 0;
    int64_t filterAux0 = 0;
    int64_t filterAux1 = 0;
    int64_t filterNegate = 0;
    bool enableBitmapFilter = false;
    bool enablePrefixFilter = false;
    bool enableRangeFilter = false;
    int64_t prefixSortedCount = 0;
    int64_t prefixShift = 0;
    int64_t prefixBucketCount = 0;
    int32_t burstMaskNum = 0;

    int32_t mask = 64;
    int32_t maskNum;
    float32_t oneFloat = 1.0;
    float32_t zeroFloat = 0.0;
    float32_t reduceCmpInitValue = 0.0;
    T cur_centroidsl2;
    T cur_queryl2;
    T multiplier = 0.0;
    T sumQuery = 0.0;
};

}  // namespace kernels

extern "C" __global__ __aicore__ void distance_ivf_rabitq_l2_fp32(
    GM_ADDR queryl2, GM_ADDR querylut, GM_ADDR centroidslut, GM_ADDR queryid, GM_ADDR centroidsid, GM_ADDR centroidsl2,
    GM_ADDR base, GM_ADDR offset, GM_ADDR actual_size, GM_ADDR indexl2, GM_ADDR indexl1, GM_ADDR indexl2offset,
    GM_ADDR indexl1offset, GM_ADDR ids, GM_ADDR filter_attrs, GM_ADDR result, GM_ADDR min_result, GM_ADDR flag,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    GM_ADDR usrWorkspace = GetUserWorkspace(workspace);
    TPipe pipe;
    kernels::DistanceIVFRabitqL2FP32<float32_t> op(&pipe);
    op.Init(queryl2, querylut, centroidslut, queryid, centroidsid, centroidsl2, base, offset, actual_size, indexl2,
            indexl1, indexl2offset, indexl1offset, ids, filter_attrs, result, min_result, flag, usrWorkspace,
            &tiling_data);
    op.Process();
}
