#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------
This file is part of the IndexSDK project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

IndexSDK is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

# TIK tensors and scalars are initialized in the kernel construction phases.
# pylint: disable=attribute-defined-outside-init

from te import tik
import tbe.common.platform as tbe_platform

# The full package may replace corr_compute.py with the IVFSP implementation.
from mxIndex_impl.ivfsqt_corr_compute_base import CorrCompute


class IvfsqtCorrCompute(CorrCompute):
    def set_tik_instance(self):
        super().set_tik_instance()
        soc = tbe_platform.get_soc_spec("SHORT_SOC_VERSION")
        self.use_column_tiles = soc in ("Ascend910B", "Ascend910_93") and self.dim == 256

    def cal_num_each_core(self):
        if not self.use_column_tiles:
            super().cal_num_each_core()
            return
        # The AIC and AIV must independently read the row count from immutable GM.
        actual_num = self.tik_instance.Scalar(dtype="uint32", name="actual_code_num", init_value=0)
        actual_num.set_as(self.input_actual_num_gm.reinterpret_cast_to("uint32")[0])
        self.seg_num = actual_num // 16

    def corr_compute_each_core(self):
        if not self.use_column_tiles:
            super().corr_compute_each_core()
            return
        # Two N tiles fit L0C while preserving the original K accumulation order.
        with self.tik_instance.for_range(0, 2) as column_tile:
            self.corr_compute_column_tile(column_tile * 128)

    def corr_compute_column_tile(self, column_offset):
        result_l0c = self.tik_instance.Tensor(
            "float32", (128 // 16, self.dim, 16), name="result_l0c", scope=tik.scope_cbuf_out
        )
        seg_loops = self.seg_num // self.seg_each_loop

        # The first K tile initializes L0C; later tiles accumulate into the same matrix.
        with self.tik_instance.new_stmt_scope():
            self.multiply_column_tile(result_l0c, column_offset, 0, initialize=True)

        with self.tik_instance.for_range(1, seg_loops) as seg_loop_i:
            self.multiply_column_tile(result_l0c, column_offset, seg_loop_i * self.seg_each_loop, initialize=False)

        self.store_result_tile(result_l0c, column_offset, 128 // self.dim_each_loop, threads=1)

    def multiply_column_tile(self, result_l0c, column_offset, start_segment, initialize):
        code_l1 = self.load_code_block(start_segment)
        code_b = self.tik_instance.Tensor("float16", (self.seg_each_loop, 128, 16), name="code_b", scope=tik.scope_cbuf)
        self.tik_instance.data_move(
            code_b,
            self.input_code_gm[0, start_segment, column_offset, 0],
            0,
            self.seg_each_loop,
            128,
            self.dim - 128,
            0,
        )
        self.tik_instance.matmul(
            result_l0c, code_l1, code_b, self.dim, self.seg_each_loop * 16, 128, init_l1out=initialize
        )


def ivfsqt_corr_compute(
    input_code, input_actual_num, output_corr_result, output_flag, kernel_name="ivfsqt_corr_compute"
):
    return IvfsqtCorrCompute(
        input_code, input_actual_num, output_corr_result, output_flag, kernel_name
    ).get_tik_instance()
