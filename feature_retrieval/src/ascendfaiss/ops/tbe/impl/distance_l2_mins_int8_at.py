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

from te import tik
import numpy as np
from mxIndex_impl.distance_flat_l2_mins_at import DistanceFlatL2MinsAt

np.random.seed(1234)


class DistanceL2MinsInt8At(DistanceFlatL2MinsAt):
    cube_dtype = "int8"
    accumulator_dtype = "int32"
    elements_per_block = 32

    # The INT8 operator has a different default kernel name from its base class.
    # pylint: disable-next=useless-parent-delegation
    def __init__(
        self,
        input_queries,
        input_code,
        input_queries_norm,
        input_code_norm,
        output_distances,
        output_mins,
        output_flag,
        kernel_name="distance_l2_mins_int8_at",
    ):
        super().__init__(
            input_queries,
            input_code,
            input_queries_norm,
            input_code_norm,
            output_distances,
            output_mins,
            output_flag,
            kernel_name,
        )

    def combine_query_norms(self, query_norm_l1, code_norm_l1, query_offset, code_offset, loop_ub, inner_product_l0c):
        query_norm_ub = self.tik_instance.Tensor(
            "int32", (self.query_sub_loop // 16, 16), name="query_norm_ub", scope=tik.scope_ubuf
        )
        # mov query norm to UB
        self.tik_instance.data_move(
            query_norm_ub,
            query_norm_l1[query_offset + loop_ub * self.query_sub_loop],
            0,
            1,
            self.query_sub_loop // 8,
            0,
            0,
        )

        add_ub_fp = self.tik_instance.Tensor(
            "float32", (self.query_sub_loop // 16, self.code_each_loop, 16), name="add_ub_fp", scope=tik.scope_ubuf
        )

        inner_product_ub_fp = self.tik_instance.Tensor(
            "float32",
            (self.query_sub_loop // 16, self.code_each_loop, 16),
            name="inner_product_ub_fp",
            scope=tik.scope_ubuf,
        )

        # conv add_ub and inner_product_ub from int32 to fp32
        vconv_repeats_int2fp = self.query_sub_loop * self.code_each_loop // self.fp32_mask
        with self.tik_instance.new_stmt_scope():
            add_ub = self.tik_instance.Tensor(
                "int32", (self.query_sub_loop // 16, self.code_each_loop, 16), name="add_ub", scope=tik.scope_ubuf
            )
            self.tik_instance.data_move(
                add_ub,
                code_norm_l1[code_offset // self.code_each_loop, 0, 0, 0],
                0,
                1,
                self.code_each_loop * self.query_sub_loop // 8,
                0,
                0,
            )

            for i in range(self.query_sub_loop // 16):
                for j in range(self.code_each_loop // self.max_repeats):
                    self.tik_instance.vadd(
                        16,
                        add_ub[i, j * self.max_repeats, 0],
                        add_ub[i, j * self.max_repeats, 0],
                        query_norm_ub[i, 0],
                        self.max_repeats,
                        1,
                        1,
                        1,
                        2,
                        2,
                        0,
                    )

            self.tik_instance.vconv(self.fp32_mask, "none", add_ub_fp, add_ub, vconv_repeats_int2fp, 1, 1, 8, 8)

        with self.tik_instance.new_stmt_scope():
            # mov xy from L0-C to UB
            inner_product_ub = self.tik_instance.Tensor(
                "int32",
                (self.query_sub_loop // 16, self.code_each_loop, 16),
                name="inner_product_ub",
                scope=tik.scope_ubuf,
            )
            self.tik_instance.data_move(
                inner_product_ub, inner_product_l0c, 0, 1, self.query_sub_loop * self.code_each_loop // 256, 0, 0
            )

            self.tik_instance.vconv(
                self.fp32_mask, "none", inner_product_ub_fp, inner_product_ub, vconv_repeats_int2fp, 1, 1, 8, 8
            )

        vapxy_repeats = self.query_sub_loop * self.code_each_loop // self.fp32_mask
        self.tik_instance.vaxpy(self.fp32_mask, add_ub_fp, inner_product_ub_fp, self.coeff, vapxy_repeats, 1, 1, 8, 8)

        # /65536 for int32 to float32 to float16
        vmuls_repeat = self.query_sub_loop * self.code_each_loop // self.fp32_mask
        fp16_coeff = self.tik_instance.Scalar("float32", name="fp16_coeff", init_value=1.0 / 65536)
        self.tik_instance.vmuls(self.fp32_mask, add_ub_fp, add_ub_fp, fp16_coeff, vmuls_repeat, 1, 1, 8, 8)

        return add_ub_fp


def distance_l2_mins_int8_at(
    input_queries,
    input_code,
    input_queries_norm,
    input_code_norm,
    output_distances,
    output_mins,
    output_flag,
    kernel_name="distance_l2_mins_int8_at",
):
    """
    calculating distance

    Parameters
    ----------
    input_queries : dict
        shape and dtype of query vector
    input_code : dict
        shape and dtype of coarse code
    input_queries_norm : dict
        shape and dtype of L2 distance of query vector
    input_code_norm : dict
        shape and dtype of precomputed L2 distance of coarse code
    output_distances : dict
        shape and dtype of distances, should be same dtype as input_queries
    output_mins : dict
        shape and dtype of min distances
    output_flag : dict
        shape and dtype of flag, only the 1th and 17th is valid
    kernel_name : str
        kernel name, default value is "distance_int8_l2_mins_at"

    Returns
    -------
    None
    """
    distance_int8 = DistanceL2MinsInt8At(
        input_queries,
        input_code,
        input_queries_norm,
        input_code_norm,
        output_distances,
        output_mins,
        output_flag,
        kernel_name,
    )
    tik_instance = distance_int8.get_tik_instance()
    return tik_instance
