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

import os
import argparse

import common as utils
from common import OpJsonGenerator

_CODE_NUM = 16384 * 2
_CODE_NUM_FLAT = 16384 * 16
_SCAN_BIT = 8
_LUT_NUM = 2**_SCAN_BIT
_METRIC_IDS = {"L2": 0, "IP": 1}


def arg_parse():
    """
    Parse arguements to the operator model
    """

    parser = argparse.ArgumentParser(description="Generate IVFRaBitQ offline operator models")
    utils.op_common_parse(parser, "--cores", 'core_num', 40, int, "Core number, 40 by default")
    utils.op_common_parse(parser, "-d", "dim", 128, int, "Number of Feature dimension")
    utils.op_common_parse(parser, "-c", "coarse_centroid_num", 16384, int, "Number of coarse centroid")
    utils.op_common_parse(parser, "-p", "process_id", 0, int, "Number of process_id")
    utils.op_common_parse(parser, "-pool", "pool_size", 10, int, "Number of pool_size")
    utils.op_common_parse(
        parser, "-t", 'npu_type', "910B4", str, "NPU type, e.g. 910B4, 910_9392, or Ascend950PR. 910B4 by default"
    )
    utils.op_common_parse(parser, "-m", 'metric_type', "L2", str, "Metric: L2 (default) or IP")
    utils.op_common_parse(parser, "--quant-bits", 'quant_bits', 1, int, "RaBitQ bits per dimension: 1, 2, or 4")
    return parser.parse_args()


def metric_model(generator, metric, model_name):
    generator.add_attr("metric_type", "required", "int", _METRIC_IDS[metric])
    model = generator.generate_obj()
    # ATC's default OM name includes tensor shapes but omits operator attributes.
    model["name"] = f"{model_name}_{metric.lower()}"
    return model


def generate_distance_rabitq_l2_fp32_json(core_num, list_num, dim, metric, quant_bits, file_path):
    search_batch_sizes = utils.rabitq_search_batch_sizes()
    dist_rabitq_l2_obj = []
    burst_len = 64
    for query_num in search_batch_sizes:
        generator = OpJsonGenerator("DistanceIVFRabitqL2FP32")
        generator.add_input("ND", [query_num], "float32")
        code_bytes = dim * quant_bits // _SCAN_BIT
        generator.add_input("ND", [query_num * code_bytes, _LUT_NUM], "float32")
        generator.add_input("ND", [list_num * code_bytes, _LUT_NUM], "float32")
        generator.add_input("ND", [core_num], "uint32")
        generator.add_input("ND", [core_num], "uint32")
        generator.add_input("ND", [core_num], "float32")
        generator.add_input("ND", [_CODE_NUM, code_bytes], "uint8")
        generator.add_input("ND", [core_num], "uint64")
        generator.add_input("ND", [core_num], "uint32")
        generator.add_input("ND", [_CODE_NUM], "float32")
        generator.add_input("ND", [_CODE_NUM], "float32")
        generator.add_input("ND", [core_num], "uint64")
        generator.add_input("ND", [core_num], "uint64")
        generator.add_input("ND", [core_num], "int64")
        generator.add_input("ND", [5], "int64")
        generator.add_output("ND", [core_num, _CODE_NUM], "float32")
        generator.add_output("ND", [core_num, (_CODE_NUM + burst_len - 1) // burst_len * 2], "float32")
        generator.add_output("ND", [core_num, 32], "uint16")
        generator.add_attr("quant_bits", "required", "int", quant_bits)
        name = f"distance_rabitq_cube_core_k{core_num}_d{dim}_n{list_num}_b{quant_bits}_q{query_num}"
        dist_rabitq_l2_obj.append(metric_model(generator, metric, name))

    schedule_cap = 16384
    for query_num in search_batch_sizes:
        generator = OpJsonGenerator("DistanceIVFRabitqL2FP32")
        generator.add_input("ND", [query_num], "float32")
        code_bytes = dim * quant_bits // _SCAN_BIT
        generator.add_input("ND", [query_num * code_bytes, _LUT_NUM], "float32")
        generator.add_input("ND", [list_num * code_bytes, _LUT_NUM], "float32")
        generator.add_input("ND", [schedule_cap], "uint32")
        generator.add_input("ND", [schedule_cap], "uint32")
        generator.add_input("ND", [schedule_cap], "float32")
        generator.add_input("ND", [_CODE_NUM, code_bytes], "uint8")
        generator.add_input("ND", [schedule_cap], "uint64")
        generator.add_input("ND", [schedule_cap], "uint32")
        generator.add_input("ND", [_CODE_NUM], "float32")
        generator.add_input("ND", [_CODE_NUM], "float32")
        generator.add_input("ND", [schedule_cap], "uint64")
        generator.add_input("ND", [schedule_cap], "uint64")
        generator.add_input("ND", [schedule_cap], "int64")
        generator.add_input("ND", [8], "int64")
        generator.add_output("ND", [schedule_cap, _CODE_NUM], "float32")
        generator.add_output("ND", [schedule_cap, (_CODE_NUM + burst_len - 1) // burst_len * 2], "float32")
        generator.add_output("ND", [schedule_cap, 32], "uint16")
        generator.add_attr("quant_bits", "required", "int", quant_bits)
        name = f"distance_rabitq_cube_schedule_k{schedule_cap}_d{dim}_n{list_num}_b{quant_bits}_q{query_num}"
        dist_rabitq_l2_obj.append(metric_model(generator, metric, name))

    utils.generate_op_config(dist_rabitq_l2_obj, file_path)


def generate_distance_rabitq_l2_fp32_simt_json(core_num, list_num, dim, metric, file_path, quant_bits=1):
    search_batch_sizes = utils.rabitq_search_batch_sizes()
    dist_rabitq_l2_simt_obj = []
    code_bytes = dim * quant_bits // _SCAN_BIT
    burst_len = 64
    for query_num in search_batch_sizes:
        generator = OpJsonGenerator("DistanceIVFRabitqL2FP32Simt")
        generator.add_input("ND", [query_num], "float32")
        generator.add_input("ND", [query_num * code_bytes, _LUT_NUM], "float32")
        generator.add_input("ND", [list_num * code_bytes, _LUT_NUM], "float32")
        generator.add_input("ND", [core_num], "uint32")
        generator.add_input("ND", [core_num], "uint32")
        generator.add_input("ND", [core_num], "float32")
        generator.add_input("ND", [_CODE_NUM, code_bytes], "uint8")
        generator.add_input("ND", [core_num], "uint64")
        generator.add_input("ND", [core_num], "uint32")
        generator.add_input("ND", [_CODE_NUM], "float32")
        generator.add_input("ND", [_CODE_NUM], "float32")
        generator.add_input("ND", [core_num], "uint64")
        generator.add_input("ND", [core_num], "uint64")
        generator.add_input("ND", [core_num], "int64")
        generator.add_input("ND", [5], "int64")
        generator.add_output("ND", [core_num, _CODE_NUM], "float32")
        generator.add_output("ND", [core_num, (_CODE_NUM + burst_len - 1) // burst_len * 2], "float32")
        generator.add_output("ND", [core_num, 32], "uint16")
        if quant_bits != 1:
            generator.add_attr("quant_bits", "optional", "int", quant_bits)
        name = f"distance_rabitq_simt_core_k{core_num}_d{dim}_n{list_num}_b{quant_bits}_q{query_num}"
        dist_rabitq_l2_simt_obj.append(metric_model(generator, metric, name))

    utils.generate_op_config(dist_rabitq_l2_simt_obj, file_path)


def generate_910b_index_code_and_precompute_json(dim, metric, quant_bits, file_path):
    generator = OpJsonGenerator("IndexCodeAndPrecompute")
    generator.add_input("ND", [1], "int32")
    generator.add_input("ND", [_CODE_NUM, dim], "float32")
    generator.add_input("ND", [_CODE_NUM], "float32")
    generator.add_input("ND", [1, dim], "float32")
    generator.add_input("ND", [1], "float32")
    generator.add_output("ND", [_CODE_NUM, dim * quant_bits // 8], "uint8")
    generator.add_output("ND", [_CODE_NUM], "float32")
    generator.add_output("ND", [_CODE_NUM], "float32")
    generator.add_attr("quant_bits", "required", "int", quant_bits)
    name = f"index_code_and_precompute_d{dim}_b{quant_bits}"
    utils.generate_op_config([metric_model(generator, metric, name)], file_path)


def generate_910b_matmul_at_fp32_json(list_num, dim, quant_bits, file_path):
    search_batch_sizes = utils.rabitq_search_batch_sizes()
    matmul_at_fp32_obj = []
    for query_num in search_batch_sizes:
        generator = OpJsonGenerator("MatmulAtFP32")
        generator.add_input("ND", [query_num * dim // _SCAN_BIT, _SCAN_BIT], "float32")
        generator.add_input("ND", [_SCAN_BIT, _LUT_NUM * quant_bits], "float32")
        generator.add_output("ND", [query_num * dim // _SCAN_BIT, _LUT_NUM * quant_bits], "float32")
        matmul_at_fp32_obj.append(generator.generate_obj())

    generator = OpJsonGenerator("MatmulAtFP32")
    generator.add_input("ND", [list_num * dim // _SCAN_BIT, _SCAN_BIT], "float32")
    generator.add_input("ND", [_SCAN_BIT, _LUT_NUM * quant_bits], "float32")
    generator.add_output("ND", [list_num * dim // _SCAN_BIT, _LUT_NUM * quant_bits], "float32")
    matmul_at_fp32_obj.append(generator.generate_obj())

    utils.generate_op_config(matmul_at_fp32_obj, file_path)


def generate_910b_rotate_and_l2_at_fp32_json(list_num, dim, file_path):
    # write dist_compute_flat_mins json
    rotate_and_l2_at_fp32_obj = []
    generator = OpJsonGenerator("RotateAndL2AtFP32")
    generator.add_input("ND", [list_num, dim], "float32")
    generator.add_input("ND", [1], "int32")
    generator.add_input("ND", [dim, dim], "float32")
    generator.add_output("ND", [list_num, dim], "float32")
    generator.add_output("ND", [list_num], "float32")
    rotate_and_l2_at_fp32_obj.append(generator.generate_obj())

    generator = OpJsonGenerator("RotateAndL2AtFP32")
    generator.add_input("ND", [_CODE_NUM, dim], "float32")
    generator.add_input("ND", [1], "int32")
    generator.add_input("ND", [dim, dim], "float32")
    generator.add_output("ND", [_CODE_NUM, dim], "float32")
    generator.add_output("ND", [_CODE_NUM], "float32")
    rotate_and_l2_at_fp32_obj.append(generator.generate_obj())

    search_batch_sizes = utils.rabitq_search_batch_sizes()
    for query_num in search_batch_sizes:
        generator = OpJsonGenerator("RotateAndL2AtFP32")
        generator.add_input("ND", [query_num, dim], "float32")
        generator.add_input("ND", [1], "int32")
        generator.add_input("ND", [dim, dim], "float32")
        generator.add_output("ND", [query_num, dim], "float32")
        generator.add_output("ND", [query_num], "float32")
        rotate_and_l2_at_fp32_obj.append(generator.generate_obj())

    utils.generate_op_config(rotate_and_l2_at_fp32_obj, file_path)


def generate_distance_flat_l2_mins_at_fp32_json(core_num, code_num, dim, file_path):
    # write dist_compute_flat_mins json
    search_batch_sizes = utils.rabitq_search_batch_sizes()
    dist_flat_mins_obj = []
    for query_num in search_batch_sizes:
        generator = OpJsonGenerator("DistanceFlatL2MinsAtFP32")
        generator.add_input("ND", [query_num, dim], "float32")
        generator.add_input("ND", [code_num, dim], "float32")
        generator.add_input("ND", [code_num], "float32")
        generator.add_output("ND", [query_num, code_num], "float32")
        generator.add_output("ND", [query_num, code_num // 64 * 2], "float32")
        generator.add_output("ND", [core_num, 16], "uint16")
        dist_flat_mins_obj.append(generator.generate_obj())
    utils.generate_op_config(dist_flat_mins_obj, file_path)


def generate_910b_flat_ip_fp32_json(core_num, dim, file_path):
    # write dist_compute_flat_mins json
    dist_flat_ip_obj = []
    burst_len = 64
    generator = OpJsonGenerator("DistanceIVFFlatIpFP32")
    generator.add_input("ND", [1, dim], "float32")
    generator.add_input("ND", [_CODE_NUM_FLAT, dim], "float32")
    generator.add_input("ND", [core_num], "uint64")
    generator.add_input("ND", [core_num], "uint32")
    generator.add_output("ND", [core_num, _CODE_NUM_FLAT], "float32")
    generator.add_output("ND", [core_num, (_CODE_NUM_FLAT + burst_len - 1) // burst_len * 2], "float32")
    generator.add_output("ND", [core_num, 16], "uint16")
    dist_flat_ip_obj.append(generator.generate_obj())
    utils.generate_op_config(dist_flat_ip_obj, file_path)


def generate_rabitq_offline_model():
    utils.set_env()
    args = arg_parse()
    dim = args.dim
    metric = args.metric_type.upper()
    if metric not in _METRIC_IDS:
        raise ValueError(f"not support metric: {metric}, metric should be L2 or IP")
    quant_bits = args.quant_bits
    if quant_bits not in {1, 2, 4}:
        raise ValueError("quant_bits must be 1, 2, or 4")
    if quant_bits == 2 and dim > 512:
        raise ValueError("2-bit RaBitQ POC supports dimensions up to 512 (query LUT UB limit)")
    if quant_bits == 4 and dim > 256:
        raise ValueError("4-bit RaBitQ POC supports dimensions up to 256 (query LUT UB limit)")
    process_id = args.process_id
    soc_version = utils.get_soc_version_from_npu_type(args.npu_type)
    core_num = utils.get_core_num_by_npu_type(args.core_num, args.npu_type)
    work_dir = "."
    valid_centroid_num = {1024, 2048, 4096, 8192, 10048, 16384, 32768}
    utils.check_param_range(args.coarse_centroid_num, valid_centroid_num, "coarse_centroid_num")
    config_path = utils.get_config_path(work_dir)
    valid_dims = {64, 128, 256, 384, 512, 768, 1024}
    if dim not in valid_dims:
        raise ValueError(f"not support dim: {dim}, dim should be in {sorted(valid_dims)}")

    op_name_ = f"rotate_and_l2_at_fp32_op_pid{process_id}"
    file_path_ = os.path.join(config_path, f"{op_name_}.json")
    generate_910b_rotate_and_l2_at_fp32_json(args.coarse_centroid_num, dim, file_path_)
    utils.atc_model(op_name_, soc_version)

    if args.npu_type in {'Ascend950PR', 'Ascend950'}:
        op_name_ = f"distance_rabitq_l2_fp32_simt_{metric.lower()}_op_pid{process_id}"
        file_path_ = os.path.join(config_path, f"{op_name_}.json")
        generate_distance_rabitq_l2_fp32_simt_json(
            core_num, args.coarse_centroid_num, dim, metric, file_path_, quant_bits
        )
        utils.atc_model(op_name_, soc_version)
    else:
        op_name_ = f"distance_rabitq_l2_fp32_{metric.lower()}_op_pid{process_id}"
        file_path_ = os.path.join(config_path, f"{op_name_}.json")
        generate_distance_rabitq_l2_fp32_json(core_num, args.coarse_centroid_num, dim, metric, quant_bits, file_path_)
        utils.atc_model(op_name_, soc_version)

    op_name_ = f"index_code_and_precompute_{metric.lower()}_op_pid{process_id}"
    file_path_ = os.path.join(config_path, f"{op_name_}.json")
    generate_910b_index_code_and_precompute_json(dim, metric, quant_bits, file_path_)
    utils.atc_model(op_name_, soc_version)

    op_name_ = f"matmul_at_fp32_op_pid{process_id}"
    file_path_ = os.path.join(config_path, f"{op_name_}.json")
    generate_910b_matmul_at_fp32_json(args.coarse_centroid_num, dim, quant_bits, file_path_)
    utils.atc_model(op_name_, soc_version)

    op_name_ = f"flat_l2_mins_at_fp32_op_pid{process_id}"
    file_path_ = os.path.join(config_path, f"{op_name_}.json")
    generate_distance_flat_l2_mins_at_fp32_json(core_num, args.coarse_centroid_num, dim, file_path_)
    utils.atc_model(op_name_, soc_version)

    op_name_ = f"distance_flat_ip_fp32_op_pid{process_id}"
    file_path_ = os.path.join(config_path, f"{op_name_}.json")
    generate_910b_flat_ip_fp32_json(core_num, dim, file_path_)
    utils.atc_model(op_name_, soc_version)


if __name__ == "__main__":
    generate_rabitq_offline_model()
