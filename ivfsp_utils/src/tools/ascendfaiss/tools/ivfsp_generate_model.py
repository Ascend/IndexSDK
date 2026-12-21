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

# fmt: off
# pylint: disable=duplicate-code
import os
import argparse
from multiprocessing import Pool

import common as utils


def add_flag_core_num_attr(op_config, core_num):
    if core_num == 8:
        return
    if core_num not in (40, 48):
        raise ValueError("unsupported IVFSP flag core count: {}".format(core_num))
    op_config[0]["attr"] = [{
        "name": "flag_core_num",
        "param_type": "optional",
        "type": "int",
        "value": core_num,
    }]


def check_param_range(param, valid_params, param_name):
    if param not in valid_params:
        raise ValueError("not support {0}: {1}, should be in {2}".format(param_name, param, valid_params))


def check_param_multiple(param, param_name):
    if param % 16 != 0:
        raise ValueError("not support {0}: {1}, should be a multiple of 16.".format(param_name, param))


def check_param_not_greater_than(param, compared, param_name):
    if param > compared:
        raise ValueError("not support {0}: {1}, should be <= {2}".format
                        (param_name, param, compared))


def check_pool_size(pool_size):
    if pool_size > 32 or pool_size < 1:
        raise ValueError("input variable pool_size {0}, should be in range[1, 32]".format(pool_size))


def arg_parse():
    """
    Parse arguements to the operator model
    """
    parser = argparse.ArgumentParser(
        description='generate aicore operator model')

    parser.add_argument("--cores",
                        dest='core_num',
                        default=None,
                        type=int,
                        help="Optional core count must match the NPU selected by -t")

    parser.add_argument("-t",
                        dest='npu_type',
                        default="310P",
                        type=utils.parse_ivfsp_npu_type,
                        help="NPU type, 310P (default) / 910B1-4 / 910_{NPU Name} / A3 (910_9382)")

    parser.add_argument("-d",
                        dest='dim',
                        default=256,
                        type=int,
                        required=True,
                        help="Feature dimension")
    parser.add_argument("-nonzero_num",
                        dest='low_dim',
                        default=32,
                        type=int,
                        required=True,
                        help="Non-zero dimension after dimension reduction")
    parser.add_argument("-nlist",
                        dest='k',
                        default=1024,
                        type=int,
                        required=True,
                        help="centroids number")

    parser.add_argument("-p",
                        dest='process_id',
                        default=0,
                        type=int,
                        help="Number of process_id")

    parser.add_argument("-handle_batch",
                        dest='handle_batch',
                        default=32,
                        type=int,
                        required=True,
                        help="nprobe handle batch.")

    parser.add_argument("-code_num",
                        dest='code_num',
                        default=32768,
                        type=int,
                        required=True,
                        help="feature code search list size.")

    parser.add_argument("--train-code-num",
                        dest='train_code_num',
                        default=None,
                        type=int,
                        help="feature count per bucket used by codebook training; defaults to code_num")

    parser.add_argument("--pool",
                        dest="pool_size",
                        default=16,
                        type=int,
                        help="Number of pool_size")

    return parser.parse_args()


def generate_distance_compute_qc_json(core_num, query_num, dim, low_dim, k, zregion_height, file_path,
                                      raw_layout=False):
    coarse_shape = [low_dim * k, dim] if raw_layout else [low_dim * k // zregion_height,
                                                          dim // 16, zregion_height, 16]
    generate_qc_config(core_num, query_num, dim, k, coarse_shape, "float16" if raw_layout else "float32", file_path)


def generate_qc_config(core_num, query_num, dim, k, coarse_shape, precomputed_type, file_path):
    dist_compute_sp_mins_obj = [{
        "op":
            "DistanceComputeQC",
        "input_desc": [{
            "format": "ND",
            "shape": [query_num, dim],
            "type": "float16"
        }, {
            "format": "ND",
            "shape": coarse_shape,
            "type": "float16"
        }, {
            "format": "ND",
            "shape": [k],
            "type": precomputed_type
        }],
        "output_desc": [{
            "format": "ND",
            "shape": [query_num, k],
            "type": "float16"
        }, {
            "format": "ND",
            "shape": [core_num, 16],
            "type": "uint16"
        }]
    }]

    add_flag_core_num_attr(dist_compute_sp_mins_obj, core_num)
    utils.generate_op_config(dist_compute_sp_mins_obj, file_path)


def generate_distance_compute_qcip_json(query_num, dim, low_dim, k, file_path):
    op_config = [{
        "op": "DistanceComputeQCIP",
        "input_desc": [{
            "format": "ND", "shape": [query_num, dim], "type": "float16"
        }, {
            "format": "ND", "shape": [low_dim * k, dim], "type": "float16"
        }],
        "output_desc": [{
            "format": "ND", "shape": [query_num, low_dim * k], "type": "float16"
        }]
    }]
    utils.generate_op_config(op_config, file_path)


def generate_distance_compute_qcip_reduce_json(core_num, query_num, low_dim, k, file_path):
    op_config = [{
        "op": "DistanceComputeQCIPReduce",
        "input_desc": [{
            "format": "ND", "shape": [query_num, low_dim * k], "type": "float16"
        }, {
            "format": "ND", "shape": [k], "type": "float16"
        }],
        "output_desc": [{
            "format": "ND", "shape": [query_num, k], "type": "float16"
        }, {
            "format": "ND", "shape": [core_num, 16], "type": "uint16"
        }]
    }]
    add_flag_core_num_attr(op_config, core_num)
    utils.generate_op_config(op_config, file_path)


def generate_distance_ivf_sp_int_l2_mins_json(core_num, code_num, handle_batch, dim, low_dim, k, zregion_height,
                                              file_path, query_num=1, use_projection=False):
    result_shape = [handle_batch, code_num]
    min_result_shape = [handle_batch, (code_num + 63) // 64 * 2]
    flag_shape = [core_num, 16]
    meta_shape = [handle_batch]
    if query_num > 1:
        result_shape = [query_num, handle_batch, code_num]
        min_result_shape = [query_num, handle_batch, (code_num + 63) // 64 * 2]
        flag_shape = [query_num, core_num, 16]
        meta_shape = [query_num, handle_batch]

    codebook_shape = ([query_num, low_dim * k] if use_projection else
                      [low_dim * k // zregion_height, dim // 16, zregion_height, 16])
    dist_compute_sp_mins_obj = [{
        "op":
            "DistanceIVFSpIntL2Mins",
        "input_desc": [{
            "format": "ND",
            "shape": [query_num, dim],
            "type": "float16"
        }, {
            "format": "ND",
            "shape": codebook_shape,
            "type": "float16"
        },
            {
            "format": "ND",
            "shape": [code_num*low_dim],
            "type": "uint8"
        }, {
            "format": "ND",
            "shape": [code_num],
            "type": "float32"
        }, {
                "format": "ND",
                "shape": [low_dim],
                "type": "float16"
        }, {
                "format": "ND",
                "shape": [low_dim],
                "type": "float16"
        }, {
            "format": "ND",
            "shape": meta_shape,
            "type": "uint32"
        }, {
            "format": "ND",
            "shape": meta_shape,
            "type": "uint64"
        }, {
                "format": "ND",
                "shape": meta_shape,
                "type": "uint64"
        }, {
                "format": "ND",
                "shape": meta_shape,
                "type": "uint64"
        }
        ],
        "output_desc": [{
            "format": "ND",
            "shape": result_shape,
            "type": "float16"
        }, {
            "format": "ND",
            "shape": min_result_shape,
            "type": "float16"
        }, {
            "format": "ND",
            "shape": flag_shape,
            "type": "uint16"
        }]
    }]

    add_flag_core_num_attr(dist_compute_sp_mins_obj, core_num)
    utils.generate_op_config(dist_compute_sp_mins_obj, file_path)


def generate_distance_masked_ivf_sp_int_l2_mins_json(core_num, code_num, handle_batch, dim, low_dim, k,
                                                     zregion_height, file_path, query_num=1,
                                                     use_projection=False):
    codebook_shape = ([query_num, low_dim * k] if use_projection else
                      [low_dim * k // zregion_height, dim // 16, zregion_height, 16])
    metadata_shape = [handle_batch] if query_num == 1 else [query_num, handle_batch]
    mask_shape = ([handle_batch, code_num // 8] if query_num == 1 else
                  [query_num, handle_batch, code_num // 8])
    result_shape = ([handle_batch, code_num] if query_num == 1 else
                    [query_num, handle_batch, code_num])
    min_result_shape = ([handle_batch, (code_num + 63) // 64 * 2] if query_num == 1 else
                        [query_num, handle_batch, (code_num + 63) // 64 * 2])
    flag_shape = [core_num, 16] if query_num == 1 else [query_num, core_num, 16]
    dist_compute_sp_mins_obj = [{
        "op":
            "DistanceMaskedIVFSpIntL2Mins",
        "input_desc": [{
            "format": "ND",
            "shape": [query_num, dim],
            "type": "float16"
        }, {
            "format": "ND",
            "shape": codebook_shape,
            "type": "float16"
        }, {
            "format": "ND",
            "shape": [code_num*low_dim],
            "type": "uint8"
        }, {
                "format": "ND",
                "shape": mask_shape,
                "type": "uint8"
        }, {
            "format": "ND",
            "shape": [code_num],
            "type": "float32"
        }, {
                "format": "ND",
                "shape": [2, low_dim],
                "type": "float16"
        }, {
            "format": "ND",
            "shape": metadata_shape,
            "type": "uint32"
        }, {
            "format": "ND",
            "shape": metadata_shape,
            "type": "uint64"
        }, {
                "format": "ND",
                "shape": metadata_shape,
                "type": "uint64"
        }, {
                "format": "ND",
                "shape": metadata_shape,
                "type": "uint64"
        }
        ],
        "output_desc": [{
            "format": "ND",
            "shape": result_shape,
            "type": "float16"
        }, {
            "format": "ND",
            "shape": min_result_shape,
            "type": "float16"
        }, {
            "format": "ND",
            "shape": flag_shape,
            "type": "uint16"
        }]
    }]

    add_flag_core_num_attr(dist_compute_sp_mins_obj, core_num)
    utils.generate_op_config(dist_compute_sp_mins_obj, file_path)


def generate_ivf_cid_filter3_json(handle_batch, core_num, cid_num, file_path, query_num=1, batched=False):
    total_lists = query_num * handle_batch
    mask_shape = [query_num, 4, 64] if batched or query_num > 1 else [4, 64]
    time_shape = [query_num, 8] if batched or query_num > 1 else [8]
    cid_filter_obj = [{
        "op":
            "IvfCidFilter3",
        "input_desc": [{
            "format": "ND",
            "shape": [cid_num],
            "type": "uint8"
        }, {
            "format": "ND",
            "shape": [cid_num],
            "type": "int32"
        }, {
            "format": "ND",
            "shape": [cid_num],
            "type": "int32"
        }, {
            "format": "ND",
            "shape": [3, total_lists],
            "type": "uint64"
        }, {
            "format": "ND",
            "shape": [total_lists],
            "type": "uint32"
        }, {
            "format": "ND",
            "shape": mask_shape,
            "type": "int32"
        }, {
            "format": "ND",
            "shape": time_shape,
            "type": "int32"
        }, {
            "format": "ND",
            "shape": [4, 128],
            "type": "uint16"
        }, {
            "format": "ND",
            "shape": [4, 128],
            "type": "float16"
        }],
        "output_desc": [{
            "format": "ND",
            "shape": [total_lists, cid_num // 16],
            "type": "uint16"
        }, {
            "format": "ND",
            "shape": [core_num, 16],
            "type": "uint16"
        }]
    }]

    add_flag_core_num_attr(cid_filter_obj, core_num)
    utils.generate_op_config(cid_filter_obj, file_path)


def generate_fp_to_fp16_json(core_num, queries_num, dim, file_path):
    fp_to_fp16_obj = [{
        "op":
            "FpToFp16",
        "input_desc": [{
            "format": "ND",
            "shape": [queries_num, dim],
            "type": "float32"
        }],
        "output_desc": [{
            "format": "ND",
            "shape": [queries_num, dim],
            "type": "float16"
        }, {
            "format": "ND",
            "shape": [core_num, 16],
            "type": "uint16"
        }]
    }]

    add_flag_core_num_attr(fp_to_fp16_obj, core_num)
    utils.generate_op_config(fp_to_fp16_obj, file_path)


def generate_corr_compute_json(core_num, code_num, dim, file_path):
    corr_compute_obj = [{
        "op": "CorrCompute",
        "input_desc": [{
            "format": "ND",
            "shape": [1, code_num // 16, dim, 16],
            "type": "float16"
        }, {
            "format": "ND",
            "shape": [core_num],
            "type": "uint64"
        }],
        "output_desc": [{
            "format": "ND",
            "shape": [dim, dim],
            "type": "float16"
        }, {
            "format": "ND",
            "shape": [core_num, 16],
            "type": "uint16"
        }]
    }]
    utils.generate_op_config(corr_compute_obj, file_path)


def generate_flat_offline_model():
    utils.set_env()
    args = arg_parse()
    core_num = utils.get_core_num_by_npu_type(args.core_num, args.npu_type, require_match=True)
    dim = args.dim
    check_param_range(dim, [64, 128, 256, 512, 768], "dim")
    low_dim = args.low_dim
    check_param_multiple(low_dim, "nonzero_num")
    check_param_not_greater_than(low_dim, dim, "nonzero_num")
    check_param_not_greater_than(low_dim, 128, "nonzero_num")

    # 空数组用来填装多进程执行的函数参数
    map_args = []
    check_pool_size(args.pool_size)

    soc_version = utils.get_soc_version_from_npu_type(args.npu_type)
    use_batched_ascendc_path = soc_version.startswith(("Ascend910B", "Ascend910_9"))
    if not use_batched_ascendc_path and args.npu_type != "310P":
        raise ValueError("IVFSP does not support npu_type: {}".format(args.npu_type))

    k = args.k
    high_dims = [512, 768] # nlist should be <= 2048 if dim is in high_dims
    if dim not in high_dims:
        check_param_range(k, [256, 512, 1024, 2048, 4096, 8192, 16384], "centroid num")
    else:
        check_param_range(k, [256, 512, 1024, 2048], "centroid num")

    zregion_height = 16
    process_id = args.process_id
    handle_batch = args.handle_batch
    check_param_multiple(handle_batch, "handle_batch")
    handle_batch_min = 16
    handle_batch_max = 240
    if handle_batch < handle_batch_min or handle_batch > handle_batch_max:
        raise ValueError("not support {0}: {1}, {2} should be between {3} and {4}".format
                         ("handle_batch", handle_batch, "handle_batch", handle_batch_min, handle_batch_max))
    code_num = args.code_num
    train_code_num = args.train_code_num if args.train_code_num is not None else code_num
    check_param_multiple(train_code_num, "train_code_num")
    check_param_not_greater_than(train_code_num, 32768, "train_code_num")
    work_dir = '.'
    config_path = utils.get_config_path(work_dir)

    ivf_cid_filter3_op_name = "ivf_cid_filter3_op{}_pid{}"
    compute_qc_op_name = "distance_compute_qc_op{}_pid{}"
    compute_qcip_op_name = "distance_compute_qcip_op{}_pid{}"
    compute_qcip_reduce_op_name = "distance_compute_qcip_reduce_op{}_pid{}"
    ivf_sp_sq8_l2_min_op_name = "distance_ivf_sp_int_l2_mins_op{}_pid{}"
    masked_ivf_sp_sq8_l2_min_tune_op_name = "distance_masked_ivf_sp_int_l2_mins_op{}_pid{}"
    fp2fp16_op_name = "fp_to_fp16_op_{}_pid{}"
    corr_compute_op_name = "corr_compute_op{}_pid{}"

    if use_batched_ascendc_path:
        op_name_ = corr_compute_op_name.format(train_code_num, process_id)
        file_path_ = os.path.join(config_path, '%s.json' % op_name_)
        generate_corr_compute_json(core_num, train_code_num, dim, file_path_)
        map_args.append((op_name_, soc_version))

    cid_query_nums = (1, 2, 4, 8, 9, 16, 32, 64, 128, 256) if use_batched_ascendc_path else (1,)
    if use_batched_ascendc_path:
        legacy_name = "ivf_cid_filter3_legacy_op1_pid{}".format(process_id)
        legacy_path = os.path.join(config_path, '%s.json' % legacy_name)
        generate_ivf_cid_filter3_json(handle_batch, core_num, code_num, legacy_path)
        map_args.append((legacy_name, soc_version))
    for cid_query_num in cid_query_nums:
        op_name_ = ivf_cid_filter3_op_name.format(cid_query_num, process_id)
        file_path_ = os.path.join(config_path, '%s.json' % op_name_)
        generate_ivf_cid_filter3_json(handle_batch, core_num, code_num, file_path_, cid_query_num,
                                      batched=use_batched_ascendc_path)
        map_args.append((op_name_, soc_version))

    masked_query_nums = (1, 4, 9) if use_batched_ascendc_path else (1,)
    for masked_query_num in masked_query_nums:
        op_name_ = masked_ivf_sp_sq8_l2_min_tune_op_name.format(masked_query_num, process_id)
        file_path_ = os.path.join(config_path, '%s.json' % op_name_)
        generate_distance_masked_ivf_sp_int_l2_mins_json(core_num, code_num, handle_batch, dim, low_dim, k,
                                                         zregion_height, file_path_, query_num=masked_query_num,
                                                         use_projection=use_batched_ascendc_path)
        map_args.append((op_name_, soc_version))

    l2_query_nums = (1, 2, 4, 8, 9, 16) if use_batched_ascendc_path else (1,)
    for l2_query_num in l2_query_nums:
        op_name_ = ivf_sp_sq8_l2_min_op_name.format(l2_query_num, process_id)
        file_path_ = os.path.join(config_path, '%s.json' % op_name_)
        generate_distance_ivf_sp_int_l2_mins_json(core_num, code_num, handle_batch, dim, low_dim, k, zregion_height,
                                                  file_path_, query_num=l2_query_num,
                                                  use_projection=use_batched_ascendc_path)
        map_args.append((op_name_, soc_version))

    search_page_sizes = ((1024, 256, 128, 64, 48, 36, 32, 30, 24, 18, 16, 12, 9, 8, 6, 4, 2, 1)
                         if use_batched_ascendc_path else (1024, 32, 16, 8, 4, 2, 1))
    for page_size in search_page_sizes:
        op_name_ = compute_qc_op_name.format(page_size, process_id)
        file_path_ = os.path.join(config_path, '%s.json' % op_name_)
        generate_distance_compute_qc_json(core_num, page_size, dim, low_dim, k, zregion_height, file_path_,
                                          raw_layout=use_batched_ascendc_path)
        map_args.append((op_name_, soc_version))
        if use_batched_ascendc_path:
            op_name_ = compute_qcip_op_name.format(page_size, process_id)
            file_path_ = os.path.join(config_path, '%s.json' % op_name_)
            generate_distance_compute_qcip_json(page_size, dim, low_dim, k, file_path_)
            map_args.append((op_name_, soc_version))

            op_name_ = compute_qcip_reduce_op_name.format(page_size, process_id)
            file_path_ = os.path.join(config_path, '%s.json' % op_name_)
            generate_distance_compute_qcip_reduce_json(core_num, page_size, low_dim, k, file_path_)
            map_args.append((op_name_, soc_version))

    search_optimize_page_sizes = (1024, 256, 128, 64, 48, 36, 32, 30, 24, 18, 16, 12, 9, 8, 6, 4, 2, 1)
    for page_size in search_optimize_page_sizes:
        op_name_ = fp2fp16_op_name.format(page_size, process_id)
        file_path_ = os.path.join(config_path, '%s.json' % op_name_)
        generate_fp_to_fp16_json(core_num, page_size, dim, file_path_)
        map_args.append((op_name_, soc_version))

    # 使用多进程进行算子生成
    with Pool(args.pool_size) as pool:
        pool.starmap(utils.atc_model, map_args)


if __name__ == '__main__':
    generate_flat_offline_model()
