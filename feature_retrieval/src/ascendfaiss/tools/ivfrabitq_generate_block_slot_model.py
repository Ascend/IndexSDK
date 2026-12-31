#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------
This file is part of the IndexSDK project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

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

# Bake DistanceIVFRabitqL2FP32 models whose slot width is not the default 32768.
# Host construction loads a CORE_NUM-row model for every search batch, so a custom
# IVFRABITQ_BLOCK_SLOT fails at index init unless these models are present.
# Other operators do not depend on slot width and stay with ivfrabitq_generate_model.py.

import os
import sys
from pathlib import Path

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import common as utils  # noqa: E402
from common import OpJsonGenerator  # noqa: E402

# Defaults match A2 / 910B4. Override CORE_NUM, LIST_NUM, SLOT_NUM, DIM, QUANT_BITS,
# METRIC and SOC before baking.
CORE_NUM = utils.env_int("CORE_NUM", 40, 1)
LIST_NUM = utils.env_int("LIST_NUM", 4096, 1)
DIM = utils.env_int("DIM", 128, 1)
QUANT_BITS = utils.env_int("QUANT_BITS", 1)
if QUANT_BITS not in (1, 2, 4):
    raise ValueError("QUANT_BITS must be 1, 2, or 4")
if DIM % 8 != 0:
    raise ValueError("DIM must be divisible by 8")
if QUANT_BITS == 2 and DIM > 512:
    raise ValueError("2-bit RaBitQ supports DIM up to 512")
if QUANT_BITS == 4 and DIM > 256:
    raise ValueError("4-bit RaBitQ supports DIM up to 256")
CODE_BYTES = DIM * QUANT_BITS // 8
METRIC = os.environ.get("METRIC", "L2").strip().upper()
_METRIC_IDS = {"L2": 0, "IP": 1}
if METRIC not in _METRIC_IDS:
    raise ValueError("METRIC must be L2 or IP")
LUT_NUM = 256
BURST_LEN = 64
SOC = os.environ.get("SOC", "Ascend910B4")

CODE_NUM = utils.rabitq_block_slot_num()
BATCHES = utils.rabitq_search_batch_sizes()


def gen_rabitq_l2(query_num, config_path):
    generator = OpJsonGenerator("DistanceIVFRabitqL2FP32")
    generator.add_input("ND", [query_num], "float32")
    generator.add_input("ND", [query_num * CODE_BYTES, LUT_NUM], "float32")
    generator.add_input("ND", [LIST_NUM * CODE_BYTES, LUT_NUM], "float32")
    generator.add_input("ND", [CORE_NUM], "uint32")
    generator.add_input("ND", [CORE_NUM], "uint32")
    generator.add_input("ND", [CORE_NUM], "float32")
    generator.add_input("ND", [CODE_NUM, CODE_BYTES], "uint8")
    generator.add_input("ND", [CORE_NUM], "uint64")
    generator.add_input("ND", [CORE_NUM], "uint32")
    generator.add_input("ND", [CODE_NUM], "float32")
    generator.add_input("ND", [CODE_NUM], "float32")
    generator.add_input("ND", [CORE_NUM], "uint64")
    generator.add_input("ND", [CORE_NUM], "uint64")
    generator.add_input("ND", [CORE_NUM], "int64")
    generator.add_input("ND", [5], "int64")
    generator.add_output("ND", [CORE_NUM, CODE_NUM], "float32")
    generator.add_output("ND", [CORE_NUM, (CODE_NUM + BURST_LEN - 1) // BURST_LEN * 2], "float32")
    generator.add_output("ND", [CORE_NUM, 32], "uint16")
    generator.add_attr("metric_type", "required", "int", _METRIC_IDS[METRIC])
    generator.add_attr("quant_bits", "required", "int", QUANT_BITS)
    tag = "rabitq_block_slot_b%d_k%d_d%d_n%d_s%d_q%d_%s" % (
        query_num,
        CORE_NUM,
        DIM,
        LIST_NUM,
        CODE_NUM,
        QUANT_BITS,
        METRIC.lower(),
    )
    model = generator.generate_obj()
    model["name"] = tag + "_rabitq_l2"
    utils.generate_op_config([model], os.path.join(config_path, tag + "_rabitq_l2.json"))
    utils.atc_model(tag + "_rabitq_l2", SOC)


def main():
    utils.set_env()
    config_path = utils.get_config_path(".")
    for query_num in BATCHES:
        gen_rabitq_l2(query_num, config_path)
    print(
        "BLOCK_SLOT_GEN_DONE",
        "CODE_NUM=%d" % CODE_NUM,
        "CORE_NUM=%d" % CORE_NUM,
        "LIST_NUM=%d" % LIST_NUM,
        "DIM=%d" % DIM,
        "QUANT_BITS=%d" % QUANT_BITS,
        "METRIC=%s" % METRIC,
        "SOC=%s" % SOC,
        "batches=%s" % ",".join(str(x) for x in BATCHES),
    )


if __name__ == "__main__":
    main()
