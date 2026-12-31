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

# Bake static DistanceIVFRabitqL2FP32 models for single-launch search.
# Each model uses row dim = totalSlots so the host can launch every block in one
# operator call when IVFRABITQ_SINGLE_LAUNCH=1. Missing shapes fall back to
# multi-wave search and do not change results.
#
# Combo sources:
#   1) Base combos from IVFRABITQ_SINGLE_LAUNCH_BATCHES x IVFRABITQ_SINGLE_LAUNCH_PROBES,
#      aligned to the same bucket as the host.
#   2) Extra (batch, totalSlots) pairs from --combos-file, typically produced by
#      ivfrabitq_extract_missing_single_launch_shapes.py after a fallback log.

import argparse
import os
import sys

TOOLS = os.path.dirname(os.path.abspath(__file__))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import common as utils  # noqa: E402
from common import OpJsonGenerator  # noqa: E402

CORE_NUM = utils.env_int("CORE_NUM", 40, 1)
LIST_NUM = utils.env_int("LIST_NUM", 4096, 1)
DIM = utils.env_int("DIM", 128, 1)
if DIM % 8 != 0:
    raise ValueError("DIM must be divisible by 8 for 1-bit RaBitQ")
SCAN_BIT = 8
LUT_NUM = 2**SCAN_BIT
BURST_LEN = 64
SOC = os.environ.get("SOC", "Ascend910B4")
QUANT_BITS = 1

CODE_NUM = utils.rabitq_block_slot_num()
BATCHES = utils.env_positive_int_list("IVFRABITQ_SINGLE_LAUNCH_BATCHES", (1, 2, 4, 8, 16, 32, 64, 512))
NPROBES = utils.env_positive_int_list("IVFRABITQ_SINGLE_LAUNCH_PROBES", (16, 32, 64))
# Host rejects distance result buffers at or above MEMCPY_S_THRESHOLD (2GiB).
MAX_DIST_RESULT_BYTES = 0x80000000


def _parse_launch_bucket():
    raw = os.environ.get("IVFRABITQ_SINGLE_LAUNCH_BUCKET", "480")
    try:
        return int(raw)
    except ValueError:
        print(
            f"Warning: invalid IVFRABITQ_SINGLE_LAUNCH_BUCKET={raw}; using default 480.",
            file=sys.stderr,
        )
        return 480


LAUNCH_BUCKET = _parse_launch_bucket()


def launch_bucket(core_num):
    bucket = LAUNCH_BUCKET
    if bucket <= 0:
        return core_num
    bucket = max(bucket, core_num)
    return (bucket + core_num - 1) // core_num * core_num


def align_launch_slots(slots, core_num):
    slots = (max(0, slots) + core_num - 1) // core_num * core_num
    bucket = launch_bucket(core_num)
    return (slots + bucket - 1) // bucket * bucket


def base_combos():
    """Combos for lists that occupy one block, aligned to the host launch bucket."""
    combos = set()
    for batch in BATCHES:
        for nprobe in NPROBES:
            raw = (batch * nprobe + CORE_NUM - 1) // CORE_NUM * CORE_NUM
            combos.add((batch, align_launch_slots(raw, CORE_NUM)))
    return sorted(combos)


def gen_rabitq_l2_single(query_num, row_slots, config_path):
    generator = OpJsonGenerator("DistanceIVFRabitqL2FP32")
    generator.add_input("ND", [query_num], "float32")
    generator.add_input("ND", [query_num * DIM // SCAN_BIT, LUT_NUM], "float32")
    generator.add_input("ND", [LIST_NUM * DIM // SCAN_BIT, LUT_NUM], "float32")
    generator.add_input("ND", [row_slots], "uint32")
    generator.add_input("ND", [row_slots], "uint32")
    generator.add_input("ND", [row_slots], "float32")
    generator.add_input("ND", [CODE_NUM, DIM // 8], "uint8")
    generator.add_input("ND", [row_slots], "uint64")
    generator.add_input("ND", [row_slots], "uint32")
    generator.add_input("ND", [CODE_NUM], "float32")
    generator.add_input("ND", [CODE_NUM], "float32")
    generator.add_input("ND", [row_slots], "uint64")
    generator.add_input("ND", [row_slots], "uint64")
    generator.add_input("ND", [row_slots], "int64")
    generator.add_input("ND", [5], "int64")
    generator.add_output("ND", [row_slots, CODE_NUM], "float32")
    generator.add_output("ND", [row_slots, (CODE_NUM + BURST_LEN - 1) // BURST_LEN * 2], "float32")
    generator.add_output("ND", [row_slots, 32], "uint16")
    generator.add_attr("metric_type", "required", "int", 0)
    generator.add_attr("quant_bits", "required", "int", QUANT_BITS)
    tag = "rabitq_single_launch_b%d_r%d_d%d_n%d_s%d" % (query_num, row_slots, DIM, LIST_NUM, CODE_NUM)
    model = generator.generate_obj()
    model["name"] = tag + "_rabitq_l2"
    utils.generate_op_config([model], os.path.join(config_path, tag + "_rabitq_l2.json"))
    utils.atc_model(tag + "_rabitq_l2", SOC)


def dist_result_fits(row_slots):
    return row_slots > 0 and row_slots * CODE_NUM * 4 < MAX_DIST_RESULT_BYTES


def parse_combo_line(combos_file, line_no, raw_line):
    text = raw_line.strip()
    if not text or text.startswith("#"):
        return None
    fields = text.replace(",", " ").split()
    if len(fields) != 2:
        raise ValueError("%s:%d: expected 'batch totalSlots'" % (combos_file, line_no))
    try:
        query_num, row_slots = int(fields[0]), int(fields[1])
    except ValueError as exc:
        raise ValueError("%s:%d: invalid integer pair %r" % (combos_file, line_no, text)) from exc
    if query_num <= 0 or row_slots <= 0:
        raise ValueError("%s:%d: batch and totalSlots must be positive" % (combos_file, line_no))
    return query_num, row_slots


def collect_combos(combos_file):
    combos, skipped = set(), set()
    for query_num, row_slots in base_combos():
        if dist_result_fits(row_slots):
            combos.add((query_num, row_slots))
        else:
            skipped.add((query_num, row_slots))
    if combos_file:
        with open(combos_file, encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, 1):
                parsed = parse_combo_line(combos_file, line_no, raw_line)
                if parsed is None:
                    continue
                query_num, row_slots = parsed
                aligned_slots = align_launch_slots(row_slots, CORE_NUM)
                if not dist_result_fits(aligned_slots):
                    skipped.add((query_num, aligned_slots))
                    continue
                combos.add((query_num, aligned_slots))
    return combos, skipped


def main():
    parser = argparse.ArgumentParser(description="Bake IVF-RaBitQ single-launch distance operator models")
    parser.add_argument("--dry-run", action="store_true", help="Print planned (batch, totalSlots) pairs and exit")
    parser.add_argument(
        "--combos-file",
        default=os.environ.get("IVFRABITQ_SINGLE_LAUNCH_COMBOS_FILE", ""),
        help="Extra (batch, totalSlots) pairs, one per line",
    )
    args = parser.parse_args()
    combos, skipped = collect_combos(args.combos_file)
    for query_num, row_slots in sorted(skipped):
        print(
            "Warning: skip (%d, %d): distance result exceeds 2GiB limit." % (query_num, row_slots),
            file=sys.stderr,
        )
    print(
        "SINGLE_LAUNCH_COMBOS_PLAN CODE_NUM=%d CORE_NUM=%d LIST_NUM=%d DIM=%d SOC=%s combos=%d"
        % (CODE_NUM, CORE_NUM, LIST_NUM, DIM, SOC, len(combos))
    )
    for query_num, row_slots in sorted(combos):
        print("  (%d, %d)" % (query_num, row_slots))
    if args.dry_run:
        print("SINGLE_LAUNCH_DRY_RUN")
        return
    utils.set_env()
    config_path = utils.get_config_path(".")
    for query_num, row_slots in sorted(combos):
        gen_rabitq_l2_single(query_num, row_slots, config_path)
    print(
        "SINGLE_LAUNCH_GEN_DONE",
        "CODE_NUM=%d" % CODE_NUM,
        "CORE_NUM=%d" % CORE_NUM,
        "LIST_NUM=%d" % LIST_NUM,
        "DIM=%d" % DIM,
        "SOC=%s" % SOC,
        "combos=%d" % len(combos),
    )


if __name__ == "__main__":
    main()
