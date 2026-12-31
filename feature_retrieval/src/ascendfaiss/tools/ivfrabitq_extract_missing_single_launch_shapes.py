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

# Collect missing single-launch (batch, totalSlots) pairs from runtime logs.
#
# Usage:
#   python3 ivfrabitq_extract_missing_single_launch_shapes.py run.log
#   python3 ivfrabitq_extract_missing_single_launch_shapes.py run1.log run2.log
#   python3 ivfrabitq_extract_missing_single_launch_shapes.py - --dry-run < run.log
#   python3 ivfrabitq_extract_missing_single_launch_shapes.py run.log --output missing_shapes.txt
#
# Row width defaults to CORE_NUM, otherwise 40. Use the actual AI Core count
# for the target device (for example 910B3/910B4=40, 910B1/910B2=48,
# Ascend950=56), or pass --core-num.
#   python3 ivfrabitq_extract_missing_single_launch_shapes.py run.log --core-num 48
#
# Host warning when the matching om is absent:
#   single-launch om missing for (batch=512,rowSlots=8640); fallback to multi-wave.

import argparse
import os
import re
import sys
from pathlib import Path

CORE_NUM = int(os.environ.get("CORE_NUM", "40"))
FALLBACK_RE = re.compile(r"single-launch om missing for \(batch=(\d+),rowSlots=(\d+)\)")
DEFAULT_OUTPUT = "single_launch_missing_shapes.txt"


def iter_log_lines(paths):
    for path in paths:
        if path == "-":
            yield from sys.stdin
            continue
        file = Path(path)
        if not file.is_file():
            raise SystemExit("log file not found: %s" % file)
        with file.open("r", encoding="utf-8", errors="replace") as handle:
            yield from handle


def extract_combos(lines, core_num):
    found, skipped = set(), set()
    for line in lines:
        for batch_s, slots_s in FALLBACK_RE.findall(line):
            batch, slots = int(batch_s), int(slots_s)
            if batch <= 0 or slots <= 0 or slots % core_num != 0:
                skipped.add((batch, slots))
                continue
            found.add((batch, slots))
    return found, skipped


def parse_combos_file(path):
    combos = set()
    if not path.is_file():
        return combos
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            text = raw_line.strip()
            if not text or text[0] == "#":
                continue
            fields = text.replace(",", " ").split()
            if len(fields) < 2:
                continue
            combos.add((int(fields[0]), int(fields[1])))
    return combos


def render_combos(combos):
    lines = ["# batch totalSlots"]
    for batch, slots in sorted(combos):
        lines.append("%d %d" % (batch, slots))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(
        description="Extract missing single-launch (batch, totalSlots) shapes from fallback logs"
    )
    parser.add_argument("logs", nargs="+", help="Runtime log path, or '-' for stdin")
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="Combos file written for ivfrabitq_generate_single_launch_model.py --combos-file",
    )
    parser.add_argument(
        "--core-num",
        type=int,
        default=CORE_NUM,
        help="Row width / CORE_NUM (for example 910B4=40, 910B2=48, Ascend950=56; default CORE_NUM env, otherwise 40)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print extracted shapes without writing a file")
    args = parser.parse_args()
    if args.core_num <= 0:
        parser.error("--core-num must be positive")

    found, skipped = extract_combos(iter_log_lines(args.logs), args.core_num)
    if skipped:
        for batch, slots in sorted(skipped):
            print(
                "skip invalid combo (%d, %d): totalSlots must be a multiple of %d" % (batch, slots, args.core_num),
                file=sys.stderr,
            )

    output_path = Path(args.output)
    existing = parse_combos_file(output_path)
    added = sorted(found - existing)
    merged = existing | found

    print("log hits: %d, existing: %d, new: %d" % (len(found), len(existing), len(added)))
    for batch, slots in added:
        print("  + (%d, %d)" % (batch, slots))

    if not found and not existing:
        print("no missing single-launch shapes found")
        return

    if args.dry_run:
        print("dry-run, file not written:")
        print(render_combos(merged), end="")
        return

    output_path.write_text(render_combos(merged), encoding="utf-8")
    print(
        "wrote %s with %d combos. Next: python3 ivfrabitq_generate_single_launch_model.py --combos-file %s"
        % (output_path, len(merged), output_path)
    )


if __name__ == "__main__":
    main()
