#!/usr/bin/env python3
# -------------------------------------------------------------------------
# This file is part of the IndexSDK project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# IndexSDK is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------
"""Shared model lifecycle and CLI for IVFSP operator regression tests."""

import argparse
from contextlib import contextmanager
from pathlib import Path
import sys

import acl

TRAIN_DIR = Path(__file__).resolve().parents[4] / 'ivfsp_utils/src/tools/ascendfaiss/train'
sys.path.insert(0, str(TRAIN_DIR))
from SP import Net, check_ret  # noqa: E402


def input_shape(model, index):
    result, ret = acl.mdl.get_input_dims(model.model_desc, index)
    check_ret('get_input_dims', ret)
    return result['dims']


@contextmanager
def model_context(args):
    model = Net(args.device, args.model)
    try:
        yield model
    finally:
        model.release_resource()


def main(check, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--model', required=True)
    parser.add_argument('--device', type=int, default=0)
    check(parser.parse_args())
