#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# IndexSDK is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

python3 - <<'PY'
import os
import re
import sys

sys.path.insert(0, '.nightly/context')
from nightly_common import CONFIG, WORK, context, read_json, require, validate_config, verify_checkout, write_json


def prepare():
    config = read_json(CONFIG)
    version = os.environ['VERSION']
    config['version'] = version
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', version), 'Invalid configured IndexSDK version')
    validate_config(config)
    number = os.environ.get('ATOMGIT_RUN_NUMBER', '')
    require(number.isdigit(), 'ATOMGIT_RUN_NUMBER is required')
    repository = os.environ['SOURCE_REPOSITORY']
    source_ref = os.environ['SOURCE_REF']
    commit = verify_checkout(repository, source_ref, WORK / 'work-build/IndexSDK')
    run_key = os.environ['RUN_KEY']
    require(re.fullmatch(number + r'-[0-9a-f]{32}', run_key), 'Run number mismatch')
    image_tag = os.environ['IMAGE_TAG']
    require(re.fullmatch(r'[0-9]{14}', image_tag), 'Invalid image timestamp')
    data = {
        'schema_version': 1,
        'product': 'IndexSDK',
        'version': version,
        'run_key': run_key,
        'image_timestamp': image_tag,
        'source_repository': repository,
        'source_ref': source_ref,
        'source_commit': commit,
        'workflow_id': os.environ['ATOMGIT_WORKFLOW_ID'],
        'platform_run_id': os.environ['ATOMGIT_RUN_ID'],
        'obs_prefix': os.environ['OBS_PREFIX'],
        'config': config,
    }
    write_json(WORK / 'context/context.json', data)
    context()
    print(f"Prepared {run_key}: IndexSDK {version} {commit}")


prepare()
PY
