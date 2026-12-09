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

set -eu
python3 - "$1" <<'PY'
import os
import sys
from pathlib import Path

sys.path.insert(0, '.nightly/context')
from nightly_common import ARCHES, WORK, context, read_json, require, sha256, validate_manifest

data = context()
items = []
for arch in ARCHES:
    manifest = read_json(WORK / ('build-' + arch) / 'manifest.json')
    validate_manifest(manifest, data, arch)
    items.extend((arch, item) for item in manifest['objects'])
if sys.argv[1] == 'prepare':
    with Path(os.environ['ATOMGIT_OUTPUT']).open('a', encoding='utf-8') as output:
        output.write('keys<<ARCHIVE_KEYS\n')
        output.writelines(item['object_uri'].removeprefix('obs://mindcluster/') + '\n' for _, item in items)
        output.write('ARCHIVE_KEYS\n')
        output.write(f"object_prefix=actions_version_snapshot/IndexSDK/{data['version']}/{data['run_key']}/\n")
elif sys.argv[1] == 'verify':
    for arch, item in items:
        source = WORK / 'archive/download' / item['filename']
        require(sha256(source) == item['sha256'], 'Archive checksum mismatch: ' + item['filename'])
        target = WORK / 'archive/upload' / arch / item['filename']
        target.parent.mkdir(parents=True, exist_ok=True)
        source.replace(target)
else:
    raise ValueError('Expected prepare or verify')
PY
