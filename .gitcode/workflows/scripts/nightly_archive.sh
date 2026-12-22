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
python3 - <<'PY'
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, '.nightly/context')
from nightly_common import ARCHES, WORK, context, identity, require, sha256, validate_manifest

data = context()
destination = WORK / 'archive'
destination.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=destination) as temporary:
    staged = Path(temporary) / 'upload'
    for arch in ARCHES:
        package = WORK / ('build-' + arch) / f'artifacts_IndexSDK_{arch}.zip'
        with ZipFile(package) as archive:
            names = archive.namelist()
            require(names.count('manifest.json') == 1, 'Expected exactly one package manifest')
            manifest = json.loads(archive.read('manifest.json'))
            validate_manifest(manifest, data, arch)
            require(all(manifest.get(key) == value for key, value in identity(data).items()),
                    'Archive build identity mismatch')
            expected = {'manifest.json', *(item['filename'] for item in manifest['objects'])}
            require(len(names) == len(expected) and set(names) == expected, 'Unexpected archive file set')
            for item in manifest['objects']:
                filename = item['filename']
                require(archive.getinfo(filename).file_size > 0, 'Empty archive artifact: ' + filename)
                target = staged / filename
                require(not target.exists(), 'Duplicate archive artifact: ' + filename)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(filename) as source, target.open('wb') as output:
                    shutil.copyfileobj(source, output)
                require(sha256(target) == item['sha256'], 'Archive checksum mismatch: ' + filename)
    upload = destination / 'upload'
    if upload.exists():
        shutil.rmtree(upload)
    staged.replace(upload)
archive_timestamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d%H%M%S')
with Path(os.environ['ATOMGIT_OUTPUT']).open('a', encoding='utf-8') as output:
    output.write(f"object_prefix=version_snapshot/IndexSDK-{data['version']}-{archive_timestamp}/\n")
PY
