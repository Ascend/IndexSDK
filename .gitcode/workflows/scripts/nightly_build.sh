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
import shutil
import sys
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

sys.path.insert(0, '.nightly/context')
from nightly_common import (
    ARCHES,
    WORK,
    context,
    identity,
    require,
    run,
    sha256,
    verify_checkout,
    write_json,
)


def package_manifest(data, arch, output, target):
    expected = f"Ascend-mindxsdk-mxindex_{data['version']}_linux-{ARCHES[arch]}.run"
    packages = list(output.glob('*.run'))
    require(
        len(packages) == 1 and packages[0].name == expected and packages[0].stat().st_size > 0,
        f'Expected exactly one nonempty package: {expected}',
    )
    package = packages[0]
    target.mkdir(parents=True, exist_ok=True)
    digest = sha256(package)
    metadata = target / (expected + '.json')
    write_json(
        metadata,
        {
            'sha256Sum': digest,
            'repoInfo': [
                {
                    'repoUrl': data['source_repository'],
                    'repoBranch': data['source_ref'],
                    'commitId': data['source_commit'],
                }
            ],
            'buildTime': time.strftime('%Y%m%d%H%M%S', time.gmtime()),
        },
    )
    checksum = target / (expected + '.sha256sum')
    checksum.write_text(f'{digest}  {expected}\n', encoding='utf-8')
    prefix = data['obs_prefix']
    files = [package, metadata, checksum]
    manifest = {
        **identity(data),
        'architecture': arch,
        'objects': [
            {'filename': file.name, 'sha256': sha256(file), 'object_uri': prefix + '/' + file.name} for file in files
        ],
    }
    return manifest, files


def package_artifacts(arch, files, manifest):
    artifacts = WORK / ('artifacts-' + arch)
    artifacts.mkdir(parents=True, exist_ok=True)
    with ZipFile(artifacts / f'artifacts_IndexSDK_{arch}.zip', 'w', compression=ZIP_DEFLATED) as archive:
        for file in [*files, manifest]:
            archive.write(file, arcname=file.name)


def build(arch):
    data = context()
    require(os.environ['BUILD_IMAGE'] == data['config']['build_images'][arch], 'Build image configuration mismatch')
    destination = WORK / 'work-build'
    source = destination / 'IndexSDK'
    verify_checkout(data['source_repository'], data['source_commit'], source)
    for dependency in ('makeself', 'makeself_patch', 'mockcpp', 'mockcpp_patch', 'huawei_secure_c', 'googletest'):
        require((source / dependency / '.git').exists(), 'Cloned dependency is missing: ' + dependency)
    require((source / 'feature_retrieval/src/ascendfaiss/third_party/CRoaring/amalgamation.sh').is_file(),
            'Git clone did not initialize the CRoaring submodule')
    config = destination / 'ci/config/config.ini'
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text('version:' + data['version'] + '\n', encoding='utf-8')
    build_env = os.environ.copy()
    build_env.update(
        MULTI_FAISS_PACKAGE='ON',
        DEFAULT_FAISS_ABI='faiss1.10',
        FAISS_110_HOME='/usr/local/faiss/faiss1.10.0',
        FAISS_114_HOME='/usr/local/faiss/faiss1.14.1',
    )
    machine = run('uname', '-m', capture=True).strip()
    require(machine == ARCHES[arch], f'Runner architecture mismatch: {machine} != {ARCHES[arch]}')
    # shortcut: Remove this workaround once the product build keeps its output outside the shared ops tree.
    ops_script = source / 'feature_retrieval/build/build.sh'
    ops_contents = ops_script.read_text(encoding='utf-8')
    legacy_ops_dir = '    local ops_build_dir="${PROJECT_SRC_PATH}/ops/build_${npu_device_type}"\n'
    if legacy_ops_dir in ops_contents:
        isolated_ops_dir = legacy_ops_dir.replace('/ops/build_', '/ops_build_')
        ops_script.write_text(ops_contents.replace(legacy_ops_dir, isolated_ops_dir), encoding='utf-8')
    run('bash', 'build/build.sh', cwd=source, env=build_env)
    require(config.read_text(encoding='utf-8').strip() == 'version:' + data['version'], 'Build changed VERSION')
    target = WORK / ('build-' + arch)
    manifest, files = package_manifest(data, arch, source / 'build/output', target)
    write_json(target / 'manifest.json', manifest)
    upload = WORK / ('upload-' + arch)
    upload.mkdir(parents=True, exist_ok=True)
    for file in files:
        shutil.copy2(file, upload / file.name)
    package_artifacts(arch, [upload / file.name for file in files], target / 'manifest.json')
    with Path(os.environ['ATOMGIT_OUTPUT']).open('a', encoding='utf-8') as stream:
        stream.write('object_prefix=' + data['obs_prefix'].removeprefix('obs://mindcluster/') + '/\n')


build(os.environ['ARCH'])
PY
