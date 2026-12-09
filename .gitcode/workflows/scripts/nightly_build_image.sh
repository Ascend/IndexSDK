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
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, '.nightly/context')
from nightly_common import WORK, context, identity, read_json, require, run, verify_checkout, write_json


def image():
    data = context()
    config = data['config']['image']
    source = WORK / 'work-image'
    dockerfile_commit = verify_checkout(config['source_repository'], config['source_ref'], source)
    # The BuildKit pool cannot reach Docker Hub; use its documented Ubuntu mirror.
    dockerfile = source / config['dockerfile']
    contents, replacements = re.subn(
        r'(?m)^FROM ubuntu:22\.04[ \t]*$',
        'FROM swr.cn-southwest-2.myhuaweicloud.com/ascend_infra/base/ubuntu:22.04',
        dockerfile.read_text(encoding='utf-8'),
    )
    require(replacements == 1, 'Expected one Ubuntu 22.04 base image in the IndexSDK Dockerfile')
    # Avoid the old repository's redirect, which the build proxy rewrites incorrectly.
    contents = contents.replace(
        'https://github.com/xianyi/OpenBLAS/archive/v0.3.10.tar.gz',
        'https://github.com/OpenMathLib/OpenBLAS/archive/v0.3.10.tar.gz',
    )
    dockerfile.write_text(contents, encoding='utf-8')
    registry = config['repository'].split('/')[0]
    docker_config = Path(os.environ['DOCKER_CONFIG']) / 'config.json'
    require(registry in read_json(docker_config).get('auths', {}), 'OIDC login did not provide SWR credentials')
    env = os.environ.copy()
    tag = config['repository'] + ':' + data['image_timestamp'] + '-' + data['run_key']
    metadata = WORK / 'image/buildkit.json'
    metadata.parent.mkdir(parents=True, exist_ok=True)
    run('docker', 'buildx', 'version', env=env)
    address = env.get('BUILDKITD_ADDR')
    if not address:
        # Match buildkit-dev v1.0.1's routing across the two ARM64 replicas.
        repository = config['source_repository'].removeprefix('https://gitcode.com/').removesuffix('.git')
        checksum = run('bash', '-c', 'printf "%s" "$1" | cksum', '--', repository, capture=True)
        replica = int(checksum.split()[0]) % 2
        address = (
            f'tcp://buildkitd-arm64-deployment-{replica}.'
            'buildkitd-arm64-headless.buildkitd:1234'
        )
    builder = 'indexsdk-' + data['run_key']
    try:
        run(
            'docker', 'buildx', 'create', '--name', builder, '--driver', 'remote',
            '--driver-opt', 'cacert=/home/user/.docker/ca.pem',
            '--driver-opt', 'cert=/home/user/.docker/cert.pem',
            '--driver-opt', 'key=/home/user/.docker/key.pem', address,
            env=env,
        )
        run('docker', 'buildx', 'inspect', builder, env=env)
        run(
            'docker', 'buildx', 'build', '--builder', builder,
            '--platform', config['platform'], '--progress=plain',
            '--provenance=false', '--sbom=false',
            '--file', dockerfile, '--tag', tag,
            '--metadata-file', metadata, '--push', source / config['context'],
            env=env,
        )
    finally:
        subprocess.run(['docker', 'buildx', 'rm', builder], env=env, check=False)
    digest = read_json(metadata).get('containerimage.digest', '')
    require(re.fullmatch(r'sha256:[0-9a-f]{64}', digest), 'BuildKit did not produce a pushed image digest')
    reference = config['repository'] + '@' + digest
    inspect_image(reference, 'arm', env)
    write_json(
        WORK / 'image/image.json',
        {
            **identity(data),
            'tag': tag,
            'image_timestamp': data['image_timestamp'],
            'digest': reference,
            'dockerfile_commit': dockerfile_commit,
            'platform': config['platform'],
        },
    )


def inspect_image(reference, arch, env=None):
    info = json.loads(run(
        'docker', 'buildx', 'imagetools', 'inspect', reference,
        '--format', '{{json .Image}}', env=env, capture=True,
    ))
    require(
        info['os'] == 'linux' and info['architecture'] == ('arm64' if arch == 'arm' else 'amd64'),
        f'Test image architecture mismatch: {reference}',
    )


image()
PY
