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
mkdir -p .nightly/context
cat > .nightly/context/nightly_indexsdk.json <<'NIGHTLY_CONFIG_JSON'
{
  "build_images": {
    "x86": "swr.cn-north-4.myhuaweicloud.com/ascend-mindx/mindx_x86:indexSDK_20260518",
    "arm": "swr.cn-north-4.myhuaweicloud.com/ascend-mindx/mindx_arm:indexSDK_20260518"
  },
  "image": {
    "runner_label": "buildkitTest",
    "source_repository": "https://gitcode.com/Ascend/pytest-infra.git",
    "source_ref": "main",
    "dockerfile": "resources/dockerfile/Dockerfile.mindsdk_index",
    "context": "resources/dockerfile",
    "platform": "linux/arm64",
    "repository": "swr.cn-north-4.myhuaweicloud.com/atlas-ci/mindsdk-index-nightly",
    "oidc": {
      "account_id": "0d336831568090260fd5c01450729240",
      "region": "cn-north-4",
      "provider_name": "pta_swr_nightly",
      "audience": "pta_swr_nightly",
      "agency_name": "pta_swr_nightly",
      "duration_seconds": "3600"
    }
  },
  "executor": {
    "ref": "master"
  },
  "smoke": {
    "smoke1": {
      "repository": "https://gitcode.com/Ascend/pytest-infra.git",
      "ref": "main",
      "ini": "resources/pytest_mindsdk_index_910B.ini",
      "environment_mode": "scheduled",
      "deploy_model": "Dislocated",
      "log_conf": null
    },
    "smoke2": {
      "repository": "https://gitcode.com/Ascend/pytest-infra.git",
      "ref": "main",
      "ini": "resources/pytest_mindsdk_index_310P_2.ini",
      "environment_mode": "fixed",
      "architecture": "x86",
      "npu": "310P",
      "deploy_model": "Dislocated",
      "log_conf": null
    },
    "smoke3": {
      "repository": "https://gitcode.com/Ascend/pytest-infra.git",
      "ref": "main",
      "ini": "resources/pytest_mindsdk_index_310P_1.ini",
      "environment_mode": "fixed",
      "architecture": "arm",
      "npu": "310P",
      "deploy_model": "Dislocated",
      "log_conf": null
    }
  }
}
NIGHTLY_CONFIG_JSON
set -eu
cat > .nightly/context/nightly_common.py <<'NIGHTLY_COMMON_PY'
"""Shared Nightly configuration, identity and artifact validation; no stage execution."""

import hashlib
import json
import re
import subprocess
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

ROOT = Path.cwd().resolve()
WORK = ROOT / '.nightly'
GROUPS = ('smoke1', 'smoke2', 'smoke3')
ARCHES = {'x86': 'x86_64', 'arm': 'aarch64'}
CONFIG = Path(__file__).with_name('nightly_indexsdk.json')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run(*args, cwd=None, env=None, capture=False):
    return subprocess.run(
        [str(arg) for arg in args],
        cwd=cwd,
        env=env,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    ).stdout


def safe_relative(value):
    path = PurePosixPath(value)
    require(
        value and not path.is_absolute() and '..' not in path.parts and '\\' not in value,
        f'Expected a relative path: {value!r}',
    )
    return value


def repository_url(value):
    parts = urlsplit(value)
    require(
        parts.scheme == 'https'
        and parts.hostname
        and not parts.username
        and not parts.password
        and not parts.query
        and not parts.fragment,
        'Repository URLs must be HTTPS without credentials',
    )


def validate_config(config):
    missing = []
    for key in ('runner_label',):
        if not config['image'][key]:
            missing.append(f'image.{key}')
    oidc = config['image']['oidc']
    for key in ('account_id', 'region', 'provider_name', 'audience', 'agency_name', 'duration_seconds'):
        if not oidc[key]:
            missing.append(f'image.oidc.{key}')
    require(not missing, 'Fill required Nightly configuration: ' + ', '.join(missing))
    require(
        all(isinstance(value, str) and '\n' not in value and '\r' not in value for value in oidc.values()),
        'OIDC configuration must contain single-line strings',
    )
    require(
        oidc['duration_seconds'].isdigit() and 900 <= int(oidc['duration_seconds']) <= 43200,
        'OIDC duration_seconds must be between 900 and 43200',
    )
    require(
        config['image']['repository'].split('/')[0] == f"swr.{oidc['region']}.myhuaweicloud.com",
        'OIDC region differs from the SWR registry',
    )
    repository_url(config['image']['source_repository'])
    for key in ('dockerfile', 'context'):
        safe_relative(config['image'][key])
    require(config['image']['platform'] == 'linux/arm64', 'The legacy Dockerfile supports ARM64 only')
    require(
        re.fullmatch(r'swr\.[a-z0-9.-]+/[a-z0-9_./-]+', config['image']['repository']), 'Invalid SWR image repository'
    )
    for group in GROUPS:
        case = config['smoke'][group]
        repository_url(case['repository'])
        safe_relative(case['ini'])
        require(case['environment_mode'] in ('fixed', 'scheduled'), f'Invalid environment mode: {group}')
        if case['environment_mode'] == 'fixed':
            require(case['architecture'] in ARCHES, f'Invalid fixed-device architecture: {group}')
            require(case['npu'] in ('310P', '910B'), f'Invalid fixed-device NPU: {group}')
        require(case['deploy_model'] in ('Co-located', 'Dislocated'), f'Invalid deployment model: {group}')



def verify_checkout(repository, ref, destination):
    repository_url(repository)
    require(ref and not ref.startswith('-') and not any(char.isspace() for char in ref), 'Invalid Git ref')
    require((destination / '.git').exists(), f'Git clone did not prepare: {destination}')
    origin = run('git', '-C', destination, 'config', '--local', '--get', 'remote.origin.url', capture=True).strip()
    require(origin.removesuffix('.git') == repository.removesuffix('.git'), 'Cloned repository mismatch')
    actual = run('git', '-C', destination, 'rev-parse', 'HEAD', capture=True).strip()
    require(not re.fullmatch(r'[0-9a-f]{40}', ref) or actual == ref, 'Source commit mismatch')
    return actual


def context():
    value = read_json(WORK / 'context/context.json')
    require(
        value['product'] == 'IndexSDK' and re.fullmatch(r'[0-9]+-[0-9a-f]{32}', value['run_key']),
        'Invalid run identity',
    )
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', value['version']), 'Invalid version')
    require(
        value['obs_prefix'] == f"obs://mindcluster/IndexSDK/actions_daily/{value['version']}/{value['run_key']}",
        'OBS prefix differs from this run',
    )
    return value


def identity(data):
    return {key: data[key] for key in ('product', 'version', 'run_key', 'source_commit')}


def verify_identity(record, data):
    require(record.get('run_key') == data['run_key'], 'Cross-run identity mismatch')


def validate_manifest(manifest, data, arch):
    verify_identity(manifest, data)
    require(manifest['architecture'] == arch, 'Package architecture mismatch')
    expected = f"Ascend-mindxsdk-mxindex_{data['version']}_linux-{ARCHES[arch]}.run"
    names = {expected, expected + '.json', expected + '.sha256sum'}
    require(
        len(manifest['objects']) == 3 and {item['filename'] for item in manifest['objects']} == names,
        'Incomplete or unexpected package object set',
    )
    for item in manifest['objects']:
        require(re.fullmatch(r'[0-9a-f]{64}', item['sha256']), 'Invalid object checksum')
        parent, filename = item['object_uri'].rsplit('/', 1)
        require(
            filename == item['filename']
            and parent == f"{data['obs_prefix']}/{arch}",
            'Object outside this run',
        )


NIGHTLY_COMMON_PY
