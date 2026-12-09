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

set -euo pipefail
git log -1 --format='Testcase commit: %H'
node <<'JS'
const fs = require('fs');
const { GROUP: group, VERSION: version, RUN_KEY: run, OBS_PREFIX: prefix, ARCH: arch, TESTCASE_CONFIG: config } = process.env;
if (!['smoke1', 'smoke2', 'smoke3'].includes(group) || !['arm', 'x86'].includes(arch) ||
    !/^[0-9]+-[0-9a-f]{32}$/.test(run || '') || !/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(version || '') ||
    prefix !== `obs://mindcluster/IndexSDK/actions_daily/${version}/${run}` || !fs.existsSync(config)) {
  throw new Error('Invalid smoke inputs');
}
const machine = arch === 'arm' ? 'aarch64' : 'x86_64';
const filename = `Ascend-mindxsdk-mxindex_${version}_linux-${machine}.run`;
const verified = `IndexSDK checksum verified: ${run}/${filename}`;
const library = 'lib/mindsdk/index.py';
let source = fs.readFileSync(library, 'utf8').replace(/\r\n/g, '\n');
const body = [
  '        from pathlib import Path',
  '        import hashlib',
  '        import shlex',
  `        package = Path(__file__).resolve().parents[2] / 'nightly_packages' / '${filename}'`,
  '        checksum = package.with_name(package.name + ".sha256sum")',
  '        expected = checksum.read_text().split()',
  '        assert len(expected) == 2 and expected[1] == package.name, "Invalid checksum file"',
  '        digest = hashlib.sha256()',
  '        with package.open("rb") as stream:',
  '            for chunk in iter(lambda: stream.read(1024 * 1024), b""):',
  '                digest.update(chunk)',
  '        assert digest.hexdigest() == expected[0], "Package checksum mismatch"',
  '        self.exec_command("mkdir -p -- " + shlex.quote(dest_path))',
  '        for local in (package, checksum):',
  '            assert self.env.upload_file(str(local), dest_path + "/" + local.name), "Package transfer failed"',
  '        cmd = "cd " + shlex.quote(dest_path) + " && sha256sum -c " + shlex.quote(checksum.name)',
  `        result = self.exec_command(cmd + " && echo '${verified}'", timeout=timeout)`,
  `        assert "${verified}" in result.splitlines(), "Device checksum verification failed"`,
  `        return ["${filename}"]`, ''
].join('\n');
const method = /(^    def download_mxindex_pkg\(self, dest_path, request, timeout=300\):\n)[\s\S]*?(?=^    def install_mxindex_pkg\()/gm;
if ((source.match(method) || []).length !== 1) throw new Error('IndexSDK download interface changed');
source = source.replace(method, (_, signature) => signature + body + '\n');
fs.writeFileSync(library, source);
fs.mkdirSync('nightly_packages', { recursive: true });
const key = `${prefix.slice('obs://mindcluster/'.length)}/${arch}/${filename}`;
fs.appendFileSync(process.env.ATOMGIT_OUTPUT, `keys<<SMOKE_PACKAGE_KEYS\n${key}\n${key}.sha256sum\nSMOKE_PACKAGE_KEYS\n`);
console.log(`Prepared package: ${prefix}/${arch}/${filename}`);
console.log(`Smoke configuration: ${config}`);
JS
