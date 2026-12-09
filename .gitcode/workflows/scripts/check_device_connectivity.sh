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

python3 -u - <<'PY'
import json
import logging
import os
import socket
import subprocess
import sys
import time

# Avoid library tracebacks containing device addresses or credentials.
logging.getLogger('paramiko').setLevel(logging.CRITICAL)


def parse_resource(raw):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Match pytest-orch's legacy unquoted object format, including
    # backtick-wrapped values and empty passwords. Never eval secrets.
    result, stack = [], []
    index, expect = 0, 'key'
    while index < len(raw):
        char = raw[index]
        if char in '{[':
            result.append(char)
            stack.append(char)
            expect = 'key' if char == '{' else 'value'
        elif char in '}]':
            if expect == 'value' and result and result[-1] == ':':
                result.append('""')
            result.append(char)
            if stack:
                stack.pop()
            expect = 'key' if stack and stack[-1] == '{' else 'none'
        elif char == ',':
            if expect == 'value' and result and result[-1] == ':':
                result.append('""')
            result.append(char)
            expect = 'key' if stack and stack[-1] == '{' else 'value'
        elif char == ':':
            result.append(char)
            expect = 'value'
        elif not char.isspace():
            start = index
            delimiters = '{}[]:,' if expect == 'key' else '{}[],'
            while index < len(raw) and raw[index] not in delimiters:
                index += 1
            value = raw[start:index].strip()
            if len(value) >= 2 and value[0] == value[-1] == '`':
                value = value[1:-1]
            result.append(json.dumps(value))
            continue
        index += 1
    return json.loads(''.join(result))


def check(machine, index):
    label = f'device[{index}]'
    stage = 'CONFIG'
    started = time.monotonic()
    client = None
    try:
        host = machine['ip']
        port = int(machine.get('port', 22))
        user = machine['username']
        if not host or not user or not 1 <= port <= 65535:
            raise ValueError('Invalid device configuration')
        stage = 'SSH_AUTH'
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        client.connect(
            hostname=host, port=port, username=user,
            password=machine.get('password', ''),
            timeout=10, banner_timeout=10, auth_timeout=10,
            look_for_keys=False, allow_agent=False,
        )
        print(f'{label} SSH_AUTH PASS', flush=True)
        stage = 'REMOTE_COMMAND'
        _, stdout, _ = client.exec_command(
            'printf "INDEXSDK_CONNECTIVITY_OK\\n"', timeout=10,
        )
        marker = stdout.read(128).decode('utf-8').strip()
        status = stdout.channel.recv_exit_status()
        if status != 0 or marker != 'INDEXSDK_CONNECTIVITY_OK':
            raise RuntimeError('Remote command did not succeed')
        print(f'{label} REMOTE_COMMAND PASS ({time.monotonic() - started:.1f}s)')
        return True
    except Exception as error:
        # Print only the type; exception messages can contain secrets.
        print(f'{label} {stage} FAIL: {type(error).__name__} '
              f'({time.monotonic() - started:.1f}s)', flush=True)
        return False
    finally:
        if client is not None:
            client.close()


def main():
    group = os.environ['GROUP']
    print(f'{group}: checking the first device pool, as pytest-orch does')
    try:
        resource = parse_resource(os.environ.get('ENV_DEVICE_RESOURCE', '').strip())
        if not isinstance(resource, dict) or not resource:
            raise ValueError('Missing device resource')
        machines = next(iter(resource.values()))
        if not isinstance(machines, list) or not machines:
            raise ValueError('Empty or invalid first device pool')
        if not all(isinstance(machine, dict) for machine in machines):
            raise ValueError('Invalid device entry')
    except Exception as error:
        print(f'{group} CONFIG FAIL: {type(error).__name__}; '
              'check the corresponding ENV_DEVICE_RESOURCE secret')
        return 1
    # Check every TCP endpoint before any third-party dependency download.
    reachable = []
    for index, machine in enumerate(machines, 1):
        stage = 'CONFIG'
        try:
            host = machine['ip']
            port = int(machine.get('port', 22))
            if not isinstance(host, str) or not host or not 1 <= port <= 65535:
                raise ValueError('Invalid endpoint')
            stage = 'TCP'
            with socket.create_connection((host, port), timeout=10):
                pass
            print(f'device[{index}] TCP PASS', flush=True)
            reachable.append(index)
        except Exception as error:
            print(f'device[{index}] {stage} FAIL: {type(error).__name__}', flush=True)
    if not reachable:
        print(f'{group}: no reachable TCP endpoints; skipping SSH dependencies')
        return 1

    global paramiko
    try:
        import paramiko
    except ImportError:
        print('SSH_DEPENDENCY_INSTALL: TCP already passed; preparing SSH client', flush=True)
        try:
            subprocess.run(
                [sys.executable, '-m', 'pip', 'install',
                 '--index-url', 'https://pypi.tuna.tsinghua.edu.cn/simple',
                 '--disable-pip-version-check', '--retries', '1', '--timeout', '15',
                 'paramiko>=3,<4'],
                check=True, timeout=90,
            )
            import paramiko
        except Exception as error:
            print(f'SSH_DEPENDENCY FAIL: {type(error).__name__}; '
                  'TCP results above remain valid; SSH authentication was not tested')
            return 1
    results = [check(machine, index) if index in reachable else False
               for index, machine in enumerate(machines, 1)]
    print(f'{group}: {sum(results)}/{len(results)} devices passed')
    return 0 if all(results) else 1


sys.exit(main())
PY
