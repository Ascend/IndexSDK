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
IMAGE=swr.cn-north-4.myhuaweicloud.com/atlas-ci/common:latest
PREVIOUS=a082bad02669dba7f76fc398d43d8706fe5a3c0ec7f7903a879670d7869baddc
DEFAULT_ID=''
KEEPALIVE_ID=''
cleanup() {
  if [ -n "$DEFAULT_ID" ]; then docker rm -f "$DEFAULT_ID" >/dev/null 2>&1 || true; fi
  if [ -n "$KEEPALIVE_ID" ]; then docker rm -f "$KEEPALIVE_ID" >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT

echo '=== Previous failed container ==='
if docker inspect "$PREVIOUS" >/dev/null 2>&1; then
  docker inspect "$PREVIOUS" --format 'State={{json .State}} ImageID={{.Image}}'
else
  echo 'PREVIOUS_CONTAINER_UNAVAILABLE: cleaned up or assigned to another runner'
fi

# Preserve the locally cached image when possible. Pulling latest
# first could hide the image used by the failed job.
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo 'No cached image; pulling current tag for reproduction'
  docker pull "$IMAGE"
fi
IMAGE_ID=$(docker image inspect "$IMAGE" --format '{{.Id}}')
docker image inspect "$IMAGE_ID" --format 'ID={{.Id}} OS={{.Os}} Arch={{.Architecture}} Digests={{json .RepoDigests}}'
# Docker may omit optional Config keys entirely. The index
# function handles missing keys without aborting the template.
docker image inspect "$IMAGE_ID" --format 'Entrypoint={{json (index .Config "Entrypoint")}} Cmd={{json (index .Config "Cmd")}}'

echo '=== Default image startup ==='
DEFAULT_FAILED=0
if DEFAULT_ID=$(docker create --user root "$IMAGE_ID"); then
  if docker start "$DEFAULT_ID"; then
    sleep 2
  else
    echo 'DEFAULT_START_FAILED'
    DEFAULT_FAILED=1
  fi
  docker inspect "$DEFAULT_ID" --format 'State={{json .State}}'
  docker logs --tail 50 "$DEFAULT_ID" 2>&1 || true
  if [ "$(docker inspect "$DEFAULT_ID" --format '{{.State.Running}}')" != true ]; then
    echo 'DEFAULT_NOT_RUNNING: inspect exit code and logs above'
    DEFAULT_FAILED=1
  fi
else
  echo 'DEFAULT_CREATE_FAILED: check whether the image has a default command'
  DEFAULT_FAILED=1
fi

echo '=== Explicit shell keepalive ==='
KEEPALIVE_ID=$(docker create --user root --entrypoint /bin/sh "$IMAGE_ID" -c 'sleep 120')
if ! docker start "$KEEPALIVE_ID"; then
  echo 'KEEPALIVE_START_FAILED'
  docker inspect "$KEEPALIVE_ID" --format 'State={{json .State}}'
  docker logs --tail 50 "$KEEPALIVE_ID" 2>&1 || true
  exit 1
fi
sleep 2
docker inspect "$KEEPALIVE_ID" --format 'State={{json .State}}'
if ! docker exec "$KEEPALIVE_ID" /bin/sh -c 'printf "CONTAINER_EXEC_OK\n"; uname -m; python3 --version'; then
  echo 'KEEPALIVE_EXEC_FAILED'
  docker logs --tail 50 "$KEEPALIVE_ID" 2>&1 || true
  exit 1
fi
if docker exec "$KEEPALIVE_ID" python3 -c 'import paramiko; print("PARAMIKO_AVAILABLE")'; then
  echo 'SSH_CLIENT_READY'
else
  echo 'PARAMIKO_MISSING: connectivity workflow will need its dependency installation step'
fi
if [ "$DEFAULT_FAILED" = 1 ]; then
  echo 'DEFAULT_EXIT_KEEPALIVE_OK: image can run with an explicit long-lived command; compare runner startup settings'
else
  echo 'BOTH_STARTUPS_OK: startup issue did not reproduce on this runner with this image ID'
fi
