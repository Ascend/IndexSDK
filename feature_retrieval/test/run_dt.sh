#!/bin/bash
# -------------------------------------------------------------------------
# This file is part of the IndexSDK project.
# Copyright (c) 2025-2026 Huawei Technologies Co.,Ltd.
#
# IndexSDK is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------
set -e
usage() {
    echo "Usage:"
    echo "run_dt.sh [-o openblas_path] [-f faiss_path] [-p protobuf_host_path] [-g googletest_path] [-m modelpath]"
    echo "run_dt.sh --bm25 <dt_binary> <sdk_home> <device_id> <report_dir> [gtest_filter]"
    echo "Set BM25_DT_DEVICE and BM25_DT_NPU_TYPE (e.g. 910B2, 910_9382, default Ascend950PR) for BM25 DT."
    exit 1
}

run_bm25_dt() (
    set -euo pipefail

    if [[ $# -lt 4 || $# -gt 5 ]]; then
        usage >&2
    fi

    binary=$(realpath -e -- "$1")
    sdk_home=$(realpath -e -- "$2")
    device=${3:-${BM25_DT_DEVICE:-${MX_INDEX_DEVICE:-}}}
    filter="${5:-*}"
    model_tool="$sdk_home/tools/bm25_generate_model.py"
    if [[ ! -x "$binary" || ! -r "$model_tool" || ! "$device" =~ ^[0-9]+$ ]]; then
        echo "Expected an executable BM25 DT binary, BM25 model tool and numeric device ID" >&2
        exit 1
    fi
    if ! atc=$(command -v atc); then
        echo "Source the CANN Toolkit environment before running BM25 DT" >&2
        exit 1
    fi
    atc=$(realpath -e -- "$atc")

    mkdir -p -- "$4"
    report_dir=$(mktemp -d "$(realpath -e -- "$4")/bm25-dt.XXXXXX")
    echo "BM25 DT artifacts: $report_dir"
    export LD_LIBRARY_PATH="${BM25_DT_HOST_LIB:-$sdk_home/host/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export MX_INDEX_DEVICE="$device"
    export MX_INDEX_MODELPATH="$report_dir/op_models"
    unset MX_INDEX_USE_ONLINEOP
    unset GTEST_TOTAL_SHARDS GTEST_SHARD_INDEX GTEST_REPEAT
    cd "$report_dir"

    "$binary" --gtest_filter="$filter" --gtest_list_tests | tee gtest-list.log
    expected_cases=$(awk '/^  [^[:space:]]/ { count++ } END { print count + 0 }' gtest-list.log)
    if [[ "$expected_cases" -eq 0 ]]; then
        echo "The GoogleTest filter matched no BM25 device tests: $filter" >&2
        exit 1
    fi

    "$binary" --write-model-configs "$report_dir/model-configs.tsv"
    if [[ ! -s model-configs.tsv ]]; then
        echo "The BM25 DT binary did not provide any OM configurations" >&2
        exit 1
    fi

    while IFS=$'\t' read -r docs vocab postings queries words topk; do
        python3 -B "$model_tool" --docs "$docs" --vocab-size "$vocab" --posting-count "$postings" \
            --query-count "$queries" --max-query-words "$words" --top-k "$topk" \
            -t "${BM25_DT_NPU_TYPE:-Ascend950PR}" --atc "$atc" || exit $?
    done < model-configs.tsv 2>&1 | tee atc.log

    "$binary" --gtest_filter="$filter" --gtest_output=xml:"$report_dir/bm25-dt.xml" 2>&1 | tee device.log
    python3 -B - "$report_dir/bm25-dt.xml" "$expected_cases" <<'PY'
import sys
import xml.etree.ElementTree as ET

root = ET.parse(sys.argv[1]).getroot()
ran = [case for case in root.findall(".//testcase") if case.get("status") == "run"]
passed = [case for case in ran if case.find("skipped") is None and case.find("failure") is None]
expected = int(sys.argv[2])
if len(ran) != expected or len(passed) != expected:
    raise SystemExit(f"BM25 DT incomplete: selected {expected}, ran {len(ran)}, passed {len(passed)}")
print(f"BM25 DT passed {expected}/{expected}")
PY
)

if [[ "${1:-}" == --bm25 ]]; then
    shift
    run_bm25_dt "$@"
    exit
fi

openblas_path="/opt/OpenBLAS/lib"
faiss_path="/usr/local/index_dev/faiss-1.7.1/build/faiss"
protobuf_path="/usr/local/protobuf/lib/"
googletest_path="/usr/local/googletest-release-1.10.0/lib"
modelpath="/home/lijunyu/modelpath"

while getopts 'ho:f:p:g:m:' OPT; do
    case "$OPT" in
        o)
		openblas_path="$OPTARG";;
        f)
		faiss_path="$OPTARG";;
        p)
		protobuf_path="$OPTARG";;
        g)
		googletest_path="true";;
        m)
		modelpath="$OPTARG";;
        h)
		usage;;
    esac
done

echo "openblas_path: ${openblas_path}"
echo "faiss_path: ${faiss_path}"
echo "protobuf_path: ${protobuf_path}"
echo "googletest_path: ${googletest_path}"
echo "modelpath: ${modelpath}"

CUR_DIR=$(dirname "$(readlink -f "$0")")
cd ${CUR_DIR}
cd ../src/ascendfaiss/

find ./ -name "*.sh" -exec dos2unix {} \;
find ./ -name "*.sh" -exec chmod +x {} \;

mkdir -p build
cd build

bm25_dt=OFF
if [[ -n "${BM25_DT_DEVICE:-}" ]]; then
    bm25_dt=ON
fi
cmake .. -DBUILD_ASCENDCTL=OFF -DBUILD_ASCENDDEVICE=OFF -DBUILD_OPS=OFF -DBUILD_TESTS=on -DCOVERAGE=on \
    "-DENABLE_BM25_DT=$bm25_dt"
make -j

export MX_INDEX_MODELPATH=${modelpath}

CUR_DIR=$(dirname "$(readlink -f "$0")")

export LD_LIBRARY_PATH=${CUR_DIR}/host/lib:${openblas_path}:${faiss_path}:${protobuf_path}:${googletest_path}:$LD_LIBRARY_PATH

export ASCEND_SLOG_PRINT_TO_STDOUT=1

CTEST_OUTPUT_ON_FAILURE=1 make test

make mxindex-lcov

cp -r cover_report ../../../test/
cp -r ./test/test_detail.xml ../../../test
