#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under Mulan PSL v2. See the repository LICENSE for details.

set -euo pipefail

usage() {
    echo "Usage: bash $0 ACCEPTANCE_ROOT DEVICE [all|scifact|trec-covid|msmarco] [BEIR_ARCHIVE_DIR]"
    echo "Use the original BM25 acceptance tree and optional official BEIR ZIP files."
    echo "Set MXINDEX_HOME, FAISS_HOME and GTEST_HOME in the CANN test environment first."
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
if [[ $# -lt 2 || $# -gt 4 || ! ${2:-} =~ ^[0-9]+$ ]]; then
    usage >&2
    exit 2
fi

acceptance_root=$(cd -- "$1" && pwd -P)
device=$2
case ${3:-all} in
    all) datasets=(scifact trec-covid msmarco) ;;
    scifact|trec-covid|msmarco) datasets=("$3") ;;
    *) usage >&2; exit 2 ;;
esac

archive_dir=${4:-}
if [[ -n $archive_dir ]]; then
    archive_dir=$(cd -- "$archive_dir" && pwd -P)
    for dataset in "${datasets[@]}"; do
        if [[ ! -f "$archive_dir/$dataset.zip" ]]; then
            echo "Missing official archive $archive_dir/$dataset.zip" >&2
            exit 2
        fi
    done
fi

if [[ ! -f "$acceptance_root/standalone/beir_real.py" || ! -f "$acceptance_root/tools/a5_environment.py" ||
      ! -f "$acceptance_root/reference_only/bm25s_original/source.json" ]]; then
    echo "Expected the original BM25 acceptance tree at $acceptance_root" >&2
    exit 2
fi

: "${MXINDEX_HOME:?Set MXINDEX_HOME to the installed IndexSDK path}"
: "${FAISS_HOME:?Set FAISS_HOME to the matching Faiss installation}"
: "${GTEST_HOME:?Set GTEST_HOME to the GTest installation}"
: "${ASCEND_HOME_PATH:?Load the CANN environment before running the BM25 test}"
atc=$(command -v atc) || { echo "CANN atc is unavailable" >&2; exit 2; }
atc=$(realpath -- "$atc")
toolkit_home="$ASCEND_HOME_PATH/$(uname -m)-linux"
[[ -f "$toolkit_home/include/acl/acl.h" ]] || toolkit_home=$ASCEND_HOME_PATH
tools_dir="$(cd -- "$MXINDEX_HOME" && pwd -P)/tools"
index_builder="$tools_dir/bm25_build_index.py"
data_tool="$tools_dir/bm25_prepare_dataset.py"
model_tool="$tools_dir/bm25_generate_model.py"
if [[ ! -f $index_builder || ! -f $data_tool || ! -f $model_tool ]]; then
    echo "Expected the BM25 preprocessing, index builder and model generator in $tools_dir" >&2
    exit 2
fi
examples_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
mkdir -p "$acceptance_root/results"
run_root=$(mktemp -d "$acceptance_root/results/indexsdk_beir_XXXXXX")
echo "BM25 test output $run_root"
unset MX_INDEX_USE_ONLINEOP

cmake -S "$examples_dir" -B "$run_root/build" \
    -DCMAKE_CXX_COMPILER="${CXX:-g++}" -DMXINDEX_HOME="$MXINDEX_HOME" \
    -DFAISS_HOME="$FAISS_HOME" -DGTEST_HOME="$GTEST_HOME" -DTOOLKIT_HOME="$toolkit_home" 2>&1 | tee "$run_root/configure.log"
cmake --build "$run_root/build" --target TestAscendIndexBm25Performance -j8 2>&1 | tee "$run_root/build.log"
runner="$run_root/build/TestAscendIndexBm25Performance"

generate_models() (
    local input=$1 model_dir=$2 parameters
    local -a model_args
    parameters=$("$runner" --describe "$input")
    mkdir -p "$model_dir"
    printf '%s\n' "$parameters" > "$model_dir/model-parameters.txt"
    read -r -a model_args <<< "$parameters"
    cd "$model_dir"
    python3 -B "$model_tool" "${model_args[@]}" -t Ascend950PR --atc "$atc" 2>&1 | tee atc.log
)

for dataset in "${datasets[@]}"; do
    dataset_dir="$run_root/$dataset"
    prepare_args=(--acceptance-root "$acceptance_root" --dataset "$dataset"
        --sdk-tools "$tools_dir" --output "$dataset_dir")
    if [[ -n $archive_dir ]]; then
        prepare_args+=(--archive "$archive_dir/$dataset.zip")
    fi
    python3 -B -u "$examples_dir/bm25_beir_benchmark.py" "${prepare_args[@]}" \
        2>&1 | tee "$run_root/$dataset-prepare.log"

    quality="$run_root/$dataset-quality"
    generate_models "$dataset_dir/quality" "$quality"
    MX_INDEX_MODELPATH="$quality/op_models" \
        "$runner" --verify-quality "$dataset_dir/quality" "$device" "$quality" \
        2>&1 | tee "$quality/device.log"

    performance="$run_root/$dataset-performance"
    generate_models "$dataset_dir/performance" "$performance"
    MX_INDEX_MODELPATH="$performance/op_models" \
        "$runner" "$dataset_dir/performance" "$device" "$performance/report.json" 5 30 \
        2>&1 | tee "$performance/device.log"
    echo "PASS $dataset $performance/report.json"
done
