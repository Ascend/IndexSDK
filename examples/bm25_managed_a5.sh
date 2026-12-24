#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under Mulan PSL v2. See the repository LICENSE for details.

set -eo pipefail

usage()
{
    echo "Usage: bash examples/bm25_managed_a5.sh /path/to/scifact.zip [device_id]"
    echo "Set BM25_DT_NPU_TYPE to the ATC model, e.g. 910B2 (A2) or 910_9382 (A3). Default: Ascend950PR."
    echo "Set BM25_TIMING_ROUNDS=7 to include stage and end-to-end timings."
    echo "Set BM25_PR_CHECK=1 to include boundary tests, full SciFact and the offline OM example."
    echo "Set BM25_FULL_CHECK=1 to also check retrieval quality and compare performance with BM25S."
}

fail()
{
    printf '%s\n' "$*" >&2
    exit 1
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
if (( $# < 1 || $# > 2 )); then
    usage >&2
    exit 2
fi

device=${2:-0}
full_check=${BM25_FULL_CHECK:-0}
pr_check=${BM25_PR_CHECK:-0}
timing_rounds=${BM25_TIMING_ROUNDS:-0}
[[ $full_check == 0 || $full_check == 1 ]] || fail "BM25_FULL_CHECK 须为 0 或 1。"
if [[ $full_check == 1 ]]; then
    pr_check=1
    timing_rounds=${BM25_TIMING_ROUNDS:-7}
fi
[[ $device =~ ^[0-9]+$ ]] || fail "设备号须为非负整数。"
[[ $timing_rounds =~ ^(0|[1-9][0-9]?|100)$ ]] || fail "BM25_TIMING_ROUNDS 须为 0 到 100。"
[[ $pr_check == 0 || $pr_check == 1 ]] || fail "BM25_PR_CHECK 须为 0 或 1。"
npu_type=${BM25_DT_NPU_TYPE:-Ascend950PR}
case "$npu_type" in
    910B[1-4]|910B4-1) ops_type=A2; unit=ascend910b ;;
    910_93[6-9]2) ops_type=A3; unit=ascend910_93 ;;
    Ascend950PR) ops_type=Ascend950; unit=ascend950 ;;
    *) fail "Unsupported BM25_DT_NPU_TYPE=$npu_type" ;;
esac
[[ -f $1 && -r $1 ]] || fail "找不到可读取的 SciFact ZIP：$1"
archive=$(realpath -- "$1")
examples=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(dirname -- "$examples")
sdk_src="$repo/feature_retrieval/src/ascendfaiss"
runner_src="$examples/TestAscendIndexBm25Managed.cpp"

[[ -f $runner_src ]] || fail "源码缺少 $runner_src。请使用包含 BM25 批量新增的代码。"
cr_path=feature_retrieval/src/ascendfaiss/third_party/CRoaring
[[ -f $repo/$cr_path/amalgamation.sh ]] || fail "缺少 CRoaring。请在 $repo 执行 git submodule update --init -- $cr_path"

cann_env=${CANN_ENV:-}
if [[ -n $cann_env ]]; then
    [[ -f $cann_env && -r $cann_env ]] || fail "找不到 CANN_ENV 指定的环境脚本 $cann_env"
elif [[ ! -d ${ASCEND_HOME_PATH:-} || ! -d ${ASCEND_OPP_PATH:-} ]]; then
    candidates=(
        /usr/local/Ascend/cann-9.2.0/set_env.sh
        /usr/local/Ascend/cann-9.3.0/set_env.sh
        /usr/local/Ascend/ascend-toolkit/set_env.sh
        /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
        /usr/local/Ascend/cann/set_env.sh
        "$HOME/Ascend/ascend-toolkit/set_env.sh"
        "$HOME/Ascend/cann/set_env.sh"
    )
    for home in "${ASCEND_HOME_PATH:-}" "${ASCEND_TOOLKIT_HOME:-}"; do
        if [[ -n $home ]]; then
            candidates=("$home/set_env.sh" "$home/../set_env.sh" "${candidates[@]}")
        fi
    done
    for candidate in "${candidates[@]}"; do
        if [[ -f $candidate && -r $candidate ]]; then
            cann_env=$candidate
            break
        fi
    done
    [[ -n $cann_env ]] || fail '找不到 CANN 环境脚本。请加载本机 CANN 环境或通过 CANN_ENV 指定 set_env.sh。'
fi
if [[ -n $cann_env ]]; then
    echo "加载 CANN 环境 $cann_env"
    # shellcheck disable=SC1090
    source "$cann_env"
fi
cann_home=${ASCEND_HOME_PATH:-}
[[ -d $cann_home ]] || fail "CANN 环境未提供有效的 ASCEND_HOME_PATH。"
cann_host="$cann_home/$(uname -m)-linux"
[[ -d $cann_host/lib64 ]] || cann_host=$cann_home
[[ -r $cann_host/include/acl/acl.h && -d $cann_host/lib64 ]] || fail "缺少 CANN 主机头文件或 lib64：$cann_host"

faiss_home=${FAISS_HOME:-/usr/local/faiss/faiss1.14.1}
openblas=${OPENBLAS:-/opt/OpenBLAS}
jobs=${JOBS:-8}
[[ -r $faiss_home/include/faiss/Index.h ]] || fail "找不到 Faiss 头文件。请检查 FAISS_HOME=$faiss_home"
[[ -r $openblas/lib/libopenblas.so ]] || fail "找不到 libopenblas.so。请检查 OPENBLAS=$openblas"
for tool in cmake g++ python3; do
    command -v "$tool" >/dev/null || fail "缺少命令 $tool。"
done
if [[ $pr_check == 1 ]]; then
    atc=$(command -v atc) || fail '找不到 atc。请加载 CANN 开发环境后运行离线 OM 验收。'
fi
if [[ $full_check == 1 ]]; then
    acceptance_root=${BM25_ACCEPTANCE_ROOT:-}
    if [[ -z $acceptance_root ]]; then
        [[ $archive == */results/scifact_data_01/* ]] || fail '请用 BM25_ACCEPTANCE_ROOT 指定测试数据和参考结果所在的目录。'
        acceptance_root=${archive%/results/scifact_data_01/*}
    fi
    legacy_root=${BM25_LEGACY_ROOT:-$(dirname -- "$acceptance_root")/bm25-npu}
    real_root="$acceptance_root/results"
    cpu_params="$legacy_root/results/bm25s_numba_py39"
    cpu_indexes="$real_root/concentrated_preindex_02/performance"
    cpu_worker="$acceptance_root/standalone/bm25s_benchmark.py"
    quality_reference="$acceptance_root/evidence/concentrated_preindex_a5_20261106.json"
    required=("$cpu_params/installation.json" "$cpu_worker" "$quality_reference")
    for dataset in scifact trec_covid msmarco; do
        data="$real_root/${dataset}_data_01"
        required+=("$data/preparation.json" "$data/quality/qids.json" "$data/quality/index/doc_norm.bin"
            "$data/performance/preparation_report.json")
    done
    for input in score_bitmap_scales1/inputs/{8192,65536} large_scale_close1/inputs/10000000; do
        required+=("$legacy_root/results/$input/preparation_report.json")
    done
    for dataset in sparse8192 sparse65536 synthetic10m scifact trec_covid msmarco; do
        required+=("$cpu_indexes/$dataset/bm25s_index/report.json")
    done
    missing=0
    for file in "${required[@]}"; do
        if [[ ! -f $file || ! -r $file ]]; then
            printf '无法读取测试文件 %s\n' "$file" >&2
            missing=1
        fi
    done
    [[ $missing == 0 ]] || fail '请检查 BM25_ACCEPTANCE_ROOT 和 BM25_LEGACY_ROOT 指向的目录。'
fi

work_root=${BM25_WORK_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/indexsdk/bm25-a5}
mkdir -p -- "$work_root"
work_root=$(cd -- "$work_root" && pwd -P)
run_dir=$(mktemp -d "$work_root/run-XXXXXX")
echo "日志和验收结果目录 $run_dir"

run_stage()
{
    local stage=$1
    shift
    local log="$run_dir/$stage.log"
    echo "运行 $stage，日志 $log"
    if ! "$@" >"$log" 2>&1; then
        tail -n 60 -- "$log" >&2
        fail "失败阶段 $stage，完整日志 $log"
    fi
}

build_dir="$run_dir/build"
cache_locked=false
if revision=$(git -C "$repo" rev-parse HEAD 2>/dev/null) &&
    git -C "$repo" diff --quiet HEAD -- feature_retrieval examples/TestAscendIndexBm25Managed.cpp &&
    command -v flock >/dev/null; then
    build_key=$(printf '%s\n' "$repo" "$revision" "$cann_home" "$cann_host" "$faiss_home" "$openblas" "$ops_type" | sha256sum)
    build_dir="$work_root/build-${build_key:0:16}"
    mkdir -p -- "$build_dir"
    exec 9>"$build_dir/.lock"
    flock 9
    cache_locked=true
fi

export LD_LIBRARY_PATH="$faiss_home/lib:$faiss_home/lib64:$openblas/lib:$cann_host/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
runner="$build_dir/TestAscendIndexBm25Managed"
vendor="$build_dir/ops/makepkg/packages/vendors/mxIndex"
op_api="$vendor/op_api/lib/libcust_opapi.so"
kernel_info="$vendor/op_impl/ai_core/tbe/kernel/config/$unit/binary_info_config.json"
export LD_LIBRARY_PATH="$build_dir/host:$LD_LIBRARY_PATH"

if [[ -f $build_dir/.ready && -x $runner && -r $op_api && -r $kernel_info && -r $build_dir/host/libascendfaiss.so ]]; then
    echo "复用已构建的 BM25 主机库、算子和验收程序。"
else
    run_stage host-configure cmake -S "$sdk_src/ascendhost" -B "$build_dir/host" \
        -DASCEND_TOOLKIT_PATH="$cann_host" -DFAISS_HOME="$faiss_home" -DBUILD_ASCEND_SEARCH=OFF -DBUILD_OCK=OFF \
        -DCMAKE_CXX_STANDARD_LIBRARIES:STRING="$openblas/lib/libopenblas.so"
    run_stage host-build cmake --build "$build_dir/host" --target ascendfaiss_host -j"$jobs"
    run_stage ops-configure cmake -S "$sdk_src/ops" -B "$build_dir/ops" \
        -DNPU_TYPE="$ops_type" -DASCEND_TOOLKIT_PATH="$cann_home"
    run_stage ops-build cmake --build "$build_dir/ops" --target prepare_op_package -j"$jobs"
    [[ -r $op_api && -r $kernel_info ]] || fail "算子包缺少 BM25 二进制。请查看 $run_dir/ops-build.log"

    public_headers="$build_dir/include/faiss/ascend"
    install -D "$sdk_src/ascendhost/include/index/AscendIndexBm25.h" "$public_headers/AscendIndexBm25.h"
    install -D "$sdk_src/common/ErrorCode.h" "$public_headers/ErrorCode.h"
    run_stage runner-build g++ -std=c++14 -O2 -pthread -I"$build_dir/include" -I"$cann_host/include" \
        "$runner_src" -L"$build_dir/host" -L"$cann_host/lib64" -lascendfaiss -lascendcl -o "$runner"
    touch -- "$build_dir/.ready"
fi

if $cache_locked; then
    flock -u 9
    exec 9>&-
fi
export ASCEND_CUSTOM_OPP_PATH="$vendor"
check_args=()
if [[ $pr_check == 1 ]]; then
    check_args+=(--pr-check)
fi
run_stage scifact python3 -B "$examples/bm25_managed_test.py" --archive "$archive" --runner "$runner" \
    --device "$device" --output "$run_dir/scifact" --timing-rounds "$timing_rounds" "${check_args[@]}"
grep -E '^(PASS |TIMING |COMPARISON |TIMING_REPORT )' "$run_dir/scifact.log"

if [[ $pr_check == 1 ]]; then
    legacy="$run_dir/legacy-om"
    mkdir -p -- "$legacy/op_models"
    run_stage legacy-runner-build g++ -std=c++14 -O2 -pthread -I"$build_dir/include" -I"$cann_host/include" \
        "$examples/TestAscendIndexBm25.cpp" -L"$build_dir/host" -L"$cann_host/lib64" -lascendfaiss -lascendcl \
        -o "$legacy/TestAscendIndexBm25"
    (
        cd "$legacy"
        run_stage legacy-models python3 -B "$sdk_src/tools/bm25_generate_model.py" --atc "$atc" \
            --docs 8193 --vocab-size 2 --posting-count 5 --query-count 4 --max-query-words 8 --top-k 3 -t "$npu_type"
    )
    run_stage legacy-search env -u MX_INDEX_USE_ONLINEOP MX_INDEX_MODELPATH="$legacy/op_models" \
        "$legacy/TestAscendIndexBm25" "$device"
    grep '^PASS:' "$run_dir/legacy-search.log"
fi

if [[ $full_check == 1 ]]; then
    benchmark_runner="$run_dir/TestAscendIndexBm25Performance"
    profile_sdk="$run_dir/sdk"
    mkdir -p -- "$profile_sdk/host/lib"
    ln -s -- "$build_dir/host/libascendfaiss.so" "$profile_sdk/host/lib/libascendfaiss.so"
    ln -s -- "$sdk_src/tools" "$profile_sdk/tools"
    run_stage performance-runner-build g++ -std=c++14 -O2 -pthread -I"$build_dir/include" -I"$cann_host/include" \
        "$examples/TestAscendIndexBm25Performance.cpp" -L"$build_dir/host" -L"$cann_host/lib64" \
        -lascendfaiss -lascendcl -o "$benchmark_runner"
    full_status=0
    profile_args=(--sdk "$profile_sdk" --runner "$benchmark_runner" --real-root "$real_root" --device "$device" --atc "$atc")
    profile_args+=(--npu-type "$npu_type")
    if ! python3 -B "$examples/bm25_quality.py" "${profile_args[@]}" --reference "$quality_reference" \
        --output "$run_dir/quality" 2>&1 | tee "$run_dir/quality.log"; then
        full_status=1
    fi
    if ! python3 -B "$examples/bm25_performance.py" "${profile_args[@]}" --legacy-root "$legacy_root" \
        --bm25s-script "$cpu_worker" --bm25s-index-root "$cpu_indexes" --bm25s-dependency-dir "$cpu_params" \
        --require-acceptance --output "$run_dir/performance" 2>&1 | tee "$run_dir/performance.log"; then
        full_status=1
    fi
    echo "BM25_FULL_CHECK_EXIT=$full_status 日志和验收结果目录 $run_dir"
    exit "$full_status"
fi
