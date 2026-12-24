#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under Mulan PSL v2. See the repository LICENSE for details.
"""Compare BM25 OM with original BM25S or the existing C++ runners on frozen A/B inputs."""

import argparse
import csv
import hashlib
import json
import math
import os
import shlex
import shutil
import statistics
import struct
import subprocess
import sys
from pathlib import Path

CPU_THREADS = 32
BM25S_WORKERS = {f'original_native_t{workers}': workers for workers in (1, 8, 32)}
BM25S_COMMIT = '03eac5a8fb3aa4958ce37415a4cf2220d35157f7'
ACCEPTANCE_ROUNDS, ACCEPTANCE_WARMUP, ACCEPTANCE_REPEATS = 6, 5, 30


def run(command, log, environment, directory=None):
    with log.open('w', encoding='utf-8') as output:
        result = subprocess.run(
            [str(item) for item in command],
            cwd=directory,
            env=environment,
            stdout=output,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode:
        detail = '\n'.join(log.read_text(encoding='utf-8', errors='replace').splitlines()[-30:])
        raise RuntimeError(f'Command failed ({result.returncode}), log {log}\n{detail}')


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def read_array(path, dtype):
    return [item[0] for item in struct.iter_unpack('<' + dtype, path.read_bytes())]


def check_cpu_oracle(output, source):
    for case in ('A', 'B'):
        ids = read_array(source / case / 'expected_top_ids.bin', 'i')
        scores = read_array(source / case / 'expected_top_scores.bin', 'f')
        for checkpoint in ('before_', 'after_'):
            actual = output / (checkpoint + case)
            actual_ids = read_array(actual / 'top_ids.bin', 'i')
            actual_scores = read_array(actual / 'top_scores.bin', 'f')
            if actual_ids != ids or len(actual_scores) != len(scores):
                raise ValueError(f'CPU oracle shape/ranking differs at {actual}')
            for rank, (score, expected) in enumerate(zip(actual_scores, scores)):
                if (
                    not math.isfinite(score)
                    or not math.isfinite(expected)
                    or score < 0
                    or abs(score - expected) > 1e-6 + 2e-6 * abs(expected)
                ):
                    raise ValueError(f'CPU oracle score differs at {actual}, rank {rank}')


def timing_summary(record, query_count, repeats):
    samples = record['samples']
    if len(samples) != 2 * repeats:
        raise ValueError('Unexpected number of timing samples')
    result = {}
    for case in ('A', 'B'):
        selected = [row for row in samples if row['case'] == case]
        if len(selected) != repeats or {row['cycle'] for row in selected} != set(range(repeats)):
            raise ValueError(f'Missing/duplicate {case} timing samples')
        values = sorted(row['call_wall_ms'] for row in selected)
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError('Invalid timing sample')
        result[case] = {
            'median_ms': statistics.median(values),
            'p95_ms': values[math.ceil(0.95 * len(values)) - 1],
            'search_qps': 1000 * query_count * repeats / sum(values),
        }
    return result


def model_arguments(runner, source, environment):
    result = subprocess.run(
        [str(runner), '--describe', str(source)], env=environment, text=True, capture_output=True, check=True
    )
    arguments = shlex.split(result.stdout.strip())
    names = ['--docs', '--vocab-size', '--posting-count', '--query-count', '--max-query-words', '--top-k']
    if arguments[::2] != names or len(arguments) != 12:
        raise ValueError(f'Unexpected workload description for {source}: {result.stdout}')
    dimensions = dict(zip(names, map(int, arguments[1::2])))
    padded = ((dimensions['--docs'] + 8191) // 8192) * 8192
    if padded * dimensions['--query-count'] > 2147483647 or padded // 8192 > 65536:
        raise ValueError(f'Workload exceeds BM25 model limits: {source}')
    return arguments, dimensions


def check_sdk_linkage(runner, sdk, output, environment):
    ldd = shutil.which('ldd')
    if ldd is None:
        raise RuntimeError('ldd is required to verify runtime libraries')
    linkage = subprocess.check_output([ldd, str(runner)], env=environment, text=True)
    (output / 'linkage.log').write_text(linkage, encoding='utf-8')
    if 'not found' in linkage or 'AscendCLMock' in linkage or 'libasan.' in linkage:
        raise RuntimeError(f'Runtime libraries need correction, see {output / "linkage.log"}')
    sdk_link = next((line for line in linkage.splitlines() if 'libascendfaiss.so =>' in line), None)
    if (
        sdk_link is None
        or Path(sdk_link.split('=>', 1)[1].strip().split()[0]).resolve()
        != (sdk / 'host/lib/libascendfaiss.so').resolve()
    ):
        raise RuntimeError('BM25 example loaded a different SDK library')


def workload_paths(real_root, legacy_root):
    return {
        'sparse8192': legacy_root / 'results/score_bitmap_scales1/inputs/8192',
        'sparse65536': legacy_root / 'results/score_bitmap_scales1/inputs/65536',
        'synthetic10m': legacy_root / 'results/large_scale_close1/inputs/10000000',
        'scifact': real_root / 'scifact_data_01/performance',
        'trec_covid': real_root / 'trec_covid_data_01/performance',
        'msmarco': real_root / 'msmarco_data_01/performance',
    }


def save_summary(output, rounds, cpu_roles, cpu_baseline):
    rows = []
    for name, measurements in rounds.items():
        for case in ('A', 'B'):
            om = [item['om'][case] for item in measurements]
            cpu_medians = [min(item[role][case]['median_ms'] for role in cpu_roles) for item in measurements]
            cpu_p95s = [min(item[role][case]['p95_ms'] for role in cpu_roles) for item in measurements]
            om_median = statistics.median(item['median_ms'] for item in om)
            om_p95 = statistics.median(item['p95_ms'] for item in om)
            rows.append(
                {
                    'workload': name,
                    'case': case,
                    'rounds': len(om),
                    'om_median_ms': om_median,
                    'om_p95_ms': om_p95,
                    'om_search_qps': statistics.median(item['search_qps'] for item in om),
                    'cpu_best_median_ms': statistics.median(cpu_medians),
                    'cpu_best_p95_ms': statistics.median(cpu_p95s),
                    'om_median_wins': sum(item['median_ms'] < cpu for item, cpu in zip(om, cpu_medians)),
                    'cpu_over_om_median_ratio': statistics.median(cpu_medians) / om_median,
                    'cpu_baseline': cpu_baseline,
                }
            )
    with (output / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def acceptance_cases(summary):
    results = []
    for row in summary:
        median_passed = row['rounds'] == row['om_median_wins'] == ACCEPTANCE_ROUNDS
        p95_passed = row['om_p95_ms'] < row['cpu_best_p95_ms']
        results.append(
            {
                'workload': row['workload'],
                'case': row['case'],
                'median_passed': median_passed,
                'p95_passed': p95_passed,
                'passed': median_passed and p95_passed,
            }
        )
    return results


def bm25s_indexes(root, inputs):
    indexes = {}
    for name, source in inputs.items():
        directory = (root / name / 'bm25s_index').resolve(strict=True)
        manifest = directory / 'report.json'
        built = json.loads(manifest.read_text(encoding='utf-8'))
        preparation = json.loads((source / 'preparation_report.json').read_text(encoding='utf-8'))
        if (
            built['status'] != 'original_bm25s_large_index_and_formula_checked'
            or built['index_id'] != preparation['index_id']
            or built['bm25s_source']['commit'] != BM25S_COMMIT
        ):
            raise ValueError(f'Original BM25S index does not match frozen input {source}: {manifest}')
        indexes[name] = {
            'path': str(directory),
            'index_id': built['index_id'],
            'manifest_sha256': digest(manifest),
        }
    return indexes


def bm25s_interpreter(dependency, override):
    manifest = dependency / 'installation.json'
    installation = json.loads(manifest.read_text(encoding='utf-8'))
    recorded = Path(installation['python_executable'])
    if not recorded.is_absolute():
        raise ValueError(f'Original BM25S Python path must be absolute in {manifest}')
    python = recorded if override is None else override.absolute()
    if not python.is_file():
        raise ValueError(f'Original BM25S Python executable missing: {python} (see {manifest})')
    if python.resolve() != recorded.resolve():
        raise ValueError(f'Original BM25S Python {python} differs from {recorded} recorded in {manifest}')
    return python


def check_bm25s_report(record, index, workers, arguments, query_count):
    expected = {
        'status': 'actual_original_bm25s_large_search_checked',
        'variant': 'original_native',
        'index_id': index['index_id'],
        'requested_query_workers': workers,
        'maximum_active_queries': min(workers, query_count),
        'warmup_cycles': arguments.warmup,
        'measured_cycles': arguments.repeats,
    }
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError(f'Original BM25S report does not match {index["path"]}, {workers} workers')
    if record['source_sha256']['commit'] != BM25S_COMMIT or not record['compiled_signatures'].get('original_retrieval'):
        raise ValueError(f'Original BM25S source or Numba signature not verified for {index["path"]}')


def benchmark(arguments):
    if sys.platform != 'linux':
        raise RuntimeError('Actual OM performance execution requires the Linux/CANN environment')
    if not (1 <= arguments.rounds <= 100 and 1 <= arguments.warmup <= 10000 and 10 <= arguments.repeats <= 100000):
        raise ValueError('Invalid rounds/warmup/repeats')
    runner = arguments.runner.resolve(strict=True)
    sdk = arguments.sdk.resolve(strict=True)
    paths = {
        name: path.resolve(strict=True)
        for name, path in workload_paths(arguments.real_root, arguments.legacy_root).items()
    }
    native = arguments.bm25s_script is not None
    if native:
        cpu_baseline = 'original_native_bm25s'
        cpu_roles = tuple(BM25S_WORKERS)
        bm25s_script = arguments.bm25s_script.resolve(strict=True)
        bm25s_dependency = arguments.bm25s_dependency_dir.resolve(strict=True)
        bm25s_python = bm25s_interpreter(bm25s_dependency, arguments.bm25s_python)
        bm25s_command = [bm25s_python, '-E', '-B', '-u']
        indexes = bm25s_indexes(arguments.bm25s_index_root, paths)
        cpu_metadata = {
            'bm25s': {
                'source_commit': BM25S_COMMIT,
                'script': str(bm25s_script),
                'script_sha256': digest(bm25s_script),
                'python': str(bm25s_python),
                'dependency_dir': str(bm25s_dependency),
                'dependency_record_sha256': digest(bm25s_dependency / 'installation.json'),
                'query_workers': list(BM25S_WORKERS.values()),
                'indexes': indexes,
            },
        }
        odd_order = ('om', *cpu_roles)
    else:
        cpu_baseline = 'optimized_cpp'
        cpu_runners = {
            role: (arguments.cpu_build / name).resolve(strict=True)
            for role, name in (('cpu', 'bm25_cpu_search_benchmark'), ('cpu_directory', 'bm25_directory_cpu_benchmark'))
        }
        cpu_roles = tuple(cpu_runners)
        cpu_metadata = {
            'cpu_threads': CPU_THREADS,
            'cpu_runner_sha256': {name: digest(path) for name, path in cpu_runners.items()},
        }
        odd_order = ('cpu', 'om', 'cpu_directory')
    generator = (sdk / 'tools/bm25_generate_model.py').resolve(strict=True)
    output = arguments.output.absolute()
    output.mkdir(parents=True, exist_ok=False)
    environment = os.environ.copy()
    environment.pop('MX_INDEX_USE_ONLINEOP', None)
    environment['ASCEND_GLOBAL_LOG_LEVEL'] = '3'
    environment['ASCEND_SLOG_PRINT_TO_STDOUT'] = '0'
    environment['LD_LIBRARY_PATH'] = str(sdk / 'host/lib') + ':' + environment.get('LD_LIBRARY_PATH', '')
    if native:
        run(
            bm25s_command
            + [
                '-c',
                (
                    'import sys\n'
                    'from pathlib import Path\n'
                    'from standalone.prepare_bm25s_numba import installed_record\n'
                    'installed_record(Path(sys.argv[1]))\n'
                    'print(sys.executable, sys.version)\n'
                ),
                bm25s_dependency,
            ],
            output / 'bm25s-environment.log',
            environment,
            directory=bm25s_script.parent.parent,
        )
    check_sdk_linkage(runner, sdk, output, environment)
    descriptions = {name: model_arguments(runner, path, environment) for name, path in paths.items()}
    if arguments.require_acceptance:
        for name, (_, dimensions) in descriptions.items():
            if dimensions['--query-count'] != 8 or dimensions['--top-k'] != 10:
                raise ValueError(f'Performance acceptance requires Q8/K10 for {name}')
    input_records = {
        name: {
            'path': str(path),
            'dimensions': descriptions[name][1],
            'preparation_sha256': digest(path / 'preparation_report.json'),
        }
        for name, path in paths.items()
    }
    cpu_ids = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                '-c',
                f'import json, os\nprint(json.dumps(sorted(os.sched_getaffinity(0))[:{CPU_THREADS}]))',
            ],
            env=environment,
            text=True,
        )
    )
    if arguments.require_acceptance and len(cpu_ids) != CPU_THREADS:
        raise ValueError(f'Performance acceptance requires {CPU_THREADS} allowed CPUs, found {len(cpu_ids)}')
    bind_and_execute = f'import os, sys\nos.sched_setaffinity(0, {cpu_ids!r})\nos.execv(sys.argv[1], sys.argv[1:])\n'
    affinity = [sys.executable, '-c', bind_and_execute]
    run(
        affinity + [sys.executable, '-c', 'import os\nprint(sorted(os.sched_getaffinity(0)))'],
        output / 'affinity.log',
        environment,
    )
    print(f'CPU baseline={cpu_baseline}, bound CPUs={cpu_ids}, NUMA memory policy=inherited', flush=True)
    model_metadata = {
        'npu_type': arguments.npu_type,
        'dense_cache': environment.get('MX_INDEX_BM25_OM_DENSE', '0'),
        'small_index_shards': environment.get('MX_INDEX_BM25_OM_SHARDS', '1'),
        'sdk_sha256': digest(sdk / 'host/lib/libascendfaiss.so'),
        'model_generator_sha256': digest(generator),
        'inputs': input_records,
    }
    atc_options = []
    if arguments.atc is not None:
        atc = arguments.atc.absolute()
        atc_options = ['--atc', atc]
        model_metadata['atc'] = str(atc)
    previous_report = None
    if arguments.reuse_models_from is None:
        models = output / 'models'
        models.mkdir()
        for name, (options, _) in descriptions.items():
            print(f'Generating {name} OM models', flush=True)
            model_workspace = models / name
            model_workspace.mkdir()
            run(
                [sys.executable, '-B', generator, *options, '-t', arguments.npu_type, *atc_options],
                output / (name + '-atc.log'),
                environment,
                directory=model_workspace,
            )
    else:
        previous_run = arguments.reuse_models_from.resolve(strict=True)
        previous_report = json.loads((previous_run / 'performance.json').read_text(encoding='utf-8'))
        # Reports predating target selection always generated Ascend950PR models.
        previous_report.setdefault('npu_type', 'Ascend950PR')
        previous_report.setdefault('dense_cache', '0')
        previous_report.setdefault('small_index_shards', '1')
        for key, value in model_metadata.items():
            if previous_report.get(key) != value:
                raise ValueError(f'Previous OM run differs in {key}: {previous_run}')
        if 'model_dirs' not in previous_report:
            raise ValueError('Previous run used a shared OM directory. Rerun without --reuse-models-from.')
    model_dirs = {}
    model_hashes = {}
    for name in descriptions:
        model_directory = (
            models / name / 'op_models' if previous_report is None else Path(previous_report['model_dirs'][name])
        ).resolve(strict=True)
        files = sorted(model_directory.glob('*.om'))
        if not files or any(path.stat().st_size == 0 for path in files):
            raise ValueError(f'Expected nonempty OM files in {model_directory}')
        model_dirs[name] = str(model_directory)
        model_hashes[name] = {path.name: digest(path) for path in files}
    if previous_report is not None and previous_report.get('om_sha256') != model_hashes:
        raise ValueError(f'OM files differ from the previous performance report: {previous_run}')
    report = {
        'status': 'running',
        'device': arguments.device,
        'rounds': arguments.rounds,
        'warmup': arguments.warmup,
        'repeats': arguments.repeats,
        'cpu_baseline': cpu_baseline,
        'cpu_affinity': cpu_ids,
        'cpu_affinity_backend': 'os.sched_setaffinity',
        'memory_node': None,
        'memory_policy': 'inherited',
        **model_metadata,
        'runner_sha256': digest(runner),
        'model_dirs': model_dirs,
        'om_sha256': model_hashes,
        **cpu_metadata,
        'measurements': {},
        'performance_acceptance': 'pending_review',
    }
    report_path = output / 'performance.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    for name, source in paths.items():
        om_environment = {**environment, 'MX_INDEX_MODELPATH': model_dirs[name]}
        print(f'{name} MX_INDEX_MODELPATH={model_dirs[name]}', flush=True)
        dimensions = descriptions[name][1]
        # The reference benchmark uses one CPU document shard per thread, bounded by N.
        cpu_document_shards = min(CPU_THREADS, dimensions['--docs'])
        rounds = report['measurements'][name] = []
        for ordinal in range(1, arguments.rounds + 1):
            order = odd_order if ordinal % 2 else odd_order[::-1]
            measured = {'round': ordinal, 'process_order': list(order)}
            if not native:
                measured['cpu_document_shards'] = cpu_document_shards
            rounds.append(measured)
            for role in order:
                target = output / name / ('round' + str(ordinal)) / role
                target.parent.mkdir(parents=True, exist_ok=True)
                if role == 'om':
                    command = [
                        runner,
                        source,
                        arguments.device,
                        str(target) + '.json',
                        arguments.warmup,
                        arguments.repeats,
                    ]
                    record_path = Path(str(target) + '.json')
                elif native:
                    command = bm25s_command + [
                        bm25s_script,
                        'measure',
                        '--input',
                        source,
                        '--built',
                        indexes[name]['path'],
                        '--output',
                        target,
                        '--dependency-dir',
                        bm25s_dependency,
                        '--workers',
                        BM25S_WORKERS[role],
                        '--variant',
                        'original_native',
                        '--warmup',
                        arguments.warmup,
                        '--repeats',
                        arguments.repeats,
                    ]
                    record_path = target / 'report.json'
                else:
                    command = [
                        cpu_runners[role],
                        source / 'index',
                        source / 'A.txt',
                        source / 'B.txt',
                        target,
                        CPU_THREADS,
                        dimensions['--top-k'],
                        cpu_document_shards,
                        dimensions['--query-count'],
                        dimensions['--max-query-words'],
                        arguments.warmup,
                        arguments.repeats,
                    ]
                    record_path = target / 'benchmark_session.json'
                print(f'{name} round {ordinal}/{arguments.rounds} {role}', flush=True)
                run(affinity + command, Path(str(target) + '.log'), om_environment if role == 'om' else environment)
                record = json.loads(record_path.read_text(encoding='utf-8'))
                query_count = dimensions['--query-count']
                if native and role in BM25S_WORKERS:
                    check_bm25s_report(record, indexes[name], BM25S_WORKERS[role], arguments, query_count)
                    if report['bm25s'].setdefault('packages', record['packages']) != record['packages']:
                        raise ValueError('Original BM25S package versions changed between rounds')
                elif record['queries'] != query_count or record['k'] != dimensions['--top-k']:
                    raise ValueError('Measured query count/Top-K differs from the declared workload')
                elif role == 'om':
                    if (
                        not record['oracle_checked']
                        or not record['repeated_bits_checked']
                        or record['device'] != arguments.device
                        or record['warmup'] != arguments.warmup
                        or record['repeats'] != arguments.repeats
                    ):
                        raise ValueError('OM correctness/device checks incomplete')
                else:
                    check_cpu_oracle(target, source)
                measured[role] = timing_summary(record, query_count, arguments.repeats)
                report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    report['summary'] = save_summary(output, report['measurements'], cpu_roles, cpu_baseline)
    report['status'] = 'completed_scores_ranking_and_performance'
    failed_cases = []
    if arguments.require_acceptance:
        cases = acceptance_cases(report['summary'])
        report['performance_acceptance_cases'] = cases
        failed_cases = [f"{row['workload']}/{row['case']}" for row in cases if not row['passed']]
        report['performance_acceptance'] = 'failed' if failed_cases else 'passed'
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print((output / 'summary.csv').read_text(encoding='utf-8'), end='')
    print(f'BM25_PERFORMANCE_OUTPUT={output}', flush=True)
    if failed_cases:
        print('BM25_PERFORMANCE_EXIT=1', flush=True)
        raise ValueError('RFC latency acceptance failed for ' + ', '.join(failed_cases))
    print('BM25_PERFORMANCE_EXIT=0', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('sdk', 'runner', 'real-root', 'legacy-root', 'output'):
        parser.add_argument('--' + option, type=Path, required=True)
    baseline = parser.add_mutually_exclusive_group(required=True)
    baseline.add_argument('--bm25s-script', type=Path, help='Historical original BM25S benchmark worker')
    baseline.add_argument('--cpu-build', type=Path, help='Directory containing both optimized C++ benchmarks')
    parser.add_argument('--bm25s-index-root', type=Path, help='Historical performance directory holding BM25S indexes')
    parser.add_argument('--bm25s-dependency-dir', type=Path, help='Prepared original BM25S CPU dependency directory')
    parser.add_argument(
        '--bm25s-python', type=Path, help='Original BM25S Python 3.9, defaults to the dependency installation record'
    )
    parser.add_argument(
        '--reuse-models-from', type=Path, help='Reuse verified OM files from a previous output directory'
    )
    parser.add_argument(
        '--npu-type', default='Ascend950PR', help='Exact ATC target accepted by the installed BM25 generator'
    )
    parser.add_argument('--device', type=int, default=7)
    parser.add_argument('--atc', type=Path, help='ATC executable from the loaded CANN environment')
    parser.add_argument(
        '--require-acceptance', action='store_true', help='Apply the median and P95 gates to all six datasets'
    )
    parser.add_argument('--rounds', type=int, default=ACCEPTANCE_ROUNDS)
    parser.add_argument('--warmup', type=int, default=ACCEPTANCE_WARMUP)
    parser.add_argument('--repeats', type=int, default=ACCEPTANCE_REPEATS)
    arguments = parser.parse_args()
    if not 0 <= arguments.device <= 2147483647:
        parser.error('--device must be a nonnegative INT32 device ID')
    if arguments.bm25s_script is not None:
        if arguments.bm25s_index_root is None or arguments.bm25s_dependency_dir is None:
            parser.error('--bm25s-script requires --bm25s-index-root and --bm25s-dependency-dir')
        if arguments.warmup > 1000:
            parser.error('Original BM25S supports at most 1000 warmup cycles')
    if arguments.require_acceptance and (
        arguments.bm25s_script is None
        or (arguments.rounds, arguments.warmup, arguments.repeats)
        != (ACCEPTANCE_ROUNDS, ACCEPTANCE_WARMUP, ACCEPTANCE_REPEATS)
    ):
        parser.error('--require-acceptance requires original BM25S and 6 rounds, 5 warmups and 30 repeats')
    try:
        benchmark(arguments)
    except (OSError, ValueError, RuntimeError, KeyError, StopIteration, subprocess.CalledProcessError) as error:
        parser.exit(1, f'BM25 performance failed: {error}\n')


if __name__ == '__main__':
    main()
