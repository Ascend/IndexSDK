#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under Mulan PSL v2. See the repository LICENSE for details.
"""Compare all judged BEIR queries with the archived Ascend950PR split results."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from bm25_performance import check_sdk_linkage, digest, model_arguments, read_array, run

DATASETS = {'scifact': 300, 'trec_covid': 50, 'msmarco': 43}
METRICS = ('ndcg_at_10', 'recall_at_10', 'mrr_at_10')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_quality(data, output, dimensions, count, reference):
    qrels = read_json(data / 'qrels.json')
    document_ids = read_json(data / 'mapping.json')['doc_ids']
    groups = read_json(data / 'quality/qids.json')
    query_ids = [qid for case in ('A', 'B') for qid in groups[case] if qid is not None]
    if len(query_ids) != count or len(set(query_ids)) != count or set(query_ids) != set(qrels):
        raise ValueError(f'{data.name} must cover all {count} judged queries exactly once')
    query_count = dimensions['--query-count']
    if (
        dimensions['--top-k'] != 10
        or query_count * 2 != count + count % 2
        or (len(document_ids) != dimensions['--docs'])
    ):
        raise ValueError(f'{data.name} quality dimensions differ from the frozen workload')
    totals = dict.fromkeys(METRICS, 0.0)
    hashes = {}
    for case in ('A', 'B'):
        for kind in ('ids', 'scores'):
            key = f'{case}_{kind}'
            hashes[key] = digest(output / f'{key}.bin')
            if hashes[key] != reference['TopK_sha256'][key]:
                raise ValueError(f'{data.name}/{case} Top-10 {kind} bits differ from the frozen device baseline')
        labels = read_array(output / f'{case}_ids.bin', 'i')
        if len(groups[case]) != query_count or len(labels) != query_count * 10:
            raise ValueError(f'{data.name}/{case} query and result lengths differ')
        for position, qid in enumerate(groups[case]):
            if qid is None:
                continue
            ids = labels[position * 10 : (position + 1) * 10]
            if len(set(ids)) != 10 or any(doc < 0 or doc >= len(document_ids) for doc in ids):
                raise ValueError(f'{data.name}/{qid} has invalid Top-10 document IDs')
            truth = {doc: grade for doc, grade in qrels[qid].items() if grade > 0}
            if not truth:
                continue
            gains = [truth.get(document_ids[doc], 0) for doc in ids]
            dcg = sum(grade / math.log2(rank + 2) for rank, grade in enumerate(gains))
            ideal = sum(
                grade / math.log2(rank + 2) for rank, grade in enumerate(sorted(truth.values(), reverse=True)[:10])
            )
            totals['ndcg_at_10'] += dcg / ideal
            totals['recall_at_10'] += sum(grade > 0 for grade in gains) / len(truth)
            totals['mrr_at_10'] += next((1 / (rank + 1) for rank, grade in enumerate(gains) if grade > 0), 0)
    metrics = {metric: total / count for metric, total in totals.items()}
    for metric, value in metrics.items():
        expected = reference['metrics'][metric]
        if not math.isclose(value, expected, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f'{data.name} {metric} differs: actual={value}, expected={expected}')
    return {'queries': count, **metrics, 'TopK_sha256': hashes}


def verify_quality(arguments):
    sdk = arguments.sdk.resolve(strict=True)
    runner = arguments.runner.resolve(strict=True)
    generator = (sdk / 'tools/bm25_generate_model.py').resolve(strict=True)
    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    snapshot = read_json(arguments.reference)['run_snapshot']
    environment = os.environ.copy()
    environment.pop('MX_INDEX_USE_ONLINEOP', None)
    environment['LD_LIBRARY_PATH'] = str(sdk / 'host/lib') + ':' + environment.get('LD_LIBRARY_PATH', '')
    check_sdk_linkage(runner, sdk, output, environment)
    report = {
        'device': arguments.device,
        'sdk_sha256': digest(sdk / 'host/lib/libascendfaiss.so'),
        'reference_sha256': digest(arguments.reference),
        'datasets': {},
    }
    failed = False
    for name, count in DATASETS.items():
        data = (arguments.real_root / f'{name}_data_01').absolute()
        directory = output / name
        directory.mkdir()
        try:
            preparation = data / 'preparation.json'
            if digest(preparation) != snapshot['real_preparation_sha256'][name]:
                raise ValueError(f'Frozen preparation manifest differs: {preparation}')
            input_hashes = read_json(preparation)['file_sha256']
            for relative in ('qrels.json', 'mapping.json', 'quality/qids.json'):
                if digest(data / relative) != input_hashes[relative]:
                    raise ValueError(f'Frozen quality input differs: {data / relative}')
            reference = snapshot['quality'][name]['split']
            if reference['metrics']['queries'] != count:
                raise ValueError(f'Frozen query count differs for {name}')
            inputs = data / 'quality'
            options, dimensions = model_arguments(runner, inputs, environment)
            target = arguments.npu_type
            run(
                [sys.executable, '-B', generator, *options, '-t', target, '--atc', arguments.atc.absolute()],
                directory / 'atc.log',
                environment,
                directory,
            )
            model_environment = {**environment, 'MX_INDEX_MODELPATH': str(directory / 'op_models')}
            run(
                [runner, '--verify-quality', inputs, arguments.device, directory],
                directory / 'device.log',
                model_environment,
            )
            result = check_quality(data, directory, dimensions, count, reference)
            report['datasets'][name] = {'passed': True, **result}
            print(
                f'QUALITY PASS {name} queries={count} ' + ' '.join(f'{key}={result[key]:.9f}' for key in METRICS),
                flush=True,
            )
        except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
            failed = True
            report['datasets'][name] = {'passed': False, 'error': str(error)}
            print(f'QUALITY FAIL {name}: {error}', file=sys.stderr, flush=True)
    report_path = output / 'quality.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'BM25_QUALITY_OUTPUT={report_path}', flush=True)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('sdk', 'runner', 'real-root', 'reference', 'atc', 'output'):
        parser.add_argument('--' + option, type=Path, required=True)
    parser.add_argument('--device', type=int, required=True)
    parser.add_argument('--npu-type', default='Ascend950PR')
    arguments = parser.parse_args()
    if not 0 <= arguments.device <= 2147483647:
        parser.error('--device must be a nonnegative INT32 device ID')
    try:
        return verify_quality(arguments)
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
        print(f'BM25 quality failed: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
