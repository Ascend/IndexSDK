#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under Mulan PSL v2. See the repository LICENSE for details.

"""Exercise managed BM25 on original text from an official BEIR SciFact ZIP."""

import argparse
import csv
import io
import json
import math
import re
import statistics
import subprocess
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile, ZipFile

BASE_COUNT = 64
ADD_COUNT = 16
WORD_PATTERN = re.compile(r'\w+')


def archive_member(archive, relative_path):
    paths = [name for name in archive.namelist() if name == relative_path or name.endswith('/' + relative_path)]
    if len(paths) != 1:
        raise ValueError(f'Expected exactly one {relative_path} in the SciFact archive')
    return io.TextIOWrapper(archive.open(paths[0]), encoding='utf-8')


def load_scifact(path):
    with ZipFile(path) as archive:
        with archive_member(archive, 'corpus.jsonl') as source:
            documents = []
            for line in source:
                record = json.loads(line)
                title = record.get('title')
                body = record['text']
                documents.append((int(record['_id']), f'{title} {body}' if title else body))
        with archive_member(archive, 'queries.jsonl') as source:
            questions = {
                str(record['_id']): ' '.join(record['text'].splitlines()) for record in map(json.loads, source)
            }
        with archive_member(archive, 'qrels/test.tsv') as source:
            judgments = [
                (row['query-id'], int(row['corpus-id']))
                for row in csv.DictReader(source, delimiter='\t')
                if int(row['score']) > 0
            ]
    if len(documents) < BASE_COUNT * 2 or len({doc_id for doc_id, _ in documents}) != len(documents):
        raise ValueError('SciFact corpus is too small or contains duplicate IDs')
    return documents, questions, judgments


def words(text):
    return set(WORD_PATTERN.findall(text.lower()))


def alphabetic_probes(terms):
    return sorted(word for word in terms if word.isascii() and word.isalpha() and len(word) >= 4)


def select_fixture(documents, questions, judgments):
    base = documents[: BASE_COUNT * 2 : 2]
    base_ids = {doc_id for doc_id, _ in base}
    base_words = Counter(word for _, text in base for word in words(text))
    baseline_word = min((word for word in base_words if word.isascii()), key=lambda word: (-base_words[word], word))
    candidates = documents[1 : BASE_COUNT * 2 : 2]
    by_id = dict(documents)

    for question_id, target_id in judgments:
        if target_id in base_ids:
            continue
        question = questions[question_id]
        target_text = by_id[target_id]
        delta = [(doc_id, text) for doc_id, text in candidates if doc_id != target_id][: ADD_COUNT - 1]
        delta_words = Counter(word for _, text in delta for word in words(text))
        target_words = words(target_text)
        novel = alphabetic_probes((words(question) & target_words) - base_words.keys() - delta_words.keys())
        if not novel:
            continue
        for second_id, second_text in delta:
            unique = (word for word in words(second_text) - base_words.keys() - target_words if delta_words[word] == 1)
            second_novel = alphabetic_probes(unique)
            if second_novel:
                # Probe words newly added by two documents from the same batch.
                probes = [
                    novel[0].upper() + '?',
                    question,
                    f'{baseline_word.upper()} {baseline_word}',
                    second_novel[0].upper() + '?',
                ]
                return base, [(target_id, target_text), *delta], probes, (target_id, second_id)
    raise ValueError('No SciFact judgment and second added document have distinct new words')


def write_documents(path, documents):
    path.mkdir()
    with path.with_suffix('.ids').open('w', encoding='ascii', newline='\n') as ids:
        for document_id, text in documents:
            ids.write(f'{document_id}\n')
            (path / f'{document_id}.txt').write_bytes(text.encode('utf-8'))


def prepare_fixture(archive, output):
    base, delta, questions, target_ids = select_fixture(*load_scifact(archive))
    output.mkdir(parents=True)
    write_documents(output / 'base', base)
    write_documents(output / 'delta', delta)
    (output / 'questions.txt').write_bytes(('\n'.join(questions) + '\n').encode('utf-8'))
    (output / 'novel_documents.txt').write_bytes(''.join(f'{target_id}\n' for target_id in target_ids).encode('ascii'))
    print(f'Prepared {len(base)} base and {len(delta)} added SciFact documents in {output}', flush=True)


def run_acceptance(runner, device, fixture, output):
    for name, phase in (('journal', 'commit'), ('compaction', 'compact')):
        scenario = output / name
        scenario.mkdir()
        for step in (phase, 'restore'):
            subprocess.run([str(runner), step, str(device), str(fixture), str(scenario)], check=True)


def run_pr_checks(runner, device, archive, fixture, output):
    edge = output / 'edge-checks'
    edge.mkdir()
    subprocess.run([str(runner), 'edge', str(device), str(fixture), str(edge)], check=True)

    documents, questions, judgments = load_scifact(archive)
    test_questions = [questions[query_id] for query_id in dict.fromkeys(query_id for query_id, _ in judgments)]
    if len(documents) != 5183 or len(test_questions) != 300:
        raise ValueError('Expected the full SciFact corpus and all 300 test questions')
    full_fixture = output / 'full-fixture'
    full_fixture.mkdir()
    write_documents(full_fixture / 'base', documents[:4096])
    write_documents(full_fixture / 'delta', documents[4096:])
    (full_fixture / 'questions.txt').write_text('\n'.join(test_questions) + '\n', encoding='utf-8')
    scenario = output / 'full-corpus'
    scenario.mkdir()
    for phase in ('full-commit', 'full-restore'):
        subprocess.run([str(runner), phase, str(device), str(full_fixture), str(scenario)], check=True)


def read_timings(path, rounds):
    samples = {}
    with path.open(encoding='ascii', newline='') as source:
        for row in csv.DictReader(source):
            metric, round_number, elapsed = row['metric'], int(row['round']), float(row['milliseconds'])
            series = samples.setdefault(metric, {})
            if round_number in series or not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError(f'Invalid timing sample for {metric} in round {round_number}')
            series[round_number] = elapsed
    expected_rounds = set(range(1, rounds + 1))
    if not samples or any(series.keys() != expected_rounds for series in samples.values()):
        raise ValueError(f'Expected {rounds} samples for each timing metric')
    return samples


def run_timing(runner, device, fixture, output, rounds):
    output.mkdir()
    subprocess.run([str(runner), 'timing', str(device), str(fixture), str(output), str(rounds)], check=True)
    samples_path = output / 'samples.csv'
    samples = read_timings(samples_path, rounds)
    metrics = {
        metric: {
            'median_ms': statistics.median(series.values()),
            'min_ms': min(series.values()),
            'max_ms': max(series.values()),
        }
        for metric, series in samples.items()
    }
    for metric, stats in metrics.items():
        print(
            f'TIMING {metric} median_ms={stats["median_ms"]:.6f} min_ms={stats["min_ms"]:.6f} max_ms={stats["max_ms"]:.6f}'
        )

    baseline = 'full_rebuild_to_query'
    full = samples[baseline]
    if any(elapsed <= 0 for elapsed in full.values()):
        raise ValueError('Expected a positive full-rebuild timing in every round')
    comparisons = {}
    for metric in ('incremental_update_to_query', 'incremental_from_empty_to_query', 'compaction_update_to_query'):
        change = statistics.median(100 * (full[i] - elapsed) / full[i] for i, elapsed in samples[metric].items())
        comparisons[metric] = {'baseline': baseline, 'paired_median_reduction_percent': change}
        print(
            f'COMPARISON {metric} median_ms={metrics[metric]["median_ms"]:.6f} '
            f'baseline_median_ms={metrics[baseline]["median_ms"]:.6f} paired_median_reduction_pct={change:.2f}'
        )
    report = {
        'device': device,
        'base_documents': BASE_COUNT,
        'added_documents': ADD_COUNT,
        'query_batch_size': 5,
        'raw_questions_per_batch': 4,
        'top_k': 5,
        'rounds': rounds,
        'excluded_warmup_rounds': 1,
        'samples_csv': samples_path.name,
        'metrics': metrics,
        'comparisons': comparisons,
    }
    report_path = output / 'timing.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'TIMING_REPORT {report_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path, help='Official BEIR scifact.zip')
    parser.add_argument('--output', required=True, type=Path, help='New directory for inputs and persisted indexes')
    parser.add_argument('--runner', type=Path, help='Built TestAscendIndexBm25Managed executable')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--timing-rounds', type=int, default=0, help='Add 1..100 measured rounds after acceptance')
    parser.add_argument('--pr-check', action='store_true', help='Also run boundary tests and full SciFact comparisons')
    parser.add_argument('--prepare-only', action='store_true', help='Extract raw fixtures without running on Ascend')
    args = parser.parse_args()
    if args.device < 0 or (not args.prepare_only and (args.runner is None or not args.runner.is_file())):
        parser.error('Expected a nonnegative device ID and, for device runs, a built --runner executable')
    if not 0 <= args.timing_rounds <= 100 or (args.prepare_only and args.timing_rounds):
        parser.error('Expected --timing-rounds in [0, 100] for a device run')
    if args.prepare_only and args.pr_check:
        parser.error('--pr-check requires a device run')
    if args.output.exists() or args.output.is_symlink():
        parser.error(f'Output already exists: {args.output}')
    try:
        fixture = args.output.resolve() / 'fixture'
        prepare_fixture(args.archive, fixture)
        if not args.prepare_only:
            runner = args.runner.resolve()
            run_acceptance(runner, args.device, fixture, fixture.parent)
            if args.pr_check:
                run_pr_checks(runner, args.device, args.archive, fixture, fixture.parent)
            if args.timing_rounds:
                run_timing(runner, args.device, fixture, fixture.parent / 'timing', args.timing_rounds)
    except (BadZipFile, KeyError, OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'Managed BM25 acceptance failed: {error}\n')


if __name__ == '__main__':
    main()
