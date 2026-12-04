#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under Mulan PSL v2. See the repository LICENSE for details.
"""Assemble the original BEIR benchmark from the SDK preprocessing outputs."""

import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from bm25_benchmark_data import write_benchmark_queries


def write_json(path, value):
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False)
        stream.write('\n')


def write_beir_mapping(prepared, output, qrels, expected_documents):
    with (prepared / 'document_ids.jsonl').open(encoding='utf-8') as stream:
        doc_ids = [json.loads(line) for line in stream]
    unique_ids = set(doc_ids)
    if len(unique_ids) != len(doc_ids) or len(doc_ids) != expected_documents:
        raise ValueError('Missing or duplicate source document IDs')
    if any(not unique_ids.issuperset(judgments) for judgments in qrels.values()):
        raise ValueError('A relevance judgment refers to a missing document')
    del unique_ids

    vocabulary = json.loads((prepared / 'vocabulary.json').read_text(encoding='utf-8'))
    write_json(output / 'mapping.json', {'doc_ids': doc_ids, 'vocabulary': vocabulary})


def prepare_beir(acceptance_root, dataset, archive, sdk_tools, output):
    sys.path.insert(0, str(acceptance_root))
    from standalone import beir_real

    sys.path.insert(0, str(sdk_tools))
    from bm25_prepare_dataset import parse_record, prepare_dataset

    if output.exists() or output.is_symlink():
        raise ValueError(f'Output already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / 'dataset'
        staging.mkdir()
        if archive is None:
            archive = staging / 'source.zip'
            url = beir_real.URL.rsplit('/', 1)[0] + f'/{dataset}.zip'
            with urlopen(url, timeout=30) as response, archive.open('wb') as stream:
                shutil.copyfileobj(response, stream, 256 * 1024)

        docs, texts, qrels = beir_real.read_source(archive, dataset)
        stopwords = beir_real.english_stopwords()
        prepared = staging / 'prepared'
        prepare_dataset(
            (parse_record(doc, row, documents=True) for row, doc in enumerate(docs)),
            prepared,
            (texts[qid] for qid in qrels),
            tokenizer=lambda text: beir_real.tokenize(text, stopwords),
        )
        write_beir_mapping(prepared, staging, qrels, beir_real.DATASETS[dataset]['docs'])
        write_json(staging / 'qrels.json', qrels)
        with (prepared / 'query_ids.jsonl').open(encoding='ascii') as stream:
            encoded = {qid: json.loads(line) for qid, line in zip(qrels, stream)}

        performance = staging / 'performance'
        performance.mkdir()
        (prepared / 'index').rename(performance / 'index')
        quality = staging / 'quality'
        shutil.copytree(performance / 'index', quality / 'index')
        for name, group in beir_real.query_groups(qrels, dataset).items():
            target = staging / name
            write_benchmark_queries(
                target,
                [encoded.get(qid, []) for qid in group['A']],
                [encoded.get(qid, []) for qid in group['B']],
                10,
            )
            write_json(target / 'qids.json', group)
        staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--acceptance-root', required=True, type=Path)
    parser.add_argument('--dataset', required=True, choices=('scifact', 'trec-covid', 'msmarco'))
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--sdk-tools', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    try:
        prepare_beir(args.acceptance_root, args.dataset, args.archive, args.sdk_tools, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f'BEIR preparation failed: {error}\n')
    print(f'Prepared {args.dataset} BM25 input at {args.output}')


if __name__ == '__main__':
    main()
