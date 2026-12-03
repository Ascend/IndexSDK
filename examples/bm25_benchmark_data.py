#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under Mulan PSL v2. See the repository LICENSE for details.
"""Create benchmark query batches and CPU references from SDK-prepared BM25 data."""

import argparse
from contextlib import ExitStack
import heapq
from itertools import islice
import json
import mmap
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory


INT32_MAX = (1 << 31) - 1
DOCUMENTS_PER_LEAF = 8192
DOC_ID = struct.Struct('<i')
TERM_OFFSET = struct.Struct('<q')
FLOAT32 = struct.Struct('<f')


def read_query_ids(path, vocabulary_size, limit=None):
    queries = []
    with path.open(encoding='utf-8-sig') as stream:
        for line_number, line in enumerate(islice(stream, limit), 1):
            try:
                query = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f'{path}:{line_number}: {error.msg}') from error
            if not isinstance(query, list) or any(
                not isinstance(term, int) or isinstance(term, bool) or not 0 <= term < vocabulary_size for term in query
            ):
                raise ValueError(f'{path}:{line_number}: expected term IDs in [0, {vocabulary_size})')
            queries.append(query)
    return queries


def fp32(value):
    return FLOAT32.unpack(FLOAT32.pack(value))[0]


def reference_top_k(query, index_buffers, top_k):
    offsets, docs, frequencies, norms, idfs = index_buffers
    scores = {}
    numerator_scale = fp32(2.2)
    for term_id in query:
        start = TERM_OFFSET.unpack_from(offsets, term_id * TERM_OFFSET.size)[0]
        end = TERM_OFFSET.unpack_from(offsets, (term_id + 1) * TERM_OFFSET.size)[0]
        weight = FLOAT32.unpack_from(idfs, term_id * FLOAT32.size)[0]
        for position in range(start, end):
            doc_id = DOC_ID.unpack_from(docs, position * DOC_ID.size)[0]
            frequency = FLOAT32.unpack_from(frequencies, position * FLOAT32.size)[0]
            norm = FLOAT32.unpack_from(norms, doc_id * FLOAT32.size)[0]
            # Match the device evaluator's FP32 expression and query term order.
            numerator = fp32(frequency * numerator_scale)
            contribution = fp32(fp32(weight * numerator) / fp32(frequency + norm))
            if contribution > 0:
                scores[doc_id] = fp32(scores.get(doc_id, 0.0) + contribution)

    best = heapq.nsmallest(top_k, scores.items(), key=lambda item: (-item[1], item[0]))
    if len(best) < top_k:
        for doc_id in range(len(norms) // FLOAT32.size):
            if doc_id not in scores:
                best.append((doc_id, 0.0))
                if len(best) == top_k:
                    break
    return best


def write_queries(directory, name, queries, index_buffers, top_k):
    with (directory / f'{name}.txt').open('w', encoding='ascii', newline='\n') as stream:
        stream.write(f'BM25_QUERY_IDS_V1 {len(queries)}\n')
        for query in queries:
            stream.write(' '.join(map(str, [len(query), *query])) + '\n')

    result_dir = directory / name
    result_dir.mkdir()
    with (result_dir / 'expected_top_ids.bin').open('wb') as id_file:
        with (result_dir / 'expected_top_scores.bin').open('wb') as score_file:
            for query in queries:
                for doc_id, score in reference_top_k(query, index_buffers, top_k):
                    id_file.write(DOC_ID.pack(doc_id))
                    score_file.write(FLOAT32.pack(score))


def write_benchmark_queries(directory, queries_a, queries_b, top_k):
    index = directory / 'index'
    document_count = (index / 'doc_norm.bin').stat().st_size // FLOAT32.size
    query_count = len(queries_a)
    if not 1 <= query_count <= 10000 or query_count != len(queries_b) or queries_a == queries_b:
        raise ValueError('A and B must have the same 1 to 10000 queries in different encoded batches')
    if any(len(query) > 64 for group in (queries_a, queries_b) for query in group):
        raise ValueError('A query exceeds 64 indexed tokens')
    if not 1 <= top_k <= min(32, document_count):
        raise ValueError('Top-K must be between 1 and min(32, document count)')
    padded_docs = ((document_count + DOCUMENTS_PER_LEAF - 1) // DOCUMENTS_PER_LEAF) * DOCUMENTS_PER_LEAF
    if padded_docs > 65536 * DOCUMENTS_PER_LEAF or query_count * padded_docs > INT32_MAX:
        raise ValueError('Document count and query batch size exceed the SDK limits')

    with ExitStack() as stack:
        index_buffers = []
        for name in ('term_offsets', 'posting_doc_ids', 'posting_tf', 'doc_norm', 'idf'):
            stream = stack.enter_context((index / f'{name}.bin').open('rb'))
            index_buffers.append(stack.enter_context(mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)))
        write_queries(directory, 'A', queries_a, index_buffers, top_k)
        write_queries(directory, 'B', queries_b, index_buffers, top_k)
    return query_count


def prepare_benchmark(prepared, output, top_k, queries_per_batch, queries_a=None, queries_b=None):
    if output.exists() or output.is_symlink():
        raise ValueError(f'Output already exists: {output}')
    if not 1 <= queries_per_batch <= 10000:
        raise ValueError('Queries per batch must be between 1 and 10000')
    vocabulary_size = (prepared / 'index/idf.bin').stat().st_size // FLOAT32.size
    if queries_a is None:
        queries = read_query_ids(prepared / 'query_ids.jsonl', vocabulary_size, limit=2 * queries_per_batch)
        split = len(queries) // 2
        batch_a, batch_b = queries[:split], queries[split : 2 * split]
    else:
        batch_a = read_query_ids(queries_a, vocabulary_size)
        batch_b = read_query_ids(queries_b, vocabulary_size)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / 'dataset'
        staged.mkdir()
        shutil.copytree(prepared / 'index', staged / 'index')
        query_count = write_benchmark_queries(staged, batch_a, batch_b, top_k)
        staged.rename(output)
    return query_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Directory produced by the SDK preprocessing tool')
    parser.add_argument('--queries-a', type=Path, help='External JSONL query IDs for batch A')
    parser.add_argument('--queries-b', type=Path, help='External JSONL query IDs for batch B')
    parser.add_argument(
        '--queries-per-batch', type=int, default=8, help='Maximum queries per batch from query_ids.jsonl'
    )
    parser.add_argument('--top-k', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New benchmark input directory')
    args = parser.parse_args()
    if (args.queries_a is None) != (args.queries_b is None):
        parser.error('--queries-a and --queries-b must be used together')
    try:
        query_count = prepare_benchmark(
            args.input, args.output, args.top_k, args.queries_per_batch, args.queries_a, args.queries_b
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f'BM25 dataset preparation failed: {error}\n')
    print(f'Prepared BM25 benchmark input at {args.output} with {query_count} queries per batch')


if __name__ == '__main__':
    main()
