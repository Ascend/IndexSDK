#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------
This file is part of the IndexSDK project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

IndexSDK is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import common as model_utils
from common import OpJsonGenerator

DOCUMENTS_PER_LEAF, MERGE_FAN_IN, INT32_DIMENSION_LIMIT = 8192, 32, 2147483647


def model_specs(document_count, vocab_size, posting_count, query_count, max_query_words, top_k):
    """Match bm25large::Plan and the two registered op signatures exactly."""
    if not (
        1 <= top_k <= 32
        and top_k <= document_count <= INT32_DIMENSION_LIMIT
        and 1 <= vocab_size < INT32_DIMENSION_LIMIT
        and 1 <= posting_count <= INT32_DIMENSION_LIMIT
        and 1 <= query_count <= 10000
        and 0 <= max_query_words <= 16777216
    ):
        raise ValueError("Unsupported BM25 index/query/K dimensions")
    leaf_count = (document_count + DOCUMENTS_PER_LEAF - 1) // DOCUMENTS_PER_LEAF
    padded_document_count = leaf_count * DOCUMENTS_PER_LEAF
    shards = os.environ.get("MX_INDEX_BM25_OM_SHARDS", "1")
    if len(shards) != 1 or shards not in "12345678":
        raise ValueError("Expected MX_INDEX_BM25_OM_SHARDS=1..8")
    if leaf_count == 1 and shards != "1":
        leaf_count = int(shards)
        width = max(top_k, (document_count + leaf_count - 1) // leaf_count)
        padded_document_count = leaf_count * ((width + 7) // 8 * 8)
    if (
        leaf_count > 65536
        or padded_document_count > INT32_DIMENSION_LIMIT
        or query_count * padded_document_count > INT32_DIMENSION_LIMIT
    ):
        raise ValueError("Padded index/Q*N exceeds explicit INT32 contract")
    query_word_storage_count = max(1, max_query_words)
    dense = os.environ.get('MX_INDEX_BM25_OM_DENSE', '0')
    if dense not in ('0', '1', '2'):
        raise ValueError('Expected MX_INDEX_BM25_OM_DENSE=0, 1 or 2')
    extra = min(4 * posting_count, 1 << 26, INT32_DIMENSION_LIMIT - posting_count) if dense != '0' else 0
    if dense == '2' and extra > 1:
        extra -= 1  # Distinguish precomputed scores from raw TF in the OM descriptor.
    fused_op = OpJsonGenerator("Bm25FusedScoreTopK")
    for element_count, dtype in (
        (vocab_size * (leaf_count + 1), "int64"),
        (posting_count, "int32"),
        (posting_count + extra, "float32"),
        (padded_document_count, "float32"),
        (vocab_size, "float32"),
        (query_count + 1, "int64"),
        (query_word_storage_count, "int32"),
    ):
        fused_op.add_input("ND", [element_count], dtype)
    fused_op.add_output("ND", [query_count, leaf_count, top_k], "float32")
    fused_op.add_output("ND", [query_count, leaf_count, top_k], "int32")
    fused_op.add_output("ND", [1], "float32")
    for attribute_name, attribute_value in (("k", top_k), ("shards", leaf_count), ("diagnostic_mode", 0)):
        fused_op.add_attr(attribute_name, "required", "int", attribute_value)
    model_name = (
        f"ascendc_bm25_fused_n{padded_document_count}_v{vocab_size}_m{posting_count}"
        f"_q{query_count}_w{query_word_storage_count}_k{top_k}"
    )
    if extra:
        model_name += f"_dense{extra}"
    model_definitions = [(model_name, fused_op.generate_obj())]
    # There is a merge even for a single leaf, as in the existing execution plan.
    input_list_count = leaf_count
    while True:
        output_list_count = (input_list_count + MERGE_FAN_IN - 1) // MERGE_FAN_IN
        merge_op = OpJsonGenerator("Bm25TopKMerge")
        for dtype in ("float32", "int32"):
            merge_op.add_input("ND", [query_count, input_list_count, top_k], dtype)
            merge_op.add_output("ND", [query_count, output_list_count, top_k], dtype)
        merge_op.add_attr("k", "required", "int", top_k)
        merge_op.add_attr("doc_count", "required", "int", padded_document_count)
        model_name = f"ascendc_bm25_merge_n{padded_document_count}_q{query_count}_s{input_list_count}_k{top_k}"
        model_definitions.append((model_name, merge_op.generate_obj()))
        if output_list_count == 1:
            return model_definitions
        input_list_count = output_list_count


def generate_models(arguments, atc=None):
    model_definitions = model_specs(
        arguments.docs,
        arguments.vocab_size,
        arguments.posting_count,
        arguments.query_count,
        arguments.max_query_words,
        arguments.top_k,
    )
    if arguments.npu_type == "Ascend950PR" and os.environ.get("MX_INDEX_BM25_OM_SHARDS", "1") != "1":
        raise ValueError("Small-index OM splitting is only supported on A2/A3")
    if arguments.npu_type == 'Ascend950PR' and os.environ.get('MX_INDEX_BM25_OM_DENSE', '0') != '0':
        raise ValueError('Dense OM caching requires A2/A3')
    soc_version = model_utils.get_soc_version_from_npu_type(arguments.npu_type)
    config_path = model_utils.get_config_path('.')
    for model_name, model_definition in model_definitions:
        model_utils.generate_op_config([model_definition], os.path.join(config_path, model_name + '.json'))
        print(f"BM25 {model_definition['op']}: {model_name}.json", flush=True)
    if not arguments.json_only:
        if atc is None:
            model_utils.set_env()
        else:
            os.environ['MAX_COMPILE_CORE_NUMBER'] = '1'
        output_directory = Path('op_models')
        with tempfile.TemporaryDirectory(dir=output_directory) as atc_output:
            for model_name, _ in model_definitions:
                if atc is None:
                    model_utils.atc_model(model_name, soc_version, output_dir=atc_output)
                else:
                    subprocess.run(
                        [
                            str(atc),
                            f'--singleop=./config/{model_name}.json',
                            f'--soc_version={soc_version}',
                            f'--output={atc_output}',
                            '--log=error',
                        ],
                        check=True,
                    )
                generated = list(Path(atc_output).glob('*.om'))
                if len(generated) != 1 or generated[0].stat().st_size == 0:
                    raise RuntimeError(f'Expected one nonempty OM for {model_name}')
                # ATC names the output by tensor signature. Preserve attrs such as doc_count in the published name.
                generated[0].replace(output_directory / (model_name + '.om'))
        print("BM25 OMs generated in op_models; set MX_INDEX_MODELPATH before SDK initialization")
    return model_definitions


def arg_parse():
    parser = argparse.ArgumentParser(description="Generate fixed-shape BM25 single-op OMs")
    parser.add_argument('--docs', required=True, type=int, help='index.norm.size() (real document count)')
    parser.add_argument('--vocab-size', required=True, type=int, help='index.idf.size()')
    parser.add_argument('--posting-count', required=True, type=int, help='index.docs.size() == index.tf.size()')
    parser.add_argument('--query-count', required=True, type=int, help='config.queryCount')
    parser.add_argument(
        '--max-query-words', required=True, type=int, help='config.maxQueryWords (total batch capacity)'
    )
    parser.add_argument('--top-k', required=True, type=int, help='config.topK')
    parser.add_argument(
        '-t',
        dest='npu_type',
        choices='910B1 910B2 910B3 910B4 910B4-1 910_9392 910_9382 910_9372 910_9362 Ascend950PR'.split(),
        default='Ascend950PR',
        help='Exact NPU model used by ATC, e.g. 910B2 (A2) or 910_9382 (A3)',
    )
    parser.add_argument('--json-only', action='store_true', help='Validate and write JSON without CANN/ATC')
    parser.add_argument('--atc', type=Path, help='ATC executable from the loaded CANN environment')
    return parser.parse_args()


if __name__ == '__main__':
    options = arg_parse()
    generate_models(options, options.atc)
