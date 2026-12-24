#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BM25 offline model contract checks, runnable without CANN.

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
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import bm25_generate_model as bm25_models  # noqa: E402


class TestBm25Models(unittest.TestCase):
    @staticmethod
    def fake_atc(command, shell):
        if shell:
            raise AssertionError('ATC must be invoked directly')
        config = Path(command[1].split('=', 1)[1])
        output = Path(command[3].split('=', 1)[1])
        definition = json.loads(config.read_text(encoding='utf-8'))[0]
        # Model ATC's output name based on tensor descriptors alone, omitting attributes.
        signature = '_'.join(
            str(dimension)
            for descriptor in definition['input_desc'] + definition['output_desc']
            for dimension in descriptor['shape']
        )
        (output / f'0_{definition["op"]}_{signature}.om').write_bytes(config.read_bytes())
        return 0

    def test_dense_capacity(self):
        for mode, extra in [('1', 20), ('2', 19)]:
            with self.subTest(mode=mode), patch.dict(os.environ, MX_INDEX_BM25_OM_DENSE=mode):
                name, fused = bm25_models.model_specs(8193, 2, 5, 4, 8, 3)[0]
                self.assertEqual(fused['input_desc'][2]['shape'], [5 + extra])
                self.assertIn(f'_dense{extra}', name)

    def test_fixed_signature_and_types(self):
        model_definitions = bm25_models.model_specs(8193, 2, 5, 4, 8, 3)
        fused_definition, merge_definition = [model_definition for _, model_definition in model_definitions]
        self.assertEqual(
            [descriptor['shape'] for descriptor in fused_definition['input_desc']],
            [[6], [5], [5], [16384], [2], [5], [8]],
        )
        self.assertEqual(
            [descriptor['type'] for descriptor in fused_definition['input_desc']],
            ['int64', 'int32', 'float32', 'float32', 'float32', 'int64', 'int32'],
        )
        self.assertEqual(
            fused_definition['output_desc'],
            [
                {'format': 'ND', 'shape': [4, 2, 3], 'type': 'float32'},
                {'format': 'ND', 'shape': [4, 2, 3], 'type': 'int32'},
                {'format': 'ND', 'shape': [1], 'type': 'float32'},
            ],
        )
        self.assertEqual(
            {attribute['name']: attribute['value'] for attribute in fused_definition['attr']},
            {'k': 3, 'shards': 2, 'diagnostic_mode': 0},
        )
        self.assertEqual(merge_definition['input_desc'][0]['shape'], [4, 2, 3])
        self.assertEqual(merge_definition['output_desc'][0]['shape'], [4, 1, 3])
        self.assertEqual(
            {attribute['name']: attribute['value'] for attribute in merge_definition['attr']},
            {'k': 3, 'doc_count': 16384},
        )

    def test_small_index_shards(self):
        cases = [(5183, 10, 4, 4, 5184), (5183, 10, 5, 5, 5200), (32, 32, 8, 8, 256), (8193, 10, 4, 2, 16384)]
        for n, k, shards, leaves, padded in cases:
            with patch.dict(os.environ, MX_INDEX_BM25_OM_SHARDS=str(shards)):
                models = bm25_models.model_specs(n, 12, 45, 8, 64, k)
                self.assertEqual(len(models), 2)
                self.assertEqual(models[0][1]['input_desc'][0]['shape'], [12 * (leaves + 1)])
                self.assertEqual(models[0][1]['input_desc'][3]['shape'], [padded])
                self.assertEqual(models[1][1]['input_desc'][0]['shape'], [8, leaves, k])
        for bad in ('', '0', '9', '02', '-1'):
            with patch.dict(os.environ, MX_INDEX_BM25_OM_SHARDS=bad), self.assertRaises(ValueError):
                bm25_models.model_specs(5183, 12, 45, 8, 64, 10)

    def test_all_merge_levels_and_single_leaf(self):
        for document_count, expected_merge_list_counts in [
            (1, [1]),
            (8192, [1]),
            (8193, [2]),
            (32 * 8192 + 1, [33, 2]),
            (65536 * 8192, [65536, 2048, 64, 2]),
        ]:
            model_definitions = bm25_models.model_specs(document_count, 1, 1, 1, 0, 1)
            self.assertEqual(
                [model_definition['input_desc'][0]['shape'][1] for _, model_definition in model_definitions[1:]],
                expected_merge_list_counts,
            )
            self.assertEqual(model_definitions[0][1]['input_desc'][6]['shape'], [1])
            self.assertEqual(model_definitions[-1][1]['output_desc'][0]['shape'], [1, 1, 1])

    def test_invalid_dimensions(self):
        for invalid_dimensions in [
            (0, 1, 1, 1, 1, 1),
            (1, 0, 1, 1, 1, 1),
            (1, 1, 0, 1, 1, 1),
            (1, 1, 1, 0, 1, 1),
            (1, 1, 1, 1, -1, 1),
            (32, 1, 1, 1, 1, 33),
            (1, 1, 1, 1, 1, 2),
            (1, 1, 1, 10001, 1, 1),
            (1, 1, 1, 1, 16777217, 1),
            (65536 * 8192 + 1, 1, 1, 1, 1, 1),
            (65536 * 8192, 1, 1, 4, 1, 1),
        ]:
            with self.subTest(dimensions=invalid_dimensions), self.assertRaises(ValueError):
                bm25_models.model_specs(*invalid_dimensions)

    def test_cli_and_rewrite_existing_json(self):
        generator_script = Path(bm25_models.__file__).resolve()
        generate_command = [
            sys.executable,
            '-B',
            str(generator_script),
            '--docs',
            '8193',
            '--vocab-size',
            '2',
            '--posting-count',
            '5',
            '--query-count',
            '4',
            '--max-query-words',
            '8',
            '--top-k',
            '3',
            '--json-only',
        ]
        for model in ('910B1', '910B2', '910B3', '910B4', '910B4-1', '910_9392', '910_9382', '910_9372', '910_9362'):
            with self.subTest(model=model), patch.object(sys, 'argv', generate_command[2:] + ['-t', model]):
                target = bm25_models.arg_parse().npu_type
                self.assertEqual(bm25_models.model_utils.get_soc_version_from_npu_type(target), 'Ascend' + model)

        with tempfile.TemporaryDirectory() as temporary_directory:
            subprocess.run(generate_command, cwd=temporary_directory, check=True, capture_output=True)
            config_files = list((Path(temporary_directory) / 'config').glob('*.json'))
            self.assertEqual(len(config_files), 2)
            for config_file in config_files:
                config_file.write_text(config_file.read_text() + ' ' * 1000)
            subprocess.run(generate_command, cwd=temporary_directory, check=True, capture_output=True)
            for config_file in config_files:
                self.assertEqual(len(json.loads(config_file.read_text())), 1)
                self.assertFalse(config_file.read_text().endswith(' '))

    def test_atc_singleop_commands_and_failure(self):
        arguments = argparse.Namespace(
            docs=32 * 8192 + 1,
            vocab_size=2,
            posting_count=5,
            query_count=4,
            max_query_words=8,
            top_k=3,
            npu_type='Ascend950PR',
            json_only=False,
        )
        previous_directory = os.getcwd()
        with tempfile.TemporaryDirectory() as temporary_directory:
            try:
                os.chdir(temporary_directory)
                with (
                    patch.object(bm25_models.model_utils, 'set_env'),
                    patch.dict(
                        os.environ, {'ASCEND_HOME': '/usr/local/Ascend', 'ASCEND_VERSION': 'ascend-toolkit/latest'}
                    ),
                ):
                    with patch.object(
                        bm25_models.model_utils.subprocess, 'call', side_effect=self.fake_atc
                    ) as atc_mock:
                        model_definitions = bm25_models.generate_models(arguments)
                        self.assertEqual(atc_mock.call_count, 3)
                        for atc_call, (model_name, _) in zip(atc_mock.call_args_list, model_definitions):
                            self.assertEqual(
                                atc_call.args[0][1:3],
                                [f'--singleop=./config/{model_name}.json', '--soc_version=Ascend950PR_957c'],
                            )
                            self.assertEqual(
                                Path(atc_call.args[0][3].split('=', 1)[1]).resolve().parent, Path('op_models').resolve()
                            )
                            self.assertEqual(atc_call.args[0][4], '--log=error')
                            self.assertFalse(atc_call.kwargs['shell'])
                    with patch.object(bm25_models.model_utils.subprocess, 'call', return_value=1) as atc_mock:
                        with self.assertRaises(RuntimeError):
                            bm25_models.generate_models(arguments)
                        self.assertEqual(atc_mock.call_count, 1)
                    with patch.object(bm25_models.model_utils.subprocess, 'call', return_value=0):
                        with self.assertRaisesRegex(RuntimeError, 'Expected one nonempty OM'):
                            bm25_models.generate_models(arguments)
            finally:
                os.chdir(previous_directory)

    def test_equal_merge_shapes_keep_distinct_doc_count_models(self):
        previous_directory = os.getcwd()
        with tempfile.TemporaryDirectory() as temporary_directory:
            try:
                os.chdir(temporary_directory)
                final_models = []
                with (
                    patch.object(bm25_models.model_utils, 'set_env'),
                    patch.dict(
                        os.environ, {'ASCEND_HOME': '/usr/local/Ascend', 'ASCEND_VERSION': 'ascend-toolkit/latest'}
                    ),
                    patch.object(bm25_models.model_utils.subprocess, 'call', side_effect=self.fake_atc),
                ):
                    for documents in (10_000_000, 8_841_823):
                        arguments = argparse.Namespace(
                            docs=documents,
                            vocab_size=2,
                            posting_count=5,
                            query_count=8,
                            max_query_words=24,
                            top_k=10,
                            npu_type='Ascend950PR',
                            json_only=False,
                        )
                        model_name, _ = bm25_models.generate_models(arguments)[-1]
                        final_models.append(Path('op_models') / (model_name + '.om'))
                definitions = [json.loads(path.read_text(encoding='utf-8'))[0] for path in final_models]
                self.assertNotEqual(final_models[0], final_models[1])
                self.assertEqual(definitions[0]['input_desc'], definitions[1]['input_desc'])
                self.assertEqual(definitions[0]['output_desc'], definitions[1]['output_desc'])
                self.assertEqual(
                    [definition['attr'][1]['value'] for definition in definitions], [10_002_432, 8_847_360]
                )
            finally:
                os.chdir(previous_directory)


ROOT = Path(__file__).resolve().parents[1] / 'ops/ascendc'
OPS = ('bm25_fused_score_top_k', 'bm25_top_k_merge', 'bm25_merge_sections')


class TestBm25Package(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        vendor = self.root / 'install/packages/vendors/mxIndex'
        self.kernel = vendor / 'op_impl/ai_core/tbe/kernel'
        api = vendor / 'op_api/lib'
        api.mkdir(parents=True)
        (api / 'libcust_opapi.so').touch()

    def add_unit(self, unit):
        config = self.kernel / 'config' / unit
        config.mkdir(parents=True)
        (config / 'binary_info_config.json').write_text('{}', encoding='utf-8')
        (self.kernel / unit).mkdir(parents=True)
        for op in OPS:
            (self.kernel / unit / f'{op}.o').touch()

    def stage(self, target, error=None):
        dest = self.root / target
        command = ['cmake', '-DNPU_TYPE=' + target, '-DVENDOR_NAME=mxIndex']
        command.extend([f'-DBM25_INSTALL_DIR={self.root / "install"}', f'-DOPP_INSTALL_DIR={dest}'])
        command.extend(['-P', ROOT / 'cmake/func.cmake'])
        result = subprocess.run(command, text=True, capture_output=True, check=False)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((dest / 'op_api/lib/libcust_opapi.so').is_file())
        return dest / 'op_impl/ai_core/tbe'

    def test_shared_package(self):
        self.add_unit('ascend910b')
        self.stage('A2', 'Missing ascend910_93')
        self.add_unit('ascend910_93')
        for target in ('A2', 'A3', '910B'):
            tbe = self.stage(target)
            dynamic = tbe / 'mxIndex_impl/dynamic'
            self.assertFalse((dynamic / 'bm25_fused_score_top_k_layout.h').exists())
            for name in [op + '.cpp' for op in OPS] + ['bm25_top_k.h']:
                self.assertEqual((dynamic / name).read_bytes(), (ROOT / 'op_kernel' / name).read_bytes())
            for unit in ('ascend910b', 'ascend910_93'):
                self.assertEqual(len(list((tbe / 'kernel' / unit).rglob('*.o'))), 3)
        (self.kernel / 'ascend910b' / f'{OPS[2]}.o').unlink()
        self.stage('A3', 'Missing ascend910b binary for bm25_merge_sections')

    def test_950_package(self):
        self.add_unit('ascend950')
        for target in ('Ascend950', 'Ascend950PR'):
            dynamic = self.stage(target) / 'mxIndex_impl/dynamic'
            self.assertFalse((dynamic / 'bm25_top_k.h').exists())
            for op in OPS:
                source = ROOT / 'op_kernel' / (op + '_simt.cpp')
                self.assertEqual((dynamic / (op + '.cpp')).read_bytes(), source.read_bytes())
            self.assertTrue((dynamic / 'bm25_fused_score_top_k_layout.h').is_file())
        self.stage('A3', 'Missing ascend910b')
        self.stage('310P', 'Unsupported BM25 platform')


if __name__ == '__main__':
    unittest.main()
