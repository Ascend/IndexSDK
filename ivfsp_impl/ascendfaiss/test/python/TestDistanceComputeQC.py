#!/usr/bin/env python3
# -------------------------------------------------------------------------
# This file is part of the IndexSDK project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# IndexSDK is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------
"""Check a training QC OM against CPU projection energies, including both layouts.

Requires acl, numpy, faiss and tqdm, as does the official Python trainer.
The model descriptor supplies the batch, dimension, nlist and flag core count.
"""

import json

import acl
import numpy as np

from ivfsp_model_test_utils import check_ret, input_shape, main, model_context


def run(args):
    with model_context(args) as model:
        batch, dim = input_shape(model, 0)
        (nlist,) = input_shape(model, 2)
        coarse_shape = input_shape(model, 1)
        packed = len(coarse_shape) == 4
        nonzero = coarse_shape[0] * (16 if packed else 1) // nlist
        rng = np.random.default_rng(20261015)
        queries = (rng.standard_normal((batch, dim)) / np.sqrt(dim)).astype(np.float16)
        coarse = (rng.standard_normal((nlist * nonzero, dim)) / np.sqrt(dim)).astype(np.float16)
        selected = np.unique(np.linspace(0, batch - 1, min(batch, 16), dtype=int))
        for case in ('random', 'zero_queries', 'zero_codebook'):
            x = np.zeros_like(queries) if case == 'zero_queries' else queries
            c = np.zeros_like(coarse) if case == 'zero_codebook' else coarse
            payload = c.reshape(-1, 16, dim // 16, 16).transpose(0, 2, 1, 3) if packed else c
            # Poison every output so unwritten query tails or flags cannot pass as zeros.
            for item in model.output_data:
                check_ret('memset', acl.rt.memset(item['buffer'], item['size'], 255, item['size']))
            scores, flags = model.run([x, np.ascontiguousarray(payload), np.full(nlist, 7, np.float16)])
            if not np.isfinite(scores).all():
                raise AssertionError('Non-finite or unwritten QC output')
            np.testing.assert_array_equal(flags[:, 0], np.ones(flags.shape[0], dtype=flags.dtype))
            projected = x[selected].astype(np.float32) @ c.astype(np.float32).T
            reference = (projected.reshape(len(selected), nlist, nonzero) ** 2).sum(axis=2)
            actual = scores[selected].astype(np.float32)
            np.testing.assert_allclose(actual, reference, rtol=2e-3, atol=5e-4)
            relative = float(np.linalg.norm(actual - reference) / max(float(np.linalg.norm(reference)), 1e-10))
            if relative > 1e-3:
                raise AssertionError(f'QC relative Frobenius error {relative} exceeds 0.1%')
            if case != 'random':
                np.testing.assert_array_equal(scores, np.zeros_like(scores))
            print(
                json.dumps(
                    dict(
                        status='PASS',
                        case=case,
                        batch=batch,
                        dim=dim,
                        nlist=nlist,
                        nonzero=nonzero,
                        packed=packed,
                        checked_rows=selected.tolist(),
                        relative_frobenius_error=relative,
                        max_abs_error=float(np.abs(actual - reference).max()),
                    )
                ),
                flush=True,
            )


if __name__ == '__main__':
    main(run, __doc__)
