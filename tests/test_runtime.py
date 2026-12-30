import json
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from magma.engine import reusable_prefix, swa_capacity
from magma.runtime import _find_dll_pair
from magma.sampler import SamplingParams, sample_logits
from magma.tools import parse_tool_calls


class OfflineChecks(unittest.TestCase):
    def test_local_cache_window(self):
        self.assertEqual(swa_capacity(262144, 2048, 512), 4096)
        self.assertEqual(swa_capacity(262144, 0, 512), 262144)
        for end in (4097, 8192, 262144):
            first = end - 4096 + 2048 - 1
            self.assertEqual(reusable_prefix(first, end, 4096, 2048), first)
            self.assertEqual(reusable_prefix(first-1, end, 4096, 2048), 0)

    def test_runtime_override_and_incompatible_dlls(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"MAGMA_ROCM_BIN": temp}):
            root = Path(temp)
            (root / "amdhip64_7.dll").touch()
            (root / "amd_comgr_2.dll").touch()
            with self.assertRaisesRegex(RuntimeError, "MAGMA_ROCM_BIN"):
                _find_dll_pair()
            (root / "amd_comgr_3.dll").touch()
            hip, comgr, folder = _find_dll_pair()
            self.assertEqual(Path(hip).name, "amdhip64_7.dll")
            self.assertEqual(Path(comgr).name, "amd_comgr_3.dll")
            self.assertEqual(Path(folder), root.resolve())

    def test_sampling(self):
        params = SamplingParams()
        self.assertTrue(params.is_greedy_gpu_safe())
        self.assertEqual(sample_logits([0., 1., 2.], params, [], random.Random(1)), 2)
        biased = SamplingParams(logit_bias={0: 9.})
        self.assertFalse(biased.is_greedy_gpu_safe())
        self.assertEqual(sample_logits([0., 1., 2.], biased, [], random.Random(1)), 0)

    def test_muse_edit_round_trip(self):
        payload = [{"path": "pricing.js", "find": "> 100", "replacement": ">= 100"}]
        text = ('Reading file.<atem:function_calls><atem:invoke name="project_patch">'
                '<atem:parameter name="changes_json">' + json.dumps(payload) +
                '</atem:parameter></atem:invoke></atem:function_calls>')
        progress, calls = parse_tool_calls(text)
        self.assertEqual(progress, "Reading file.")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "project_patch")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"])["changes_json"], payload)
