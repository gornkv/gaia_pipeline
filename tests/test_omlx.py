"""Контракт oMLX: установка, конфигурация и расчёт кэша без загрузки весов."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dotenv import dotenv_values
from backends import omlx

DEFAULTS = dotenv_values(Path(omlx.__file__).with_name('.env.default'), interpolate=False)


class OmlxTests(unittest.TestCase):
    def test_cache_scales_with_jobs(self):
        with patch.dict(os.environ, DEFAULTS | {'WORKER_PARALLEL': '32', 'WORKER_MODEL_CONTEXT_LIMIT': '262144'}):
            self.assertEqual(omlx.hot_cache_size(), '41GB')
            os.environ['WORKER_PARALLEL'] = '16'
            self.assertEqual(omlx.hot_cache_size(), '23GB')
            os.environ['WORKER_PARALLEL'] = '1'
            self.assertEqual(omlx.hot_cache_size(), '3GB')
            os.environ['WORKER_PARALLEL'] = '20'
            self.assertEqual(omlx.hot_cache_size(), '27GB')

    def test_system_install_is_used_without_installing(self):
        with patch('backends.omlx.shutil.which', return_value='/usr/local/bin/omlx'), \
             patch('backends.omlx.subprocess.run') as install:
            omlx.install()
            install.assert_not_called()

    def test_install_uses_lock_ready_file_and_private_environment(self):
        with tempfile.TemporaryDirectory() as directory, patch('backends.omlx.ROOT', Path(directory)), \
             patch.dict(os.environ, DEFAULTS), patch('backends.omlx.shutil.which', return_value=None), \
             patch('backends.omlx.venv.EnvBuilder') as builder, \
             patch('backends.omlx.subprocess.run') as pip:
            omlx.install()
            omlx.install()
            builder.return_value.create.assert_called_once()
            pip.assert_called_once()
            self.assertTrue(pip.call_args.kwargs['check'])
            self.assertEqual(pip.call_args.args[0][-1], f"https://github.com/jundot/omlx/archive/refs/tags/v{DEFAULTS['BACKEND_OMLX_VERSION']}.tar.gz")
            self.assertTrue((Path(directory) / f"_state/runtime/omlx/install-{DEFAULTS['BACKEND_OMLX_VERSION']}.ready").exists())

    def test_failed_install_does_not_mark_ready(self):
        with tempfile.TemporaryDirectory() as directory, patch('backends.omlx.ROOT', Path(directory)), \
             patch.dict(os.environ, DEFAULTS), patch('backends.omlx.shutil.which', return_value=None), \
             patch('backends.omlx.venv.EnvBuilder'), \
             patch('backends.omlx.subprocess.run', side_effect=RuntimeError('installation failed')):
            with self.assertRaises(RuntimeError):
                omlx.install()
            self.assertFalse((Path(directory) / f"_state/runtime/omlx/install-{DEFAULTS['BACKEND_OMLX_VERSION']}.ready").exists())

    def test_run_writes_supported_settings_and_executes_server(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = DEFAULTS | {
                'WORKER_MODEL': 'thederby/Qwen3.5-9B-oQ4e-fp16-mtp',
                'WORKER_MODEL_ALIAS': 'Qwen3.5-9B',
                'WORKER_PARALLEL': '16', 'WORKER_MODEL_CONTEXT_LIMIT': '262144',
                'BACKEND_OMLX_MODEL_DIR': str(root / 'models'),
            }
            with patch.dict(os.environ, env), patch('backends.omlx.ROOT', root), \
                 patch('backends.omlx.install'), patch('huggingface_hub.snapshot_download') as download, \
                 patch('backends.omlx.os.execvp') as execute:
                omlx.run(18000)
            download.assert_called_once_with(env['WORKER_MODEL'], local_dir=root / 'models/thederby--Qwen3.5-9B-oQ4e-fp16-mtp')
            config = root / '_state/runtime/omlx/18000'
            settings = json.loads((config / 'settings.json').read_text())
            self.assertEqual(settings['scheduler'], {
                'max_concurrent_requests': 16, 'decode_fairness': True, 'chunked_prefill': False,
            })
            self.assertEqual(settings['cache'], {
                'enabled': True, 'hot_cache_only': True,
                'hot_cache_write_through': False, 'gdn_ssd_split_enabled': False,
            })
            model = next(iter(json.loads((config / 'model_settings.json').read_text())['models'].values()))
            self.assertEqual(model['model_alias'], env['WORKER_MODEL'])
            self.assertEqual(model['max_context_window'], 262144)
            self.assertEqual(model['turboquant_kv_scheme'], 'affine4')
            self.assertFalse(model['mtp_enabled'])
            self.assertFalse(model['turboquant_skip_last'])
            command = execute.call_args.args[1]
            for flag, value in [('--host', '0.0.0.0'), ('--api-key', 'local'), ('--port', '18000'), ('--hot-cache-max-size', '23GB'), ('--max-concurrent-requests', '16')]:
                self.assertEqual(command[command.index(flag) + 1], value)
            self.assertIn('--no-hf-cache', command)
            self.assertNotIn('--paged-ssd-cache-dir', command)
            self.assertNotIn('--no-cache', command)
            self.assertEqual(omlx.enrich_payload({'messages': []}), {'messages': []})
