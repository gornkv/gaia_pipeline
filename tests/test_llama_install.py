import io
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from backends import llama


class VulkanInstallTest(unittest.TestCase):
    def test_vulkan_archive_is_reused(self):
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode='w:gz') as package:
            executable = tarfile.TarInfo('llama-build/llama-server')
            executable.mode = 0o755
            executable.size = 3
            package.addfile(executable, io.BytesIO(b'bin'))
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(llama, 'ROOT', Path(directory)), \
             patch.object(llama.platform, 'system', return_value='Linux'), \
             patch.object(llama.platform, 'machine', return_value='x86_64'), \
             patch.object(llama.shutil, 'which', return_value=None), \
             patch.object(llama, 'urlopen', return_value=io.BytesIO(archive.getvalue())) as download, \
             patch.dict(os.environ, BACKEND_LLAMA_ACCELERATOR='vulkan'):
            llama.install()
            # Готовая установка повторно не скачивается даже без системного llama-server.
            llama.install()
            download.assert_called_once()
            self.assertIn('ubuntu-vulkan-x64', download.call_args.args[0])
            self.assertTrue((Path(os.environ['PATH'].split(os.pathsep)[0]) / 'llama-server').is_file())

    def test_cuda_runtime_libraries_are_beside_server(self):
        archives = []
        for name, data in [('llama-b11850/llama-server', b'bin'),
                           ('cudart-llama-b11850-bin-ubuntu-cuda-12.8-x64/libcublas.so.12', b'cuda')]:
            buffer = io.BytesIO()
            with tarfile.open(fileobj=buffer, mode='w:gz') as package:
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                package.addfile(entry, io.BytesIO(data))
            archives.append(io.BytesIO(buffer.getvalue()))
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(llama, 'ROOT', Path(directory)), \
             patch.object(llama.platform, 'system', return_value='Linux'), \
             patch.object(llama.platform, 'machine', return_value='x86_64'), \
             patch.object(llama.shutil, 'which', return_value=None), \
             patch.object(llama, 'urlopen', side_effect=archives) as download, \
             patch.dict(os.environ, BACKEND_LLAMA_ACCELERATOR='cuda'):
            llama.install()
            llama.install()
            # CUDA-библиотеки поставляются рядом с сервером, системный Toolkit не нужен.
            self.assertEqual(download.call_count, 2)
            binary = Path(os.environ['PATH'].split(os.pathsep)[0])
            self.assertEqual((binary / 'libcublas.so.12').read_bytes(), b'cuda')
            self.assertTrue((binary / 'llama-server').is_file())
