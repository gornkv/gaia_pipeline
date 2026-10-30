import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import zipfile

from worker.job import prepare_local_python


class ToolPythonTest(unittest.TestCase):
    def test_pip_upgrade_and_uninstall_do_not_change_shared_package(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shared = root / 'shared'
            shared.mkdir()
            (shared / 'gaia_probe_dependency.py').write_text('VERSION = "1.0"\n')
            metadata = shared / 'gaia_probe_dependency-1.0.dist-info'
            metadata.mkdir()
            (metadata / 'METADATA').write_text('Metadata-Version: 2.1\nName: gaia-probe-dependency\nVersion: 1.0\n')
            env = os.environ.copy()
            prepare_local_python(env, root)
            packages = next((root / 'python').glob('lib/python*/site-packages'))
            with (packages / 'framework.pth').open('a') as file:
                file.write(str(shared) + '\n')
            wheel = root / 'gaia_probe_dependency-2.0-py3-none-any.whl'
            files = {
                'gaia_probe_dependency.py': 'VERSION = "2.0"\n',
                'gaia_probe_dependency-2.0.dist-info/METADATA': 'Metadata-Version: 2.1\nName: gaia-probe-dependency\nVersion: 2.0\n',
                'gaia_probe_dependency-2.0.dist-info/WHEEL': 'Wheel-Version: 1.0\nGenerator: isolation-test\nRoot-Is-Purelib: true\nTag: py3-none-any\n',
            }
            files['gaia_probe_dependency-2.0.dist-info/RECORD'] = ''.join(name + ',,\n' for name in files)
            with zipfile.ZipFile(wheel, 'w') as archive:
                for name, value in files.items():
                    archive.writestr(name, value)
            # Используем настоящий pip без сети: обновление не должно удалить общую версию.
            run = lambda command: subprocess.run(['bash', '--login', '-c', command], env=env,
                                                 text=True, capture_output=True, check=True)
            self.assertEqual(run('python3 -c "import gaia_probe_dependency as p; print(p.VERSION)"').stdout.strip(), '1.0')
            run(f'pip install --no-index --no-deps --upgrade {wheel}')
            self.assertEqual(run('python3 -c "import gaia_probe_dependency as p; print(p.VERSION)"').stdout.strip(), '2.0')
            self.assertIn('1.0', (shared / 'gaia_probe_dependency.py').read_text())
            run('pip uninstall -y gaia-probe-dependency')
            self.assertEqual(run('python3 -c "import gaia_probe_dependency as p; print(p.VERSION)"').stdout.strip(), '1.0')
            # После удаления локальной копии остаётся доступной нетронутая общая библиотека.
            self.assertTrue((metadata / 'METADATA').exists())
