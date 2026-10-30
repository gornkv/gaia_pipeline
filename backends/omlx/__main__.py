"""Запуск oMLX через python -m backends.omlx."""

import sys
import os
from dotenv import load_dotenv
from . import ROOT, run

os.environ["WORKER_ROOT"] = str(ROOT)
for path in (ROOT / ".env", ROOT / "worker/.env.default", ROOT / "backends/omlx/.env.default"):
    load_dotenv(path, override=False)

run(int(sys.argv[1]))
