"""Discover the experiments without collecting private, third-party packages."""
from pathlib import Path
import os
import sys

import pytest

ROOT = Path(__file__).resolve().parent
collect_ignore = ['local']
modules = {p.parent for p in ROOT.glob('0[1-6]_*/*/*.py')
           if p.parent.name in {'models', 'features', 'analysis', 'evaluation', 'scripts', 'builders'}}
for directory in [*sorted(modules), ROOT/'shared', ROOT/'local/deps']:
    if directory.is_dir() and str(directory) not in sys.path:
        sys.path.insert(0, str(directory))


@pytest.fixture(autouse=True)
def notebook_dependencies(monkeypatch):
    """A fresh notebook subprocess needs the same optional Parquet engine as pytest."""
    deps = ROOT / 'local/deps'
    if deps.is_dir() and str(deps) not in os.environ.get('PYTHONPATH', '').split(os.pathsep):
        monkeypatch.setenv('PYTHONPATH', str(deps), prepend=os.pathsep)
