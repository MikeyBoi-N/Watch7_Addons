import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_DIR = REPO_ROOT / "schema"


@pytest.fixture(scope="session")
def schema_dir() -> Path:
    return SCHEMA_DIR


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


# Make the package importable even if not pip-installed (CI installs it, but this helps local runs).
sys.path.insert(0, str(REPO_ROOT / "backend"))
