import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Isolate tests from real data *before* the app's settings are imported.
_TMP = Path(tempfile.mkdtemp(prefix="complaints-test-"))
shutil.copy(ROOT / "config" / "categories.yaml", _TMP / "categories.yaml")
os.environ.update({
    "CATEGORIES_FILE": str(_TMP / "categories.yaml"),
    "DB_PATH": str(_TMP / "test.db"),
    "CLASSIFIER_MODE": "embedding",  # never call a paid API from tests
    "API_KEY": "",
})


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def classifier(client):
    return client.app.state.classifier
