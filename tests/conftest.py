"""Shared set-up. The processor reads its settings when it is imported, so the
environment is fixed here, before any test imports it: a throwaway database,
single-site mode, a known collector key and a known admin token."""
import os
import pathlib
import sys
import tempfile

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "Processor"), str(ROOT / "Collector")]

_TMP = tempfile.mkdtemp(prefix="aareka-tests-")
for name in ("AAREKA_ACCOUNTS", "AAREKA_OPEN_DASHBOARD", "AAREKA_API_KEYS",
             "AAREKA_MAX_BODY_BYTES", "AAREKA_SETTINGS_PER_MINUTE"):
    os.environ.pop(name, None)
os.environ.update(
    AAREKA_DB_PATH=os.path.join(_TMP, "test.db"),
    AAREKA_KEYS_FILE=os.path.join(_TMP, "no-keys.json"),
    AAREKA_COLLECTOR_KEY="ak_test_shared",
    AAREKA_ADMIN_TOKEN="adm_test_token",
)

KEY = {"X-Aareka-Key": "ak_test_shared"}
ADMIN = {"Authorization": "Bearer adm_test_token"}


@pytest.fixture(scope="session")
def api():
    import ingest_api
    return ingest_api


@pytest.fixture
def client(api):
    from fastapi.testclient import TestClient
    api._SETTINGS_CALLS.clear()
    api._LAST_RECALC.clear()
    return TestClient(api.app)


def gpu_batch(host, util=50.0, watts=100.0, owner=None, **extra):
    """A minimal batch from one server with one GPU."""
    gpu = {"gpu_id": "gpu0", "watts": watts, "util_pct": util,
           "mem_used_mb": 1000, "mem_total_mb": 8000}
    if owner:
        gpu["owner"] = owner
    batch = {"host": host, "gpus": [gpu]}
    batch.update(extra)
    return batch
