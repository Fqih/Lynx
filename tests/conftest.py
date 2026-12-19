"""Shared pytest fixtures for Lynx API smoke tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# Make the project root importable.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="session", autouse=True)
def _set_test_env():
    """Provide safe defaults so importing the app doesn't blow up."""
    os.environ["SECRET_KEY"] = "test-secret-key-do-not-use-in-prod"
    os.environ["COOKIE_SECURE"] = "false"
    os.environ["DEMO_USERNAME"] = "demo"
    os.environ["DEMO_PASSWORD"] = "demo-pass"
    os.environ["DASHBOARD_USERNAME"] = "dashboard"
    os.environ["DASHBOARD_PASSWORD"] = "dashboard-pass"
    os.environ["POSTGRES_HOST"] = "localhost"
    os.environ["POSTGRES_USER"] = "test"
    os.environ["POSTGRES_PASSWORD"] = "test"
    os.environ["MEMGRAPH_URI"] = "bolt://localhost:7687"
    os.environ["MEMGRAPH_USER"] = "test"
    os.environ["MEMGRAPH_PASSWORD"] = "test"
    os.environ["DEEPSEEK_API_KEY"] = "sk-test"
    # Background warm-up tasks would consume mocks installed by individual tests.
    os.environ["LYNX_DISABLE_BACKGROUND_INIT"] = "1"
    yield


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    """Reset slowapi's per-IP counter between tests so the login budget doesn't
    leak across tests in the same process.

    Runs before every test (autouse, function-scoped). When slowapi isn't
    installed the no-op limiter's .reset() is a no-op, so this is safe.
    """
    from core.rate_limit import limiter

    limiter.reset()
    yield


@pytest.fixture
def client():
    """FastAPI TestClient. Skips startup if external services aren't reachable."""
    from fastapi.testclient import TestClient
    from main import app

    # Lifespan tries to load a real PyTorch model + DB; for smoke tests we
    # patch those out so we can still exercise route wiring.
    from core.model import model as model_module
    from services import db_service, memgraph_service

    model_module._model_instance = object()  # type: ignore[assignment]
    model_module._graph_data = {  # type: ignore[assignment]
        "edge_index": None,
        "feature_cols": [],
        "scaler": None,
        "x": None,
        "node_to_userid": {},
        "next_node_idx": 0,
    }

    real_get_conn = db_service.get_conn
    real_close_driver = memgraph_service.close_driver
    db_service.get_conn = lambda: _nullcontext()
    memgraph_service.close_driver = lambda: None

    try:
        with TestClient(app) as c:
            yield c
    finally:
        db_service.get_conn = real_get_conn
        memgraph_service.close_driver = real_close_driver


class _nullcontext:
    """Mimics contextlib.nullcontext for the test environment."""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False
