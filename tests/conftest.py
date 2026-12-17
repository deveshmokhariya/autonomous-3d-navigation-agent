"""Pytest configuration enforcing offline execution and test isolation."""

from __future__ import annotations

import socket
from typing import Any
import urllib.request

import pytest


def _block_network(*args: Any, **kwargs: Any) -> Any:
    """Fail immediately if any test attempts a real network connection."""
    raise RuntimeError("Network access is disabled during offline tests.")


@pytest.fixture(autouse=True)
def _disable_network_and_isolate_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Block network connections and isolate logs/env for every pytest run."""
    monkeypatch.setattr(urllib.request, "urlopen", _block_network)
    monkeypatch.setattr(socket, "create_connection", _block_network)
    log_dir = tmp_path_factory.mktemp("pytest_logs")
    monkeypatch.setenv("NAVAGENT_LOG_DIR", str(log_dir))
    monkeypatch.setenv("LLM_PROVIDER", "stub")
