"""Shared pytest fixtures for the test suite.

Path setup lives in pyproject.toml (`[tool.pytest.ini_options] pythonpath`).
"""
import pytest


@pytest.fixture
def tmp_log_dir(tmp_path, monkeypatch):
    """Redirect the MCP call log to a temp dir so tests don't touch logs/."""
    import _log
    monkeypatch.setattr(_log, "LOG_DIR", tmp_path)
    return tmp_path


@pytest.fixture(scope="session")
def mcp_urls():
    """Start the MCP servers on ports for the whole test session; yield URLs.

    The only tool provider is HTTP-based, so agent tests need live servers.
    This spawns them once per session (or reuses ones already running) and
    tears them down at the end.
    """
    import serving
    with serving.serve_mcp_background(log_path=str(serving.ROOT / "logs" / "serve_test.log")) as urls:
        yield urls
