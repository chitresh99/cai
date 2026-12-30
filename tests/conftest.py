from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def own_cache(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty cache for each test. The user's own is never touched."""
    folder = tmp_path_factory.mktemp("cache")
    monkeypatch.setenv("CAI_CACHE", str(folder))
    return folder
