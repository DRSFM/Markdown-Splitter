from pathlib import Path

from md_splitter.cache import FileCache


def test_file_cache_round_trip(tmp_path: Path) -> None:
    cache = FileCache(tmp_path / ".cache")
    payload = {"answer": "cached-value"}

    cache.set("demo-key", payload)

    assert cache.get("demo-key") == payload
