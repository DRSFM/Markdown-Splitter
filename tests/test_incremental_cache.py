from md_splitter.cache import DocumentSplitCache
from md_splitter.models import Chapter


def test_document_split_cache_finds_longest_prefix_hit(tmp_path) -> None:
    cache = DocumentSplitCache(tmp_path / ".cache")
    chapters = [
        Chapter(
            index=1,
            title="A",
            content="abc",
            char_count=3,
            summary=None,
            split_reasons=("reason",),
            start_offset=0,
            end_offset=3,
        )
    ]

    cache.save_snapshot("abc", chapters)

    hit = cache.find_longest_prefix_hit("abcdef")

    assert hit is not None
    assert hit["text"] == "abc"
    assert hit["chapters"][0]["end_offset"] == 3
