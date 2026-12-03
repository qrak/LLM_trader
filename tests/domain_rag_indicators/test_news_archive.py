

import json

from src.rag.news_archive import NewsArchive
from tests.conftest import null_logger

ARTICLES = [
    {"id": "a1", "title": "First", "url": "https://example.com/1", "published_on": 1795000000.0,
     "source_info": {"name": "decrypt"}, "detected_coins": ["BTC"]},
    {"id": "a2", "title": "Second", "url": "https://example.com/2", "published_on": 1795000100.0,
     "source_info": {"name": "coindesk"}, "detected_coins": []},
]


def archive_lines(directory):

    files = sorted(directory.glob("*.jsonl"))
    assert len(files) == 1
    return [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()]


def test_append_writes_one_record_per_article(tmp_path):
    archive = NewsArchive(tmp_path, null_logger())

    assert archive.append(ARTICLES) == 2

    records = archive_lines(tmp_path)
    assert [record["id"] for record in records] == ["a1", "a2"]
    assert records[0]["source"] == "decrypt"
    assert records[0]["coins"] == ["BTC"]


def test_append_skips_articles_already_archived(tmp_path):
    archive = NewsArchive(tmp_path, null_logger())
    archive.append(ARTICLES)

    assert archive.append(ARTICLES) == 0
    assert len(archive_lines(tmp_path)) == 2


def test_append_keys_articles_without_id_by_url_and_dedupes_within_a_batch(tmp_path):
    archive = NewsArchive(tmp_path, null_logger())
    no_id = {"title": "No id", "url": "https://example.com/x"}

    assert archive.append([no_id, no_id, {"title": "Nothing"}]) == 1
    assert archive.append([no_id]) == 0
    assert [record["id"] for record in archive_lines(tmp_path)] == ["https://example.com/x"]


def test_append_prunes_months_outside_the_retention_window(tmp_path):
    stale = tmp_path / "2020-01.jsonl"
    stale.write_text('{"id": "old"}\n', encoding="utf-8")
    archive = NewsArchive(tmp_path, null_logger())

    archive.append(ARTICLES[:1])

    assert not stale.exists()


def test_append_failure_does_not_raise(tmp_path):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("", encoding="utf-8")
    archive = NewsArchive(blocker / "news_archive", null_logger())

    assert archive.append(ARTICLES) == 0
