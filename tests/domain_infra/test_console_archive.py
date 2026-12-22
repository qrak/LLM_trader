
from __future__ import annotations

from pathlib import Path

from src.dashboard.console_archive import ConsoleArchive

STAMP = "06.12.2026 10:00:00 +01:00"


def write_day(root: Path, day: str, lines: list[str], name: str = "Bot.log") -> Path:
    folder = root / "Bot" / day
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def archive(root: Path, **overrides: object) -> ConsoleArchive:
    return ConsoleArchive(root, "Bot", **overrides)


def test_a_missing_log_directory_loads_nothing(tmp_path):

    assert archive(tmp_path).load() == {}


def test_only_the_newest_seven_day_folders_load(tmp_path):

    days = [f"2026_11_{day:02d}" for day in range(28, 31)]
    days += [f"2026_12_{day:02d}" for day in range(1, 7)]
    for day in days:
        write_day(tmp_path, day, [f"[{STAMP}] [INFO] app.py.run - {day}"])
    (tmp_path / "Bot" / "probe").mkdir()
    (tmp_path / "Bot" / "probe" / "Bot.log").write_text("ignored\n", encoding="utf-8")

    loaded = archive(tmp_path).load()

    assert sorted(loaded) == days[-7:]


def test_a_tagged_record_keeps_its_clock_level_and_location(tmp_path):

    write_day(tmp_path, "2026_12_06", [f"[{STAMP}] [WARNING] app.py.run - Careful"])

    assert archive(tmp_path).load()["2026_12_06"] == [
        "10:00:00 [WARNING] Bot: app.py.run - Careful"
    ]


def test_an_untagged_record_is_info(tmp_path):

    write_day(tmp_path, "2026_12_06", [f"[{STAMP}] - Bot ready"])

    assert archive(tmp_path).load()["2026_12_06"] == ["10:00:00 [INFO] Bot: Bot ready"]


def test_debug_records_and_their_tracebacks_never_load(tmp_path):

    write_day(
        tmp_path,
        "2026_12_06",
        [
            f"[{STAMP}] [INFO] app.py.run - visible",
            f"[{STAMP}] [DEBUG] app.py.run - noisy",
            "Traceback (most recent call last):",
            '  File "app.py", line 1, in <module>',
            f"[{STAMP}] [INFO] app.py.run - after",
        ],
    )

    assert archive(tmp_path).load()["2026_12_06"] == [
        "10:00:00 [INFO] Bot: app.py.run - visible",
        "10:00:00 [INFO] Bot: app.py.run - after",
    ]


def test_the_console_dumps_never_load(tmp_path):

    write_day(
        tmp_path,
        "2026_12_06",
        [
            f"[{STAMP}] [INFO] provider_orchestrator.py.x - Full prompt content: market data",
            f"[{STAMP}] [INFO] provider_orchestrator.py.x - [BTC/USDT 1h] Full prompt content: market data",
            f"[{STAMP}] [INFO] model_manager.py.y - Full response content: answer",
            f"[{STAMP}] [INFO] model_manager.py.y - [BTC/USDT 1h] Full response content: answer",
            f"[{STAMP}] [DEBUG] rag_engine.py.z - RAG ranking stage=rendered",
            f"[{STAMP}] [INFO] app.py.run - kept",
        ],
    )

    assert archive(tmp_path).load()["2026_12_06"] == ["10:00:00 [INFO] Bot: app.py.run - kept"]


def test_a_traceback_stays_with_its_own_record(tmp_path):

    write_day(
        tmp_path,
        "2026_12_06",
        [
            f"[{STAMP}] [ERROR] app.py.run - Boom",
            "Traceback (most recent call last):",
            "ValueError: bad",
        ],
    )

    assert archive(tmp_path).load()["2026_12_06"] == [
        "10:00:00 [ERROR] Bot: app.py.run - Boom\n"
        "Traceback (most recent call last):\nValueError: bad"
    ]


def test_errors_log_is_never_read(tmp_path):

    write_day(tmp_path, "2026_12_06", [f"[{STAMP}] [ERROR] app.py.run - duplicate"], "errors.log")

    assert archive(tmp_path).load() == {}


def test_a_prefixed_log_file_is_used(tmp_path):

    write_day(tmp_path, "2026_12_06", [f"[{STAMP}] - via prefix"], "run_Bot.log")

    assert archive(tmp_path).load()["2026_12_06"] == ["10:00:00 [INFO] Bot: via prefix"]


def test_only_the_tail_of_an_oversized_file_is_read(tmp_path):

    lines = [f"[06.12.2026 10:00:{index:02d} +01:00] [INFO] app.py.run - line {index}"
             for index in range(20)]
    write_day(tmp_path, "2026_12_06", lines)

    loaded = archive(tmp_path, max_file_bytes=300).load()["2026_12_06"]

    assert loaded
    assert len(loaded) < 20
    assert loaded[-1] == "10:00:19 [INFO] Bot: app.py.run - line 19"
    assert all(line.startswith("10:00:") for line in loaded)


def test_the_newest_lines_survive_the_daily_cap(tmp_path):

    lines = [f"[06.12.2026 10:00:{index:02d} +01:00] [INFO] app.py.run - line {index}"
             for index in range(5)]
    write_day(tmp_path, "2026_12_06", lines)

    loaded = archive(tmp_path, max_lines_per_day=2).load()["2026_12_06"]

    assert [line.split(" - ")[-1] for line in loaded] == ["line 3", "line 4"]
