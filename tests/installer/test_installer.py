from __future__ import annotations

import os
from pathlib import Path

import pytest

from installer.config_ops import env_value, seed_configs, set_env_value, set_ini_value
from installer.detect import classify


def test_installer_text_is_english():
    root = Path(__file__).resolve().parents[2]
    files = [
        root / "install.cmd", root / "install.ps1", root / "install.sh",
        root / "src" / "config" / "provider_catalog.py", *(root / "installer").glob("*.py"),
    ]
    polish = set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")
    offenders = [str(path.relative_to(root)) for path in files if polish & set(path.read_text(encoding="utf-8"))]
    assert offenders == []


def test_android_and_proot_are_distinguished_but_android_is_not_native_supported():
    supported, profile, reason = classify(system="Linux", family="Android", architecture="aarch64", is_termux=True)
    assert not supported and profile == "android" and "proot-distro" in reason
    supported, profile, reason = classify(system="Linux", family="Linux", architecture="aarch64", is_proot=True)
    assert supported and profile == "proot" and "without Chromium" in reason
    assert not classify(system="Linux", family="Linux", architecture="aarch64", is_root=True)[0]
    assert not classify(system="Linux", family="Linux", architecture="x86_64", libc="musl")[0]


def test_windows_release_label_is_not_parsed_as_a_number(monkeypatch):
    monkeypatch.setattr("installer.detect.platform.release", lambda: "2025Server")
    monkeypatch.setattr("installer.detect.platform.version", lambda: "10.0.26100")
    assert classify(system="Windows", family="Windows", architecture="AMD64") == (True, "windows", "Windows x64.")


def test_windows_older_than_10_is_rejected(monkeypatch):
    monkeypatch.setattr("installer.detect.platform.version", lambda: "6.3.9600")
    assert classify(system="Windows", family="Windows", architecture="AMD64") == (False, "unsupported", "Windows 10 or newer is required.")


def test_ini_edit_preserves_comments_other_keys_and_crlf():
    original = "# top\r\n[ai_providers]\r\nprovider = opencode\r\n# keep\r\nopencode_model = old\r\n\r\n[other]\r\nx = 1\r\n"
    updated = set_ini_value(original, "ai_providers", "provider", "custom")
    assert "provider = custom\r\n" in updated and "# keep\r\n" in updated and "[other]\r\nx = 1\r\n" in updated
    assert set_ini_value(updated, "other", "new_key", "v").count("new_key = v") == 1
    with_comments = "[s]\nkey = old   # note\n"
    assert set_ini_value(with_comments, "s", "key", "new").startswith("[s]\nkey = new")


def test_ini_insert_terminates_a_last_line_without_newline():
    assert set_ini_value("[s]\na = 1", "s", "b", "2") == "[s]\na = 1\nb = 2\n"
    assert set_ini_value("[s]", "s", "b", "2") == "[s]\nb = 2\n"


def test_seed_configs_only_creates_missing_files(tmp_path):
    config = tmp_path / "config"
    config.mkdir()
    for name in ("trading.ini", "models.ini", "research.ini", "app.ini"):
        (config / f"{name}.example").write_text(f"[s]\nkey = example-{name}\n", encoding="utf-8")
    (config / "models.ini").write_text("[s]\nkey = mine\n", encoding="utf-8")
    created = seed_configs(tmp_path)
    assert {p.name for p in created} == {"trading.ini", "research.ini", "app.ini"}
    assert (config / "models.ini").read_text(encoding="utf-8") == "[s]\nkey = mine\n"


def test_secret_file_is_private_and_preserves_other_keys(tmp_path):
    path = tmp_path / "keys.env"
    path.write_text("OTHER=1\nSELECTED=old\n", encoding="utf-8")
    set_env_value(tmp_path, "SELECTED", "new-value")
    assert path.read_text(encoding="utf-8") == "OTHER=1\nSELECTED=new-value\n"
    assert env_value(path.read_text(encoding="utf-8"), "SELECTED") == "new-value"
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(Exception, match="control characters"):
        set_env_value(tmp_path, "SELECTED", "bad\nvalue")


def test_secret_refuses_symlink(tmp_path):
    target = tmp_path / "outside.env"
    target.write_text("SELECTED=old\n", encoding="utf-8")
    link = tmp_path / "keys.env"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(Exception, match="symbolic link"):
        set_env_value(tmp_path, "SELECTED", "new")
    assert target.read_text(encoding="utf-8") == "SELECTED=old\n"
