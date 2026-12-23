from __future__ import annotations

import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

CONFIG_NAMES = ("trading.ini", "models.ini", "research.ini", "app.ini")


class ConfigWriteError(RuntimeError):
    pass


def _section_name(line: str) -> str | None:
    match = re.match(r"^\s*\[([^]]+)\]\s*(?:[#;].*)?$", line)
    return match.group(1).strip() if match else None


def set_ini_value(text: str, section: str, key: str, value: str) -> str:
    lines = text.splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines) if _section_name(line) == section), None)
    if start is None:
        suffix = "" if not lines or lines[-1].endswith(("\n", "\r")) else "\n"
        return text + suffix + f"\n[{section}]\n{key} = {value}\n"
    end = next((i for i in range(start + 1, len(lines)) if _section_name(lines[i]) is not None), len(lines))
    pattern = re.compile(rf"^(\s*{re.escape(key)}\s*=\s*)([^#\r\n]*?)(\s*(?:[#;].*)?)(\r?\n)?$")
    for i in range(start + 1, end):
        match = pattern.match(lines[i].rstrip("\r\n"))
        if match:
            newline = lines[i][len(lines[i].rstrip("\r\n")):]
            lines[i] = f"{match.group(1)}{value}{match.group(3)}{newline}"
            return "".join(lines)
    newline = "\r\n" if "\r\n" in text else "\n"
    if not lines[end - 1].endswith(("\n", "\r")):
        lines[end - 1] += newline
    lines.insert(end, f"{key} = {value}{newline}")
    return "".join(lines)


def _atomic_write(path: Path, data: str, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if mode is not None:
            os.chmod(temporary, mode)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def backup_file(root: Path, path: Path, backup_root: Path) -> Path:
    try:
        relative = path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ConfigWriteError(f"File is outside the repository: {path}") from exc
    destination = backup_root / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f") / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, destination)
    return destination


def write_ini_value(root: Path, filename: str, section: str, key: str, value: str, *, backup: bool) -> None:
    path = root / "config" / filename
    if path.is_symlink():
        raise ConfigWriteError(f"Refusing to edit a symbolic link: {path}")
    original = path.read_text(encoding="utf-8") if path.exists() else ""
    updated = set_ini_value(original, section, key, value)
    if updated == original:
        return
    if backup and path.exists():
        backup_file(root, path, root / ".installer" / "backups")
    _atomic_write(path, updated)


def seed_configs(root: Path) -> list[Path]:
    created: list[Path] = []
    config_dir = root / "config"
    for name in CONFIG_NAMES:
        target = config_dir / name
        template = config_dir / f"{name}.example"
        if target.is_symlink():
            raise ConfigWriteError(f"Refusing to edit a symbolic link: {target}")
        if target.exists():
            continue
        if not template.is_file():
            raise ConfigWriteError(f"Missing template: {template}")
        target.write_text(template.read_text(encoding="utf-8"), encoding="utf-8")
        created.append(target)
    return created


def env_value(text: str, name: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        if key.strip() == name:
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            return value
    return None


def set_env_value(root: Path, name: str, value: str) -> Path:
    if not re.fullmatch(r"[A-Z][A-Z0-9_]*", name):
        raise ConfigWriteError(f"Invalid variable name: {name!r}")
    if not value or any(character in value for character in "\r\n\x00"):
        raise ConfigWriteError("API key must not be empty or contain control characters")
    path = root / "keys.env"
    if path.is_symlink():
        raise ConfigWriteError(f"keys.env is a symbolic link ({path.resolve()}); leaving it unchanged; use an environment variable instead")
    original = path.read_text(encoding="utf-8") if path.exists() else ""
    lines = original.splitlines(keepends=True)
    replaced = False
    newline = "\r\n" if "\r\n" in original else "\n"
    for i, line in enumerate(lines):
        if line.strip() and not line.lstrip().startswith("#") and "=" in line and line.split("=", 1)[0].strip() == name:
            lines[i] = f"{name}={value}{newline}"
            replaced = True
            break
    if not replaced:
        if lines and not lines[-1].endswith(("\n", "\r")):
            lines[-1] += newline
        lines.append(f"{name}={value}{newline}")
    _atomic_write(path, "".join(lines), mode=0o600)
    return path


def ensure_gitignore(root: Path) -> None:
    path = root / ".gitignore"
    if not path.is_file():
        return
    text = path.read_text(encoding="utf-8")
    if any(line.strip() in (".installer/", ".installer") for line in text.splitlines()):
        return
    suffix = "" if text.endswith("\n") else "\n"
    _atomic_write(path, text + suffix + "\n# Native installer state and private runtime\n.installer/\n")
