from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

Log = Callable[[str], None]


class RuntimeInstallError(RuntimeError):
    pass


@dataclass(frozen=True)
class VenvPlan:
    python: Path
    target: Path
    staging: Path | None


def venv_python(root: Path) -> Path:
    return root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _run(command: list[str], *, cwd: Path, capture: bool = False) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, cwd=cwd, text=True, capture_output=capture, check=False)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip() if capture else ""
        raise RuntimeInstallError(f"Command exited with code {result.returncode}: {' '.join(command[:5])}" + (f": {detail}" if detail else ""))
    return result


def _python_is_313(python: Path, root: Path) -> bool:
    if not python.is_file():
        return False
    code = (
        "import sys; raise SystemExit(0 if sys.implementation.name == 'cpython' "
        "and sys.version_info[:2] == (3, 13) and sys.maxsize > 2**32 else 1)"
    )
    version = subprocess.run([str(python), "-c", code], cwd=root, capture_output=True, check=False)
    return version.returncode == 0


def dependencies_are_satisfied(root: Path, python: Path) -> bool:
    check = subprocess.run([str(python), str(root / "scripts" / "check_requirements.py")], cwd=root, text=True, capture_output=True, check=False)
    return check.returncode == 0 and not (check.stdout or "").strip()


def prepare_venv(root: Path, base_python: str, log: Log = print, *, force_rebuild: bool = False) -> VenvPlan:
    target = root / ".venv"
    python = venv_python(root)
    if not force_rebuild and _python_is_313(python, root):
        return VenvPlan(python=python, target=target, staging=None)
    staging = root / ".venv.installing"
    if staging.exists():
        shutil.rmtree(staging)
    log("Creating a new .venv environment in a temporary directory...")
    _run([base_python, "-m", "venv", str(staging)], cwd=root)
    staging_python = staging / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not _python_is_313(staging_python, root):
        raise RuntimeInstallError("The new environment is not a 64-bit CPython 3.13 interpreter with pip")
    return VenvPlan(python=staging_python, target=target, staging=staging)


def commit_venv(root: Path, plan: VenvPlan, log: Log = print) -> Path:
    if plan.staging is None:
        return plan.target
    backup: Path | None = None
    if plan.target.exists():
        backup = root / ".installer" / "replaced" / datetime.now(timezone.utc).strftime("venv-%Y%m%d-%H%M%S-%f")
        backup.parent.mkdir(parents=True, exist_ok=True)
        os.replace(plan.target, backup)
    try:
        os.replace(plan.staging, plan.target)
    except BaseException:
        if backup is not None and not plan.target.exists():
            os.replace(backup, plan.target)
        raise
    log("The .venv environment has been replaced." + (f" Previous: {backup}" if backup else ""))
    return plan.target


def _pip(python: Path, root: Path, args: list[str]) -> None:
    # A fresh download per install avoids reusing a stale or corrupt shared pip cache.
    _run([str(python), "-m", "pip", "install", "--no-compile", "--no-cache-dir", *args], cwd=root)


def install_dependencies(root: Path, python: Path, log: Log = print) -> None:
    constraints = root / "constraints.txt"
    base = ["-c", str(constraints)] if constraints.is_file() else []
    log("Installing LLM_trader dependencies...")
    _pip(python, root, ["-r", str(root / "requirements.txt")] + base)
    check = subprocess.run([str(python), str(root / "scripts" / "check_requirements.py")], cwd=root, text=True, capture_output=True, check=False)
    if check.returncode != 0 or (check.stdout or "").strip():
        raise RuntimeInstallError("Dependencies do not match requirements: " + ((check.stdout or check.stderr or "").strip() or "unknown error"))


def install_browser(root: Path, python: Path, log: Log = print) -> bool:
    log("Installing Chromium for charts (optional; failure does not abort installation)...")
    result = subprocess.run([str(python), "-m", "playwright", "install", "chromium"], cwd=root, check=False)
    if result.returncode != 0:
        log("WARNING: Chromium was not installed. The bot runs without charts; on Linux run sudo .venv/bin/python -m playwright install-deps chromium, then retry the browser installation.")
        return False
    return True
