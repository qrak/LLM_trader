from __future__ import annotations

import ctypes
import os
import platform
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

DEBIAN_ANDROID_HELP = (
    (
        "Native Android/Termux is not supported: this stack requires Python 3.13 with glibc wheels "
        "(numba, chromadb) and a Chromium browser. Run LLM_trader in Debian under Termux:"
    ),
    "  pkg install proot-distro",
    "  proot-distro install debian",
    "  proot-distro login debian",
    "Inside Debian, run the installer again as a regular user (tester).",
)


@dataclass(frozen=True)
class Environment:
    system: str
    family: str
    os_version: str
    distro: str
    architecture: str
    cpu_model: str
    logical_cores: int | None
    physical_cores: int | None
    ram_bytes: int | None
    features: tuple[str, ...]
    is_wsl: bool
    is_proot: bool
    is_termux: bool
    is_root: bool
    supported: bool
    profile: str
    reason: str

    def public_dict(self) -> dict[str, object]:
        return asdict(self)


def _read(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _distro_name() -> str:
    text = _read("/etc/os-release")
    for line in text.splitlines():
        if line.startswith("PRETTY_NAME="):
            return line.split("=", 1)[1].strip().strip('\"')
    return ""


def _linux_cpu() -> tuple[str, tuple[str, ...]]:
    text = _read("/proc/cpuinfo")
    model = ""
    features: set[str] = set()
    for line in text.splitlines():
        key, _, value = line.partition(":")
        key = key.strip().lower()
        if key in ("model name", "hardware") and not model:
            model = value.strip()
        elif key == "flags":
            features.update(value.split())
    return model, tuple(sorted(features))


def _memory_bytes(family: str) -> int | None:
    if family == "Linux":
        for line in _read("/proc/meminfo").splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
        return None
    if family == "Windows":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                        ("page_total", ctypes.c_ulonglong), ("page_available", ctypes.c_ulonglong),
                        ("virtual_total", ctypes.c_ulonglong), ("virtual_available", ctypes.c_ulonglong),
                        ("extended", ctypes.c_ulonglong)]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.total)
        return None
    if family == "Darwin":
        result = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=False)
        return int(result.stdout.strip()) if result.stdout.strip().isdigit() else None
    return None


def _windows_cpu() -> tuple[str, tuple[str, ...]]:
    import winreg

    key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
    try:
        model = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    except OSError:
        model = ""
    finally:
        winreg.CloseKey(key)
    features: list[str] = []
    kernel32 = ctypes.windll.kernel32
    for name, code in (("avx2", 40), ("avx512f", 41)):
        try:
            if kernel32.IsProcessorFeaturePresent(code):
                features.append(name)
        except OSError:
            pass
    return model, tuple(features)


def _darwin_cpu() -> tuple[str, tuple[str, ...], int | None]:
    def sysctl(name: str) -> str:
        result = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=False)
        return result.stdout.strip()

    model = sysctl("machdep.cpu.brand_string") or sysctl("hw.model")
    features: list[str] = []
    if sysctl("hw.optional.avx2_0") == "1":
        features.append("avx2")
    physical = int(sysctl("hw.physicalcpu")) if sysctl("hw.physicalcpu").isdigit() else None
    return model, tuple(features), physical


def classify(
    *, system: str, family: str, architecture: str, is_wsl: bool = False,
    is_proot: bool = False, is_termux: bool = False, is_root: bool = False,
    libc: str = "glibc",
) -> tuple[bool, str, str]:
    if is_termux or family == "Android":
        return False, "android", "Native Android/Termux will not work; use Debian inside Termux (proot-distro)."
    if is_root:
        return False, "root", "Do not run the installer as root; files and the API key would be owned by root."
    if family == "Linux":
        if architecture not in ("x86_64", "aarch64"):
            return False, "unsupported", f"Linux {architecture} is not supported (x86_64 or aarch64 required)."
        if libc != "glibc":
            return False, "unsupported", "glibc is required; musl/Alpine is not supported."
        suffix = " WSL" if is_wsl else ""
        return True, ("proot" if is_proot else "linux"), ("Linux in proot/Termux: lightweight profile without Chromium." if is_proot else f"Linux glibc{suffix}.")
    if family == "Windows":
        if architecture != "AMD64":
            return False, "unsupported", f"Windows {architecture} is not supported; x64 is required."
        if int(platform.version().split(".")[0]) < 10:
            return False, "unsupported", "Windows 10 or newer is required."
        return True, "windows", "Windows x64."
    if family == "Darwin":
        if architecture not in ("x86_64", "arm64"):
            return False, "unsupported", f"macOS {architecture} is not supported."
        return True, "macos", "macOS."
    return False, "unsupported", f"Unknown system: {system or family or '?'}."


def detect_environment() -> Environment:
    family = platform.system()
    machine = platform.machine()
    architecture = {"arm64": "arm64", "aarch64": "aarch64", "AMD64": "AMD64", "x86_64": "x86_64"}.get(machine, machine)
    features: tuple[str, ...] = ()
    cpu_model = ""
    physical: int | None = None
    libc = "glibc" if family != "Linux" else (platform.libc_ver()[0] or "")
    if family == "Linux":
        cpu_model, flags = _linux_cpu()
        features = tuple(flag for flag in ("avx", "avx2", "avx512f", "asimd") if flag in flags)
    elif family == "Windows":
        cpu_model, features = _windows_cpu()
    elif family == "Darwin":
        cpu_model, features, physical = _darwin_cpu()
    is_termux = bool(os.environ.get("TERMUX_VERSION")) or "/com.termux/" in os.environ.get("PREFIX", "")
    if family == "Linux" and "android" in platform.release().lower():
        is_termux = is_termux or bool(os.environ.get("ANDROID_ROOT"))
    is_wsl = bool(os.environ.get("WSL_DISTRO_NAME")) or "microsoft" in platform.release().lower()
    is_proot = family == "Linux" and (
        "proot" in _read("/proc/version").lower() or bool(os.environ.get("PROOT_DISTRO"))
        or (Path("/data/data/com.termux").exists() and "debian" in _distro_name().lower())
    )
    geteuid = getattr(os, "geteuid", None)
    is_root = callable(geteuid) and geteuid() == 0
    supported, profile, reason = classify(system=platform.system(), family=family, architecture=architecture,
                                            is_wsl=is_wsl, is_proot=is_proot, is_termux=is_termux,
                                            is_root=is_root, libc=libc or "musl")
    return Environment(system=platform.system(), family=family, os_version=platform.version() or platform.release(),
                       distro=_distro_name() if family == "Linux" else "", architecture=architecture,
                       cpu_model=cpu_model or platform.processor() or "unknown", logical_cores=os.cpu_count(),
                       physical_cores=physical, ram_bytes=_memory_bytes(family), features=features,
                       is_wsl=is_wsl, is_proot=is_proot, is_termux=is_termux, is_root=is_root,
                       supported=supported, profile=profile, reason=reason)


def format_environment(env: Environment) -> str:
    ram = f"{env.ram_bytes / (1024 ** 3):.1f} GiB" if env.ram_bytes else "unknown"
    cores = f"{env.physical_cores} physical cores / {env.logical_cores} logical threads" if env.physical_cores else f"{env.logical_cores} logical threads"
    lines = [
        f"System: {env.family} {env.os_version}" + (f" ({env.distro})" if env.distro else "") + (" [WSL]" if env.is_wsl else "") + (" [proot/Termux]" if env.is_proot else ""),
        f"Architecture: {env.architecture}; profile: {env.profile}",
        f"CPU: {env.cpu_model}; {cores}",
        f"CPU features: {', '.join(env.features) or 'no data'}; RAM: {ram}",
        f"Eligibility: {'supported' if env.supported else 'UNSUPPORTED'} — {env.reason}",
    ]
    if env.is_termux:
        lines.extend(DEBIAN_ANDROID_HELP)
    return "\n".join(lines)


def chromium_recommended(env: Environment) -> bool:
    return env.supported and not env.is_proot


def file_sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
