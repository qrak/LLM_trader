#!/bin/sh
# Native bootstrap for Linux and macOS. Installs only into .installer and then runs the Python installer.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$ROOT"
UV_VERSION="0.13.16"

is_python313() {
  [ -x "$1" ] || return 1
  "$1" -c 'import sys; raise SystemExit(0 if sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 13) and sys.maxsize > 2**32 else 1)' >/dev/null 2>&1
}

PYTHON=""
if [ -n "${LLM_TRADER_PYTHON:-}" ]; then
  is_python313 "$LLM_TRADER_PYTHON" || { echo "LLM_TRADER_PYTHON is not a 64-bit CPython 3.13 interpreter." >&2; exit 2; }
  PYTHON=$LLM_TRADER_PYTHON
elif [ "${LLM_TRADER_FORCE_UV:-0}" != "1" ]; then
  for candidate in python3.13 python3 python; do
    resolved=$(command -v "$candidate" 2>/dev/null || true)
    if [ -n "$resolved" ] && is_python313 "$resolved"; then PYTHON=$resolved; break; fi
  done
fi

if [ -z "$PYTHON" ]; then
  system=$(uname -s)
  machine=$(uname -m)
  case "$system:$machine" in
    Linux:x86_64) asset=uv-x86_64-unknown-linux-gnu.tar.gz; digest=26978cb79bfc8ce241cbe9d991003bd83a261c4e585d54c8a02901ee4783f806 ;;
    Linux:aarch64|Linux:arm64) asset=uv-aarch64-unknown-linux-gnu.tar.gz; digest=749fd234af76f25cbcce0d2d2e9be86e3c0d66fbfe41d8154f29f29b9face1fe ;;
    Darwin:x86_64) asset=uv-x86_64-apple-darwin.tar.gz; digest=e76e05d64074f93886ea529d35cbadea6e416761c901912ccf2e921529b51ef2 ;;
    Darwin:arm64) asset=uv-aarch64-apple-darwin.tar.gz; digest=6705a3fdf9d789910aeb02bcd0b5aa865c62e7a524c5ef997599f263d98ec94c ;;
    *) echo "Unknown or unsupported bootstrap environment: $system $machine" >&2; exit 2 ;;
  esac
  tools="$ROOT/.installer/tools"
  uv="$tools/uv"
  mkdir -p "$tools" "$ROOT/.installer/cache"
  if [ ! -x "$uv" ]; then
    archive="$tools/$asset"
    url="https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$asset"
    echo "Downloading project-local uv $UV_VERSION into .installer/tools..."
    if command -v curl >/dev/null 2>&1; then curl -fL --retry 5 --retry-delay 2 --retry-all-errors -o "$archive" "$url";
    elif command -v wget >/dev/null 2>&1; then wget -O "$archive" "$url";
    else echo "Neither curl nor wget is available; cannot download uv." >&2; exit 2; fi
    if command -v sha256sum >/dev/null 2>&1; then actual=$(sha256sum "$archive" | awk '{print $1}');
    elif command -v shasum >/dev/null 2>&1; then actual=$(shasum -a 256 "$archive" | awk '{print $1}');
    else echo "No SHA-256 tool is available to verify uv." >&2; exit 2; fi
    if [ "$actual" != "$digest" ]; then echo "ERROR: uv SHA-256 mismatch. Aborting." >&2; exit 1; fi
    mkdir -p "$tools/uv-extract"
    tar -xzf "$archive" -C "$tools/uv-extract"
    found=$(find "$tools/uv-extract" -type f -name uv | head -n 1)
    [ -n "$found" ] || { echo "ERROR: uv not found in the archive." >&2; exit 1; }
    cp "$found" "$uv" && chmod 755 "$uv"
  fi
  export UV_PYTHON_INSTALL_DIR="$ROOT/.installer/python"
  export UV_CACHE_DIR="$ROOT/.installer/cache"
  echo "Installing a private CPython 3.13..."
  "$uv" python install 3.13 --no-bin >/dev/null
  PYTHON=$("$uv" python find 3.13 --managed-python --no-python-downloads)
  is_python313 "$PYTHON" || { echo "ERROR: uv did not provide a 64-bit CPython 3.13 interpreter." >&2; exit 1; }
fi

exec "$PYTHON" -m installer "$@"
