from __future__ import annotations

import os
from pathlib import Path


def bot_is_running(lock_path: Path | None = None) -> bool:
    path = lock_path or (Path.home() / ".llm_trader.lock")
    if not path.is_file():
        return False
    try:
        handle = os.open(str(path), os.O_RDWR)
        try:
            if os.name == "nt":
                import msvcrt
                try:
                    msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)
                except OSError:
                    return True
                finally:
                    try:
                        msvcrt.locking(handle, msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
            else:
                import fcntl
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return True
                finally:
                    try:
                        fcntl.flock(handle, fcntl.LOCK_UN)
                    except OSError:
                        pass
        finally:
            os.close(handle)
    except OSError:
        return True
    return False
