

import asyncio
import signal
import sys
import time
import warnings

try:
    import tkinter as tk
    from tkinter import messagebox

    TKINTER_AVAILABLE = True
except ImportError:
    TKINTER_AVAILABLE = False


class GracefulShutdownManager:
    CALLBACK_TIMEOUT_SECONDS = 15.0
    CALLBACK_BUDGET_SECONDS = 60.0
    SHUTDOWN_SETTLE_SECONDS = 0.5

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        logger=None,
    ):
        self.loop = loop
        self.logger = logger
        self._callbacks = []
        self._shutting_down = False
        self._reload_requested = False
        self._shutdown_task: asyncio.Task[None] | None = None

    @property
    def is_shutting_down(self) -> bool:

        return self._shutting_down

    @property
    def reload_requested(self) -> bool:

        return self._reload_requested

    def request_reload(self) -> bool:

        if self._shutting_down:
            return False
        self._reload_requested = True
        return True

    def request_shutdown(self) -> bool:

        if self._shutting_down or self._shutdown_task is not None:
            return False
        self._request_shutdown()
        return True

    def setup_signal_handlers(self):
        if sys.platform == "win32":
            return

        for sig in (signal.SIGINT, signal.SIGTERM):
            self.loop.add_signal_handler(sig, lambda s=sig: self.handle_signal(s))

    def _request_shutdown(self):
        if self.loop.is_running() and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self._start_shutdown_task)

    def _start_shutdown_task(self):
        if self._shutdown_task is None:
            self._shutdown_task = self.loop.create_task(self.shutdown_gracefully())

    async def wait_for_shutdown(self, timeout: float) -> bool:

        task = self._shutdown_task
        if task is None:
            return True
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        except TimeoutError:
            return False
        return True

    def _log_shutdown(self, message: str, *args) -> None:

        if self.logger:
            self.logger.error(message, *args)
        else:
            print(message % args if args else message)

    def register_shutdown_callback(self, callback):

        self._callbacks.append(callback)

    def handle_signal(self, sig: int):
        if self._shutting_down:
            return

        if self.logger:
            self.logger.info("Signal %s received; shutting down without confirmation...", sig)
        else:
            print(f"Received signal {sig}, shutting down without confirmation...")
        self._request_shutdown()

    async def shutdown_gracefully(self):

        if self._shutting_down:
            return
        self._shutting_down = True

        if self.logger:
            self.logger.info("Performing graceful shutdown...")
        else:
            print("Performing graceful shutdown...")

        if self._callbacks:
            if self.logger:
                self.logger.info(
                    "Executing %s shutdown callbacks...", len(self._callbacks)
                )
            else:
                print(f"Executing {len(self._callbacks)} shutdown callbacks...")

            budget_deadline = time.monotonic() + self.CALLBACK_BUDGET_SECONDS
            for index, callback in enumerate(self._callbacks, start=1):
                label = getattr(callback, "__qualname__", None) or repr(callback)
                remaining = budget_deadline - time.monotonic()
                if remaining <= 0:
                    self._log_shutdown(
                        "Shutdown callback budget of %.0f s exhausted; %s callbacks skipped",
                        self.CALLBACK_BUDGET_SECONDS,
                        len(self._callbacks) - index + 1,
                    )
                    break
                timeout = min(self.CALLBACK_TIMEOUT_SECONDS, remaining)
                try:
                    if asyncio.iscoroutinefunction(callback):
                        await asyncio.wait_for(callback(), timeout=timeout)
                    else:
                        callback()
                except TimeoutError:
                    self._log_shutdown(
                        "Shutdown callback %s/%s %s exceeded %.1f s and was abandoned; continuing",
                        index, len(self._callbacks), label, timeout,
                    )
                except Exception as e:  # noqa: BLE001
                    self._log_shutdown("Error in shutdown callback %s: %s", label, e)

        remaining = [
            t
            for t in asyncio.all_tasks()
            if t is not asyncio.current_task() and not t.done()
        ]
        if remaining:
            if self.logger:
                self.logger.info(
                    "Draining %s remaining tasks (no cancellation)...", len(remaining)
                )
            await asyncio.sleep(0.2)

        try:
            await asyncio.wait_for(self.loop.shutdown_asyncgens(), timeout=2.0)
        except (TimeoutError, Exception) as e:  # noqa: BLE001
            err_msg = f"Error shutting down async generators: {e}"
            if self.logger:
                self.logger.error(err_msg)
            else:
                print(err_msg)

        try:
            for _ in range(5):
                self.loop.call_soon(lambda: None)
                await asyncio.sleep(0.01)
        except RuntimeError:
            pass

        warnings.filterwarnings(
            "ignore",
            category=ResourceWarning,
            message="unclosed transport",
        )

        await asyncio.sleep(self.SHUTDOWN_SETTLE_SECONDS)

    @staticmethod
    def _prompt_exit_confirmation() -> bool:
        try:
            response = input("\nAre you sure you want to exit? (y/n): ").strip().lower()
            return response in ["y", "yes"]
        except (EOFError, KeyboardInterrupt):
            return True

    @staticmethod
    def _is_headless() -> bool:

        import os as _os

        return not _os.environ.get("DISPLAY") and not sys.stdin.isatty()

    @staticmethod
    def show_exit_confirmation() -> bool:

        if GracefulShutdownManager._is_headless():
            return True

        if not TKINTER_AVAILABLE:
            return GracefulShutdownManager._prompt_exit_confirmation()

        root = None
        try:
            root = tk.Tk()  # type: ignore[reportPossiblyUnboundVariable]
            root.withdraw()
            root.attributes("-topmost", True)
            result = messagebox.askyesno(  # type: ignore[reportPossiblyUnboundVariable]
                "Exit Confirmation",
                "Are you sure you want to close the Crypto Trading Bot application?",
                parent=root,
            )
            return bool(result)
        except Exception as e:  # noqa: BLE001
            print(
                f"Warning: Could not show confirmation dialog: {e}. Falling back to terminal prompt."
            )
            return GracefulShutdownManager._prompt_exit_confirmation()
        finally:
            if root is not None:
                try:
                    root.destroy()
                except Exception:  # noqa: BLE001, S110 # best-effort cleanup
                    pass
