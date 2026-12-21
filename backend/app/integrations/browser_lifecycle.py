from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from DrissionPage.errors import PageDisconnectedError
from psutil import AccessDenied, NoSuchProcess, Process, wait_procs

if TYPE_CHECKING:
    from DrissionPage import ChromiumPage

SHUTDOWN_TIMEOUT = 4.0
_DISCONNECTED = (PageDisconnectedError, ConnectionError, ProcessLookupError)


class ProcessLifecycle(Protocol):
    def query(self, pid: int) -> Process: ...

    def wait(self, processes: list[Process], *, timeout: float) -> list[Process]: ...

    def terminate(self, process: Process) -> None: ...


class LocalProcessLifecycle:
    query = staticmethod(Process)

    def wait(self, processes: list[Process], *, timeout: float) -> list[Process]:
        _, alive = wait_procs(processes, timeout=timeout)
        return alive

    def terminate(self, process: Process) -> None:
        # The Process object retains its creation time for PID-reuse checks.
        with suppress(NoSuchProcess):
            process.kill()


@dataclass
class ChromiumInstance:
    page: "ChromiumPage"
    port: int
    profile_dir: Path
    _processes: list[Process] = field(default_factory=list, init=False)

    def capture_process_tree(self, lifecycle: ProcessLifecycle) -> None:
        pid = self.page.browser.process_id
        if pid is None:
            return
        with suppress(NoSuchProcess, AccessDenied, OSError):
            root = self._processes[0] if self._processes else lifecycle.query(pid)
            if not root.is_running():
                return
            args = root.cmdline()
            if f"--remote-debugging-port={self.port}" not in args or not any(
                Path(arg.removeprefix("--user-data-dir=")).resolve() == self.profile_dir
                for arg in args
                if arg.startswith("--user-data-dir=")
            ):
                return
            # Chromium subprocesses can omit the port and profile switches.
            # Discover them only by descent from the verified browser PID.
            self._processes = list(
                dict.fromkeys([root, *self._processes, *root.children(recursive=True)])
            )

    def stop_driver(self) -> None:
        browser = self.page.browser
        with suppress(*_DISCONNECTED):
            browser._driver.stop()
        for group in list(browser._all_drivers.values()):
            for driver in list(group):
                with suppress(*_DISCONNECTED):
                    driver.stop()

    def close(self, lifecycle: ProcessLifecycle) -> None:
        self.capture_process_tree(lifecycle)
        try:
            with suppress(*_DISCONNECTED):
                # Send without waiting for a response from a closing browser.
                self.page.browser._driver.run("Browser.close", _timeout=0)
        finally:
            self.stop_driver()
        if not self._processes:
            return
        alive = lifecycle.wait(self._processes, timeout=SHUTDOWN_TIMEOUT)
        if alive:
            exited = set(self._processes).difference(alive)
            self.capture_process_tree(lifecycle)
            alive = [process for process in self._processes if process not in exited]
            for process in alive:
                lifecycle.terminate(process)
            if lifecycle.wait(alive, timeout=SHUTDOWN_TIMEOUT):
                raise TimeoutError("Chromium processes did not exit after termination")
