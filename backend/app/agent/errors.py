from collections.abc import Callable
from threading import Event, Lock


class AgentError(Exception):
    def __init__(self, code: str, message: str, status: int = 409):
        super().__init__(message)
        self.code = code
        self.status = status


class TurnCancelled(AgentError):
    def __init__(self) -> None:
        super().__init__("turn_cancelled", "已停止生成。", 499)


def check_cancelled(cancel_event: Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise TurnCancelled()


class TurnCancellation(Event):
    def __init__(self) -> None:
        super().__init__()
        self._commit_lock = Lock()
        self._committed = False
        self._checkpoint = False

    def defer_completion(self) -> None:
        self._checkpoint = True

    def request(self) -> bool:
        with self._commit_lock:
            if self._committed:
                return False
            self.set()
            return True

    def commit(self, commit: Callable[[], None]) -> None:
        # An accepted cancellation must win over the final transaction commit.
        with self._commit_lock:
            check_cancelled(self)
            commit()
            self._committed = not self._checkpoint
            self._checkpoint = False
