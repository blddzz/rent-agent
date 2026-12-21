import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Condition, Lock, Thread
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel

from app.integrations import browser_sources, listing_sources
from app.integrations.browser_sources import BrowserProvider
from app.integrations.listing_source_errors import ListingSourceError
from app.integrations.platform_connection import (
    AuthorizationCancellation,
    PlatformConnectionManager,
    connection_manager,
)

logger = logging.getLogger(__name__)
TIMEOUT_SECONDS = 180
POLL_SECONDS = 1.0
FINISHED_SESSION_LIMIT = 20
AuthState = Literal[
    "starting", "waiting_user", "completed", "failed", "cancelled", "timeout"
]


class AuthSessionStatus(BaseModel):
    session_id: str
    provider: BrowserProvider
    label: str
    city: str
    status: AuthState
    message: str
    cookie_count: int = 0
    setup_command: str


@dataclass
class _Session:
    view: AuthSessionStatus
    code: str
    cancellation: AuthorizationCancellation = field(
        default_factory=AuthorizationCancellation
    )

    def update(self, status: AuthState, message: str, cookie_count: int = 0) -> None:
        self.view = self.view.model_copy(
            update={"status": status, "message": message, "cookie_count": cookie_count}
        )


class SourceAuthManager:
    """Manage the active platform connection session and its recent outcomes."""

    def __init__(
        self,
        *,
        connections: PlatformConnectionManager = connection_manager,
        require_source: Callable[
            [str, BrowserProvider], None
        ] = listing_sources.require_source,
        timeout: float = TIMEOUT_SECONDS,
        poll_interval: float = POLL_SECONDS,
        thread_factory: Callable[..., Thread] = Thread,
    ) -> None:
        self._connections = connections
        self._require_source = require_source
        self._timeout = timeout
        self._poll_interval = poll_interval
        self._thread_factory = thread_factory
        self._lock = Lock()
        self._changed = Condition(self._lock)
        self._sessions: dict[str, _Session] = {}
        self._active: _Session | None = None

    def _city_code(self, provider: BrowserProvider, city: str) -> str:
        if provider not in browser_sources.LABELS:
            raise ListingSourceError(
                "source_provider_unsupported", "该平台不支持手动连接。", 422
            )
        self._require_source(city, provider)
        return browser_sources.CITY_CODES[city]

    def _prune_finished(
        self,
    ) -> None:
        finished = [
            key
            for key, session in self._sessions.items()
            if session is not self._active
        ]
        for key in finished[:-FINISHED_SESSION_LIMIT]:
            del self._sessions[key]

    def _find_session(self, session_id: str) -> _Session:
        session = self._sessions.get(session_id)
        if session is None:
            raise ListingSourceError(
                "auth_session_not_found", "找不到该平台连接会话。", 404
            )
        return session

    @staticmethod
    def _cancel(session: _Session) -> None:
        if session.cancellation.cancel():
            session.update("cancelled", f"已取消连接{session.view.label}。")

    def start_auth_session(
        self, provider: BrowserProvider, city: str
    ) -> AuthSessionStatus:
        city = city.strip()
        code = self._city_code(provider, city)
        with self._lock:
            if self._connections.is_disconnecting(provider):
                raise ListingSourceError(
                    "auth_session_busy", "该平台正在断开连接，请稍后重试。", 409
                )
            if self._active is not None:
                view = self._active.view
                if (view.provider, view.city) == (
                    provider,
                    city,
                ) and not self._active.cancellation.is_set():
                    return view
                raise ListingSourceError(
                    "auth_session_busy",
                    "另一个平台连接会话正在使用浏览器，请完成或取消后再试。",
                    409,
                )
            label = browser_sources.LABELS[provider]
            view = AuthSessionStatus(
                session_id=uuid4().hex,
                provider=provider,
                label=label,
                city=city,
                status="starting",
                message=f"正在打开{label}的浏览器窗口。",
                setup_command=browser_sources.setup_command(provider, city),
            )
            session = _Session(view, code)
            self._sessions[view.session_id] = self._active = session
            try:
                self._thread_factory(
                    target=self._run_session,
                    args=(session,),
                    name="listing-auth",
                    daemon=True,
                ).start()
            except RuntimeError:
                session.update("failed", f"无法启动{label}连接，请稍后重试。")
                self._active = None
                self._prune_finished()
            return session.view

    def _run_session(self, session: _Session) -> None:
        provider, label, city = (
            session.view.provider,
            session.view.label,
            session.view.city,
        )

        def waiting() -> None:
            with self._lock:
                if not session.cancellation.is_set():
                    session.update(
                        "waiting_user",
                        f"请在浏览器中手动登录或验证，直到{city}租房列表出现。",
                    )

        result = None
        failure = None
        try:
            result = self._connections.verify_and_save_cookies(
                provider,
                session.code,
                parse_html=browser_sources.parse_provider_html,
                on_waiting=waiting,
                cancellation=session.cancellation,
                timeout=self._timeout,
                poll_interval=self._poll_interval,
            )
        except Exception as error:
            failure = error

        with self._changed:
            try:
                if session.cancellation.is_set():
                    self._cancel(session)
                    return
                if failure is not None:
                    logger.warning(
                        "Listing authorization failed for %s: %s",
                        provider,
                        type(failure).__name__,
                    )
                    session.update(
                        "failed",
                        f"无法完成{label}连接。请确认浏览器可以正常打开、窗口保持开启且登录状态目录可写。",
                    )
                elif result:
                    session.update(
                        "completed",
                        f"已完成{label}（{city}）连接，已保存登录状态。",
                        result.cookie_count,
                    )
                else:
                    session.update("timeout", f"连接{label}超时，请重新打开连接窗口。")
            finally:
                self._active = None
                self._prune_finished()
                self._changed.notify_all()

    def get_auth_session(self, session_id: str) -> AuthSessionStatus:
        with self._lock:
            return self._find_session(session_id).view

    def cancel_auth_session(self, session_id: str) -> AuthSessionStatus:
        with self._lock:
            session = self._find_session(session_id)
            if session is self._active and session.view.status in (
                "starting",
                "waiting_user",
            ):
                self._cancel(session)
            return session.view

    def disconnect_source(self, provider: BrowserProvider, city: str) -> bool:
        city = city.strip()
        code = self._city_code(provider, city)

        def cancel_pending() -> None:
            with self._changed:
                session = self._active
                if session is not None and session.view.provider == provider:
                    self._cancel(session)
                    self._changed.wait_for(lambda: self._active is not session)

        return self._connections.disconnect_platform(
            provider, code, cancel_pending=cancel_pending
        )


_default_auth_manager = SourceAuthManager()


def get_source_auth_manager() -> SourceAuthManager:
    return _default_auth_manager


def start_auth_session(provider: BrowserProvider, city: str) -> AuthSessionStatus:
    return get_source_auth_manager().start_auth_session(provider, city)


def get_auth_session(session_id: str) -> AuthSessionStatus:
    return get_source_auth_manager().get_auth_session(session_id)


def cancel_auth_session(session_id: str) -> AuthSessionStatus:
    return get_source_auth_manager().cancel_auth_session(session_id)


def disconnect_source(provider: BrowserProvider, city: str) -> bool:
    return get_source_auth_manager().disconnect_source(provider, city)
