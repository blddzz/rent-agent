import os
import socket
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import AbstractHTTPHandler

import httpx
import pytest
from pydantic_settings import DotEnvSettingsSource

from app import llm
from app.db import get_database_settings
from app.integrations import (
    browser_sources,
    cache,
    embeddings,
    knowledge,
    listing_sources,
    maps,
    model,
    platform_connection,
    source_auth,
    source_throttle,
    vector_config,
)
from app.rental_agent import config as v2_config
from app.rental_agent import vectors as v2_vectors

CACHED_FACTORIES = (
    get_database_settings,
    cache.get_external_cache,
    embeddings.get_embedding_client,
    embeddings.get_rag_settings,
    knowledge._load_corpus,
    listing_sources.settings,
    maps.get_map_provider,
    model.settings,
    vector_config.get_vector_settings,
    v2_config.get_v2_database_settings,
    v2_vectors.get_v2_vector_settings,
)
BACKEND_DIR = Path(__file__).resolve().parents[1]
LOCAL_ENV_FILES = {
    (root / ".env").resolve() for root in (BACKEND_DIR, BACKEND_DIR.parent)
}
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "testserver"}


@pytest.fixture(autouse=True)
def isolate_test_state(monkeypatch):
    read_env_file = DotEnvSettingsSource._read_env_file

    def read_fixture_env_file(source, path):
        if path.resolve() in LOCAL_ENV_FILES:
            return {}
        return read_env_file(source, path)

    monkeypatch.setattr(DotEnvSettingsSource, "_read_env_file", read_fixture_env_file)
    for key in tuple(os.environ):
        if key.upper().startswith("RENT_") or key.upper() == "SILICONFLOW_API_KEY":
            monkeypatch.delenv(key)
    monkeypatch.setenv("RENT_LISTING_SOURCE_MIN_INTERVAL_SECONDS", "0")
    monkeypatch.setenv("RENT_DB_AUTO_INIT", "false")
    monkeypatch.setenv("RENT_RAG_EMBEDDING_PROVIDER", "local")

    def reset():
        for factory in CACHED_FACTORIES:
            factory.cache_clear()
        model.reset_prompt_cache_downgrades()
        llm.reset_prompt_cache_downgrades()
        source_throttle.reset()

    reset()
    try:
        yield
    finally:
        reset()


@pytest.fixture(autouse=True)
def isolate_listing_source_managers(
    monkeypatch, block_external_network, isolate_test_state
):
    connections = platform_connection.PlatformConnectionManager()
    auth = source_auth.SourceAuthManager(connections=connections)
    orchestrator = listing_sources.ListingSourceOrchestrator(connections=connections)
    monkeypatch.setattr(browser_sources, "connection_manager", connections)
    monkeypatch.setattr(platform_connection, "connection_manager", connections)
    monkeypatch.setattr(source_auth, "_default_auth_manager", auth)
    monkeypatch.setattr(listing_sources, "_default_orchestrator", orchestrator)
    try:
        yield
    finally:
        try:
            if active := auth._active:
                auth.cancel_auth_session(active.view.session_id)
                with auth._changed:
                    assert auth._changed.wait_for(
                        lambda: auth._active is None, timeout=5
                    ), "Platform authorization did not stop during test teardown"
        finally:
            connections.close()


def require_local_host(host):
    if host is None:
        return
    if isinstance(host, bytes):
        host = host.decode("ascii")
    if host.lower() not in LOCAL_HOSTS:
        pytest.fail(
            f"Offline tests blocked external network access to {host!r}. "
            "Use httpx.MockTransport or a loopback address.",
            pytrace=False,
        )


@pytest.fixture(scope="session", autouse=True)
def block_external_network():
    send = httpx.HTTPTransport.handle_request
    send_async = httpx.AsyncHTTPTransport.handle_async_request
    open_http = AbstractHTTPHandler.do_open
    getaddrinfo = socket.getaddrinfo
    connect = socket.socket.connect
    connect_ex = socket.socket.connect_ex

    def local_request(transport, request):
        require_local_host(request.url.host)
        return send(transport, request)

    async def local_async_request(transport, request):
        require_local_host(request.url.host)
        return await send_async(transport, request)

    def local_urlopen(handler, http_class, request, **kwargs):
        require_local_host(urlsplit(request.full_url).hostname)
        return open_http(handler, http_class, request, **kwargs)

    # Check the actual connection too, including proxies and other HTTP clients.
    def local_getaddrinfo(host, *args, **kwargs):
        require_local_host(host)
        return getaddrinfo(host, *args, **kwargs)

    def local_connect(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            require_local_host(address[0])
        return connect(sock, address)

    def local_connect_ex(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            require_local_host(address[0])
        return connect_ex(sock, address)

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("NO_PROXY", "*")
        patch.setattr(httpx.HTTPTransport, "handle_request", local_request)
        patch.setattr(
            httpx.AsyncHTTPTransport, "handle_async_request", local_async_request
        )
        patch.setattr(AbstractHTTPHandler, "do_open", local_urlopen)
        patch.setattr(socket, "getaddrinfo", local_getaddrinfo)
        patch.setattr(socket.socket, "connect", local_connect)
        patch.setattr(socket.socket, "connect_ex", local_connect_ex)
        yield
