import ast
import asyncio
import socket
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from urllib.request import ProxyHandler, build_opener

import conftest
import httpx
import pytest

from app.integrations.maps import MapSettings

APP_DIR = Path(__file__).resolve().parents[1] / "app"
PUBLIC_URL = "https://example.com/"
BLOCKED = "Offline tests blocked external network access to 'example.com'"


def test_all_cached_app_factories_are_registered_for_test_isolation():
    discovered = set()
    for path in sorted(APP_DIR.rglob("*.py")):
        module = ".".join(path.relative_to(APP_DIR.parent).with_suffix("").parts)
        module = module.removesuffix(".__init__")
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        cache_names = {
            alias.asname or alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == "functools"
            for alias in node.names
            if alias.name == "lru_cache"
        }
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for decorator in node.decorator_list:
                target = (
                    decorator.func if isinstance(decorator, ast.Call) else decorator
                )
                if (isinstance(target, ast.Name) and target.id in cache_names) or (
                    isinstance(target, ast.Attribute) and target.attr == "lru_cache"
                ):
                    discovered.add(f"{module}.{node.name}")

    registered = {
        f"{factory.__module__}.{factory.__qualname__}"
        for factory in conftest.CACHED_FACTORIES
    }
    assert discovered == registered, (
        f"Missing from CACHED_FACTORIES: {sorted(discovered - registered)}. "
        f"No longer decorated with lru_cache: {sorted(registered - discovered)}."
    )


def test_project_dotenv_is_ignored_but_explicit_test_dotenv_is_available(
    tmp_path, monkeypatch
):
    project_env = tmp_path / ".env"
    fixture_env = tmp_path / "fixture.env"
    for path in (project_env, fixture_env):
        path.write_text("RENT_MAP_PROVIDER=amap\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(conftest, "LOCAL_ENV_FILES", {project_env.resolve()})
    assert MapSettings().provider == "demo"
    assert MapSettings(_env_file=fixture_env).provider == "amap"


def test_external_http_fails_before_dns_resolution(monkeypatch):
    def unexpected_dns(*args, **kwargs):
        raise AssertionError("External request reached DNS resolution")

    monkeypatch.setattr(socket, "getaddrinfo", unexpected_dns)

    with (
        httpx.Client(trust_env=False) as client,
        pytest.raises(pytest.fail.Exception, match=BLOCKED),
    ):
        client.get(PUBLIC_URL)

    async def request():
        async with httpx.AsyncClient(trust_env=False) as client:
            await client.get(PUBLIC_URL)

    with pytest.raises(pytest.fail.Exception, match=BLOCKED):
        asyncio.run(request())

    with pytest.raises(pytest.fail.Exception, match=BLOCKED):
        build_opener(ProxyHandler({})).open(PUBLIC_URL)


def test_http_mock_transport_can_use_an_external_url():
    def respond(request):
        assert str(request.url) == PUBLIC_URL
        return httpx.Response(200, text="mocked")

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        assert client.get(PUBLIC_URL).text == "mocked"


def test_http_can_reach_a_loopback_server():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"loopback")

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.timeout = 5
        thread = Thread(target=server.handle_request)
        thread.start()
        try:
            with httpx.Client(timeout=5) as client:
                response = client.get(f"http://127.0.0.1:{server.server_port}/")
            assert response.status_code == 200
            assert response.text == "loopback"
        finally:
            thread.join()
