import re
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from app.rental_agent.model_config import V2ModelSettings

ROOT = Path(__file__).resolve().parents[2]
DOC_FILES = [
    Path("README.md"),
    Path("AGENTS.md"),
    Path("docs/agents/supervisor.md"),
    Path("docs/agents/verification.md"),
    Path("docs/agents/dialogue-eval.md"),
    Path("backend/evals/v2_dialogue_model.md"),
    Path("docs/v2-local-trace.md"),
]

_FENCE_RE = re.compile(r"(?ms)^[ \t]*([`~]{3,})[^\n]*\n.*?^[ \t]*\1[ \t]*$")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_LINK_RE = re.compile(r"\[[^\]\n]+\]\(([^)\s]+)(?:\s+\"[^\"\n]*\")?\)")


def _extract_relative_links(markdown_text: str) -> list[str]:
    stripped = _INLINE_CODE_RE.sub("", _FENCE_RE.sub("", markdown_text))
    targets: list[str] = []
    for raw_target in _LINK_RE.findall(stripped):
        parsed = urlsplit(raw_target.strip("<>"))
        if parsed.scheme or parsed.netloc or not parsed.path:
            continue
        if not parsed.path.startswith("/"):
            targets.append(parsed.path)
    return targets


def test_readme_documents_v1_and_v2_entrypoints() -> None:
    files = ("backend/app/main.py", "backend/app/v2_main.py", "frontend/v2.html")
    for rel_path in files:
        assert (ROOT / rel_path).is_file(), f"缺少入口文件: {rel_path}"

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for token in ("app.main:app", "app.v2_main:app", "/v2.html"):
        assert token in readme, f"README.md 缺少入口说明: {token}"


def test_local_trace_env_var_documented() -> None:
    assert "local_trace" in V2ModelSettings.model_fields
    prefix = str(V2ModelSettings.model_config.get("env_prefix", ""))
    env_name = f"{prefix}local_trace".upper()
    assert env_name == "RENT_AGENT_LOCAL_TRACE"

    for rel_path in ("backend/.env.example", "docs/v2-local-trace.md"):
        content = (ROOT / rel_path).read_text(encoding="utf-8")
        assert env_name in content, f"{rel_path} 缺少 {env_name}"


def test_v2_dialogue_model_doc_lists_debug_and_trace_dirs() -> None:
    doc = (ROOT / "backend/evals/v2_dialogue_model.md").read_text(encoding="utf-8")
    required = (
        "--local-debug",
        ".scratch/v2-dialogue-debug/",
        ".scratch/v2-local-trace/",
        "../../docs/v2-local-trace.md",
    )
    for token in required:
        assert token in doc, f"backend/evals/v2_dialogue_model.md 缺少: {token}"


@pytest.mark.parametrize("rel_doc", DOC_FILES, ids=[p.as_posix() for p in DOC_FILES])
def test_key_doc_relative_links_exist(rel_doc: Path) -> None:
    doc_path = ROOT / rel_doc
    assert doc_path.is_file(), f"缺少关键文档: {rel_doc.as_posix()}"

    missing = [
        target
        for target in _extract_relative_links(doc_path.read_text(encoding="utf-8"))
        if not (doc_path.parent / target).resolve().exists()
    ]
    assert not missing, f"{rel_doc.as_posix()} 存在失效相对链接: {missing}"
