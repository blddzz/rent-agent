import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

APP_DIR = Path(__file__).resolve().parents[1] / "app"

KERNEL_FORBIDDEN_DOMAIN_TERMS = re.compile(
    r"租客|房源|看房|租金|候选房|\b(?:candidates|viewings|listings)\b"
)

V1_AGENT_TABLES = (
    "agent_sessions",
    "agent_turns",
    "agent_turn_snapshots",
    "agent_turn_requests",
    "agent_tool_runs",
    "agent_pending_actions",
    "agent_rewind_receipts",
    "agent_tasks",
    "agent_task_turns",
    "agent_runtime_settings",
    "workspace_changes",
    "saved_listing_origins",
)


def _package_files(package: str) -> list[Path]:
    target = APP_DIR / package
    if target.is_file():
        return [target]
    assert target.is_dir(), f"Missing package directory: {target}"
    files = sorted(target.rglob("*.py"))
    assert files, f"No Python modules in {target}"
    return files


def _collect_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: set[str] = set()
    rel = path.relative_to(APP_DIR).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    current_pkg = (
        ["app", *parts[:-1]] if path.name != "__init__.py" else ["app", *parts]
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base_parts = current_pkg[: len(current_pkg) - (node.level - 1)]
                module = ".".join(
                    [*base_parts, *([node.module] if node.module else [])]
                )
            else:
                module = node.module or ""
            if module:
                imports.add(module)
                for alias in node.names:
                    if alias.name != "*":
                        imports.add(f"{module}.{alias.name}")
    return imports


def _is_under(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(prefix + ".")


def test_llm_layer_has_no_other_app_imports():
    violations = []
    for path in _package_files("llm"):
        for name in sorted(_collect_imports(path)):
            if _is_under(name, "app") and not _is_under(name, "app.llm"):
                violations.append(f"{path.relative_to(APP_DIR)} -> {name}")
    assert not violations, "\n".join(violations)


def test_agent_core_only_depends_on_llm_and_db_in_storage():
    violations = []
    for path in _package_files("agent_core"):
        allowed = {"app.llm", "app.agent_core"}
        if path.name == "storage.py":
            allowed.add("app.db")
        for name in sorted(_collect_imports(path)):
            if _is_under(name, "app") and not any(
                _is_under(name, prefix) for prefix in allowed
            ):
                violations.append(f"{path.relative_to(APP_DIR)} -> {name}")
    assert not violations, "\n".join(violations)


def test_rental_agent_does_not_depend_on_api_old_agent_or_entrypoints():
    forbidden = (
        "app.api",
        "app.agent",
        "app.main",
        "app.v2_main",
        "app.v2_init",
        "app.init_db",
    )
    violations = []
    for path in _package_files("rental_agent"):
        for name in sorted(_collect_imports(path)):
            if any(_is_under(name, prefix) for prefix in forbidden):
                violations.append(f"{path.relative_to(APP_DIR)} -> {name}")
    assert not violations, "\n".join(violations)


def test_rental_workspaces_has_no_agent_or_undo_table_references():
    path = APP_DIR / "rental" / "workspaces.py"
    source = path.read_text(encoding="utf-8")
    violations = [
        f"{path.relative_to(APP_DIR)} references {table}"
        for table in V1_AGENT_TABLES
        if table in source
    ]
    for name in sorted(_collect_imports(path)):
        if _is_under(name, "app.agent") or _is_under(name, "app.agent_core"):
            violations.append(f"{path.relative_to(APP_DIR)} -> {name}")
    assert not violations, "\n".join(violations)


def test_v1_formal_entrypoint_has_no_v2_runtime_switch():
    path = APP_DIR / "main.py"
    source = path.read_text(encoding="utf-8")
    forbidden_tokens = (
        "v2_main",
        "v2_init",
        "rental_agent",
        "agent_core",
        "RENT_V2",
        "RENT_ENGINE",
        "DUAL_ENGINE",
    )
    violations = [token for token in forbidden_tokens if token in source]
    for name in sorted(_collect_imports(path)):
        if any(
            _is_under(name, prefix)
            for prefix in (
                "app.llm",
                "app.agent_core",
                "app.rental_agent",
                "app.v2_main",
            )
        ):
            violations.append(f"import {name}")
    assert not violations, f"app/main.py leaked V2 switch: {violations}"


def test_v2_entrypoint_does_not_import_v1_agent_or_v1_main():
    forbidden = (
        "app.agent",
        "app.api.agent",
        "app.api.workspaces",
        "app.api.memories",
        "app.api.skills",
        "app.api.documents",
        "app.api.system",
        "app.main",
        "app.init_db",
    )
    violations = []
    for module in ("v2_main.py", "v2_init.py"):
        for path in _package_files(module):
            for name in sorted(_collect_imports(path)):
                if any(_is_under(name, prefix) for prefix in forbidden):
                    violations.append(f"{path.relative_to(APP_DIR)} -> {name}")
    assert not violations, "\n".join(violations)


def test_vector_store_and_workspace_docs_do_not_load_app_agent_or_model():
    backend_dir = APP_DIR.parent
    probe = (
        "import sys; "
        "import app.integrations.vector_store; "
        "import app.integrations.workspace_docs; "
        "import app.rental_agent.vectors; "
        "bad = sorted(m for m in sys.modules if m == 'app.agent' or m.startswith('app.agent.') "
        "or m == 'app.integrations.model' or m.startswith('app.integrations.model.')); "
        "assert not bad, f'unexpectedly loaded: {bad}'"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=backend_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def _find_kernel_domain_leaks(path: Path, source: str) -> list[str]:
    tree = ast.parse(source, filename=str(path))
    leaks: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            match = KERNEL_FORBIDDEN_DOMAIN_TERMS.search(node.value)
            if match:
                leaks.append(f"{path.name}:{node.lineno}: {match[0]}")
    return leaks


def test_agent_core_has_no_rental_domain_terms_and_scanner_catches_regressions():
    # Prove the guard catches regressions like rewind.py:25 and runtime.py:69/1867.
    sample = (
        'target = ("candidates", "viewings")\n'
        'hint = "工作区、房源、日程功能不受影响。"\n'
        'msg = "该写入操作需要租客批准后才能执行。"\n'
    )
    sample_leaks = _find_kernel_domain_leaks(Path("sample.py"), sample)
    assert any("candidates" in item for item in sample_leaks)
    assert any("viewings" in item for item in sample_leaks)
    assert any("房源" in item for item in sample_leaks)
    assert any("租客" in item for item in sample_leaks)

    violations: list[str] = []
    for path in _package_files("agent_core"):
        violations.extend(
            _find_kernel_domain_leaks(path, path.read_text(encoding="utf-8"))
        )
    assert not violations, "\n".join(violations)


def test_rewind_effect_target_is_generic_in_kernel_and_validated_in_rental_adapter():
    from typing import get_args

    from app.agent_core.rewind import RewindEffect
    from app.rental_agent import approval_setup
    from app.rental_agent.approval_setup import (
        RENTAL_APPROVAL_REQUIRED_MESSAGE,
        RentalRewindEffect,
        RentalRewindTarget,
    )
    from app.rental_agent.model_config import RENTAL_MODEL_CONFIG_HINT
    from app.v2_main import V2Status

    # Kernel model accepts generic non-rental target and rejects empty target.
    generic = RewindEffect(
        approval_id="ap_1",
        title="更新笔记",
        target="notes",
        detail={"ok": True},
    )
    assert generic.target == "notes"
    with pytest.raises(ValidationError):
        RewindEffect(approval_id="ap_1", title="空目标", target="  ", detail={})
    assert not get_args(RewindEffect.model_fields["target"].annotation)

    # Rental adapter preserves exact public target enum and rejects unknown targets.
    assert set(get_args(RentalRewindTarget)) == {
        "candidates",
        "viewings",
        "workspace",
        "memories",
    }
    for target in ("candidates", "viewings", "workspace", "memories"):
        effect = RentalRewindEffect(
            approval_id="ap_r",
            title="租房变更",
            target=target,
            detail={},
        )
        assert isinstance(effect, RewindEffect)
        assert effect.target == target
    with pytest.raises(ValidationError):
        RentalRewindEffect.model_validate(
            {
                "approval_id": "ap_r",
                "title": "非法目标",
                "target": "notes",
                "detail": {},
            }
        )

    assert (
        V2Status(
            db_backend="sqlite",
            db_target="test.db",
            chroma_dir="chroma",
            migrations=[],
        ).model_config_hint
        == RENTAL_MODEL_CONFIG_HINT
    )
    assert not hasattr(approval_setup, "RENTAL_MODEL_CONFIG_HINT")
    assert "工作区、房源、日程、记忆、技能与文档功能不受影响。" in (
        RENTAL_MODEL_CONFIG_HINT
    )
    assert RENTAL_APPROVAL_REQUIRED_MESSAGE == (
        "该写入操作需要租客批准后才能执行，当前阶段未授予写入权限。"
    )
