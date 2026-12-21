"""Offline self-tests for scripts/review_kernel.py and scripts/arch_governance.py."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import arch_governance  # noqa: E402
import review_kernel  # noqa: E402


def _write_files(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=str(root),
        check=True,
        capture_output=True,
        text=True,
    )


def _init_git_repo(root: Path, files: dict[str, str]) -> None:
    _write_files(root, files)
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "test@example.invalid")
    _git(root, "config", "user.name", "Test Runner")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "baseline")


def _base_skeleton() -> dict[str, str]:
    return {
        "backend/app/__init__.py": "",
        "backend/app/db.py": "def connect():\n    return None\n",
        "backend/app/llm/__init__.py": "from .client import call\n",
        "backend/app/llm/client.py": "def call():\n    return 'ok'\n",
        "backend/app/agent_core/__init__.py": "from .runtime import run\n",
        "backend/app/agent_core/models.py": "class State:\n    pass\n",
        "backend/app/agent_core/storage.py": "from app.db import connect\n",
        "backend/app/agent_core/runtime.py": "from .models import State\n\ndef run():\n    return State()\n",
        "backend/app/rental/__init__.py": "",
        "backend/app/rental/listings.py": "from app.db import connect\n\nclass Listing:\n    pass\n",
        "backend/app/rental_agent/__init__.py": "",
        "backend/app/rental_agent/adapter.py": (
            "from app.agent_core.runtime import run\n"
            "from app.rental.listings import Listing\n"
        ),
        "backend/app/api/__init__.py": "",
        "backend/app/api/listings.py": "from app.rental.listings import Listing\n",
        "backend/app/api/agent.py": "",
        "backend/app/api/v2_sessions.py": (
            "from app.agent_core.runtime import run\n"
            "from app.rental_agent.adapter import Listing\n"
        ),
        "backend/app/agent/__init__.py": "",
        "backend/app/agent/service.py": "from app.rental.listings import Listing\n",
        "backend/app/integrations/__init__.py": "",
        "backend/app/integrations/sources.py": "from app.rental.listings import Listing\n",
        "backend/app/main.py": "from app.api import listings\n",
        "backend/app/init_db.py": "from app.db import connect\n",
        "backend/app/v2_init.py": "from app.rental_agent import adapter\n",
        "backend/app/v2_main.py": "from app.api import listings\nfrom app.rental_agent import adapter\n",
        "backend/evals/__init__.py": "",
        "backend/evals/runner.py": "from app.rental_agent import adapter\n",
    }


def _long_fn_source(name: str, body_lines: int) -> str:
    body = "\n".join(f"    x += {i}" for i in range(body_lines))
    return f"def {name}(x: int) -> int:\n{body}\n    return x\n"


def _complex_fn_source(name: str, branches: int) -> str:
    parts = [f"def {name}(n: int) -> int:", "    acc = 0"]
    for i in range(branches):
        parts.append(f"    if n == {i}:")
        parts.append(f"        acc += {i}")
    parts.append("    return acc")
    return "\n".join(parts) + "\n"


def _run_cli(root: Path, *extra_args: str) -> tuple[int, str]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = review_kernel.main(["--root", str(root), *extra_args])
    return code, buf.getvalue()


class ReviewKernelGovernanceTests(unittest.TestCase):
    def test_remaining_subcycle_is_neither_expansion_nor_complete_repair(self) -> None:
        def snapshot(a: bytes, b: bytes, c: bytes) -> arch_governance.RepoSnapshot:
            return arch_governance.build_snapshot(
                {
                    "backend/evals/a.py": a,
                    "backend/evals/b.py": b,
                    "backend/evals/c.py": c,
                },
                {},
            )

        ab, ba, bc, ca = (
            b"import evals.b\n",
            b"import evals.a\n",
            b"import evals.c\n",
            b"import evals.a\n",
        )
        base = snapshot(ab, ba + bc, ca)
        smaller = snapshot(ab, ba, b"")
        changes, debt, fixed = arch_governance._compare_cycles(base, smaller, True)
        self.assertEqual(changes, [])
        self.assertEqual(len(debt), 1)
        self.assertEqual(fixed, 0)
        # A smaller component can still introduce a new edge.
        changes, _, _ = arch_governance._compare_cycles(
            snapshot(ab, bc, ca), smaller, True
        )
        self.assertIn("gained 1 edge", changes[0].message)
        self.assertEqual(
            arch_governance._compare_cycles(base, snapshot(ab, b"", b""), True),
            ([], [], 1),
        )

    def test_legacy_inspect_module_and_missing_kernel_guard(self) -> None:
        src = (
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    from app.rental import listings\n"
            "from ..rental import viewings\n"
            'label = "候选房源"\n' + _long_fn_source("huge", 152)
        ).encode("utf-8")
        findings = list(
            review_kernel.inspect_module(Path("backend/app/agent_core/sample.py"), src)
        )
        errors = [(ln, msg) for lvl, ln, msg in findings if lvl == "ERROR"]
        reviews = [(ln, msg) for lvl, ln, msg in findings if lvl == "REVIEW"]
        self.assertEqual(len(errors), 1)
        self.assertIn("app.rental.viewings", errors[0][1])
        self.assertTrue(any("domain term" in msg for _, msg in reviews))
        self.assertTrue(any("huge spans" in msg for _, msg in reviews))

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as ctx:
                review_kernel.main(["--root", tmp])
            self.assertIn("No agent_core sources found", str(ctx.exception))

    def test_baseline_old_debt_does_not_block_unrelated_work(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _base_skeleton()
            files["backend/app/agent_core/old_debt.py"] = (
                "from app.rental.listings import Listing\n\n"
                + _long_fn_source("legacy_long", 155)
                + "\n"
                + _complex_fn_source("legacy_complex", 22)
            )
            files["backend/app/rental_agent/cyc_a.py"] = "from . import cyc_b\n"
            files["backend/app/rental_agent/cyc_b.py"] = "from . import cyc_a\n"
            files["frontend/src/OldView.vue"] = (
                "<script setup>\n" + ("const a = 1;\n" * 640) + "</script>\n"
            )
            _init_git_repo(root, files)

            # Unrelated edit + untracked clean file
            _write_files(
                root,
                {
                    "backend/app/rental/listings.py": "from app.db import connect\n\nclass Listing:\n    id: int = 1\n",
                    "backend/evals/clean_new.py": "from app.agent_core import models\n\ndef check():\n    return 1\n",
                },
            )

            code, out = _run_cli(root)
            self.assertEqual(code, 0, out)
            self.assertNotIn("ERROR", out)
            self.assertNotIn("BASELINE_DEBT", out)
            self.assertIn("errors=0 risks=0(", out)
            self.assertIn("baseline_debt=5(violations=1,long=1,cc=1,cycle=1,fe=1)", out)

            code_detail, out_detail = _run_cli(root, "--detail")
            self.assertEqual(code_detail, 0)
            self.assertIn(
                "BASELINE_DEBT backend/app/agent_core/old_debt.py:1 [layer_violation]",
                out_detail,
            )
            self.assertIn(
                "BASELINE_DEBT backend/app/rental_agent/cyc_a.py:1 [cycle]", out_detail
            )
            self.assertIn(
                "BASELINE_DEBT frontend/src/OldView.vue:1 [frontend_growth]", out_detail
            )

    def test_fixing_baseline_debt_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _base_skeleton()
            files["backend/app/agent_core/old_debt.py"] = (
                "from app.rental.listings import Listing\n\n"
                + _long_fn_source("legacy_long", 155)
                + "\n"
                + _complex_fn_source("legacy_complex", 22)
            )
            files["backend/app/rental_agent/cyc_a.py"] = "from . import cyc_b\n"
            files["backend/app/rental_agent/cyc_b.py"] = "from . import cyc_a\n"
            _init_git_repo(root, files)

            _write_files(
                root,
                {
                    "backend/app/agent_core/old_debt.py": "def legacy_long(x: int) -> int:\n    return x\n",
                    "backend/app/rental_agent/cyc_b.py": "VALUE = 1\n",
                },
            )

            code, out = _run_cli(root, "--detail")
            self.assertEqual(code, 0, out)
            self.assertIn("baseline_debt=0(", out)
            self.assertIn("fixed=4", out)
            self.assertIn(
                "FIXED backend/app/agent_core/old_debt.py:1 [layer_violation]", out
            )

    def test_growth_and_new_risks_are_non_blocking_and_anti_spam_truncates(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _base_skeleton()
            files["backend/app/rental_agent/grow.py"] = (
                _long_fn_source("grow_long", 155)
                + "\n"
                + _complex_fn_source("grow_cc", 22)
            )
            files["backend/app/rental_agent/cyc_a.py"] = "from . import cyc_b\n"
            files["backend/app/rental_agent/cyc_b.py"] = "from . import cyc_a\n"
            _init_git_repo(root, files)

            extra_funcs = "\n".join(
                _long_fn_source(f"eval_long_{i}", 152)
                + "\n"
                + _complex_fn_source(f"eval_cc_{i}", 21)
                for i in range(6)
            )
            _write_files(
                root,
                {
                    "backend/app/rental_agent/grow.py": (
                        _long_fn_source("grow_long", 170)
                        + "\n"
                        + _complex_fn_source("grow_cc", 26)
                    ),
                    "backend/app/rental_agent/cyc_b.py": "from . import cyc_c\n",
                    "backend/app/rental_agent/cyc_c.py": "from . import cyc_a\n",
                    "backend/evals/untracked_eval.py": extra_funcs,
                },
            )

            code, out = _run_cli(root, "--limit", "5")
            self.assertEqual(code, 0, out)
            self.assertIn("[long_func:grown]", out)
            self.assertIn("[complexity:grown]", out)
            self.assertIn("[cycle:grown]", out)
            self.assertIn("pass --detail to inspect all", out)

            _, detail_out = _run_cli(root, "--detail")
            self.assertNotIn("pass --detail to inspect all", detail_out)
            self.assertIn("eval_long_5", detail_out)
            self.assertIn("eval_cc_5", detail_out)

    def test_deterministic_new_cross_layer_violations_block_across_all_layers(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root, _base_skeleton())

            cases: list[tuple[str, str, bool]] = [
                ("backend/app/llm/bad.py", "from app.agent_core import models\n", True),
                (
                    "backend/app/agent_core/bad_abs.py",
                    "from app.rental import listings\n",
                    True,
                ),
                (
                    "backend/app/agent_core/bad_db.py",
                    "from app.db import connect\n",
                    True,
                ),
                (
                    "backend/app/agent_core/storage.py",
                    "from app.db import connect\n",
                    False,
                ),
                (
                    "backend/app/agent_core/sub/bad_rel.py",
                    "from ...rental import listings\n",
                    True,
                ),
                (
                    "backend/app/agent_core/sub/bad_rel_pkg.py",
                    "from ... import rental\n",
                    True,
                ),
                ("backend/app/agent_core/bad_eval.py", "import evals.runner\n", True),
                (
                    "backend/app/rental_agent/bad_api.py",
                    "from app.api import listings\n",
                    True,
                ),
                ("backend/app/v2_main.py", "from app.api import agent\n", True),
                (
                    "backend/app/rental/bad_core.py",
                    "from app.agent_core import runtime\n",
                    True,
                ),
                ("backend/app/api/v2_bad.py", "from app.agent import service\n", True),
                ("backend/app/main.py", "import app.v2_main\n", True),
                (
                    "backend/app/integrations/bad_eval.py",
                    "from evals import runner\n",
                    True,
                ),
                (
                    "backend/evals/ok_eval.py",
                    "from app.rental_agent import adapter\n",
                    False,
                ),
            ]
            for rel, content, should_block in cases:
                target = root / rel
                old_content = (
                    target.read_text(encoding="utf-8") if target.exists() else None
                )
                _write_files(root, {rel: content})
                # Also verify staged file is checked when staged.
                if rel.endswith("bad_abs.py"):
                    _git(root, "add", rel)
                code, out = _run_cli(root)
                if should_block:
                    self.assertEqual(code, 1, f"Expected block for {rel}: {out}")
                    self.assertIn(f"ERROR {rel}:", out)
                else:
                    self.assertEqual(code, 0, f"Unexpected block for {rel}: {out}")
                # Restore file before next probe
                if old_content is None:
                    if rel.endswith("bad_abs.py"):
                        _git(root, "reset", "-q", "HEAD", "--", rel)
                    target.unlink()
                else:
                    _write_files(root, {rel: old_content})

    def test_uncertain_syntax_and_same_package_nesting_not_misblocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _base_skeleton()
            _init_git_repo(root, files)

            _write_files(
                root,
                {
                    "backend/app/agent_core/sub/__init__.py": "",
                    "backend/app/agent_core/sub/rental.py": "VALUE = 1\n",
                    "backend/app/agent_core/sub/helper.py": (
                        "import importlib\n"
                        "import typing\n"
                        "from typing import TYPE_CHECKING\n"
                        "if TYPE_CHECKING:\n"
                        "    from app.rental.listings import Listing\n"
                        "if typing.TYPE_CHECKING:\n"
                        "    from ...rental import listings as _l\n"
                        "if not TYPE_CHECKING:\n"
                        "    x = 1\n"
                        "else:\n"
                        "    from app.rental import listings as _l2\n"
                        "from .. import models\n"
                        "from . import rental\n"
                        "from .....too_deep import ignored\n"
                        "def dyn(mod_name: str):\n"
                        "    exec('import app.rental')\n"
                        "    return importlib.import_module(mod_name), __import__(mod_name)\n"
                    ),
                },
            )

            code, out = _run_cli(root)
            self.assertEqual(code, 0, out)
            self.assertIn("errors=0", out)
            self.assertIn("cycle=0", out)

            # Confirm `if not TYPE_CHECKING:` runtime body IS still checked
            _write_files(
                root,
                {
                    "backend/app/agent_core/sub/runtime_neg_tc.py": (
                        "from typing import TYPE_CHECKING\n"
                        "if not TYPE_CHECKING:\n"
                        "    from app.rental import listings\n"
                    )
                },
            )
            code2, out2 = _run_cli(root)
            self.assertEqual(code2, 1, out2)
            self.assertIn("ERROR backend/app/agent_core/sub/runtime_neg_tc.py:3", out2)

    def test_frontend_coverage_tradeoff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _base_skeleton()
            files["frontend/src/Big.vue"] = (
                "<script setup>\n" + ("const x = 1;\n" * 620) + "</script>\n"
            )
            _init_git_repo(root, files)

            # Unchanged big file + tricky TS syntax must NOT trigger Python ERROR
            _write_files(
                root,
                {
                    "frontend/src/weird.ts": (
                        "import type { Foo } from '../../listings'\n"
                        "const s = 'from app.rental import listings';\n"
                    ),
                    "frontend/src/Big.vue": "<script setup>\n"
                    + ("const x = 1;\n" * 650)
                    + "</script>\n",
                    "frontend/src/NewHuge.vue": "<template><div/></template>\n"
                    + ("<!-- line -->\n" * 610),
                },
            )

            code, out = _run_cli(root, "--json")
            self.assertEqual(code, 0)
            report = json.loads(out)
            self.assertEqual(report["blocking_errors"], [])
            fe_risks = [
                r
                for r in report["new_or_grown_risks"]
                if r["category"] == "frontend_growth"
            ]
            self.assertEqual(len(fe_risks), 2)

            _, text_out = _run_cli(root)
            self.assertIn("FRONTEND_NOTE", text_out)

    def test_non_git_directory_and_explicit_bad_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_files(root, _base_skeleton())
            code, out = _run_cli(root)
            self.assertEqual(code, 0, out)
            self.assertIn("baseline=unavailable", out)

            _write_files(
                root,
                {"backend/app/agent_core/bad.py": "from app.rental import listings\n"},
            )
            code_err, out_err = _run_cli(root)
            self.assertEqual(code_err, 1, out_err)
            self.assertIn("ERROR backend/app/agent_core/bad.py:1", out_err)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root, _base_skeleton())
            with self.assertRaises(SystemExit):
                arch_governance.audit_repository(
                    root, baseline_ref="no-such-ref", explicit_baseline=True
                )

    def test_no_overblocking_for_unconstrained_db_rental_integrations_and_prefix_boundaries(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _base_skeleton()
            _init_git_repo(root, files)

            _write_files(
                root,
                {
                    "backend/app/shared_types.py": "TenantId = str\n",
                    "backend/app/db.py": (
                        "from app.shared_types import TenantId\n\n"
                        "def connect():\n    return None\n"
                    ),
                    "backend/app/db_repo.py": "from .shared_types import TenantId\n",
                    "backend/app/integrations/consts.py": 'DEFAULT_SRC = "demo"\n',
                    "backend/app/rental/agent.py": "LOCAL_MARKER = 1\n",
                    "backend/app/rental/service.py": (
                        "from app.integrations.consts import DEFAULT_SRC\n"
                        "from ..integrations import consts\n"
                        "from ..shared_types import TenantId\n"
                        "from ..init_db import connect as _init_connect\n"
                        "from . import agent\n"
                    ),
                    "backend/app/integrations/helper.py": (
                        "from app.shared_types import TenantId\n"
                        "from app.rental.listings import Listing\n"
                        "from app.rental_agent import adapter\n"
                    ),
                    "backend/app/rental_agent/cycle_entry.py": (
                        "from app.integrations import helper\n"
                    ),
                    "backend/app/rental_extra/__init__.py": "",
                    "backend/app/rental_extra/helper.py": "from app.api import listings\n",
                    "backend/app/api/system.py": (
                        "from app.shared_types import TenantId\n"
                        "from app.init_db import connect\n"
                    ),
                    "backend/app/api/v20_ok.py": "from app.agent import service\n",
                },
            )
            # Complete a cycle between integrations.helper and rental_agent.adapter?
            # Here adapter doesn't import cycle_entry; link adapter -> cycle_entry -> helper -> adapter.
            _write_files(
                root,
                {
                    "backend/app/rental_agent/adapter.py": (
                        "from app.agent_core.runtime import run\n"
                        "from app.rental.listings import Listing\n"
                        "from . import cycle_entry\n"
                    ),
                    "backend/app/rental/long_helper.py": _long_fn_source(
                        "long_op", 152
                    ),
                },
            )

            code, out = _run_cli(root, "--detail")
            self.assertEqual(code, 0, out)
            self.assertIn("errors=0", out)
            self.assertIn("[cycle:new]", out)
            self.assertIn("[long_func:new]", out)

        db_pkg_snapshot = arch_governance.build_snapshot(
            {
                "backend/app/shared_types.py": b"TenantId = str\n",
                "backend/app/db/__init__.py": b"",
                "backend/app/db/repo.py": b"from ..shared_types import TenantId\n",
            },
            {},
        )
        self.assertEqual(db_pkg_snapshot.violations, [])

    def test_grounded_business_v1_v2_and_eval_blocks_and_inspect_module_parity(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root, _base_skeleton())

            cases: list[tuple[str, str]] = [
                ("backend/app/db_bad_eval.py", "from evals import runner\n"),
                ("backend/app/rental/bad_agent.py", "from ..agent import service\n"),
                ("backend/app/rental/bad_llm.py", "from app.llm import client\n"),
                (
                    "backend/app/rental/bad_adapter.py",
                    "from app.rental_agent import adapter\n",
                ),
                ("backend/app/rental/bad_api.py", "from app.api import listings\n"),
                ("backend/app/rental/bad_main.py", "import app.main\n"),
                ("backend/app/rental/bad_v2_main.py", "import app.v2_main\n"),
                ("backend/app/rental/bad_v2_init.py", "import app.v2_init\n"),
                ("backend/app/rental/bad_eval.py", "import evals.runner\n"),
                ("backend/app/api/v2_rel_bad.py", "from ..agent import service\n"),
                ("backend/app/api/v2_eval_bad.py", "import evals.runner\n"),
                (
                    "backend/app/agent/bad_core.py",
                    "from app.agent_core import models\n",
                ),
                (
                    "backend/app/agent/bad_adapter.py",
                    "from app.rental_agent import adapter\n",
                ),
                ("backend/app/agent/bad_v2_main.py", "import app.v2_main\n"),
                ("backend/app/agent/bad_eval.py", "from evals import runner\n"),
            ]
            for rel, content in cases:
                target = root / rel
                _write_files(root, {rel: content})
                code, out = _run_cli(root)
                self.assertEqual(code, 1, f"Expected block for {rel}: {out}")
                self.assertIn(f"ERROR {rel}:", out)
                target.unlink()

        storage_findings = list(
            review_kernel.inspect_module(
                Path("backend/app/agent_core/storage.py"),
                b"from app.db import connect\n",
            )
        )
        self.assertEqual(storage_findings, [])

        nested_storage_findings = list(
            review_kernel.inspect_module(
                Path("backend/app/agent_core/sub/storage.py"),
                b"from app.db import connect\n",
            )
        )
        self.assertEqual(
            nested_storage_findings,
            [("ERROR", 1, "kernel depends on app.db.connect")],
        )

        rel_eval_findings = list(
            review_kernel.inspect_module(
                Path("app/agent_core/sample.py"),
                (
                    b"from typing import TYPE_CHECKING\n"
                    b"if not TYPE_CHECKING:\n"
                    b"    from evals import runner\n"
                ),
            )
        )
        self.assertEqual(
            rel_eval_findings,
            [("ERROR", 3, "kernel depends on evals.runner")],
        )


if __name__ == "__main__":
    unittest.main()
