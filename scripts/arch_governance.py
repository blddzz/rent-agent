"""Repository architecture governance with git-baseline diffing.

Covers backend kernel, adapter, business, and evaluation Python layers plus
coarse file-growth awareness for frontend sources (while delegating TS/Vue
syntax, lint, typechecking, tests, and builds to frontend's existing checks).
"""

from __future__ import annotations

import ast
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

DOMAIN = re.compile(r"租客|房源|看房|租金|候选房|\b(?:candidates|viewings|listings)\b")
DEFAULT_MAX_LINES = 150
DEFAULT_MAX_COMPLEXITY = 20
DEFAULT_FRONTEND_MAX_LINES = 600
DEFAULT_REVIEW_LIMIT = 15

SKIP_DIR_PARTS = frozenset(
    {
        "__pycache__",
        ".git",
        ".venv",
        "node_modules",
        "dist",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
    }
)
FRONTEND_EXTENSIONS = frozenset({".ts", ".tsx", ".js", ".jsx", ".vue"})

V2_ENTRY_FORBIDDEN = (
    "app.agent",
    "app.api.agent",
    "app.api.workspaces",
    "app.api.memories",
    "app.api.skills",
    "app.api.documents",
    "app.api.system",
    "app.main",
    "app.init_db",
    "evals",
)


@dataclass(frozen=True)
class _LayerPolicy:
    """Deterministic import policy for one backend module scope."""

    label: str
    prefixes: tuple[str, ...]
    allowed: tuple[str, ...] | None = None
    forbidden: tuple[str, ...] = ()
    extra_allowed_by_module: tuple[tuple[str, tuple[str, ...]], ...] = ()
    match_stem: bool = False

    def matches(self, module_name: str) -> bool:
        if self.match_stem:
            return module_name.startswith(self.prefixes)
        return any(is_under(module_name, prefix) for prefix in self.prefixes)

    def check(self, module_name: str, target: str) -> str | None:
        if not (is_under(target, "app") or is_under(target, "evals")):
            return None
        if self.allowed is not None:
            allowed = self.allowed
            for exact_mod, extra in self.extra_allowed_by_module:
                if module_name == exact_mod:
                    allowed = (*allowed, *extra)
            if not any(is_under(target, prefix) for prefix in allowed):
                return f"{self.label} depends on {target}"
            return None
        if any(is_under(target, prefix) for prefix in self.forbidden):
            return f"{self.label} depends on {target}"
        return None


LAYER_POLICIES: tuple[_LayerPolicy, ...] = (
    _LayerPolicy(
        label="llm kernel",
        prefixes=("app.llm",),
        allowed=("app.llm",),
    ),
    _LayerPolicy(
        label="kernel",
        prefixes=("app.agent_core",),
        allowed=("app.agent_core", "app.llm"),
        extra_allowed_by_module=(("app.agent_core.storage", ("app.db",)),),
    ),
    _LayerPolicy(
        label="adapter",
        prefixes=("app.rental_agent",),
        forbidden=(
            "app.api",
            "app.agent",
            "app.main",
            "app.v2_main",
            "app.v2_init",
            "app.init_db",
            "evals",
        ),
    ),
    _LayerPolicy(
        label="v2 entrypoint",
        prefixes=("app.v2_main", "app.v2_init"),
        forbidden=V2_ENTRY_FORBIDDEN,
    ),
    _LayerPolicy(
        label="v1 entrypoint",
        prefixes=("app.main",),
        forbidden=(
            "app.llm",
            "app.agent_core",
            "app.rental_agent",
            "app.v2_main",
            "app.v2_init",
            "evals",
        ),
    ),
    _LayerPolicy(
        label="v2 api",
        prefixes=("app.api.v2_",),
        forbidden=("app.agent", "evals"),
        match_stem=True,
    ),
    _LayerPolicy(
        label="v1 agent",
        prefixes=("app.agent",),
        forbidden=(
            "app.agent_core",
            "app.rental_agent",
            "app.v2_main",
            "app.v2_init",
            "evals",
        ),
    ),
    _LayerPolicy(
        label="rental business",
        prefixes=("app.rental",),
        forbidden=(
            "app.agent",
            "app.agent_core",
            "app.llm",
            "app.rental_agent",
            "app.api",
            "app.main",
            "app.v2_main",
            "app.v2_init",
            "evals",
        ),
    ),
    _LayerPolicy(
        label="app module",
        prefixes=("app",),
        forbidden=("evals",),
    ),
)


@dataclass(frozen=True)
class ParsedImport:
    """Single resolved import reference extracted from a Python module."""

    lineno: int
    targets: tuple[str, ...]
    base: str
    is_type_checking: bool


@dataclass(frozen=True)
class FuncMetric:
    """Line span and McCabe cyclomatic complexity for one Python function."""

    qname: str
    lineno: int
    lines: int
    complexity: int


@dataclass(frozen=True)
class LayerViolation:
    """Deterministic cross-layer dependency violation."""

    path: str
    lineno: int
    target: str
    message: str

    @property
    def key(self) -> tuple[str, str]:
        return (self.path, self.target)


@dataclass(frozen=True)
class DomainTermLead:
    """Kernel domain-term lead in string literals."""

    path: str
    lineno: int
    term: str

    @property
    def key(self) -> tuple[str, str]:
        return (self.path, self.term)


@dataclass(frozen=True)
class RiskLead:
    """Non-blocking review lead (new, grown, or baseline debt)."""

    category: str  # domain_term | long_func | complexity | cycle | frontend_growth
    status: str  # new | grown | baseline
    path: str
    lineno: int
    message: str


@dataclass
class ModuleAnalysis:
    """Parsed static facts for one Python module."""

    module_name: str
    path: str
    layer: str
    imports: list[ParsedImport] = field(default_factory=list)
    functions: dict[str, FuncMetric] = field(default_factory=dict)
    domain_terms: list[DomainTermLead] = field(default_factory=list)
    syntax_error: str | None = None


@dataclass
class RepoSnapshot:
    """Analyzed architectural snapshot of a repository state."""

    modules: dict[str, ModuleAnalysis]
    violations: list[LayerViolation]
    sccs: list[frozenset[str]]
    scc_edges: dict[frozenset[str], set[tuple[str, str]]]
    frontend_lines: dict[str, int]
    file_counts: dict[str, int]


@dataclass
class GovernanceReport:
    """Comparison report between baseline and current repository state."""

    baseline_label: str
    baseline_available: bool
    has_baseline_diff: bool
    file_counts: dict[str, int]
    blocking_errors: list[LayerViolation]
    syntax_errors: list[tuple[str, str]]
    baseline_violations: list[LayerViolation]
    fixed_violations: list[LayerViolation]
    new_or_grown_risks: list[RiskLead]
    baseline_risks: list[RiskLead]
    fixed_counts: dict[str, int]


def is_under(name: str, prefix: str) -> bool:
    """Return True if *name* equals *prefix* or is a submodule under it."""
    return name == prefix or name.startswith(prefix + ".")


def classify_layer(module_name: str) -> str:
    """Map a Python module name under backend/ to its architecture layer."""
    if is_under(module_name, "app.llm") or is_under(module_name, "app.agent_core"):
        return "kernel"
    if is_under(module_name, "app.rental_agent") or module_name in {
        "app.v2_main",
        "app.v2_init",
    }:
        return "adapter"
    if is_under(module_name, "evals"):
        return "evals"
    if is_under(module_name, "app"):
        return "business"
    return "other"


def module_identity(rel_posix: str) -> tuple[str, str] | None:
    """Compute (module_name, current_package) from a backend-relative posix path."""
    if not rel_posix.startswith(("backend/app/", "backend/evals/")):
        return None
    if not rel_posix.endswith(".py"):
        return None
    sub = rel_posix.removeprefix("backend/").removesuffix(".py")
    parts = sub.split("/")
    if parts[-1] == "__init__":
        pkg_parts = parts[:-1]
        return ".".join(pkg_parts), ".".join(pkg_parts)
    return ".".join(parts), ".".join(parts[:-1])


def _is_type_checking_expr(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Name):
        return expr.id == "TYPE_CHECKING"
    if isinstance(expr, ast.Attribute):
        return expr.attr == "TYPE_CHECKING"
    if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.And):
        return any(_is_type_checking_expr(v) for v in expr.values)
    return False


def _is_negated_type_checking(expr: ast.expr) -> bool:
    return (
        isinstance(expr, ast.UnaryOp)
        and isinstance(expr.op, ast.Not)
        and _is_type_checking_expr(expr.operand)
    )


def _resolve_import_from(
    node: ast.ImportFrom, current_pkg: str
) -> tuple[str, tuple[str, ...]] | None:
    if node.level:
        pkg_parts = current_pkg.split(".") if current_pkg else []
        if node.level - 1 >= len(pkg_parts):
            return None
        parent_parts = pkg_parts[: len(pkg_parts) - (node.level - 1)]
        base = ".".join([*parent_parts, *([node.module] if node.module else [])])
    else:
        base = node.module or ""
    targets: list[str] = []
    for alias in node.names:
        if alias.name == "*":
            if base:
                targets.append(base)
        elif base:
            targets.append(f"{base}.{alias.name}")
        else:
            targets.append(alias.name)
    return base, tuple(targets)


def _collect_imports(tree: ast.AST, current_pkg: str) -> list[ParsedImport]:
    found: list[ParsedImport] = []

    def visit(node: ast.AST, in_tc: bool) -> None:
        if isinstance(node, ast.If):
            if _is_type_checking_expr(node.test):
                for stmt in node.body:
                    visit(stmt, True)
                for stmt in node.orelse:
                    visit(stmt, in_tc)
                return
            if _is_negated_type_checking(node.test):
                for stmt in node.body:
                    visit(stmt, in_tc)
                for stmt in node.orelse:
                    visit(stmt, True)
                return
        if isinstance(node, ast.Import):
            found.append(
                ParsedImport(
                    lineno=node.lineno,
                    targets=tuple(alias.name for alias in node.names),
                    base="",
                    is_type_checking=in_tc,
                )
            )
            return
        if isinstance(node, ast.ImportFrom):
            resolved = _resolve_import_from(node, current_pkg)
            if resolved is not None:
                base, targets = resolved
                found.append(
                    ParsedImport(
                        lineno=node.lineno,
                        targets=targets,
                        base=base,
                        is_type_checking=in_tc,
                    )
                )
            return
        for child in ast.iter_child_nodes(node):
            visit(child, in_tc)

    visit(tree, False)
    return found


def _cyclomatic_complexity(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    score = 1

    def walk(node: ast.AST) -> None:
        nonlocal score
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(
                child,
                (
                    ast.If,
                    ast.IfExp,
                    ast.For,
                    ast.AsyncFor,
                    ast.While,
                    ast.ExceptHandler,
                    ast.match_case,
                ),
            ):
                score += 1
            elif isinstance(child, ast.comprehension):
                score += 1 + len(child.ifs)
            elif isinstance(child, ast.BoolOp):
                score += len(child.values) - 1
            walk(child)

    walk(fn_node)
    return score


def _collect_functions(tree: ast.AST) -> dict[str, FuncMetric]:
    metrics: dict[str, FuncMetric] = {}
    seen_counts: dict[str, int] = defaultdict(int)

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, f"{prefix}{child.name}.")
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                raw_qname = f"{prefix}{child.name}"
                seen_counts[raw_qname] += 1
                qname = (
                    raw_qname
                    if seen_counts[raw_qname] == 1
                    else f"{raw_qname}#{seen_counts[raw_qname]}"
                )
                end_line = child.end_lineno or child.lineno
                metrics[qname] = FuncMetric(
                    qname=qname,
                    lineno=child.lineno,
                    lines=end_line - child.lineno + 1,
                    complexity=_cyclomatic_complexity(child),
                )
                visit(child, f"{raw_qname}.")
            else:
                visit(child, prefix)

    visit(tree, "")
    return metrics


def _collect_domain_terms(tree: ast.AST, rel_path: str) -> list[DomainTermLead]:
    leads: list[DomainTermLead] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            match = DOMAIN.search(node.value)
            if match:
                leads.append(
                    DomainTermLead(path=rel_path, lineno=node.lineno, term=match[0])
                )
    return leads


def analyze_python_source(rel_posix: str, source: bytes) -> ModuleAnalysis | None:
    """Analyze a single Python file under backend/app or backend/evals."""
    ident = module_identity(rel_posix)
    if ident is None:
        return None
    module_name, current_pkg = ident
    layer = classify_layer(module_name)
    try:
        tree = ast.parse(source, filename=rel_posix)
    except SyntaxError as exc:
        return ModuleAnalysis(
            module_name=module_name,
            path=rel_posix,
            layer=layer,
            syntax_error=f"line {exc.lineno or 1}: {exc.msg}",
        )
    domain_terms = (
        _collect_domain_terms(tree, rel_posix)
        if is_under(module_name, "app.agent_core")
        else []
    )
    return ModuleAnalysis(
        module_name=module_name,
        path=rel_posix,
        layer=layer,
        imports=_collect_imports(tree, current_pkg),
        functions=_collect_functions(tree),
        domain_terms=domain_terms,
    )


def _resolve_layer_policy(module_name: str) -> _LayerPolicy | None:
    for policy in LAYER_POLICIES:
        if policy.matches(module_name):
            return policy
    return None


def check_layer_rules(mod: ModuleAnalysis) -> list[LayerViolation]:
    """Check deterministic cross-layer rules grounded in architecture tests and standards."""
    policy = _resolve_layer_policy(mod.module_name)
    if policy is None:
        return []
    violations: list[LayerViolation] = []
    seen_keys: set[tuple[str, str]] = set()
    for imp in mod.imports:
        if imp.is_type_checking:
            continue
        for target in imp.targets:
            msg = policy.check(mod.module_name, target)
            if msg is None:
                continue
            key = (mod.path, target)
            if key not in seen_keys:
                seen_keys.add(key)
                violations.append(
                    LayerViolation(
                        path=mod.path, lineno=imp.lineno, target=target, message=msg
                    )
                )
    return violations


def _build_module_graph(modules: dict[str, ModuleAnalysis]) -> dict[str, set[str]]:
    graph: dict[str, set[str]] = defaultdict(set)
    known = set(modules)
    for mod_name, mod in modules.items():
        for imp in mod.imports:
            if imp.is_type_checking:
                continue
            if not imp.base:
                for target in imp.targets:
                    if target in known and target != mod_name:
                        graph[mod_name].add(target)
            else:
                for target in imp.targets:
                    if target in known:
                        if target != mod_name:
                            graph[mod_name].add(target)
                    elif imp.base in known and imp.base != mod_name:
                        graph[mod_name].add(imp.base)
    return graph


def _tarjan_sccs(nodes: list[str], graph: dict[str, set[str]]) -> list[frozenset[str]]:
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[frozenset[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index_counter
        indices[v] = lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(graph.get(v, ())):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                sccs.append(frozenset(comp))

    for v in sorted(nodes):
        if v not in indices:
            strongconnect(v)
    return sccs


def build_snapshot(
    py_sources: dict[str, bytes], frontend_sources: dict[str, bytes]
) -> RepoSnapshot:
    """Build an analyzed RepoSnapshot from in-memory Python and frontend files."""
    modules: dict[str, ModuleAnalysis] = {}
    violations: list[LayerViolation] = []
    file_counts = {
        "kernel": 0,
        "adapter": 0,
        "business": 0,
        "evals": 0,
        "frontend_src": len(frontend_sources),
    }
    for rel_posix in sorted(py_sources):
        analysis = analyze_python_source(rel_posix, py_sources[rel_posix])
        if analysis is None:
            continue
        modules[analysis.module_name] = analysis
        if analysis.layer in file_counts:
            file_counts[analysis.layer] += 1
        if analysis.syntax_error is None:
            violations.extend(check_layer_rules(analysis))

    graph = _build_module_graph(modules)
    sccs = _tarjan_sccs(list(modules), graph)
    scc_edges: dict[frozenset[str], set[tuple[str, str]]] = {}
    for scc in sccs:
        scc_edges[scc] = {(u, v) for u in scc for v in graph.get(u, ()) if v in scc}

    frontend_lines = {
        path: len(content.decode("utf-8", errors="replace").splitlines())
        for path, content in frontend_sources.items()
    }
    return RepoSnapshot(
        modules=modules,
        violations=violations,
        sccs=sccs,
        scc_edges=scc_edges,
        frontend_lines=frontend_lines,
        file_counts=file_counts,
    )


def _should_skip(path: Path) -> bool:
    return any(part in SKIP_DIR_PARTS for part in path.parts)


def collect_working_tree_sources(
    root: Path,
) -> tuple[dict[str, bytes], dict[str, bytes]]:
    """Collect current Python (backend/app, backend/evals) and frontend/src files on disk."""
    py_sources: dict[str, bytes] = {}
    for sub in ("backend/app", "backend/evals"):
        base = root / sub
        if not base.is_dir():
            continue
        for file_path in sorted(base.rglob("*.py")):
            rel = file_path.relative_to(root)
            if _should_skip(rel):
                continue
            py_sources[rel.as_posix()] = file_path.read_bytes()

    frontend_sources: dict[str, bytes] = {}
    fe_base = root / "frontend/src"
    if fe_base.is_dir():
        for file_path in sorted(fe_base.rglob("*")):
            if not file_path.is_file() or file_path.suffix not in FRONTEND_EXTENSIONS:
                continue
            rel = file_path.relative_to(root)
            if _should_skip(rel):
                continue
            frontend_sources[rel.as_posix()] = file_path.read_bytes()
    return py_sources, frontend_sources


def _git_batch_read(root: Path, oid_to_paths: dict[str, list[str]]) -> dict[str, bytes]:
    if not oid_to_paths:
        return {}
    stdin_data = "".join(f"{oid}\n" for oid in oid_to_paths).encode("utf-8")
    proc = subprocess.run(
        ["git", "cat-file", "--batch"],
        cwd=str(root),
        input=stdin_data,
        capture_output=True,
        check=True,
    )
    raw = proc.stdout
    pos = 0
    results: dict[str, bytes] = {}
    total = len(raw)
    while pos < total:
        nl = raw.find(b"\n", pos)
        if nl == -1:
            break
        header = raw[pos:nl].decode("utf-8", errors="replace")
        pos = nl + 1
        parts = header.split()
        oid = parts[0]
        if len(parts) >= 3 and parts[1] == "blob":
            size = int(parts[2])
            blob = raw[pos : pos + size]
            pos += size + 1  # skip trailing LF
            for path in oid_to_paths.get(oid, ()):
                results[path] = blob
    return results


def collect_git_baseline_sources(
    root: Path,
    baseline_ref: str,
    explicit: bool,
) -> tuple[dict[str, bytes], dict[str, bytes], bool]:
    """Read baseline Python and frontend/src files at *baseline_ref* without writing git."""
    if not baseline_ref or baseline_ref.lower() == "none":
        return {}, {}, False

    verify = subprocess.run(
        ["git", "rev-parse", "--verify", f"{baseline_ref}^{{commit}}"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    if verify.returncode != 0:
        if explicit:
            detail = (
                verify.stderr.strip() or f"invalid git baseline ref: {baseline_ref}"
            )
            raise SystemExit(detail)
        return {}, {}, False

    ls_proc = subprocess.run(
        [
            "git",
            "ls-tree",
            "-r",
            "-z",
            baseline_ref,
            "--",
            "backend/app",
            "backend/evals",
            "frontend/src",
        ],
        cwd=str(root),
        capture_output=True,
        check=True,
    )
    py_oids: dict[str, list[str]] = defaultdict(list)
    fe_oids: dict[str, list[str]] = defaultdict(list)
    for entry in ls_proc.stdout.split(b"\0"):
        if not entry:
            continue
        meta, path_bytes = entry.split(b"\t", 1)
        rel_posix = path_bytes.decode("utf-8")
        parts = meta.decode("utf-8").split()
        if len(parts) < 3 or parts[1] != "blob":
            continue
        oid = parts[2]
        if rel_posix.startswith(
            ("backend/app/", "backend/evals/")
        ) and rel_posix.endswith(".py"):
            py_oids[oid].append(rel_posix)
        elif (
            rel_posix.startswith("frontend/src/")
            and Path(rel_posix).suffix in FRONTEND_EXTENSIONS
        ):
            fe_oids[oid].append(rel_posix)

    return _git_batch_read(root, py_oids), _git_batch_read(root, fe_oids), True


def _compare_violations(
    base: RepoSnapshot,
    curr: RepoSnapshot,
    has_diff: bool,
) -> tuple[list[LayerViolation], list[LayerViolation], list[LayerViolation]]:
    if not has_diff:
        return list(curr.violations), [], []
    base_keys = {v.key for v in base.violations}
    curr_keys = {v.key for v in curr.violations}
    blocking: list[LayerViolation] = []
    baseline_kept: list[LayerViolation] = []
    for v in curr.violations:
        if v.key in base_keys:
            baseline_kept.append(v)
        else:
            blocking.append(v)
    fixed = [v for v in base.violations if v.key not in curr_keys]
    return blocking, baseline_kept, fixed


def _compare_domain_terms(
    base: RepoSnapshot,
    curr: RepoSnapshot,
    has_diff: bool,
) -> tuple[list[RiskLead], list[RiskLead], int]:
    base_leads = [t for m in base.modules.values() for t in m.domain_terms]
    curr_leads = [t for m in curr.modules.values() for t in m.domain_terms]
    if not has_diff:
        risks = [
            RiskLead("domain_term", "new", t.path, t.lineno, f"domain term {t.term}")
            for t in curr_leads
        ]
        return risks, [], 0
    base_counts: dict[tuple[str, str], int] = defaultdict(int)
    for t in base_leads:
        base_counts[t.key] += 1
    curr_counts: dict[tuple[str, str], int] = defaultdict(int)
    new_risks: list[RiskLead] = []
    old_risks: list[RiskLead] = []
    for t in curr_leads:
        curr_counts[t.key] += 1
        if curr_counts[t.key] > base_counts[t.key]:
            new_risks.append(
                RiskLead(
                    "domain_term", "new", t.path, t.lineno, f"domain term {t.term}"
                )
            )
        else:
            old_risks.append(
                RiskLead(
                    "domain_term", "baseline", t.path, t.lineno, f"domain term {t.term}"
                )
            )
    fixed = sum(max(0, base_counts[k] - curr_counts[k]) for k in base_counts)
    return new_risks, old_risks, fixed


def _compare_functions(
    base: RepoSnapshot,
    curr: RepoSnapshot,
    has_diff: bool,
    max_lines: int,
    max_complexity: int,
) -> tuple[list[RiskLead], list[RiskLead], int, int]:
    base_by_key: dict[tuple[str, str], FuncMetric] = {}
    for mod in base.modules.values():
        for qname, fm in mod.functions.items():
            base_by_key[(mod.path, qname)] = fm

    curr_by_key: dict[tuple[str, str], FuncMetric] = {}
    for mod in curr.modules.values():
        for qname, fm in mod.functions.items():
            curr_by_key[(mod.path, qname)] = fm

    new_or_grown: list[RiskLead] = []
    baseline_debt: list[RiskLead] = []

    for key, fm in curr_by_key.items():
        path, qname = key
        old = base_by_key.get(key)
        if fm.lines >= max_lines:
            if not has_diff or old is None or old.lines < max_lines:
                new_or_grown.append(
                    RiskLead(
                        "long_func",
                        "new",
                        path,
                        fm.lineno,
                        f"{qname} spans {fm.lines} lines",
                    )
                )
            elif fm.lines > old.lines:
                new_or_grown.append(
                    RiskLead(
                        "long_func",
                        "grown",
                        path,
                        fm.lineno,
                        f"{qname} grew {old.lines} -> {fm.lines} lines",
                    )
                )
            else:
                baseline_debt.append(
                    RiskLead(
                        "long_func",
                        "baseline",
                        path,
                        fm.lineno,
                        f"{qname} spans {fm.lines} lines",
                    )
                )

        if fm.complexity >= max_complexity:
            if not has_diff or old is None or old.complexity < max_complexity:
                new_or_grown.append(
                    RiskLead(
                        "complexity",
                        "new",
                        path,
                        fm.lineno,
                        f"{qname} complexity {fm.complexity} (>= {max_complexity})",
                    )
                )
            elif fm.complexity > old.complexity:
                new_or_grown.append(
                    RiskLead(
                        "complexity",
                        "grown",
                        path,
                        fm.lineno,
                        f"{qname} complexity grew {old.complexity} -> {fm.complexity}",
                    )
                )
            else:
                baseline_debt.append(
                    RiskLead(
                        "complexity",
                        "baseline",
                        path,
                        fm.lineno,
                        f"{qname} complexity {fm.complexity} (>= {max_complexity})",
                    )
                )

    fixed_long = 0
    fixed_cc = 0
    if has_diff:
        for key, old in base_by_key.items():
            cur = curr_by_key.get(key)
            if old.lines >= max_lines and (cur is None or cur.lines < max_lines):
                fixed_long += 1
            if old.complexity >= max_complexity and (
                cur is None or cur.complexity < max_complexity
            ):
                fixed_cc += 1
    return new_or_grown, baseline_debt, fixed_long, fixed_cc


def _scc_location(
    scc: frozenset[str], modules: dict[str, ModuleAnalysis]
) -> tuple[str, int]:
    first = sorted(scc)[0]
    mod = modules.get(first)
    return (mod.path if mod else first, 1)


def _compare_cycles(
    base: RepoSnapshot,
    curr: RepoSnapshot,
    has_diff: bool,
) -> tuple[list[RiskLead], list[RiskLead], int]:
    new_or_grown: list[RiskLead] = []
    baseline_debt: list[RiskLead] = []

    for scc in curr.sccs:
        path, lineno = _scc_location(scc, curr.modules)
        members = ", ".join(sorted(scc)[:4])
        suffix = f" (+{len(scc) - 4} more)" if len(scc) > 4 else ""
        if not has_diff:
            new_or_grown.append(
                RiskLead(
                    "cycle",
                    "new",
                    path,
                    lineno,
                    f"dependency cycle ({len(scc)} modules): {members}{suffix}",
                )
            )
            continue

        overlaps = [bs for bs in base.sccs if bs & scc]
        if not overlaps:
            new_or_grown.append(
                RiskLead(
                    "cycle",
                    "new",
                    path,
                    lineno,
                    f"new dependency cycle ({len(scc)} modules): {members}{suffix}",
                )
            )
        elif len(overlaps) == 1 and scc <= overlaps[0]:
            bs = overlaps[0]
            new_edges = curr.scc_edges.get(scc, set()) - base.scc_edges.get(bs, set())
            if new_edges:
                u, v = sorted(new_edges)[0]
                new_or_grown.append(
                    RiskLead(
                        "cycle",
                        "grown",
                        path,
                        lineno,
                        f"cycle gained {len(new_edges)} edge(s) (e.g. {u} -> {v}) in {len(scc)}-module SCC",
                    )
                )
            else:
                baseline_debt.append(
                    RiskLead(
                        "cycle",
                        "baseline",
                        path,
                        lineno,
                        f"dependency cycle ({len(scc)} modules): {members}{suffix}",
                    )
                )
        else:
            union_base = frozenset().union(*overlaps)
            added = sorted(scc - union_base)
            added_text = ", ".join(added[:3]) if added else "merged SCCs"
            new_or_grown.append(
                RiskLead(
                    "cycle",
                    "grown",
                    path,
                    lineno,
                    f"dependency cycle expanded to {len(scc)} modules (added: {added_text})",
                )
            )

    fixed_cycles = 0
    if has_diff:
        for bs in base.sccs:
            # A smaller or split component may still retain cyclic edges.
            if not any(base.scc_edges[bs] & curr.scc_edges[cs] for cs in curr.sccs):
                fixed_cycles += 1
    return new_or_grown, baseline_debt, fixed_cycles


def _compare_frontend(
    base: RepoSnapshot,
    curr: RepoSnapshot,
    has_diff: bool,
    frontend_max_lines: int,
) -> tuple[list[RiskLead], list[RiskLead], int]:
    new_or_grown: list[RiskLead] = []
    baseline_debt: list[RiskLead] = []
    for path, cur_lines in sorted(curr.frontend_lines.items()):
        if cur_lines < frontend_max_lines:
            continue
        old_lines = base.frontend_lines.get(path)
        if not has_diff or old_lines is None or old_lines < frontend_max_lines:
            new_or_grown.append(
                RiskLead(
                    "frontend_growth",
                    "new",
                    path,
                    1,
                    f"frontend file spans {cur_lines} lines",
                )
            )
        elif cur_lines > old_lines:
            new_or_grown.append(
                RiskLead(
                    "frontend_growth",
                    "grown",
                    path,
                    1,
                    f"frontend file grew {old_lines} -> {cur_lines} lines",
                )
            )
        else:
            baseline_debt.append(
                RiskLead(
                    "frontend_growth",
                    "baseline",
                    path,
                    1,
                    f"frontend file spans {cur_lines} lines",
                )
            )

    fixed = 0
    if has_diff:
        for path, old_lines in base.frontend_lines.items():
            cur_lines = curr.frontend_lines.get(path)
            if old_lines >= frontend_max_lines and (
                cur_lines is None or cur_lines < frontend_max_lines
            ):
                fixed += 1
    return new_or_grown, baseline_debt, fixed


def audit_repository(
    root: Path,
    *,
    baseline_ref: str = "HEAD",
    explicit_baseline: bool = False,
    max_lines: int = DEFAULT_MAX_LINES,
    max_complexity: int = DEFAULT_MAX_COMPLEXITY,
    frontend_max_lines: int = DEFAULT_FRONTEND_MAX_LINES,
) -> GovernanceReport:
    """Run full repository governance audit comparing current workspace vs *baseline_ref*."""
    curr_py, curr_fe = collect_working_tree_sources(root)
    curr = build_snapshot(curr_py, curr_fe)

    base_py, base_fe, baseline_ok = collect_git_baseline_sources(
        root, baseline_ref, explicit_baseline
    )
    has_diff = baseline_ok
    base = build_snapshot(base_py, base_fe) if has_diff else build_snapshot({}, {})

    blocking, base_violations, fixed_violations = _compare_violations(
        base, curr, has_diff
    )
    syntax_errors = [
        (mod.path, mod.syntax_error)
        for mod in sorted(curr.modules.values(), key=lambda m: m.path)
        if mod.syntax_error is not None
    ]

    domain_new, domain_base, fixed_domain = _compare_domain_terms(base, curr, has_diff)
    fn_new, fn_base, fixed_long, fixed_cc = _compare_functions(
        base, curr, has_diff, max_lines, max_complexity
    )
    cyc_new, cyc_base, fixed_cyc = _compare_cycles(base, curr, has_diff)
    fe_new, fe_base, fixed_fe = _compare_frontend(
        base, curr, has_diff, frontend_max_lines
    )

    new_or_grown = domain_new + fn_new + cyc_new + fe_new
    baseline_risks = domain_base + fn_base + cyc_base + fe_base
    fixed_counts = {
        "violations": len(fixed_violations),
        "domain_term": fixed_domain,
        "long_func": fixed_long,
        "complexity": fixed_cc,
        "cycle": fixed_cyc,
        "frontend_growth": fixed_fe,
    }
    label = (
        baseline_ref
        if baseline_ok
        else (
            "none"
            if not baseline_ref or baseline_ref.lower() == "none"
            else "unavailable"
        )
    )
    return GovernanceReport(
        baseline_label=label,
        baseline_available=baseline_ok,
        has_baseline_diff=has_diff,
        file_counts=curr.file_counts,
        blocking_errors=blocking,
        syntax_errors=syntax_errors,
        baseline_violations=base_violations,
        fixed_violations=fixed_violations,
        new_or_grown_risks=new_or_grown,
        baseline_risks=baseline_risks,
        fixed_counts=fixed_counts,
    )


def _select_concise_risks(risks: list[RiskLead], limit: int) -> list[RiskLead]:
    """Select up to *limit* risk leads with fair representation across categories."""
    if limit <= 0 or len(risks) <= limit:
        return risks
    by_cat: dict[str, list[RiskLead]] = defaultdict(list)
    for risk in risks:
        by_cat[risk.category].append(risk)
    order = [
        c
        for c in ("domain_term", "cycle", "long_func", "complexity", "frontend_growth")
        if c in by_cat
    ]
    selected: list[RiskLead] = []
    per_cat = max(1, limit // len(order))
    leftovers: list[RiskLead] = []
    for cat in order:
        items = by_cat[cat]
        selected.extend(items[:per_cat])
        leftovers.extend(items[per_cat:])
    if len(selected) < limit and leftovers:
        selected.extend(leftovers[: limit - len(selected)])
    return selected[:limit]


def format_report(
    report: GovernanceReport, *, detail: bool = False, limit: int = DEFAULT_REVIEW_LIMIT
) -> str:
    """Format a human-readable governance report with concise overview and --detail support."""
    lines: list[str] = []
    for err in report.blocking_errors:
        lines.append(f"ERROR {err.path}:{err.lineno} {err.message}")
    for path, msg in report.syntax_errors:
        lines.append(f"ERROR {path}:1 syntax error: {msg}")

    risks = report.new_or_grown_risks
    shown_risks = risks if detail else _select_concise_risks(risks, limit)
    for risk in shown_risks:
        tag = f"[{risk.category}:{risk.status}]"
        lines.append(f"REVIEW {risk.path}:{risk.lineno} {tag} {risk.message}")
    if not detail and limit > 0 and len(risks) > len(shown_risks):
        omitted = len(risks) - len(shown_risks)
        lines.append(
            f"REVIEW ... (+{omitted} more new/grown risk leads; pass --detail to inspect all)"
        )

    if detail:
        for base_err in report.baseline_violations:
            lines.append(
                f"BASELINE_DEBT {base_err.path}:{base_err.lineno} [layer_violation] {base_err.message}"
            )
        for base_risk in report.baseline_risks:
            lines.append(
                f"BASELINE_DEBT {base_risk.path}:{base_risk.lineno} [{base_risk.category}] {base_risk.message}"
            )
        for fixed_err in report.fixed_violations:
            lines.append(
                f"FIXED {fixed_err.path}:{fixed_err.lineno} [layer_violation] {fixed_err.message}"
            )

    fc = report.file_counts
    by_cat: dict[str, int] = defaultdict(int)
    for r in risks:
        by_cat[r.category] += 1
    base_by_cat: dict[str, int] = defaultdict(int)
    for r in report.baseline_risks:
        base_by_cat[r.category] += 1

    total_errors = len(report.blocking_errors) + len(report.syntax_errors)
    total_base_debt = len(report.baseline_violations) + len(report.baseline_risks)
    total_fixed = sum(report.fixed_counts.values())

    lines.append(
        "SUMMARY "
        f"baseline={report.baseline_label} "
        f"scope(kernel={fc['kernel']},adapter={fc['adapter']},business={fc['business']},"
        f"evals={fc['evals']},frontend_src={fc['frontend_src']}) "
        f"errors={total_errors} "
        f"risks={len(risks)}(long={by_cat['long_func']},cc={by_cat['complexity']},"
        f"cycle={by_cat['cycle']},domain={by_cat['domain_term']},fe={by_cat['frontend_growth']}) "
        f"baseline_debt={total_base_debt}(violations={len(report.baseline_violations)},"
        f"long={base_by_cat['long_func']},cc={base_by_cat['complexity']},"
        f"cycle={base_by_cat['cycle']},fe={base_by_cat['frontend_growth']}) "
        f"fixed={total_fixed}"
    )
    if fc["frontend_src"] > 0:
        lines.append(
            "FRONTEND_NOTE frontend lint/format/type/test/build remain enforced by frontend npm run check; "
            "Python reports oversized file growth only."
        )
    return "\n".join(lines)
