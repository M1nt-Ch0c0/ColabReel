"""Fast (<1.5s) structural architecture guard suite (A01–A12).

Pure Python AST, FastAPI route introspection (no lifespan), and static TS/CSS
scanners. Zero network, database, GPU, or browser startup.
"""
from __future__ import annotations

import ast
import json
import re
import sys
import types
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Annotated, Any, Union, get_args, get_origin

import pytest
from fastapi.routing import APIRoute, iter_route_contexts
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
DRAW_STUDIO = ROOT / "draw_studio"
WEB_SRC = ROOT / "web" / "src"
DOCS_DIR = ROOT / "docs"
BENCHMARKS_DIR = ROOT / "benchmarks"
SCRIPTS_DIR = ROOT / ".github" / "scripts"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


_JS_TOKEN_RE = re.compile(
    r"""\{\/\*[\s\S]*?\*\/\}|\/\*[\s\S]*?\*\/|\/\/[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`"""
)
_JS_STRING_RE = re.compile(r"""("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)""")


def _strip_js_comments(text: str) -> str:
    """Strip JS/TS/JSX comments while preserving strings, template literals, and line counts."""
    def _repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok[0] in ("'", '"', "`"):
            return tok
        return "\n" * tok.count("\n")

    return _JS_TOKEN_RE.sub(_repl, text)


def _strip_css_comments(text: str) -> str:
    return re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)


def _line_no(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _extract_ts_string_literals(code_no_comments: str) -> list[tuple[int, str]]:
    """Extract single/double-quoted strings and template literal text chunks with 1-based line numbers."""
    return [
        (_line_no(code_no_comments, m.start()), m.group(0)[1:-1])
        for m in _JS_STRING_RE.finditer(code_no_comments)
    ]


def _parse_generated_catalog(path: Path) -> dict[str, Any]:
    """Parse JSON payloads exported as `export const GENERATED_* = ...` without spawning Node."""
    text = path.read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    exports: dict[str, Any] = {}
    for match in re.finditer(r"^export const (GENERATED_[A-Z0-9_]+)\s*=\s*", text, flags=re.M):
        name = match.group(1)
        val, _ = decoder.raw_decode(text, match.end())
        exports[name] = val
    return exports


def _parse_schema_paths(path: Path) -> set[tuple[str, str]]:
    """Parse live (path, method) operations from openapi-typescript `export interface paths`."""
    text = path.read_text(encoding="utf-8")
    start = text.find("export interface paths {")
    if start == -1:
        return set()
    # Find the matching closing brace of `export interface paths { ... }`
    brace_start = text.index("{", start)
    depth = 0
    end = brace_start
    for idx in range(brace_start, len(text)):
        c = text[idx]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                end = idx
                break
    body = text[brace_start + 1 : end]
    ops: set[tuple[str, str]] = set()
    current_path: str | None = None
    verbs = {"get", "post", "put", "patch", "delete", "head", "options"}
    for line in body.splitlines():
        path_m = re.match(r'^    "(/[^"]*)":\s*\{$', line)
        if path_m:
            current_path = path_m.group(1)
            continue
        if current_path is not None:
            if line == "    };":
                current_path = None
                continue
            verb_m = re.match(r"^        ([a-z]+)(\??):\s*([^;]+);", line)
            if verb_m:
                verb, _, target = verb_m.groups()
                if verb in verbs and target.strip() != "never":
                    ops.add((current_path, verb))
    return ops


def _iter_body_params(dependant):
    yield from getattr(dependant, "body_params", ()) or ()
    for sub in getattr(dependant, "dependencies", ()) or ():
        yield from _iter_body_params(sub)


def _is_bare_dict_annotation(ann: Any) -> bool:
    if ann is Any or ann is object or ann is dict:
        return True
    origin = get_origin(ann)
    if origin is Annotated:
        args = get_args(ann)
        return _is_bare_dict_annotation(args[0]) if args else False
    if origin in (Union, types.UnionType):
        return any(_is_bare_dict_annotation(arg) for arg in get_args(ann) if arg is not type(None))
    if origin in (dict, Mapping, MutableMapping):
        return True
    if isinstance(ann, type) and issubclass(ann, BaseModel):
        # Reject empty models that merely wrap arbitrary dict keys via extra="allow"
        if not ann.model_fields and ann.model_config.get("extra") == "allow":
            return True
    return False


@pytest.fixture(scope="session")
def architecture():
    from draw_studio.application import create_app

    app = create_app()
    py_sources: dict[Path, str] = {}
    py_trees: dict[Path, ast.AST] = {}
    py_nodes: dict[Path, tuple[ast.AST, ...]] = {}
    for p in sorted(DRAW_STUDIO.rglob("*.py")):
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(p))
        py_sources[p] = src
        py_trees[p] = tree
        py_nodes[p] = tuple(ast.walk(tree))

    web_sources: dict[Path, str] = {}
    web_cleaned: dict[Path, str] = {}
    generated_names = {"schema.d.ts", "generatedCatalog.ts"}
    for p in sorted(WEB_SRC.rglob("*")):
        if p.is_file() and p.suffix in {".ts", ".tsx", ".css"}:
            src = p.read_text(encoding="utf-8")
            web_sources[p] = src
            if p.suffix in {".ts", ".tsx"} and p.name not in generated_names:
                web_cleaned[p] = _strip_js_comments(src)

    return {
        "app": app,
        "routes": tuple(iter_route_contexts(app.routes)),
        "openapi": app.openapi(),
        "py_sources": py_sources,
        "py_trees": py_trees,
        "py_nodes": py_nodes,
        "web_sources": web_sources,
        "web_cleaned": web_cleaned,
    }


# ---------------------------------------------------------------------------
# A01 — API Request Models
# ---------------------------------------------------------------------------
def test_a01_api_request_models(architecture):
    violations: list[str] = []
    for ctx in architecture["routes"]:
        orig = ctx.original_route
        if not isinstance(orig, APIRoute) or not ctx.path.startswith("/api/"):
            continue
        for field in _iter_body_params(ctx.dependant):
            ann = field.field_info.annotation
            if _is_bare_dict_annotation(ann):
                violations.append(
                    f"A01 {','.join(sorted(orig.methods or ())) } {ctx.path} "
                    f"param={field.name!r}: bare/untyped body annotation {ann!r}"
                )

    openapi = architecture["openapi"]
    for path, methods in openapi.get("paths", {}).items():
        if not path.startswith("/api/"):
            continue
        for verb, op in methods.items():
            if not isinstance(op, dict):
                continue
            req = op.get("requestBody", {}).get("content", {}).get("application/json", {})
            schema = req.get("schema")
            if isinstance(schema, dict) and "$ref" not in schema:
                if schema.get("type") == "object" and not any(
                    k in schema for k in ("properties", "oneOf", "anyOf", "allOf")
                ):
                    violations.append(
                        f"A01 OpenAPI {verb.upper()} {path}: unconstrained top-level object requestBody schema"
                    )

    assert not violations, "\n".join(violations)


# ---------------------------------------------------------------------------
# A02 — OpenAPI Wire Contract
# ---------------------------------------------------------------------------
def test_a02_openapi_wire_contract(architecture):
    openapi = architecture["openapi"]
    schemas = openapi.get("components", {}).get("schemas", {})
    violations: list[str] = []

    if "ErrorEnvelope" not in schemas:
        violations.append("A02 OpenAPI missing #/components/schemas/ErrorEnvelope")
    else:
        props = set(schemas["ErrorEnvelope"].get("properties", ()))
        missing = {"error", "code", "details"} - props
        if missing:
            violations.append(f"A02 ErrorEnvelope missing properties: {sorted(missing)}")

    for forbidden_schema in ("HTTPValidationError", "ValidationError", "ApiError", "AgentError", "HarnessError"):
        if forbidden_schema in schemas:
            violations.append(f"A02 OpenAPI leaks legacy/framework error schema {forbidden_schema!r}")

    expected_ops: set[tuple[str, str]] = set()
    verbs = {"get", "post", "put", "patch", "delete", "head", "options"}
    for path, methods in openapi.get("paths", {}).items():
        for verb, op in methods.items():
            if verb not in verbs or not isinstance(op, dict):
                continue
            expected_ops.add((path, verb))
            if not path.startswith("/api/"):
                continue
            responses = op.get("responses", {})
            if "422" in responses:
                violations.append(f"A02 {verb.upper()} {path}: leaks HTTP 422 response in OpenAPI")
            default_ref = (
                responses.get("default", {})
                .get("content", {})
                .get("application/json", {})
                .get("schema", {})
                .get("$ref")
            )
            if default_ref != "#/components/schemas/ErrorEnvelope":
                violations.append(
                    f"A02 {verb.upper()} {path}: default error response must $ref ErrorEnvelope, got {default_ref!r}"
                )
            for status_code, resp in responses.items():
                if status_code.isdigit() and int(status_code) >= 400:
                    app_json = resp.get("content", {}).get("application/json", {})
                    if app_json:
                        ref = app_json.get("schema", {}).get("$ref")
                        if ref != "#/components/schemas/ErrorEnvelope":
                            violations.append(
                                f"A02 {verb.upper()} {path} {status_code}: JSON error must $ref ErrorEnvelope, got {ref!r}"
                            )

    schema_dts = WEB_SRC / "api" / "schema.d.ts"
    generated_ops = _parse_schema_paths(schema_dts)
    if not generated_ops:
        violations.append("A02 web/src/api/schema.d.ts has empty `paths` (paths: {} regression)")
    else:
        missing_in_ts = sorted(expected_ops - generated_ops)
        extra_in_ts = sorted(generated_ops - expected_ops)
        if missing_in_ts:
            violations.append(f"A02 schema.d.ts missing OpenAPI operations: {missing_in_ts[:10]}")
        if extra_in_ts:
            violations.append(f"A02 schema.d.ts has stale operations not in OpenAPI: {extra_in_ts[:10]}")

    assert not violations, "\n".join(violations)


# ---------------------------------------------------------------------------
# A03 — Retired Surface Absent & Skill/Doc Tool Registry Parity
# ---------------------------------------------------------------------------
def test_a03_retired_surface_absent(architecture):
    from draw_studio.workflows.agent_tools import TOOLS

    violations: list[str] = []
    registered_paths = {ctx.path for ctx in architecture["routes"]}
    for retired in ("/legacy", "/login", "/logout"):
        if retired in registered_paths:
            violations.append(f"A03 retired route still registered: {retired}")
    for path in sorted(registered_paths):
        if path == "/api/workflows/agent/plugins" or path.startswith("/api/workflows/agent/plugins/"):
            violations.append(f"A03 retired plugin route still registered: {path}")
    for preserved in ("/api/login", "/api/logout", "/api/colab/auth/logout"):
        if preserved not in registered_paths:
            violations.append(f"A03 required auth route missing: {preserved}")

    for retired_file in (
        DRAW_STUDIO / "legacy_ui.py",
        DRAW_STUDIO / "workflows" / "agent_plugins.py",
        WEB_SRC / "features" / "workflow" / "AgentPlugins.tsx",
    ):
        if retired_file.exists():
            violations.append(f"A03 retired file must be deleted: {retired_file.relative_to(ROOT)}")

    vite_cfg = (ROOT / "web" / "vite.config.ts").read_text(encoding="utf-8")
    for stale_proxy in ("'/login'", '"/login"', "'/logout'", '"/logout"'):
        if stale_proxy in vite_cfg:
            violations.append(f"A03 web/vite.config.ts retains stale proxy {stale_proxy}")

    for scan_root in (DRAW_STUDIO, WEB_SRC, DOCS_DIR):
        for p in sorted(scan_root.rglob("*")):
            if not p.is_file() or p.suffix not in {".py", ".ts", ".tsx", ".md", ".css"}:
                continue
            if "studio_shot_timing" in p.read_text(encoding="utf-8"):
                violations.append(f"A03 ghost tool `studio_shot_timing` referenced in {p.relative_to(ROOT)}")

    registered_tools = set(TOOLS.keys())
    skill_dir = DRAW_STUDIO / "workflows" / "skills"
    tool_name_re = re.compile(r"\bstudio_[a-z][a-z0-9_]*\b")
    for md in sorted(skill_dir.rglob("*.md")):
        text = md.read_text(encoding="utf-8")
        unknown = sorted({m.group(0) for m in tool_name_re.finditer(text)} - registered_tools)
        if unknown:
            violations.append(
                f"A03 skill {md.relative_to(ROOT)} references unregistered tools: {unknown}"
            )

    tool_catalog = DOCS_DIR / "harness" / "tool-catalog.md"
    if tool_catalog.is_file():
        cat_text = tool_catalog.read_text(encoding="utf-8")
        unknown_doc = sorted({m.group(0) for m in tool_name_re.finditer(cat_text)} - registered_tools)
        if unknown_doc:
            violations.append(
                f"A03 docs/harness/tool-catalog.md documents unregistered tools: {unknown_doc[:15]}"
            )

    assert not violations, "\n".join(violations)


# ---------------------------------------------------------------------------
# A04 — Zero Host Process Environment Mutation
# ---------------------------------------------------------------------------
def _is_remote_worker_file(rel: str) -> bool:
    return rel == "draw_studio/colab/worker.py" or (
        rel.startswith("draw_studio/colab/worker_") and rel.endswith(".py")
    )


def _str_const(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def test_a04_no_process_environment_mutation(architecture):
    violations: list[str] = []
    mutating_methods = {"pop", "popitem", "clear", "update", "setdefault"}

    for path, nodes in architecture["py_nodes"].items():
        rel = path.relative_to(ROOT).as_posix()
        os_aliases = {"os"}
        env_aliases: set[str] = set()
        putenv_aliases: set[str] = set()

        for node in nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "os":
                        os_aliases.add(alias.asname or "os")
            elif isinstance(node, ast.ImportFrom) and node.module == "os":
                for alias in node.names:
                    local = alias.asname or alias.name
                    if alias.name in {"environ", "environb"}:
                        env_aliases.add(local)
                    elif alias.name in {"putenv", "unsetenv"}:
                        putenv_aliases.add(local)
            elif isinstance(node, ast.ImportFrom) and node.module == "requests.utils":
                for alias in node.names:
                    if alias.name == "should_bypass_proxies":
                        violations.append(
                            f"A04 {rel}:{node.lineno} imports requests.utils.should_bypass_proxies "
                            "(mutates os.environ internally in requests 2.34+)"
                        )

        def is_env_expr(expr: ast.AST) -> bool:
            if isinstance(expr, ast.Name) and expr.id in env_aliases:
                return True
            if (
                isinstance(expr, ast.Attribute)
                and expr.attr in {"environ", "environb"}
                and isinstance(expr.value, ast.Name)
                and expr.value.id in os_aliases
            ):
                return True
            return False

        # Collect simple local aliases like `env = os.environ`
        for node in nodes:
            if isinstance(node, ast.Assign) and is_env_expr(node.value):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        env_aliases.add(target.id)

        if _is_remote_worker_file(rel):
            # Remote Colab worker may configure kernel env vars, EXCEPT ensure_comfy_env
            # must never set HF_XET_HIGH_PERFORMANCE="1" (breaks ensure_env 429 isolation).
            for node in nodes:
                if isinstance(node, ast.FunctionDef) and node.name == "ensure_comfy_env":
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Assign):
                            for target in sub.targets:
                                if (
                                    isinstance(target, ast.Subscript)
                                    and is_env_expr(target.value)
                                    and _str_const(target.slice) == "HF_XET_HIGH_PERFORMANCE"
                                    and _str_const(sub.value) == "1"
                                ):
                                    violations.append(
                                        f"A04 {rel}:{sub.lineno} ensure_comfy_env sets HF_XET_HIGH_PERFORMANCE='1'"
                                    )
                        elif (
                            isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Attribute)
                            and is_env_expr(sub.func.value)
                            and sub.func.attr == "setdefault"
                            and len(sub.args) >= 2
                            and _str_const(sub.args[0]) == "HF_XET_HIGH_PERFORMANCE"
                            and _str_const(sub.args[1]) == "1"
                        ):
                            violations.append(
                                f"A04 {rel}:{sub.lineno} ensure_comfy_env sets HF_XET_HIGH_PERFORMANCE='1'"
                            )
            continue

        # Host code: forbid ALL os.environ mutations and requests.utils.should_bypass_proxies calls.
        for node in nodes:
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Subscript) and is_env_expr(target.value):
                        violations.append(
                            f"A04 {rel}:{node.lineno} mutates process os.environ via subscript assignment"
                        )
            elif isinstance(node, ast.Delete):
                for target in node.targets:
                    if isinstance(target, ast.Subscript) and is_env_expr(target.value):
                        violations.append(
                            f"A04 {rel}:{node.lineno} deletes from process os.environ"
                        )
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute):
                    if is_env_expr(func.value) and func.attr in mutating_methods:
                        violations.append(
                            f"A04 {rel}:{node.lineno} mutates process os.environ via .{func.attr}()"
                        )
                    elif (
                        isinstance(func.value, ast.Name)
                        and func.value.id in os_aliases
                        and func.attr in {"putenv", "unsetenv"}
                    ):
                        violations.append(
                            f"A04 {rel}:{node.lineno} mutates process environment via os.{func.attr}()"
                        )
                    elif func.attr == "should_bypass_proxies":
                        violations.append(
                            f"A04 {rel}:{node.lineno} calls should_bypass_proxies() (mutates os.environ)"
                        )
                elif isinstance(func, ast.Name) and func.id in putenv_aliases:
                    violations.append(
                        f"A04 {rel}:{node.lineno} mutates process environment via {func.id}()"
                    )

    assert not violations, "\n".join(violations)


# ---------------------------------------------------------------------------
# A05 — No Localized Control Flow
# ---------------------------------------------------------------------------
def test_a05_no_localized_control_flow(architecture):
    violations: list[str] = []
    py_markers = ("终止", "取消", "服务重启", "任务已取消")

    for path, nodes in architecture["py_nodes"].items():
        rel = path.relative_to(ROOT).as_posix()
        for node in nodes:
            if isinstance(node, ast.Compare):
                # Inspect comparisons with In/NotIn/Eq/NotEq against localized markers
                if any(isinstance(op, (ast.In, ast.NotIn, ast.Eq, ast.NotEq)) for op in node.ops):
                    operands = [node.left, *node.comparators]
                    for operand in operands:
                        val = _str_const(operand)
                        if val and any(m in val for m in py_markers):
                            violations.append(
                                f"A05 {rel}:{node.lineno} localized control-flow comparison on {val!r}"
                            )
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in {"startswith", "endswith", "find"} and node.args:
                    val = _str_const(node.args[0])
                    if val and any(m in val for m in py_markers):
                        violations.append(
                            f"A05 {rel}:{node.lineno} localized string predicate .{node.func.attr}({val!r})"
                        )

    ts_predicate_re = re.compile(
        r"""(?:\.(?:includes|startsWith|endsWith)\(\s*['"`]([^'"`]+)['"`]\s*\)|[!=]==\s*['"`]([^'"`]+)['"`])"""
    )
    ts_markers = ("高清", "预览", "任务已取消", "服务重启", "终止")
    for path, cleaned in architecture["web_cleaned"].items():
        rel = path.relative_to(ROOT).as_posix()
        if rel.endswith("agentCopy.ts"):
            continue
        for m in ts_predicate_re.finditer(cleaned):
            needle = m.group(1) or m.group(2) or ""
            if any(marker in needle for marker in ts_markers):
                violations.append(
                    f"A05 {rel}:{_line_no(cleaned, m.start())} localized frontend control-flow check on {needle!r}"
                )

    assert not violations, "\n".join(violations)


# ---------------------------------------------------------------------------
# A06 — Safe Rendering & Copy Hygiene
# ---------------------------------------------------------------------------
def _extract_banned_internal_terms(agent_copy_text: str) -> list[str]:
    m = re.search(r"export const BANNED_INTERNAL_TERMS\s*=\s*\[(.*?)\]\s*as const", agent_copy_text, flags=re.S)
    if not m:
        return ["DSH", "dsh", "pnpm", "Harness", "studio_"]
    return re.findall(r"'([^']+)'|\"([^\"]+)\"", m.group(1)) and [
        a or b for a, b in re.findall(r"'([^']+)'|\"([^\"]+)\"", m.group(1))
    ]


def test_a06_safe_rendering_and_copy(architecture):
    violations: list[str] = []
    cjk_re = re.compile(r"[\u4e00-\u9fff]")

    for path, cleaned in architecture["web_cleaned"].items():
        rel = path.relative_to(ROOT).as_posix()
        for m in re.finditer(r"\bdangerouslySetInnerHTML\b", cleaned):
            violations.append(
                f"A06 {rel}:{_line_no(cleaned, m.start())} forbids dangerouslySetInnerHTML"
            )

    agent_copy_path = WEB_SRC / "features" / "workflow" / "agentCopy.ts"
    agent_copy_src = architecture["web_sources"][agent_copy_path]
    banned_terms = _extract_banned_internal_terms(agent_copy_src)
    # Focus on internal-contract terms that must never leak into Chinese UI copy
    # (short tokens like 'pid' or 'API' are checked with word boundaries when ASCII).
    term_patterns = [
        (term, re.compile(rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])") if term.isascii() and term.isalnum() else re.compile(re.escape(term)))
        for term in banned_terms
    ]

    # Strip the banned-term definition block itself from agentCopy.ts before scanning visible copy
    cleaned_copy = architecture["web_cleaned"][agent_copy_path]
    def_block = re.search(
        r"export const BANNED_PHRASES\b.*?export function findBannedTerms\b",
        cleaned_copy,
        flags=re.S,
    )
    if def_block:
        cleaned_copy = (
            cleaned_copy[: def_block.start()]
            + "\n" * cleaned_copy[def_block.start() : def_block.end()].count("\n")
            + cleaned_copy[def_block.end() :]
        )
    for lineno, literal in _extract_ts_string_literals(cleaned_copy):
        if not cjk_re.search(literal):
            continue
        # Remove template interpolation `${...}` before checking visible copy text
        visible = re.sub(r"\$\{[^}]*\}", "", literal)
        for term, pat in term_patterns:
            if pat.search(visible):
                violations.append(
                    f"A06 web/src/features/workflow/agentCopy.ts:{lineno} leaks banned term {term!r} in {visible!r}"
                )

    # Scan workflow feature modules (excluding agentCopy.ts) for banned internal terms in visible Chinese copy
    for path, cleaned in architecture["web_cleaned"].items():
        if path == agent_copy_path:
            continue
        rel = path.relative_to(ROOT).as_posix()
        if not rel.startswith("web/src/features/workflow/"):
            continue
        for lineno, literal in _extract_ts_string_literals(cleaned):
            if not cjk_re.search(literal):
                continue
            visible = re.sub(r"\$\{[^}]*\}", "", literal)
            for term, pat in term_patterns:
                if pat.search(visible):
                    violations.append(
                        f"A06 {rel}:{lineno} leaks banned term {term!r} in {visible!r}"
                    )

    assert not violations, "\n".join(violations)


# ---------------------------------------------------------------------------
# A07 — Workbench Motion Spec (workbench.css, app.css --ease, spec components)
# ---------------------------------------------------------------------------
def _parse_cubic_bezier(text: str) -> tuple[float, float, float, float] | None:
    m = re.search(
        r"--ease\s*:\s*cubic-bezier\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\)",
        text,
    )
    if not m:
        return None
    return tuple(float(x) for x in m.groups())  # type: ignore[return-value]


def _parse_motion_ease(text: str) -> tuple[float, float, float, float] | None:
    m = re.search(
        r"export const EASE\s*=\s*\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]",
        text,
    )
    if not m:
        return None
    return tuple(float(x) for x in m.groups())  # type: ignore[return-value]


def test_a07_workbench_motion_spec(architecture):
    violations: list[str] = []

    app_css = architecture["web_sources"][WEB_SRC / "styles" / "app.css"]
    motion_ts = architecture["web_sources"][WEB_SRC / "ui" / "motion.ts"]
    css_ease = _parse_cubic_bezier(app_css)
    js_ease = _parse_motion_ease(motion_ts)
    if css_ease is None or js_ease is None or css_ease != js_ease:
        violations.append(
            f"A07 easing drift: app.css --ease={css_ease} != motion.ts EASE={js_ease}"
        )

    wb_css_path = WEB_SRC / "features" / "workflow" / "workbench.css"
    wb_css = _strip_css_comments(architecture["web_sources"][wb_css_path])

    # Parse CSS declarations inside rule blocks so property names (like `white-space`) are separated from values.
    bare_color_re = re.compile(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(|\b(?:white|black)\b", flags=re.I)
    allowed_shadow_part = re.compile(
        r"^(?:none|var\(--shadow(?:-lg)?\)|inset\s+0\s+1px\s+0\s+var\(--glass-hi\)|0\s+0\s+0\s+[123]px\s+var\(--accent-soft\))$"
    )
    decl_re = re.compile(r"(?<=[{;\n])\s*([a-zA-Z_-][a-zA-Z0-9_-]*)\s*:\s*([^;{}]+)")

    for m in decl_re.finditer(wb_css):
        prop = m.group(1).strip().lower()
        val = " ".join(m.group(2).strip().split())
        lineno = _line_no(wb_css, m.start(1))
        if "!important" in val.lower():
            violations.append(f"A07 workbench.css:{lineno} forbids !important ({prop}: {val})")
        if bare_color_re.search(val):
            violations.append(
                f"A07 workbench.css:{lineno} bare color literal in `{prop}: {val}` (use CSS token)"
            )
        if prop == "box-shadow":
            # Split top-level commas (outside var(...))
            parts: list[str] = []
            depth = 0
            cur: list[str] = []
            for ch in val:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth = max(0, depth - 1)
                if ch == "," and depth == 0:
                    parts.append("".join(cur).strip())
                    cur = []
                else:
                    cur.append(ch)
            if cur:
                parts.append("".join(cur).strip())
            for part in parts:
                if not allowed_shadow_part.match(part):
                    violations.append(
                        f"A07 workbench.css:{lineno} disallowed box-shadow value: `{part}`"
                    )

    # Enforce >=11.5px on .graph-label small and .node-fields figcaption per spec §1.4 & §3.3
    for selector_pat, label in (
        (r"\.graph-label\s+small[^{]*\{([^}]*)\}", ".graph-label small"),
        (r"\.node-fields\s+figcaption[^{]*\{([^}]*)\}", ".node-fields figcaption"),
    ):
        for blk in re.finditer(selector_pat, wb_css):
            fs = re.search(r"font-size\s*:\s*([0-9.]+)px", blk.group(1))
            if fs and float(fs.group(1)) < 11.5:
                violations.append(
                    f"A07 workbench.css:{_line_no(wb_css, blk.start())} {label} font-size {fs.group(1)}px < 11.5px"
                )

    # Spec components: zero inline Chinese outside comments, zero literal tooltip `title="..."`
    wf_dir = WEB_SRC / "features" / "workflow"
    spec_files = [
        wf_dir / name
        for name in (
            "WorkflowBoard.tsx",
            "WorkflowAgent.tsx",
            "AgentSettingsPanel.tsx",
            "ProposalCard.tsx",
            "ConflictBar.tsx",
            "OperationCard.tsx",
        )
        if (wf_dir / name).is_file()
    ]
    agent_subdir = wf_dir / "agent"
    if agent_subdir.is_dir():
        spec_files.extend(sorted(agent_subdir.glob("*.tsx")))

    cjk_re = re.compile(r"[\u4e00-\u9fff]")
    literal_title_re = re.compile(r"""\btitle=\s*(?:\{\s*)?['"`]""")
    for p in spec_files:
        rel = p.relative_to(ROOT).as_posix()
        cleaned = architecture["web_cleaned"][p]
        for m in cjk_re.finditer(cleaned):
            lineno = _line_no(cleaned, m.start())
            line_text = cleaned.splitlines()[lineno - 1].strip()
            violations.append(
                f"A07 {rel}:{lineno} inline Chinese outside agentCopy.ts: {line_text[:80]}"
            )
            break
        for m in literal_title_re.finditer(cleaned):
            violations.append(
                f"A07 {rel}:{_line_no(cleaned, m.start())} forbids literal title= tooltip attribute"
            )

    assert not violations, "\n".join(violations)


# ---------------------------------------------------------------------------
# A08 — Single HF Parser Ownership
# ---------------------------------------------------------------------------
def test_a08_hf_parser_ownership(architecture):
    violations: list[str] = []

    # Backend: only draw_studio/generation/hf_links.py owns HF host/URL parsing regexes
    hf_host_pat = re.compile(r"huggingface\\?\.co|hf\\?\.co|hf-mirror\\?\.com")
    for path, nodes in architecture["py_nodes"].items():
        rel = path.relative_to(ROOT).as_posix()
        if rel in {
            "draw_studio/generation/hf_links.py",
            "draw_studio/generation/catalog.py",
            "draw_studio/generation/hub_metadata.py",
            "draw_studio/colab/model_registry.py",
        }:
            continue
        for node in nodes:
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {
                "compile", "match", "search", "fullmatch"
            }:
                for arg in node.args[:1]:
                    val = _str_const(arg)
                    if val and hf_host_pat.search(val):
                        violations.append(
                            f"A08 {rel}:{node.lineno} defines HF regex outside draw_studio/generation/hf_links.py"
                        )

    # Frontend: only web/src/lib/hfLinks.ts owns HF URL/host/repo regex parsers
    ts_hf_parser_pats = (
        re.compile(r"/[^/\n]*(?:huggingface\\\.co|hf\\\.co|hf-mirror\\\.com)[^/\n]*/"),
        re.compile(r"/\^\[A-Za-z0-9\._-\]\+\\/\[A-Za-z0-9\._-\]\+\$/"),
        re.compile(r"new Set\(\s*\[[^\]]*huggingface\.co[^\]]*\]"),
    )
    for path, cleaned in architecture["web_cleaned"].items():
        rel = path.relative_to(ROOT).as_posix()
        if rel == "web/src/lib/hfLinks.ts":
            continue
        for pat in ts_hf_parser_pats:
            for m in pat.finditer(cleaned):
                violations.append(
                    f"A08 {rel}:{_line_no(cleaned, m.start())} duplicates HF parser (use web/src/lib/hfLinks.ts)"
                )

    assert not violations, "\n".join(violations)


# ---------------------------------------------------------------------------
# A09 — Workflow & Catalog SSOT Parity
# ---------------------------------------------------------------------------
def test_a09_workflow_catalog_parity(architecture):
    from draw_studio.generation.catalog import (
        COMFY_BUILTIN_PRESETS,
        COMFY_CLIP_TYPES,
        COMFY_SAMPLERS,
        COMFY_SCHEDULERS,
        COMFY_TEMPLATES,
        DEFAULTS,
        GPUS,
        IMAGE_MODELS,
        LIMITS,
        STUDIO_BUILTIN_PRESETS,
        VIDEO_MODELS,
        VIDEO_OFFLOAD_MODES,
        VIDEO_WORKFLOWS,
    )
    from draw_studio.workflows.definitions import BUILTIN_WORKFLOWS, STEP_CATALOG
    from draw_studio.workflows.graph import (
        INFRA_CONFIG_FIELDS,
        INPUT_FIELDS,
        MULTI_PORTS,
        SOURCE_TYPES,
        TEMPLATE_FIELDS,
    )

    violations: list[str] = []
    gen_path = WEB_SRC / "mock" / "generatedCatalog.ts"
    if not gen_path.is_file():
        pytest.fail("A09 missing web/src/mock/generatedCatalog.ts")

    generated = _parse_generated_catalog(gen_path)
    expected = {
        "GENERATED_GPUS": GPUS,
        "GENERATED_IMAGE_MODELS": IMAGE_MODELS,
        "GENERATED_VIDEO_MODELS": VIDEO_MODELS,
        "GENERATED_VIDEO_WORKFLOWS": VIDEO_WORKFLOWS,
        "GENERATED_VIDEO_OFFLOAD_MODES": VIDEO_OFFLOAD_MODES,
        "GENERATED_COMFY_TEMPLATES": COMFY_TEMPLATES,
        "GENERATED_COMFY_SAMPLERS": COMFY_SAMPLERS,
        "GENERATED_COMFY_SCHEDULERS": COMFY_SCHEDULERS,
        "GENERATED_COMFY_CLIP_TYPES": COMFY_CLIP_TYPES,
        "GENERATED_COMFY_BUILTIN_PRESETS": COMFY_BUILTIN_PRESETS,
        "GENERATED_STUDIO_BUILTIN_PRESETS": STUDIO_BUILTIN_PRESETS,
        "GENERATED_LIMITS": LIMITS,
        "GENERATED_DEFAULTS": DEFAULTS,
        "GENERATED_STEP_CATALOG": STEP_CATALOG,
        "GENERATED_BUILTIN_WORKFLOWS": BUILTIN_WORKFLOWS,
        "GENERATED_INFRA_CONFIG_FIELDS": sorted(INFRA_CONFIG_FIELDS),
        "GENERATED_INPUT_FIELDS": {k: list(v) for k, v in INPUT_FIELDS.items()},
        "GENERATED_SOURCE_TYPES": {k: list(v) for k, v in SOURCE_TYPES.items()},
        "GENERATED_MULTI_PORTS": list(MULTI_PORTS),
        "GENERATED_TEMPLATE_FIELDS": {k: list(v) for k, v in TEMPLATE_FIELDS.items()},
    }
    for key, py_val in expected.items():
        if generated.get(key) != py_val:
            violations.append(f"A09 {key} in generatedCatalog.ts drifted from Python SSOT (run catalog:gen)")

    if "auto_fallback" not in INFRA_CONFIG_FIELDS:
        violations.append("A09 INFRA_CONFIG_FIELDS missing 'auto_fallback'")

    step_by_type = {item["type"]: item for item in STEP_CATALOG}
    if step_by_type["video_gen"]["default_config"].get("offload_mode") != "auto":
        violations.append("A09 video_gen.default_config['offload_mode'] must be 'auto'")
    if step_by_type["video_stitch"]["default_config"].get("clips_from") != []:
        violations.append(
            f"A09 video_stitch.default_config['clips_from'] must be [], got "
            f"{step_by_type['video_stitch']['default_config'].get('clips_from')!r}"
        )
    for item in STEP_CATALOG:
        cfg = item["default_config"]
        for field in MULTI_PORTS:
            if field in cfg and not isinstance(cfg[field], list):
                violations.append(
                    f"A09 {item['type']}.default_config[{field!r}] must be list for multi-port, got {cfg[field]!r}"
                )

    wf_graph_src = architecture["web_sources"][WEB_SRC / "features" / "workflow" / "workflowGraph.ts"]
    if "auto_fallback" not in wf_graph_src and "GENERATED_INFRA_CONFIG_FIELDS" not in wf_graph_src:
        violations.append("A09 workflowGraph.ts missing 'auto_fallback' / GENERATED_INFRA_CONFIG_FIELDS")

    mock_src = architecture["web_sources"][WEB_SRC / "mock" / "server.ts"]
    if re.search(r"clips_from\s*:\s*['\"]['\"]", mock_src):
        violations.append("A09 web/src/mock/server.ts still hardcodes scalar `clips_from: ''` default")

    assert not violations, "\n".join(violations)


# ---------------------------------------------------------------------------
# A10 — Async Event-Loop & Lock Discipline
# ---------------------------------------------------------------------------
def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _is_to_thread_call(call: ast.Call) -> bool:
    if isinstance(call.func, ast.Attribute) and call.func.attr == "to_thread":
        return True
    if isinstance(call.func, ast.Name) and call.func.id == "to_thread":
        return True
    return False


class _AsyncDisciplineVisitor(ast.NodeVisitor):
    BLOCKING_NAMES = frozenset({
        "stage_composer",
        "stage_composer_if_needed",
        "_call_ws",
        "stop_turn",
        "run_turn",
    })

    def __init__(self, rel: str, local_blocking: set[str]):
        self.rel = rel
        self.blocking = self.BLOCKING_NAMES | local_blocking
        self.in_async = False
        self.violations: list[str] = []

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        prev = self.in_async
        self.in_async = True
        for stmt in node.body:
            self.visit(stmt)
        self.in_async = prev

    def visit_FunctionDef(self, node: ast.FunctionDef):
        prev = self.in_async
        self.in_async = False
        for stmt in node.body:
            self.visit(stmt)
        self.in_async = prev

    def visit_Lambda(self, node: ast.Lambda):
        prev = self.in_async
        self.in_async = False
        self.visit(node.body)
        self.in_async = prev

    def visit_Call(self, node: ast.Call):
        if self.in_async:
            if _is_to_thread_call(node):
                if node.args and isinstance(node.args[0], ast.Call):
                    inner = _call_name(node.args[0])
                    self.violations.append(
                        f"A10 {self.rel}:{node.lineno} eager call `{inner}(...)` passed into asyncio.to_thread() "
                        "— pass the callable, not its return value"
                    )
                # Visit arguments other than the callable reference itself
                for arg in node.args[1:]:
                    self.visit(arg)
                for kw in node.keywords:
                    self.visit(kw.value)
                return
            name = _call_name(node)
            if name in self.blocking:
                self.violations.append(
                    f"A10 {self.rel}:{node.lineno} async function calls synchronous blocking `{name}()` "
                    "directly on the event loop; offload via asyncio.to_thread"
                )
        self.generic_visit(node)


def _with_lock_kind(ctx_expr: ast.AST) -> str | None:
    if isinstance(ctx_expr, ast.Call) and isinstance(ctx_expr.func, ast.Attribute):
        if ctx_expr.func.attr == "transaction":
            return "store_txn"
    if isinstance(ctx_expr, ast.Attribute) and ctx_expr.attr in {"_lock", "_work", "lock"}:
        owner = ctx_expr.value
        if isinstance(owner, ast.Attribute):
            if owner.attr == "studio":
                return "studio"
            if owner.attr == "gallery":
                return "gallery"
            if owner.attr == "store":
                return "store"
    return None


class _OperationLockVisitor(ast.NodeVisitor):
    FORBIDDEN_UNDER_LOCKS = frozenset({
        "cancel_job",
        "_ensure_frozen_inputs",
        "probe_reference_video",
        "probe_media",
        "image_thumbnail",
        "_image",
        "prefetch_lora_checks",
    })
    FORBIDDEN_UNDER_STORE_TXN = frozenset({"find_job", "_gallery_result"})

    def __init__(self, rel: str):
        self.rel = rel
        self.locks: list[str] = []
        self.violations: list[str] = []

    def visit_With(self, node: ast.With):
        added = [k for item in node.items if (k := _with_lock_kind(item.context_expr))]
        self.locks.extend(added)
        for stmt in node.body:
            self.visit(stmt)
        for _ in added:
            self.locks.pop()

    def visit_Call(self, node: ast.Call):
        if self.locks:
            name = _call_name(node)
            if name in self.FORBIDDEN_UNDER_LOCKS:
                self.violations.append(
                    f"A10 {self.rel}:{node.lineno} calls blocking `{name}()` while holding {self.locks}"
                )
            if "store_txn" in self.locks and name in self.FORBIDDEN_UNDER_STORE_TXN:
                self.violations.append(
                    f"A10 {self.rel}:{node.lineno} lock-rank inversion: calls `{name}()` inside store.transaction()"
                )
        self.generic_visit(node)


def test_a10_async_and_lock_discipline(architecture):
    violations: list[str] = []

    # 1. Event-loop blocking calls across draw_studio/ (only visit modules with `async def`)
    for path, tree in architecture["py_trees"].items():
        if "async def " not in architecture["py_sources"][path]:
            continue
        rel = path.relative_to(ROOT).as_posix()
        # Discover local sync wrapper helpers calling stage_composer / _call_ws / store.transaction
        local_blocking: set[str] = set()
        for node in architecture["py_nodes"][path]:
            if isinstance(node, ast.FunctionDef):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        cname = _call_name(sub)
                        if cname in _AsyncDisciplineVisitor.BLOCKING_NAMES or cname == "transaction":
                            local_blocking.add(node.name)
                            break
        visitor = _AsyncDisciplineVisitor(rel, local_blocking)
        visitor.visit(tree)
        violations.extend(visitor.violations)

    # 2. DshBridge runtime event-loop fail-fast guard in _call_ws and run_turn
    dsh_path = DRAW_STUDIO / "workflows" / "dsh_daemon.py"
    dsh_tree = architecture["py_trees"][dsh_path]
    loop_guard_helpers = {
        fn.name
        for fn in dsh_tree.body
        if isinstance(fn, ast.FunctionDef)
        and any(isinstance(sub, ast.Call) and _call_name(sub) == "get_running_loop" for sub in ast.walk(fn))
    }
    for node in ast.walk(dsh_tree):
        if isinstance(node, ast.ClassDef) and node.name == "DshBridge":
            methods = {m.name: m for m in node.body if isinstance(m, ast.FunctionDef)}
            for mname in ("_call_ws", "run_turn"):
                fn = methods.get(mname)
                if fn is None:
                    violations.append(f"A10 dsh_daemon.py missing DshBridge.{mname}")
                    continue
                has_loop_guard = any(
                    isinstance(sub, ast.Call)
                    and (_call_name(sub) == "get_running_loop" or _call_name(sub) in loop_guard_helpers)
                    for sub in ast.walk(fn)
                )
                if not has_loop_guard:
                    violations.append(
                        f"A10 draw_studio/workflows/dsh_daemon.py:{fn.lineno} DshBridge.{mname} "
                        "must guard against running on an asyncio event loop via asyncio.get_running_loop()"
                    )

    # 3. Operations lock discipline
    op_path = DRAW_STUDIO / "workflows" / "operation_service.py"
    op_visitor = _OperationLockVisitor(op_path.relative_to(ROOT).as_posix())
    op_visitor.visit(architecture["py_trees"][op_path])
    violations.extend(op_visitor.violations)

    assert not violations, "\n".join(violations)


# ---------------------------------------------------------------------------
# A11 — Packaging, Remote Worker Manifest, H3 v1 Removal & Doc Redlines
# ---------------------------------------------------------------------------
def test_a11_packaging_and_doc_redlines(architecture):
    import ci_scope
    from draw_studio.colab import WORKER_SCRIPT, worker_modules_for

    violations: list[str] = []

    # 1. Zero pnpm in Dockerfile, image_smoke.py, .agents/install.sh
    for rel in ("Dockerfile", ".github/scripts/image_smoke.py", ".agents/install.sh"):
        p = ROOT / rel
        text = p.read_text(encoding="utf-8")
        if rel == ".github/scripts/image_smoke.py":
            # Allow asserting pnpm is absent (`shutil.which('pnpm') is None`), forbid executing pnpm
            if re.search(r'docker\([^)]*["\']pnpm["\']', text):
                violations.append(f"A11 {rel} executes pnpm in smoke probe")
        else:
            if "pnpm" in text.lower():
                violations.append(f"A11 {rel} retains dead pnpm reference")

    # 2. Zero Node/npm/pnpm copied into Dockerfile runtime stage
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    stages = re.split(r"(?m)^FROM\s+", dockerfile)
    if len(stages) >= 3:
        runtime_stage = stages[-1]
        for line in runtime_stage.splitlines():
            if re.match(r"^\s*COPY\s+--from=web\b", line):
                if not re.search(r"/build/dist\s+\./web/dist\b", line):
                    violations.append(f"A11 Dockerfile runtime stage copies non-dist web artifact: {line.strip()}")
            if re.search(r"\b(?:node|npm|pnpm)\s+--version\b", line):
                violations.append(f"A11 Dockerfile runtime stage probes Node tooling: {line.strip()}")

    # 3. Retired H3 v1 / shadow planner absent
    for path, src in architecture["py_sources"].items():
        rel = path.relative_to(ROOT).as_posix()
        if "COLABREEL_H3_PLANNER" in src:
            violations.append(f"A11 {rel} retains retired COLABREEL_H3_PLANNER")
    for rel in ("draw_studio/colab/h3_runner.py", "draw_studio/colab/worker.py"):
        p = ROOT / rel
        if p in architecture["py_trees"]:
            for node in ast.walk(architecture["py_trees"][p]):
                if isinstance(node, ast.FunctionDef) and node.name in {"shadow", "_load_minimax_h3"}:
                    violations.append(f"A11 {rel}:{node.lineno} retains retired H3 v1/shadow function `{node.name}`")

    # 4. Remote worker module manifest + ci_scope ML_PATHS + compile() check
    manifest_paths = set(worker_modules_for(None, "diffusers")) | set(worker_modules_for(None, "comfyui"))
    expected_remote = [
        DRAW_STUDIO / "colab" / "model_registry.py",
        *sorted((DRAW_STUDIO / "colab").glob("worker_*.py")),
    ]
    for mod in expected_remote:
        rel = mod.relative_to(ROOT).as_posix()
        if mod not in manifest_paths:
            violations.append(f"A11 {rel} missing from draw_studio.colab.worker_modules_for()")
        if not ci_scope.is_ml_path(rel):
            violations.append(f"A11 {rel} missing from .github/scripts/ci_scope.py ML_PATHS")

    for script in sorted({WORKER_SCRIPT, *manifest_paths}):
        if not script.is_file():
            violations.append(f"A11 worker manifest module does not exist: {script.relative_to(ROOT)}")
            continue
        try:
            compile(script.read_text(encoding="utf-8"), str(script), "exec")
        except SyntaxError as exc:
            violations.append(f"A11 syntax error in remote script {script.relative_to(ROOT)}: {exc}")

    # 5. Zero unrelated standalone "CPA" in public docs/ and benchmarks/
    cpa_re = re.compile(r"(?<![A-Za-z0-9_])CPA(?![A-Za-z0-9_])")
    for base in (DOCS_DIR, BENCHMARKS_DIR):
        if not base.is_dir():
            continue
        for md in sorted(base.rglob("*.md")):
            text = md.read_text(encoding="utf-8")
            m = cpa_re.search(text)
            if m:
                violations.append(
                    f"A11 {md.relative_to(ROOT)}:{_line_no(text, m.start())} contains unrelated 'CPA' term"
                )

    assert not violations, "\n".join(violations)


# ---------------------------------------------------------------------------
# A12 — Module Size Budgets (Post-Decomposition Ratchet Ceilings)
# ---------------------------------------------------------------------------
def test_a12_module_size_budgets():
    budgets = {
        "draw_studio/generation/studio.py": 900,
        "draw_studio/colab/worker.py": 950,
        "draw_studio/workflows/engine.py": 750,
        "draw_studio/workflows/agent_tools.py": 650,
        "web/src/features/workflow/WorkflowAgent.tsx": 450,
        "web/src/features/workflow/Workflow.tsx": 300,
    }
    violations: list[str] = []
    for rel, max_lines in budgets.items():
        p = ROOT / rel
        if not p.is_file():
            violations.append(f"A12 missing budgeted module {rel}")
            continue
        actual = len(p.read_text(encoding="utf-8").splitlines())
        if actual > max_lines:
            violations.append(
                f"A12 {rel}: {actual} lines exceeds post-decomposition budget of {max_lines} lines"
            )
    assert not violations, "\n".join(violations)
