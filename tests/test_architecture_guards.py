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


def _iter_pydantic_models(ann: Any):
    origin = get_origin(ann)
    if origin is Annotated:
        args = get_args(ann)
        if args:
            yield from _iter_pydantic_models(args[0])
        return
    if origin in (Union, types.UnionType):
        for arg in get_args(ann):
            if arg is not type(None):
                yield from _iter_pydantic_models(arg)
        return
    if origin in (list, tuple, set, frozenset):
        for arg in get_args(ann):
            if arg is not Ellipsis:
                yield from _iter_pydantic_models(arg)
        return
    if isinstance(ann, type) and issubclass(ann, BaseModel):
        yield ann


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
            methods = ",".join(sorted(orig.methods or ()))
            if _is_bare_dict_annotation(ann):
                violations.append(
                    f"A01 {methods} {ctx.path} "
                    f"param={field.name!r}: bare/untyped body annotation {ann!r}"
                )
            for model_cls in _iter_pydantic_models(ann):
                extra = model_cls.model_config.get("extra")
                if extra != "forbid":
                    violations.append(
                        f"A01 {methods} {ctx.path} param={field.name!r} "
                        f"model={model_cls.__module__}.{model_cls.__name__}: "
                        f"must set ConfigDict(extra='forbid'), got extra={extra!r}"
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
                    ref = (
                        resp.get("content", {})
                        .get("application/json", {})
                        .get("schema", {})
                        .get("$ref")
                    )
                    if ref != "#/components/schemas/ErrorEnvelope":
                        violations.append(
                            f"A02 {verb.upper()} {path} {status_code}: declared error response must include "
                            f"application/json $ref ErrorEnvelope, got {ref!r}"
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
    if not tool_catalog.is_file():
        violations.append("A03 missing docs/harness/tool-catalog.md")
    else:
        cat_text = tool_catalog.read_text(encoding="utf-8")
        doc_tools = {m.group(0) for m in tool_name_re.finditer(cat_text)}
        unknown_doc = sorted(doc_tools - registered_tools)
        missing_doc = sorted(registered_tools - doc_tools)
        if unknown_doc:
            violations.append(
                f"A03 docs/harness/tool-catalog.md documents unregistered tools: {unknown_doc[:15]}"
            )
        if missing_doc:
            violations.append(
                f"A03 docs/harness/tool-catalog.md omits registered tools: {missing_doc[:15]}"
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


def _dict_sets_key_to(node: ast.AST, key: str, value: str) -> bool:
    if isinstance(node, ast.Dict):
        for k, v in zip(node.keys, node.values):
            if k is not None and _str_const(k) == key and _str_const(v) == value:
                return True
    return False


class _EnvMutationVisitor(ast.NodeVisitor):
    MUTATING_METHODS = frozenset({
        "pop",
        "popitem",
        "clear",
        "update",
        "setdefault",
        "__setitem__",
        "__delitem__",
        "__ior__",
    })
    REMOTE_POLICY_FUNCS = frozenset({"ensure_comfy_env", "_apply_hf_env_policy"})

    def __init__(self, rel: str, *, remote_worker: bool):
        self.rel = rel
        self.remote_worker = remote_worker
        self.os_aliases: set[str] = set()
        self.env_aliases: set[str] = set()
        self.putenv_aliases: set[str] = set()
        self.policy_func_stack: list[str] = []
        self.violations: list[str] = []

    def _is_env_expr(self, expr: ast.AST) -> bool:
        if isinstance(expr, ast.Name) and expr.id in self.env_aliases:
            return True
        return (
            isinstance(expr, ast.Attribute)
            and expr.attr in {"environ", "environb"}
            and isinstance(expr.value, ast.Name)
            and expr.value.id in self.os_aliases
        )

    def _visit_scope(self, node: ast.AST, *, policy_func_name: str | None = None) -> None:
        prev_os = self.os_aliases
        prev_env = self.env_aliases
        prev_put = self.putenv_aliases
        self.os_aliases = set(prev_os)
        self.env_aliases = set(prev_env)
        self.putenv_aliases = set(prev_put)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = node.args
            for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
                self.os_aliases.discard(arg.arg)
                self.env_aliases.discard(arg.arg)
                self.putenv_aliases.discard(arg.arg)
            if args.vararg:
                self.os_aliases.discard(args.vararg.arg)
                self.env_aliases.discard(args.vararg.arg)
                self.putenv_aliases.discard(args.vararg.arg)
            if args.kwarg:
                self.os_aliases.discard(args.kwarg.arg)
                self.env_aliases.discard(args.kwarg.arg)
                self.putenv_aliases.discard(args.kwarg.arg)
        if policy_func_name:
            self.policy_func_stack.append(policy_func_name)
        try:
            self.generic_visit(node)
        finally:
            if policy_func_name:
                self.policy_func_stack.pop()
            self.os_aliases = prev_os
            self.env_aliases = prev_env
            self.putenv_aliases = prev_put

    def visit_FunctionDef(self, node: ast.FunctionDef):
        policy_name = node.name if (self.remote_worker and node.name in self.REMOTE_POLICY_FUNCS) else None
        self._visit_scope(node, policy_func_name=policy_name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        self._visit_scope(node)

    def visit_ClassDef(self, node: ast.ClassDef):
        self._visit_scope(node)

    def visit_Lambda(self, node: ast.Lambda):
        self._visit_scope(node)

    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            local = alias.asname or alias.name.split(".", 1)[0]
            if alias.name == "os":
                self.os_aliases.add(local)
                self.env_aliases.discard(local)
                self.putenv_aliases.discard(local)
            else:
                self.os_aliases.discard(local)
                self.env_aliases.discard(local)
                self.putenv_aliases.discard(local)

    def visit_ImportFrom(self, node: ast.ImportFrom):
        if node.module == "os":
            for alias in node.names:
                local = alias.asname or alias.name
                if alias.name in {"environ", "environb"}:
                    self.env_aliases.add(local)
                    self.os_aliases.discard(local)
                    self.putenv_aliases.discard(local)
                elif alias.name in {"putenv", "unsetenv"}:
                    self.putenv_aliases.add(local)
                    self.os_aliases.discard(local)
                    self.env_aliases.discard(local)
        elif node.module == "requests.utils":
            for alias in node.names:
                if alias.name == "should_bypass_proxies":
                    self.violations.append(
                        f"A04 {self.rel}:{node.lineno} imports requests.utils.should_bypass_proxies "
                        "(mutates os.environ internally in requests 2.34+)"
                    )

    def _bind_name(self, name: str, value: ast.AST | None) -> None:
        if value is not None and self._is_env_expr(value):
            self.env_aliases.add(name)
            self.os_aliases.discard(name)
            self.putenv_aliases.discard(name)
        else:
            self.env_aliases.discard(name)

    def _check_policy_set(self, lineno: int, key_node: ast.AST | None, val_node: ast.AST | None) -> None:
        if (
            self.policy_func_stack
            and key_node is not None
            and val_node is not None
            and _str_const(key_node) == "HF_XET_HIGH_PERFORMANCE"
            and _str_const(val_node) == "1"
        ):
            self.violations.append(
                f"A04 {self.rel}:{lineno} {self.policy_func_stack[-1]} sets HF_XET_HIGH_PERFORMANCE='1'"
            )

    def visit_Assign(self, node: ast.Assign):
        self.visit(node.value)
        for target in node.targets:
            if isinstance(target, ast.Name):
                self._bind_name(target.id, node.value)
            elif isinstance(target, ast.Subscript) and self._is_env_expr(target.value):
                if self.remote_worker:
                    self._check_policy_set(node.lineno, target.slice, node.value)
                else:
                    self.violations.append(
                        f"A04 {self.rel}:{node.lineno} mutates process os.environ via subscript assignment"
                    )
            else:
                self.visit(target)

    def visit_AnnAssign(self, node: ast.AnnAssign):
        if node.value is not None:
            self.visit(node.value)
        target = node.target
        if isinstance(target, ast.Name):
            self._bind_name(target.id, node.value)
        elif isinstance(target, ast.Subscript) and self._is_env_expr(target.value):
            if self.remote_worker:
                self._check_policy_set(node.lineno, target.slice, node.value)
            else:
                self.violations.append(
                    f"A04 {self.rel}:{node.lineno} mutates process os.environ via annotated subscript assignment"
                )
        else:
            self.visit(target)

    def visit_AugAssign(self, node: ast.AugAssign):
        self.visit(node.value)
        target = node.target
        if isinstance(target, ast.Subscript) and self._is_env_expr(target.value):
            if self.remote_worker:
                self._check_policy_set(node.lineno, target.slice, node.value)
            else:
                self.violations.append(
                    f"A04 {self.rel}:{node.lineno} mutates process os.environ via subscript augmented assignment"
                )
        elif self._is_env_expr(target):
            if self.remote_worker:
                if self.policy_func_stack and _dict_sets_key_to(node.value, "HF_XET_HIGH_PERFORMANCE", "1"):
                    self.violations.append(
                        f"A04 {self.rel}:{node.lineno} {self.policy_func_stack[-1]} sets HF_XET_HIGH_PERFORMANCE='1'"
                    )
            else:
                self.violations.append(
                    f"A04 {self.rel}:{node.lineno} mutates process os.environ via augmented assignment"
                )
        else:
            self.visit(target)

    def visit_Delete(self, node: ast.Delete):
        if not self.remote_worker:
            for target in node.targets:
                if isinstance(target, ast.Subscript) and self._is_env_expr(target.value):
                    self.violations.append(
                        f"A04 {self.rel}:{node.lineno} deletes from process os.environ"
                    )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute):
            if self._is_env_expr(func.value) and func.attr in self.MUTATING_METHODS:
                if self.remote_worker:
                    if self.policy_func_stack:
                        if func.attr == "setdefault" and len(node.args) >= 2:
                            self._check_policy_set(node.lineno, node.args[0], node.args[1])
                        elif func.attr == "update":
                            for arg in node.args[:1]:
                                if _dict_sets_key_to(arg, "HF_XET_HIGH_PERFORMANCE", "1"):
                                    self.violations.append(
                                        f"A04 {self.rel}:{node.lineno} {self.policy_func_stack[-1]} "
                                        "sets HF_XET_HIGH_PERFORMANCE='1'"
                                    )
                            for kw in node.keywords:
                                if kw.arg == "HF_XET_HIGH_PERFORMANCE" and _str_const(kw.value) == "1":
                                    self.violations.append(
                                        f"A04 {self.rel}:{node.lineno} {self.policy_func_stack[-1]} "
                                        "sets HF_XET_HIGH_PERFORMANCE='1'"
                                    )
                else:
                    self.violations.append(
                        f"A04 {self.rel}:{node.lineno} mutates process os.environ via .{func.attr}()"
                    )
            elif (
                not self.remote_worker
                and isinstance(func.value, ast.Name)
                and func.value.id in self.os_aliases
                and func.attr in {"putenv", "unsetenv"}
            ):
                self.violations.append(
                    f"A04 {self.rel}:{node.lineno} mutates process environment via os.{func.attr}()"
                )
            elif not self.remote_worker and func.attr == "should_bypass_proxies":
                self.violations.append(
                    f"A04 {self.rel}:{node.lineno} calls should_bypass_proxies() (mutates os.environ)"
                )
        elif not self.remote_worker and isinstance(func, ast.Name) and func.id in self.putenv_aliases:
            self.violations.append(
                f"A04 {self.rel}:{node.lineno} mutates process environment via {func.id}()"
            )
        self.generic_visit(node)


def test_a04_no_process_environment_mutation(architecture):
    violations: list[str] = []
    for path, tree in architecture["py_trees"].items():
        rel = path.relative_to(ROOT).as_posix()
        visitor = _EnvMutationVisitor(rel, remote_worker=_is_remote_worker_file(rel))
        visitor.visit(tree)
        violations.extend(visitor.violations)

    assert not violations, "\n".join(violations)


# ---------------------------------------------------------------------------
# A05 — No Localized Control Flow
# ---------------------------------------------------------------------------
def test_a05_no_localized_control_flow(architecture):
    violations: list[str] = []
    py_markers = ("终止", "取消", "服务重启", "任务已取消", "图像去噪")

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


def _mask_js_strings(code_no_comments: str) -> str:
    return _JS_STRING_RE.sub(lambda m: "\n" * m.group(0).count("\n"), code_no_comments)


def test_a06_safe_rendering_and_copy(architecture):
    violations: list[str] = []
    cjk_re = re.compile(r"[\u4e00-\u9fff]")

    for path, cleaned in architecture["web_cleaned"].items():
        rel = path.relative_to(ROOT).as_posix()
        code_only = _mask_js_strings(cleaned)
        for m in re.finditer(r"\bdangerouslySetInnerHTML\b", code_only):
            violations.append(
                f"A06 {rel}:{_line_no(code_only, m.start())} forbids dangerouslySetInnerHTML"
            )

    agent_copy_path = WEB_SRC / "features" / "workflow" / "agentCopy.ts"
    agent_copy_src = architecture["web_sources"][agent_copy_path]
    banned_terms = _extract_banned_internal_terms(agent_copy_src)
    # Focus on internal-contract terms that must never leak into visible UI copy
    # (short tokens like 'pid' or 'API' are checked with word boundaries when ASCII).
    term_patterns = [
        (term, re.compile(rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])") if term.isascii() and term.isalnum() else re.compile(re.escape(term)))
        for term in banned_terms
    ]

    # Strip non-copy type/registry/banned-term definition blocks from agentCopy.ts before scanning ALL copy literals
    # (including pure-ASCII literals such as `'DSH'` or `'Harness'`).
    cleaned_copy = architecture["web_cleaned"][agent_copy_path]
    for mask_pat in (
        r"export const BANNED_PHRASES\b.*?export function findBannedTerms\b",
        r"export const STATIC_TOOLS\s*=\s*\[.*?\]\s*as const",
        r"(?m)^export type\s+[A-Za-z0-9_]+\s*=[^\n]*$",
    ):
        cleaned_copy = re.sub(
            mask_pat,
            lambda m: "\n" * m.group(0).count("\n"),
            cleaned_copy,
            flags=re.S,
        )
    for lineno, literal in _extract_ts_string_literals(cleaned_copy):
        # Remove template interpolation `${...}` before checking visible copy text
        visible = re.sub(r"\$\{[^}]*\}", "", literal)
        for term, pat in term_patterns:
            if pat.search(visible):
                violations.append(
                    f"A06 web/src/features/workflow/agentCopy.ts:{lineno} leaks banned term {term!r} in {visible!r}"
                )

    # Scan workflow feature modules (excluding agentCopy.ts) for banned internal terms in visible copy
    jsx_text_re = re.compile(r">([^<>{}\n]+)<")
    high_signal_ascii_terms = [
        (term, pat)
        for term, pat in term_patterns
        if term in {"DSH", "dsh", "Harness", "harness", "pnpm", "studio_", "NDJSON", "idempotency", "node_modules"}
    ]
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
        if path.suffix == ".tsx":
            for m in jsx_text_re.finditer(cleaned):
                text_chunk = m.group(1).strip()
                if not text_chunk:
                    continue
                for term, pat in high_signal_ascii_terms:
                    if pat.search(text_chunk):
                        violations.append(
                            f"A06 {rel}:{_line_no(cleaned, m.start(1))} JSX text leaks banned term {term!r} in {text_chunk!r}"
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
    expected_ease = (0.32, 0.72, 0.0, 1.0)
    css_ease = _parse_cubic_bezier(app_css)
    js_ease = _parse_motion_ease(motion_ts)
    if css_ease != expected_ease or js_ease != expected_ease:
        violations.append(
            f"A07 easing drift: expected {expected_ease}, got app.css --ease={css_ease}, motion.ts EASE={js_ease}"
        )

    wb_css_path = WEB_SRC / "features" / "workflow" / "workbench.css"
    wb_css = _strip_css_comments(architecture["web_sources"][wb_css_path])

    # Parse CSS declarations inside rule blocks so property names (like `white-space`) are separated from values.
    bare_color_re = re.compile(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(|\b(?:white|black)\b", flags=re.I)
    important_re = re.compile(r"!\s*important\b", flags=re.I)
    allowed_shadow_part = re.compile(
        r"^(?:none|var\(--shadow(?:-lg)?\)|inset\s+0\s+1px\s+0\s+var\(--glass-hi\)|0\s+0\s+0\s+[123]px\s+var\(--accent-soft\))$"
    )
    decl_re = re.compile(r"(?<=[{;\n])\s*([a-zA-Z_-][a-zA-Z0-9_-]*)\s*:\s*([^;{}]+)")

    for m in decl_re.finditer(wb_css):
        prop = m.group(1).strip().lower()
        val = " ".join(m.group(2).strip().split())
        lineno = _line_no(wb_css, m.start(1))
        if important_re.search(val):
            violations.append(f"A07 workbench.css:{lineno} forbids !important ({prop}: {val})")
        if bare_color_re.search(val):
            violations.append(
                f"A07 workbench.css:{lineno} bare color literal in `{prop}: {val}` (use CSS token)"
            )
        if prop == "font-size":
            px_m = re.match(r"^([0-9.]+)px$", val.lower())
            if px_m and float(px_m.group(1)) < 11.5:
                violations.append(
                    f"A07 workbench.css:{lineno} font-size `{val}` is below spec minimum 11.5px"
                )
            rem_m = re.match(r"^([0-9.]+)rem$", val.lower())
            if rem_m and float(rem_m.group(1)) * 16.0 < 11.5:
                violations.append(
                    f"A07 workbench.css:{lineno} font-size `{val}` is below spec minimum 11.5px"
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
            "workspace/StepOutput.tsx",
        )
        if (wf_dir / name).is_file()
    ]
    agent_subdir = wf_dir / "agent"
    if agent_subdir.is_dir():
        spec_files.extend(sorted(agent_subdir.glob("*.tsx")))
        spec_files.extend(sorted(agent_subdir.glob("*.ts")))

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
_RE_PATTERN_FUNCS = frozenset({
    "compile",
    "match",
    "search",
    "fullmatch",
    "sub",
    "subn",
    "split",
    "findall",
    "finditer",
})


def _resolve_str_expr(expr: ast.AST, str_bindings: dict[str, str]) -> str | None:
    direct = _str_const(expr)
    if direct is not None:
        return direct
    if isinstance(expr, ast.Name):
        return str_bindings.get(expr.id)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        left = _resolve_str_expr(expr.left, str_bindings)
        right = _resolve_str_expr(expr.right, str_bindings)
        if left is not None and right is not None:
            return left + right
    return None


def test_a08_hf_parser_ownership(architecture):
    violations: list[str] = []

    # Backend: only draw_studio/generation/hf_links.py owns HF host/URL parsing regexes
    hf_host_pat = re.compile(r"huggingface\\?\.co|hf\\?\.co|hf-mirror\\?\.com")
    for path, nodes in architecture["py_nodes"].items():
        rel = path.relative_to(ROOT).as_posix()
        if rel == "draw_studio/generation/hf_links.py":
            continue
        re_aliases: set[str] = set()
        re_fn_aliases: set[str] = set()
        str_bindings: dict[str, str] = {}
        for node in nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "re":
                        re_aliases.add(alias.asname or "re")
            elif isinstance(node, ast.ImportFrom) and node.module == "re":
                for alias in node.names:
                    if alias.name in _RE_PATTERN_FUNCS:
                        re_fn_aliases.add(alias.asname or alias.name)
            elif isinstance(node, ast.Assign):
                val = _str_const(node.value)
                if val is not None:
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            str_bindings[target.id] = val
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
                val = _str_const(node.value)
                if val is not None:
                    str_bindings[node.target.id] = val

        for node in nodes:
            if not isinstance(node, ast.Call):
                continue
            is_regex_call = False
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in _RE_PATTERN_FUNCS
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in re_aliases
            ):
                is_regex_call = True
            elif isinstance(node.func, ast.Name) and node.func.id in re_fn_aliases:
                is_regex_call = True
            if not is_regex_call:
                continue
            pat_candidates: list[ast.AST] = []
            if node.args:
                pat_candidates.append(node.args[0])
            for kw in node.keywords:
                if kw.arg == "pattern":
                    pat_candidates.append(kw.value)
            for arg in pat_candidates:
                val = _resolve_str_expr(arg, str_bindings)
                if val and hf_host_pat.search(val):
                    violations.append(
                        f"A08 {rel}:{node.lineno} defines HF regex outside draw_studio/generation/hf_links.py"
                    )

    # Frontend: only web/src/lib/hfLinks.ts owns HF URL/host/repo regex parsers
    ts_hf_parser_pats = (
        re.compile(r"/[^/\n]*(?:huggingface\\\.co|hf\\\.co|hf-mirror\\\.com)[^/\n]*/"),
        re.compile(r"new\s+RegExp\([^)\n]*(?:huggingface\\?\.co|hf\\?\.co|hf-mirror\\?\.com)"),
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
        "transaction",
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
    if isinstance(ctx_expr, ast.Call):
        cname = _call_name(ctx_expr)
        if cname == "transaction":
            return "store_txn"
        if cname == "_op_lock":
            return "op_lock"
    if isinstance(ctx_expr, ast.Attribute) and ctx_expr.attr in {"_lock", "_work", "lock", "_release_lock"}:
        owner = ctx_expr.value
        if isinstance(owner, ast.Name) and owner.id in {"studio", "self", "gallery", "store", "engine", "wf"}:
            return f"{owner.id}.{ctx_expr.attr}"
        if isinstance(owner, ast.Attribute) and owner.attr in {"studio", "gallery", "store", "engine", "workflows"}:
            return f"{owner.attr}.{ctx_expr.attr}"
    return None


def _is_thread_join_call(node: ast.Call) -> bool:
    if not isinstance(node.func, ast.Attribute) or node.func.attr != "join":
        return False
    recv = node.func.value
    # Exclude str.join(...) and os.path.join(...)
    if isinstance(recv, ast.Constant) and isinstance(recv.value, str):
        return False
    if isinstance(recv, ast.Attribute) and recv.attr == "path":
        return False
    if len(node.args) == 0 or any(kw.arg == "timeout" for kw in node.keywords):
        return True
    if len(node.args) == 1 and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, (int, float)):
        return True
    return False


def _is_store_save_call(node: ast.Call) -> bool:
    if not isinstance(node.func, ast.Attribute) or node.func.attr != "save":
        return False
    recv = node.func.value
    if isinstance(recv, ast.Name) and recv.id == "store":
        return True
    if isinstance(recv, ast.Attribute) and recv.attr == "store":
        return True
    return False


class _StateLockVisitor(ast.NodeVisitor):
    FORBIDDEN_UNDER_LOCKS = frozenset({
        "cancel_job",
        "interrupt_active",
        "_ensure_frozen_inputs",
        "_ensure_frozen_inputs_unlocked",
        "_prepare_sources_unlocked",
        "probe_reference_video",
        "probe_media",
        "image_thumbnail",
        "build_asset_thumbnail",
        "validate_upload_image",
        "probe_upload_image",
        "_image",
        "prefetch_lora_checks",
        "resolve_loras",
        "_enqueue_internal",
        "enqueue_internal",
        "on_job_finished",
        "_fire_job_finished",
        "fire_job_finished",
        "record_terminal",
        "on_forget",
        "copyfile",
        "copyfileobj",
        "write_bytes",
        "read_bytes",
        "fsync",
        "stage_bytes",
        "stage_file",
        "stage_uploaded_asset",
        "save_uploaded_asset",
        "_stage_frozen_unlocked",
    })
    FORBIDDEN_UNDER_STORE_TXN = frozenset({"find_job", "_gallery_result"})

    def __init__(
        self,
        rel: str,
        extra_forbidden: set[str] | None = None,
        allowed_in_funcs: dict[str, set[str]] | None = None,
    ):
        self.rel = rel
        self.forbidden = self.FORBIDDEN_UNDER_LOCKS | (extra_forbidden or set())
        self.allowed_in_funcs = allowed_in_funcs or {}
        self.current_func: str | None = None
        self.locks: list[str] = []
        self.violations: list[str] = []

    def visit_FunctionDef(self, node: ast.FunctionDef):
        prev_locks, prev_func = self.locks, self.current_func
        self.locks = []
        self.current_func = node.name
        for stmt in node.body:
            self.visit(stmt)
        self.locks, self.current_func = prev_locks, prev_func

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        prev_locks, prev_func = self.locks, self.current_func
        self.locks = []
        self.current_func = node.name
        for stmt in node.body:
            self.visit(stmt)
        self.locks, self.current_func = prev_locks, prev_func

    def visit_Lambda(self, node: ast.Lambda):
        prev = self.locks
        self.locks = []
        self.visit(node.body)
        self.locks = prev

    def visit_With(self, node: ast.With):
        added = [k for item in node.items if (k := _with_lock_kind(item.context_expr))]
        self.locks.extend(added)
        for stmt in node.body:
            self.visit(stmt)
        for _ in added:
            self.locks.pop()

    def visit_AsyncWith(self, node: ast.AsyncWith):
        added = [k for item in node.items if (k := _with_lock_kind(item.context_expr))]
        self.locks.extend(added)
        for stmt in node.body:
            self.visit(stmt)
        for _ in added:
            self.locks.pop()

    def visit_Call(self, node: ast.Call):
        if self.locks:
            name = _call_name(node)
            allowed = self.allowed_in_funcs.get(self.current_func or "", ())
            if name in self.forbidden and name not in allowed:
                self.violations.append(
                    f"A10 {self.rel}:{node.lineno} calls blocking/callback `{name}()` while holding {self.locks}"
                )
            elif _is_store_save_call(node):
                self.violations.append(
                    f"A10 {self.rel}:{node.lineno} calls blocking `store.save()` while holding {self.locks}"
                )
            elif _is_thread_join_call(node):
                self.violations.append(
                    f"A10 {self.rel}:{node.lineno} calls blocking `.join()` while holding {self.locks}"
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

    # 3. State lock discipline across Operations, WorkflowEngine/RunRepository, and Studio generation modules
    extra_forbidden: set[str] = set()
    for mod_path in (
        DRAW_STUDIO / "generation" / "queue_state.py",
        DRAW_STUDIO / "generation" / "job_execution.py",
        DRAW_STUDIO / "generation" / "studio.py",
    ):
        if mod_path in architecture["py_trees"]:
            for fn in architecture["py_trees"][mod_path].body:
                if isinstance(fn, ast.FunctionDef) and any(
                    isinstance(sub, ast.Call) and _call_name(sub) == "on_job_finished" for sub in ast.walk(fn)
                ):
                    extra_forbidden.add(fn.name)

    # Dynamically discover binary/upload staging helpers (calling fsync/copyfile/copyfileobj/write_bytes)
    # in run_repository.py & references.py, excluding tiny JSON metadata commits.
    metadata_commit_helpers = frozenset({
        "write_run",
        "save_definitions",
        "atomic_write_json",
        "save_refs_meta_locked",
        "save_queue_locked",
        "_save_queue_locked",
        "_atomic_link_or_copy",
    })
    for helper_path in (
        DRAW_STUDIO / "workflows" / "run_repository.py",
        DRAW_STUDIO / "generation" / "references.py",
    ):
        if helper_path in architecture["py_trees"]:
            for node in architecture["py_nodes"][helper_path]:
                if isinstance(node, ast.FunctionDef) and node.name not in metadata_commit_helpers:
                    if any(
                        isinstance(sub, ast.Call)
                        and _call_name(sub) in {"fsync", "copyfile", "copyfileobj", "write_bytes"}
                        for sub in ast.walk(node)
                    ):
                        extra_forbidden.add(node.name)

    lock_checked_paths = (
        DRAW_STUDIO / "workflows" / "operation_service.py",
        DRAW_STUDIO / "workflows" / "engine.py",
        DRAW_STUDIO / "workflows" / "run_repository.py",
        DRAW_STUDIO / "generation" / "job_execution.py",
        DRAW_STUDIO / "generation" / "queue_state.py",
        DRAW_STUDIO / "generation" / "studio.py",
        DRAW_STUDIO / "generation" / "references.py",
    )
    # Explicit read-only startup recovery & TOCTOU snapshot allowlist for read_bytes in generation modules.
    allowed_read_bytes = {
        "draw_studio/generation/queue_state.py": {"recover": {"read_bytes"}},
        "draw_studio/generation/references.py": {
            "read_last_ref_bytes": {"read_bytes"},
            "ref_blobs": {"read_bytes"},
        },
    }
    for target_path in lock_checked_paths:
        rel = target_path.relative_to(ROOT).as_posix()
        visitor = _StateLockVisitor(
            rel,
            extra_forbidden=extra_forbidden,
            allowed_in_funcs=allowed_read_bytes.get(rel),
        )
        visitor.visit(architecture["py_trees"][target_path])
        violations.extend(visitor.violations)

    # 4. Self-check: _StateLockVisitor MUST reject locked fsync, read_bytes, staging, and callback calls.
    synthetic_src = (
        "def bad(self, path, fd):\n"
        "    with self._lock:\n"
        "        os.fsync(fd)\n"
        "        path.read_bytes()\n"
        "        stage_uploaded_asset(repo, run_id, b'x', 'a.png')\n"
        "        stage_bytes(d, b'x')\n"
        "        _fire_job_finished(self, job)\n"
    )
    synthetic_visitor = _StateLockVisitor("synthetic_a10_probe.py")
    synthetic_visitor.visit(ast.parse(synthetic_src))
    if len(synthetic_visitor.violations) < 5:
        violations.append(
            f"A10 self-check failed: expected >=5 locked violations on synthetic probe, got {synthetic_visitor.violations}"
        )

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

    for required_ml_rel in ("draw_studio/colab/__init__.py", "draw_studio/generation/worker_bundle.py"):
        if not ci_scope.is_ml_path(required_ml_rel):
            violations.append(f"A11 {required_ml_rel} missing from .github/scripts/ci_scope.py ML_PATHS")

    for script in sorted({WORKER_SCRIPT, *manifest_paths}):
        rel = script.relative_to(ROOT).as_posix()
        if not ci_scope.is_ml_path(rel):
            violations.append(f"A11 {rel} missing from .github/scripts/ci_scope.py ML_PATHS")
        if not script.is_file():
            violations.append(f"A11 worker manifest module does not exist: {rel}")
            continue
        try:
            compile(script.read_text(encoding="utf-8"), str(script), "exec")
        except SyntaxError as exc:
            violations.append(f"A11 syntax error in remote script {rel}: {exc}")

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
