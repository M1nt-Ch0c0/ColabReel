"""Fast structural architecture guard suite (A01–A09, A11, A13, A14).

Pure Python AST, FastAPI route introspection (no lifespan), and static TS/CSS
scanners. Zero network, database, GPU, or browser startup.
"""
from __future__ import annotations

import ast
import json
import re
import sys
import threading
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


def _iter_pydantic_models(ann: Any, _seen: set[type[BaseModel]] | None = None):
    if _seen is None:
        _seen = set()
    origin = get_origin(ann)
    if origin is Annotated:
        args = get_args(ann)
        if args:
            yield from _iter_pydantic_models(args[0], _seen)
        return
    if origin in (Union, types.UnionType):
        for arg in get_args(ann):
            if arg is not type(None):
                yield from _iter_pydantic_models(arg, _seen)
        return
    if origin in (list, tuple, set, frozenset):
        for arg in get_args(ann):
            if arg is not Ellipsis:
                yield from _iter_pydantic_models(arg, _seen)
        return
    if origin in (dict, Mapping, MutableMapping):
        for arg in get_args(ann):
            yield from _iter_pydantic_models(arg, _seen)
        return
    if isinstance(ann, type) and issubclass(ann, BaseModel):
        if ann in _seen:
            return
        _seen.add(ann)
        yield ann
        for field_info in ann.model_fields.values():
            yield from _iter_pydantic_models(field_info.annotation, _seen)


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
def _unwrap_pydantic_prop(prop: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    if "$ref" in prop:
        prop = defs.get(prop["$ref"].rsplit("/", 1)[-1], prop)
    if "anyOf" in prop:
        non_null = [b for b in prop["anyOf"] if b.get("type") != "null"]
        if len(non_null) == 1:
            merged = dict(_unwrap_pydantic_prop(non_null[0], defs))
            for k, v in prop.items():
                if k != "anyOf":
                    merged.setdefault(k, v)
            return merged
    return prop


def _check_schema_matches_pydantic(
    label: str,
    tool_schema: dict[str, Any],
    model_cls: type[BaseModel],
    violations: list[str],
    *,
    allowed_extra: frozenset[str] = frozenset(),
    allowed_unrequired: frozenset[str] = frozenset(),
) -> None:
    model_schema = model_cls.model_json_schema()
    defs = model_schema.get("$defs", {})
    model_props = model_schema.get("properties", {})
    tool_props = tool_schema.get("properties", {})
    if missing := sorted(set(model_props) - set(tool_props)):
        violations.append(f"A03 {label}: missing properties from {model_cls.__name__}: {missing}")
    if extra := sorted(set(tool_props) - set(model_props) - set(allowed_extra)):
        violations.append(f"A03 {label}: undocumented extra properties vs {model_cls.__name__}: {extra}")
    if missing_req := sorted(set(model_schema.get("required") or ()) - set(tool_schema.get("required") or ()) - set(allowed_unrequired)):
        violations.append(f"A03 {label}: missing required fields from {model_cls.__name__}: {missing_req}")
    for name, raw_p in model_props.items():
        if name not in tool_props:
            continue
        t, p = tool_props[name], _unwrap_pydantic_prop(raw_p, defs)
        if "enum" in p and set(t.get("enum") or ()) != set(p["enum"]):
            violations.append(f"A03 {label}.{name}: enum drift tool={sorted(t.get('enum') or ())} vs pydantic={sorted(p['enum'])}")
        if "pattern" in p and t.get("pattern") != p["pattern"]:
            violations.append(f"A03 {label}.{name}: pattern drift tool={t.get('pattern')!r} vs pydantic={p['pattern']!r}")
        if "exclusiveMinimum" in p:
            gt, t_gt, t_ge = p["exclusiveMinimum"], t.get("exclusiveMinimum"), t.get("minimum")
            if not ((t_gt is not None and t_gt >= gt) or (t.get("type") == "integer" and t_ge is not None and t_ge > gt)):
                violations.append(f"A03 {label}.{name}: requires exclusiveMinimum>{gt}, got {t!r}")
        if "minimum" in p and not ((t.get("minimum") is not None and t["minimum"] >= p["minimum"]) or (t.get("exclusiveMinimum") is not None and t["exclusiveMinimum"] >= p["minimum"])):
            violations.append(f"A03 {label}.{name}: requires minimum>={p['minimum']}, got {t!r}")
        for key, op_lt in (("maximum", False), ("minLength", True), ("maxLength", False), ("minItems", True), ("maxItems", False)):
            if key in p:
                tv = t.get(key)
                if tv is None or (tv < p[key] if op_lt else tv > p[key]):
                    violations.append(f"A03 {label}.{name}: requires {key}{'>=' if op_lt else '<='}{p[key]}, got {t!r}")
        if isinstance(p.get("items"), dict):
            pi = _unwrap_pydantic_prop(p["items"], defs)
            ti = t.get("items") if isinstance(t.get("items"), dict) else {}
            if "pattern" in pi and ti.get("pattern") != pi["pattern"]:
                violations.append(f"A03 {label}.{name}[]: item pattern drift {ti.get('pattern')!r} vs {pi['pattern']!r}")
            if "enum" in pi and set(ti.get("enum") or ()) != set(pi["enum"]):
                violations.append(f"A03 {label}.{name}[]: item enum drift {sorted(ti.get('enum') or ())} vs {sorted(pi['enum'])}")


def test_a03_retired_surface_absent(architecture):
    from draw_studio.colab.memory_planner import PRECISIONS
    from draw_studio.generation.catalog import IMAGE_SIZES, STUDIO_BUILTIN_PRESETS, VIDEO_FPS, is_h3_frames_aligned
    from draw_studio.workflows.agent_tools import CATALOG, CONFIG_OPTIONS, EDIT_OPS_MAX, OP_SCHEMA, OPERATIONS, TOOLS
    from draw_studio.workflows.creative_service import GenerationSpec, JobAction, LibraryAction, MediaEdit, ReferencesAction, VideoTask
    from draw_studio.workflows.definitions import BUILTIN_WORKFLOWS, STEP_CATALOG
    from draw_studio.workflows.shot_service import RewriteInput, ShotEdit

    violations: list[str] = []
    registered_paths = {ctx.path for ctx in architecture["routes"]}
    for retired in ("/legacy", "/login", "/logout"):
        if retired in registered_paths:
            violations.append(f"A03 retired route still registered: {retired}")
    for path in sorted(registered_paths):
        if path == "/api/workflows/agent/plugins" or path.startswith("/api/workflows/agent/plugins/"):
            violations.append(f"A03 retired plugin route still registered: {path}")
        if path == "/api/llm" or path.startswith("/api/llm/"):
            violations.append(f"A03 retired legacy LLM route still registered: {path}")
    for preserved in ("/api/login", "/api/logout", "/api/colab/auth/logout", "/api/prompt", "/api/events"):
        if preserved not in registered_paths:
            violations.append(f"A03 required route missing: {preserved}")

    for retired_file in (
        DRAW_STUDIO / "legacy_ui.py",
        DRAW_STUDIO / "llm.py",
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

    impl_plan = DOCS_DIR / "harness" / "implementation-plan.md"
    if impl_plan.is_file() and "Studio.write_prompt_rich" in impl_plan.read_text(encoding="utf-8"):
        violations.append("A03 docs/harness/implementation-plan.md retains stale Studio.write_prompt_rich description")

    # Schema <-> Pydantic validator parity (never silently skip missing properties).
    _check_schema_matches_pydantic("studio_edit_media", TOOLS["studio_edit_media"][1], MediaEdit, violations)
    _check_schema_matches_pydantic("studio_references", TOOLS["studio_references"][1], ReferencesAction, violations)
    _check_schema_matches_pydantic("studio_library_actions", TOOLS["studio_library_actions"][1], LibraryAction, violations)
    _check_schema_matches_pydantic("studio_jobs", TOOLS["studio_jobs"][1], JobAction, violations)
    _check_schema_matches_pydantic(
        "studio_rewrite_prompt", TOOLS["studio_rewrite_prompt"][1], RewriteInput, violations,
        allowed_extra=frozenset({"plan_id", "run_id", "step_id", "target", "texts"}),
        allowed_unrequired=frozenset({"instruction"}),
    )
    _check_schema_matches_pydantic(
        "studio_apply_shot_edits.edits[]", TOOLS["studio_apply_shot_edits"][1]["properties"]["edits"]["items"], ShotEdit, violations,
    )
    gen_desc = TOOLS["studio_generation"][1]["properties"]["spec"].get("description", "")
    if missing_spec := sorted(f for f in GenerationSpec.model_fields if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(f)}(?![A-Za-z0-9_])", gen_desc)):
        violations.append(f"A03 studio_generation.spec.description omits GenerationSpec fields: {missing_spec}")
    if set(OP_SCHEMA["properties"]["op"]["enum"]) != set(OPERATIONS):
        violations.append("A03 OP_SCHEMA op enum drifted from OPERATIONS keys")
    if TOOLS["studio_edit_workflow"][1]["properties"]["operations"].get("maxItems") != EDIT_OPS_MAX:
        violations.append("A03 studio_edit_workflow operations.maxItems drifted from EDIT_OPS_MAX")

    # Catalog & node option projection parity (#104, #112, #114, #117).
    exposed_opts: dict[str, set[str]] = {}
    for node in CATALOG["nodes"]:
        if not node.get("name") or node.get("name") != node.get("label"):
            violations.append(f"A03 CATALOG['nodes'][{node.get('type')!r}] must expose matching 'name' and 'label'")
        for key, vals in (node.get("config_options") or {}).items():
            exposed_opts.setdefault(key, set()).update(vals)
    for key, allowed in CONFIG_OPTIONS.items():
        if exposed_opts.get(key) != set(allowed):
            violations.append(f"A03 CATALOG['nodes'] config_options[{key!r}] drifted: {sorted(exposed_opts.get(key, ()))} vs {sorted(allowed)}")

    if not any(s.get("width") == 1280 and s.get("height") == 768 for s in IMAGE_SIZES):
        violations.append("A03 IMAGE_SIZES must include 1280x768")
    if CATALOG["image"].get("size_presets") != IMAGE_SIZES:
        violations.append("A03 CATALOG['image']['size_presets'] drifted from IMAGE_SIZES")

    vcat = CATALOG["video"]
    if {item["id"] for item in vcat.get("h3_precisions", ())} != set(PRECISIONS):
        violations.append("A03 CATALOG['video']['h3_precisions'] drifted from PRECISIONS")
    if vcat.get("defaults", {}).get("h3_precision") not in set(PRECISIONS):
        violations.append("A03 CATALOG['video']['defaults'] missing valid h3_precision")
    if not set(get_args(VideoTask)) <= set(vcat.get("video_tasks", ())):
        violations.append("A03 CATALOG['video']['video_tasks'] omits GenerationSpec.video_task values")
    if vcat.get("fps") != VIDEO_FPS or any(not is_h3_frames_aligned(p.get("frames")) for p in vcat.get("frame_presets", ())):
        violations.append("A03 CATALOG['video'] fps/frame_presets misaligned")
    req_limits = {"scene_count_max", "workflow_steps_max", "video_fps", "frames_align_step", "frames_align_offset", "frames_aligned_min", "frames_aligned_max"}
    if missing_lim := sorted(req_limits - set(CATALOG["limits"])):
        violations.append(f"A03 CATALOG['limits'] missing bounds: {missing_lim}")

    for preset in STUDIO_BUILTIN_PRESETS:
        if preset.get("mode") == "video" and "num_frames" in preset and not is_h3_frames_aligned(preset["num_frames"]):
            violations.append(f"A03 STUDIO_BUILTIN_PRESETS[{preset['id']!r}] unaligned num_frames={preset['num_frames']}")
    for node in STEP_CATALOG:
        if node["type"] in ("h3_prompt", "video_gen") and not is_h3_frames_aligned(node["default_config"].get("num_frames")):
            violations.append(f"A03 STEP_CATALOG[{node['type']!r}] unaligned num_frames")
    for tpl in BUILTIN_WORKFLOWS:
        for st in tpl.get("steps", ()):
            if st.get("type") in ("h3_prompt", "video_gen") and "num_frames" in (st.get("config") or {}) and not is_h3_frames_aligned(st["config"]["num_frames"]):
                violations.append(f"A03 BUILTIN_WORKFLOWS[{tpl['id']!r}].{st['id']} unaligned num_frames")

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
    py_markers = (
        "终止",
        "取消",
        "服务重启",
        "任务已取消",
        "图像去噪",
        "已完成 ",
        "护栏1",
        "护栏2",
        "[当前界面上下文]",
        "请使用技能 ",
        "请按技能 ",
    )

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
        r"export const BANNED_PHRASES\s*=\s*\[.*?\]\s*as const",
        r"export const BANNED_PATTERNS\s*:\s*readonly RegExp\[\]\s*=\s*\[.*?\]",
        r"export const BANNED_INTERNAL_TERMS\s*=\s*\[.*?\]\s*as const",
        r"export const BANNED_IN_ANSWERS\s*=\s*\[.*?\]\s*as const",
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
    jsx_attr_re = re.compile(
        r"""\b(?:aria-label|title|placeholder|alt)\s*=\s*(?:"([^"\\]*(?:\\.[^"\\]*)*)"|'([^'\\]*(?:\\.[^'\\]*)*)'|\{\s*(?:"([^"\\]*(?:\\.[^"\\]*)*)"|'([^'\\]*(?:\\.[^'\\]*)*)'|`([^`\\]*(?:\\.[^`\\]*)*)`)\s*\})""",
        re.S,
    )
    high_signal_ascii_terms = [
        (term, pat)
        for term, pat in term_patterns
        if term in {"DSH", "dsh", "Harness", "harness", "pnpm", "studio_", "NDJSON", "idempotency", "node_modules"}
    ]
    # Lowercase 'dsh' is used as an internal wire/store origin literal (setDshStatus(..., 'dsh')),
    # while visible JSX text/attributes still ban both 'dsh' and 'DSH'.
    pure_ascii_literal_terms = [(term, pat) for term, pat in high_signal_ascii_terms if term != "dsh"]
    for path, cleaned in architecture["web_cleaned"].items():
        if path == agent_copy_path:
            continue
        rel = path.relative_to(ROOT).as_posix()
        if not rel.startswith("web/src/features/workflow/"):
            continue
        for lineno, literal in _extract_ts_string_literals(cleaned):
            visible = re.sub(r"\$\{[^}]*\}", "", literal)
            scan_patterns = term_patterns if cjk_re.search(literal) else pure_ascii_literal_terms
            for term, pat in scan_patterns:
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
            for m in jsx_attr_re.finditer(cleaned):
                attr_val = next((g for g in m.groups() if g is not None), "")
                visible = re.sub(r"\$\{[^}]*\}", "", attr_val).strip()
                if not visible:
                    continue
                for term, pat in high_signal_ascii_terms:
                    if pat.search(visible):
                        violations.append(
                            f"A06 {rel}:{_line_no(cleaned, m.start())} JSX attribute leaks banned term {term!r} in {visible!r}"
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

    # CSS hygiene: directory-default across web/src/**/*.css with frozen pre-spec legacy exemptions.
    # Any newly created stylesheet anywhere under web/src/ is automatically enforced.
    legacy_css_exemptions = frozenset({
        "web/src/styles/app.css",
        "web/src/styles/layout.css",
        "web/src/styles/shell.css",
        "web/src/features/library/library.css",
        "web/src/features/login/login.css",
        "web/src/features/settings/card-monitor.css",
        "web/src/features/studio/composer.css",
        "web/src/features/studio/stage.css",
    })
    for rel in sorted(legacy_css_exemptions):
        if not (ROOT / rel).is_file():
            violations.append(f"A07 stale CSS exemption (file removed): {rel}")

    # Parse CSS declarations inside rule blocks so property names (like `white-space`) are separated from values.
    bare_color_re = re.compile(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(|\b(?:white|black)\b", flags=re.I)
    important_re = re.compile(r"!\s*important\b", flags=re.I)
    allowed_shadow_part = re.compile(
        r"^(?:none|var\(--shadow(?:-lg)?\)|inset\s+0\s+1px\s+0\s+var\(--glass-hi\)|0\s+0\s+0\s+[123]px\s+var\(--accent-soft\))$"
    )
    decl_re = re.compile(r"(?<=[{;\n])\s*([a-zA-Z_-][a-zA-Z0-9_-]*)\s*:\s*([^;{}]+)")

    for p, raw_css in architecture["web_sources"].items():
        if p.suffix != ".css":
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel in legacy_css_exemptions:
            continue
        css_text = _strip_css_comments(raw_css)
        is_workflow_css = rel.startswith("web/src/features/workflow/")
        for m in decl_re.finditer(css_text):
            prop = m.group(1).strip().lower()
            val = " ".join(m.group(2).strip().split())
            lineno = _line_no(css_text, m.start(1))
            if important_re.search(val):
                violations.append(f"A07 {rel}:{lineno} forbids !important ({prop}: {val})")
            if bare_color_re.search(val):
                violations.append(
                    f"A07 {rel}:{lineno} bare color literal in `{prop}: {val}` (use CSS token)"
                )
            if prop == "font-size":
                px_m = re.match(r"^([0-9.]+)px$", val.lower())
                if px_m and float(px_m.group(1)) < 11.5:
                    violations.append(
                        f"A07 {rel}:{lineno} font-size `{val}` is below spec minimum 11.5px"
                    )
                rem_m = re.match(r"^([0-9.]+)rem$", val.lower())
                if rem_m and float(rem_m.group(1)) * 16.0 < 11.5:
                    violations.append(
                        f"A07 {rel}:{lineno} font-size `{val}` is below spec minimum 11.5px"
                    )
            if is_workflow_css and prop == "box-shadow":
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
                            f"A07 {rel}:{lineno} disallowed box-shadow value: `{part}`"
                        )

    # Workflow components: directory-default across web/src/features/workflow/**/*.{ts,tsx}
    # (excluding agentCopy.ts). Zero legacy exemptions remain; every file is enforced automatically.
    cjk_re = re.compile(r"[\u4e00-\u9fff]")
    literal_title_re = re.compile(r"""\btitle=\s*(?:\{\s*)?['"`]""")
    for p, cleaned in architecture["web_cleaned"].items():
        rel = p.relative_to(ROOT).as_posix()
        if not rel.startswith("web/src/features/workflow/"):
            continue
        if rel == "web/src/features/workflow/agentCopy.ts":
            continue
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
    from draw_studio.api.requests.workflows import (
        AssetInputConfig,
        H3PromptConfig,
        ImageGenConfig,
        LlmScriptConfig,
        VideoGenConfig,
        VideoStitchConfig,
        WebAssetFetchConfig,
    )
    from draw_studio.generation.catalog import (
        IMAGE_MODELS,
        IMAGE_SIZES,
        VIDEO_ALIGNED_FRAMES,
        VIDEO_FPS,
        VIDEO_FRAME_ALIGN_OFFSET,
        VIDEO_FRAME_ALIGN_STEP,
        VIDEO_FRAME_PRESETS,
        VIDEO_H3_PRECISIONS,
        VIDEO_MODELS,
        VIDEO_OFFLOAD_MODES,
        VIDEO_WORKFLOWS,
    )
    from draw_studio.workflows.definitions import STEP_CATALOG, STEP_WIRE_KEYS
    from draw_studio.workflows.graph import (
        INFRA_CONFIG_FIELDS,
        INPUT_FIELDS,
        MULTI_PORTS,
        SOURCE_TYPES,
        TEMPLATE_FIELDS,
    )
    from draw_studio.workflows.tool_schema import TOOL_META, TOOLS

    violations: list[str] = []
    if set(TOOL_META.keys()) != set(TOOLS.keys()):
        violations.append("A09 TOOL_META keys drifted from TOOLS keys")

    gen_path = WEB_SRC / "api" / "generatedCatalog.ts"
    if not gen_path.is_file():
        pytest.fail("A09 missing web/src/api/generatedCatalog.ts")

    generated = _parse_generated_catalog(gen_path)
    expected = {
        "GENERATED_STEP_CATALOG": STEP_CATALOG,
        "GENERATED_STEP_WIRE_KEYS": {k: list(v) for k, v in STEP_WIRE_KEYS.items()},
        "GENERATED_INFRA_CONFIG_FIELDS": sorted(INFRA_CONFIG_FIELDS),
        "GENERATED_INPUT_FIELDS": {k: list(v) for k, v in INPUT_FIELDS.items()},
        "GENERATED_SOURCE_TYPES": {k: list(v) for k, v in SOURCE_TYPES.items()},
        "GENERATED_MULTI_PORTS": list(MULTI_PORTS),
        "GENERATED_TEMPLATE_FIELDS": {k: list(v) for k, v in TEMPLATE_FIELDS.items()},
        "GENERATED_IMAGE_MODELS": IMAGE_MODELS,
        "GENERATED_IMAGE_SIZES": IMAGE_SIZES,
        "GENERATED_VIDEO_MODELS": VIDEO_MODELS,
        "GENERATED_VIDEO_WORKFLOWS": VIDEO_WORKFLOWS,
        "GENERATED_VIDEO_OFFLOAD_MODES": VIDEO_OFFLOAD_MODES,
        "GENERATED_VIDEO_H3_PRECISIONS": VIDEO_H3_PRECISIONS,
        "GENERATED_VIDEO_FRAME_PRESETS": VIDEO_FRAME_PRESETS,
        "GENERATED_VIDEO_FRAME_ALIGNMENT": {
            "fps": VIDEO_FPS,
            "step": VIDEO_FRAME_ALIGN_STEP,
            "offset": VIDEO_FRAME_ALIGN_OFFSET,
            "min": VIDEO_ALIGNED_FRAMES[0],
            "max": VIDEO_ALIGNED_FRAMES[-1],
            "valid_values": list(VIDEO_ALIGNED_FRAMES),
        },
    }
    for key, py_val in expected.items():
        if generated.get(key) != py_val:
            violations.append(f"A09 {key} in generatedCatalog.ts drifted from Python SSOT (run catalog:gen)")

    config_models = {
        "asset_input": AssetInputConfig,
        "llm_script": LlmScriptConfig,
        "web_asset_fetch": WebAssetFetchConfig,
        "image_gen": ImageGenConfig,
        "h3_prompt": H3PromptConfig,
        "video_gen": VideoGenConfig,
        "video_stitch": VideoStitchConfig,
    }
    for step_type, model_cls in config_models.items():
        wire_keys = set(STEP_WIRE_KEYS.get(step_type, ()))
        pydantic_keys = set(model_cls.model_fields.keys())
        if wire_keys != pydantic_keys:
            violations.append(
                f"A09 STEP_WIRE_KEYS[{step_type!r}] drifted from {model_cls.__name__}: "
                f"missing={sorted(pydantic_keys - wire_keys)}, extra={sorted(wire_keys - pydantic_keys)}"
            )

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
# A13 — Module Layer Import Boundaries
# ---------------------------------------------------------------------------
def _iter_module_imports(path: Path, tree: ast.AST) -> list[tuple[int, str, int]]:
    """Return (lineno, resolved_module, relative_level) for every import in a draw_studio module."""
    cur_pkg = list(path.relative_to(DRAW_STUDIO).parts[:-1])
    results: list[tuple[int, str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                results.append((node.lineno, alias.name, 0))
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                up = node.level - 1
                if up <= len(cur_pkg):
                    base = ["draw_studio", *cur_pkg[: len(cur_pkg) - up]]
                else:
                    base = ["draw_studio"]
                if node.module:
                    base.extend(node.module.split("."))
                    results.append((node.lineno, ".".join(base), node.level))
                else:
                    for alias in node.names:
                        if alias.name == "*":
                            results.append((node.lineno, ".".join(base), node.level))
                        else:
                            results.append((node.lineno, ".".join([*base, alias.name]), node.level))
            elif node.module == "draw_studio":
                for alias in node.names:
                    if alias.name == "*":
                        results.append((node.lineno, "draw_studio", 0))
                    else:
                        results.append((node.lineno, f"draw_studio.{alias.name}", 0))
            elif node.module:
                results.append((node.lineno, node.module, 0))
    return results


def test_a13_module_layer_boundaries(architecture):
    from draw_studio.colab import WORKER_SCRIPT, worker_modules_for

    remote_files = {
        WORKER_SCRIPT.resolve(),
        *(p.resolve() for p in worker_modules_for(None, "diffusers")),
        *(p.resolve() for p in worker_modules_for(None, "comfyui")),
    }
    remote_mod_names = {p.stem for p in remote_files}
    host_only_external = frozenset({"fastapi", "starlette", "uvicorn", "pydantic", "sqlite3"})
    leaf_root_modules = frozenset({"errors.py", "events.py", "logs.py", "media.py", "gallery.py", "proxy.py"})
    private_locks = frozenset({"_lock", "_work", "_release_lock"})

    violations: list[str] = []

    for path, tree in architecture["py_trees"].items():
        rel = path.relative_to(ROOT).as_posix()
        rel_parts = path.relative_to(DRAW_STUDIO).parts
        src_layer = rel_parts[0] if len(rel_parts) > 1 else "(root)"
        is_remote = path.resolve() in remote_files

        for lineno, mod, rel_level in _iter_module_imports(path, tree):
            top = mod.split(".", 1)[0]
            if is_remote:
                if top in host_only_external:
                    violations.append(
                        f"A13 {rel}:{lineno} remote Colab worker module imports host-only package `{mod}`"
                    )
                if rel_level >= 2 or mod == "draw_studio" or (mod.startswith("draw_studio.") and not mod.startswith("draw_studio.colab.")):
                    violations.append(
                        f"A13 {rel}:{lineno} remote Colab worker module imports non-colab host module `{mod}`"
                    )
                elif mod.startswith("draw_studio.colab."):
                    submod = mod.split(".")[2]
                    if submod not in remote_mod_names:
                        violations.append(
                            f"A13 {rel}:{lineno} remote Colab worker module imports host-only colab module `{mod}`"
                        )
                continue

            if not mod.startswith("draw_studio."):
                continue
            dst_parts = mod.split(".")
            dst_layer = dst_parts[1] if len(dst_parts) > 1 else "(root)"
            if dst_layer == "__version__":
                continue

            if src_layer == "network" and dst_layer not in {"network", "logs"}:
                violations.append(f"A13 {rel}:{lineno} network layer cannot import `{mod}`")
            elif src_layer == "colab" and dst_layer not in {"colab", "errors", "logs", "network"}:
                violations.append(f"A13 {rel}:{lineno} colab layer cannot import `{mod}`")
            elif src_layer == "generation":
                if dst_layer in {"api", "runtime", "application"}:
                    violations.append(f"A13 {rel}:{lineno} generation layer cannot import `{mod}`")
                elif dst_layer == "workflows" and mod != "draw_studio.workflows.prompt_rules":
                    violations.append(
                        f"A13 {rel}:{lineno} generation layer may only import draw_studio.workflows.prompt_rules, got `{mod}`"
                    )
            elif src_layer == "workflows":
                if dst_layer in {"runtime", "application"}:
                    violations.append(f"A13 {rel}:{lineno} workflows layer cannot import `{mod}`")
                elif dst_layer == "api" and mod != "draw_studio.api.error_models":
                    violations.append(
                        f"A13 {rel}:{lineno} workflows layer may only import draw_studio.api.error_models, got `{mod}`"
                    )
            elif src_layer == "(root)" and rel_parts[0] in leaf_root_modules:
                if dst_layer in {"api", "workflows", "generation", "colab", "runtime", "application"}:
                    violations.append(f"A13 {rel}:{lineno} leaf module cannot import higher layer `{mod}`")
            elif src_layer == "api" and dst_layer == "application":
                violations.append(f"A13 {rel}:{lineno} api layer cannot import `{mod}`")

        if src_layer == "api":
            for node in architecture["py_nodes"][path]:
                if isinstance(node, ast.Attribute) and node.attr in private_locks:
                    violations.append(
                        f"A13 {rel}:{node.lineno} api layer must not access private state lock `.{node.attr}` directly"
                    )

    assert not violations, "\n".join(violations)


# ---------------------------------------------------------------------------
# A14 — Prompt, Skills & Bridge Channel SSOT
# ---------------------------------------------------------------------------
def test_a14_prompt_and_bridge_ssot(architecture):
    from draw_studio.workflows.workbench_prompt import (
        build_context_note,
        workbench_skills_payload,
        workbench_system_prompt,
    )

    violations: list[str] = []

    # 1. workbench_skills_payload excludes colabreel-workbench and matches sorted on-demand skill dirs.
    skills_root = DRAW_STUDIO / "workflows" / "skills"
    expected_skill_dirs = sorted(
        folder.name
        for folder in skills_root.iterdir()
        if folder.is_dir() and folder.name != "colabreel-workbench" and (folder / "SKILL.md").is_file()
    )
    payload_names = [item["name"] for item in workbench_skills_payload()]
    if "colabreel-workbench" in payload_names:
        violations.append("A14 workbench_skills_payload() must exclude 'colabreel-workbench'")
    if sorted(payload_names) != expected_skill_dirs:
        violations.append(
            f"A14 workbench_skills_payload() names {sorted(payload_names)} drifted from on-demand skill dirs {expected_skill_dirs}"
        )

    # 2. Guardrails & legacy workbench skill absent from workbench_prompt.py and build_context_note() output.
    wb_path = DRAW_STUDIO / "workflows" / "workbench_prompt.py"
    wb_src = architecture["py_sources"][wb_path]
    for banned in ("护栏1", "护栏2", "与当区护栏", "legacy_workbench_skill"):
        if banned in wb_src:
            violations.append(f"A14 draw_studio/workflows/workbench_prompt.py retains retired {banned!r}")
    if "与当区护栏" in workbench_system_prompt():
        violations.append("A14 workbench_system_prompt() retains retired '与当区护栏' wording")

    stub_lock = threading.Lock()
    for ws in ("workflow", "image", "video"):
        stub_editor = types.SimpleNamespace(
            lock=stub_lock,
            workspace=ws,
            run_id=None,
            selected="",
            selected_shot="",
            editor={"workflow": {"name": "", "steps": []}},
            composer={"prompt": "test", "width": 1280, "height": 768} if ws != "workflow" else None,
            composer_patch=None,
            runtime=None,
            held_gpu_sessions=lambda: [],
        )
        note = build_context_note(stub_editor)
        for banned in ("护栏1", "护栏2"):
            if banned in note:
                violations.append(f"A14 build_context_note({ws!r}) emitted retired {banned!r}")

    # 3. workbench_prompt.py has zero private attribute accesses (e.g. ._held_gpu_sessions).
    for node in architecture["py_nodes"][wb_path]:
        if isinstance(node, ast.Attribute) and node.attr.startswith("_") and not (
            node.attr.startswith("__") and node.attr.endswith("__")
        ):
            violations.append(
                f"A14 draw_studio/workflows/workbench_prompt.py:{node.lineno} accesses private attribute `.{node.attr}`"
            )
        elif isinstance(node, ast.Constant) and node.value == "_held_gpu_sessions":
            violations.append(
                f"A14 draw_studio/workflows/workbench_prompt.py:{node.lineno} references private '_held_gpu_sessions'"
            )

    # 4. Retired wrapper stripper absent from session_sync.py.
    sync_path = DRAW_STUDIO / "workflows" / "session_sync.py"
    if "strip_studio_prompt_wrappers" in architecture["py_sources"][sync_path]:
        violations.append("A14 draw_studio/workflows/session_sync.py retains retired strip_studio_prompt_wrappers")

    # 5. Studio TurnDeadline is sole idle clock: idle_timeout_seconds absent from dsh_daemon.py.
    dsh_path = DRAW_STUDIO / "workflows" / "dsh_daemon.py"
    if "idle_timeout_seconds" in architecture["py_sources"][dsh_path]:
        violations.append("A14 draw_studio/workflows/dsh_daemon.py retains retired idle_timeout_seconds")

    # 6. prompt_rules.py imports align_h3_frames and VIDEO_FPS from generation.catalog (no inline % 17 or / 24.0).
    pr_path = DRAW_STUDIO / "workflows" / "prompt_rules.py"
    imported_catalog: set[str] = set()
    for node in architecture["py_nodes"][pr_path]:
        if isinstance(node, ast.ImportFrom) and (node.module or "").endswith("generation.catalog"):
            imported_catalog.update(alias.name for alias in node.names)
        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Mod) and isinstance(node.right, ast.Constant) and node.right.value == 17:
                violations.append(f"A14 draw_studio/workflows/prompt_rules.py:{node.lineno} hardcodes inline `% 17`")
            elif isinstance(node.op, ast.Div) and isinstance(node.right, ast.Constant) and node.right.value in (24, 24.0):
                violations.append(
                    f"A14 draw_studio/workflows/prompt_rules.py:{node.lineno} hardcodes inline `/ {node.right.value}`"
                )
    for req_name in ("align_h3_frames", "VIDEO_FPS"):
        if req_name not in imported_catalog:
            violations.append(f"A14 draw_studio/workflows/prompt_rules.py must import {req_name} from generation.catalog")

    assert not violations, "\n".join(violations)

