"""Select CI jobs from the event type and changed paths."""
from __future__ import annotations

import ast
import configparser
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from run_tests import ML_TESTS

ZERO_SHA = "0" * 40
META_FILES = {
    "README.md",
    "CONTRIBUTING.md",
    "AGENTS.md",
    "LICENSE",
    ".gitignore",
    ".github/pull_request_template.md",
}
ML_PATHS = {
    "requirements-ci.txt",
    "draw_studio/colab/__init__.py",
    "draw_studio/colab/worker.py",
    "draw_studio/colab/qwen_image.py",
    "draw_studio/colab/model_registry.py",
    "draw_studio/colab/image_offload.py",
    "draw_studio/colab/memory_planner.py",
    "draw_studio/colab/diffusion_estimate.py",
    "draw_studio/generation/diffusion_estimate.py",
    "draw_studio/generation/worker_bundle.py",
    *ML_TESTS,
}
ML_TEST_SET = set(ML_TESTS)
IMAGE_PATHS = {
    "Dockerfile",
    ".dockerignore",
    "docker-compose.yml",
    ".github/scripts/image_smoke.py",
}
UPSTREAM_PATHS = {
    ".github/workflows/upstream.yml",
    ".github/scripts/check_hub_models.py",
    ".github/scripts/check_upstream_api.py",
    ".github/scripts/test_upstream_api.py",
}
CI_INFRA_PATHS = {
    ".github/workflows/quality.yml",
    ".github/scripts/run_tests.py",
    ".github/scripts/ci_scope.py",
    ".github/scripts/test_ci_scope.py",
}
CONTRACT_TEST_FIXTURES = {
    "tests/harness_fixture.py",
    "tests/http_fixture.py",
}
WEB_FILES_READ_BY_CORE = {
    "web/src/features/workflow/agentCopy.ts",
}
REQUIRED_LIGHTWEIGHT_FILES = frozenset({
    "AGENTS.md",
    "README.md",
    "ruff.toml",
    "docs/harness/tool-catalog.md",
    "docs/harness/ui-motion-spec.md",
    ".agents/install.sh",
    "Dockerfile",
    ".github/scripts/image_smoke.py",
    "requirements-ci-browser.txt",
    ".github/workflows/quality.yml",
    ".github/workflows/build-and-deploy.yml",
    ".github/workflows/browser-weekly.yml",
})

_CPA_RE = re.compile(r"(?<![A-Za-z0-9_])CPA(?![A-Za-z0-9_])")
_TOOL_NAME_RE = re.compile(r"\bstudio_[a-z][a-z0-9_]*\b")
_REQ_SPEC_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*"
    r"(?:\[[A-Za-z0-9._,-]+\])?"
    r"(?:\s*(?:==|!=|<=|>=|<|>|~=|===)\s*[^\s;#]+(?:\s*,\s*(?:==|!=|<=|>=|<|>|~=|===)\s*[^\s;#]+)*)?"
    r"(?:\s*;.*)?$"
)


def is_doc_or_meta(path: str) -> bool:
    parts = PurePosixPath(path).parts
    return (
        path in META_FILES
        or (parts[:1] in {("docs",), ("benchmarks",)} and path.endswith(".md"))
        or parts[:1] == (".agents",)
        or parts[:2] == (".github", "rulesets")
    )


def is_browser_test(path: str) -> bool:
    p = PurePosixPath(path)
    return p.parts[:1] == ("tests",) and p.name.startswith("test_web_browser") and path.endswith(".py")


def is_workflow_yaml(path: str) -> bool:
    parts = PurePosixPath(path).parts
    return parts[:2] == (".github", "workflows") and path.endswith((".yml", ".yaml"))


def is_systemd_unit(path: str) -> bool:
    parts = PurePosixPath(path).parts
    return parts[:1] == ("deploy",) and path.endswith(".service")


def is_ml_path(path: str) -> bool:
    return (
        path in ML_PATHS
        or path.startswith("draw_studio/colab/h3")
        or path.startswith("draw_studio/colab/worker_")
    )


def is_image_path(path: str) -> bool:
    parts = PurePosixPath(path).parts
    return path in IMAGE_PATHS or parts[:1] == ("deploy",)


def is_ci_infra(path: str) -> bool:
    parts = PurePosixPath(path).parts
    return path in CI_INFRA_PATHS or parts[:2] == (".github", "actions")


def _registered_tools_from_schema(root: Path) -> set[str] | None:
    schema_path = root / "draw_studio" / "workflows" / "tool_schema.py"
    if not schema_path.is_file():
        return None
    tree = ast.parse(schema_path.read_text(encoding="utf-8"), filename=str(schema_path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "TOOLS" and isinstance(node.value, ast.Dict):
                    names = {
                        k.value
                        for k in node.value.keys
                        if isinstance(k, ast.Constant) and isinstance(k.value, str)
                    }
                    if names:
                        return names
    return None


def check_doc_and_packaging_redlines(paths: list[str], root: Path | None = None) -> list[str]:
    """Stdlib-only fast redline check for docs, tool-catalog parity, and packaging files."""
    base = root or Path.cwd()
    violations: list[str] = []

    for rel in paths:
        target = base / rel
        if not target.is_file():
            if rel in REQUIRED_LIGHTWEIGHT_FILES:
                violations.append(f"Required repository file was deleted or is missing: {rel}")
            continue
        parts = PurePosixPath(rel).parts
        if parts[:1] in {("docs",), ("benchmarks",)} and rel.endswith(".md"):
            text = target.read_text(encoding="utf-8")
            if _CPA_RE.search(text):
                violations.append(f"{rel} contains forbidden standalone 'CPA' term")
        if parts[:1] in {("docs",), ("draw_studio",), ("web",)} and target.suffix in {".py", ".ts", ".tsx", ".md", ".css"}:
            text = target.read_text(encoding="utf-8")
            if "studio_shot_timing" in text:
                violations.append(f"{rel} references retired ghost tool 'studio_shot_timing'")
        if rel == "docs/harness/tool-catalog.md":
            registered = _registered_tools_from_schema(base)
            if registered is not None:
                doc_tools = {m.group(0) for m in _TOOL_NAME_RE.finditer(target.read_text(encoding="utf-8"))}
                unknown = sorted(doc_tools - registered)
                missing = sorted(registered - doc_tools)
                if unknown:
                    violations.append(f"{rel} documents unregistered tools: {unknown}")
                if missing:
                    violations.append(f"{rel} omits registered tools: {missing}")
        if rel in {"Dockerfile", ".agents/install.sh"}:
            text = target.read_text(encoding="utf-8")
            if "pnpm" in text.lower():
                violations.append(f"{rel} retains dead pnpm reference")
            if rel == "Dockerfile":
                stages = re.split(r"(?m)^FROM\s+", text)
                if len(stages) >= 3:
                    for line in stages[-1].splitlines():
                        if re.match(r"^\s*COPY\s+--from=web\b", line) and not re.search(
                            r"/build/dist\s+\./web/dist\b", line
                        ):
                            violations.append(f"Dockerfile runtime stage copies non-dist web artifact: {line.strip()}")
                        if re.search(r"\b(?:node|npm|pnpm)\s+--version\b", line):
                            violations.append(f"Dockerfile runtime stage probes Node tooling: {line.strip()}")
        if rel == ".github/scripts/image_smoke.py":
            text = target.read_text(encoding="utf-8")
            if re.search(r'docker\([^)]*["\']pnpm["\']', text):
                violations.append(f"{rel} executes pnpm in smoke probe")

    return violations


def _module_exported_names(mod_path: Path) -> set[str] | None:
    tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
                elif isinstance(target, (ast.Tuple, ast.List)):
                    for elt in target.elts:
                        if isinstance(elt, ast.Name):
                            names.add(elt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add((alias.asname or alias.name).split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    return None
                names.add(alias.asname or alias.name)
    return names


def _resolve_repo_module(module: str, root: Path) -> Path | None:
    parts = module.split(".")
    if parts[0] in {"tests", "draw_studio"}:
        rel_dir = root.joinpath(*parts)
        if rel_dir.with_suffix(".py").is_file():
            return rel_dir.with_suffix(".py")
        if (rel_dir / "__init__.py").is_file():
            return rel_dir / "__init__.py"
        return None
    if len(parts) == 1:
        sibling = root / "tests" / f"{parts[0]}.py"
        if sibling.is_file():
            return sibling
    return None


def _validate_browser_test_file(path: Path, root: Path) -> list[str]:
    violations: list[str] = []
    py_compile.compile(str(path), doraise=True)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    rel = path.relative_to(root).as_posix()

    for node in tree.body:
        if not isinstance(node, ast.ImportFrom) or not node.module:
            continue
        mod = node.module
        is_repo_pkg = mod.startswith(("tests.", "draw_studio.")) or mod in {"tests", "draw_studio"}
        target = _resolve_repo_module(mod, root)
        if target is None:
            if is_repo_pkg:
                violations.append(f"{rel}:{node.lineno} imports missing local module '{mod}'")
            continue
        exported = _module_exported_names(target)
        if exported is None:
            continue
        pkg_dir = target.parent if target.name == "__init__.py" else None
        for alias in node.names:
            if alias.name == "*":
                continue
            if alias.name in exported:
                continue
            if pkg_dir is not None and (
                (pkg_dir / f"{alias.name}.py").is_file() or (pkg_dir / alias.name / "__init__.py").is_file()
            ):
                continue
            violations.append(
                f"{rel}:{node.lineno} imports missing symbol '{alias.name}' from '{mod}' ({target.relative_to(root).as_posix()})"
            )
    return violations


def _validate_requirements_file(path: Path, root: Path) -> list[str]:
    violations: list[str] = []
    rel = path.relative_to(root).as_posix()
    has_spec = False
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith(("-r ", "--requirement ")):
            ref = line.split(None, 1)[1].strip()
            ref_path = (path.parent / ref).resolve()
            if not ref_path.is_file():
                violations.append(f"{rel}:{lineno} references missing requirement file '{ref}'")
            continue
        if not _REQ_SPEC_RE.match(line):
            violations.append(f"{rel}:{lineno} invalid requirement syntax: {line!r}")
            continue
        has_spec = True
    if not has_spec:
        violations.append(f"{rel} defines no package requirements")
    return violations


def _parse_yaml_file(path: Path) -> object:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        ruby = shutil.which("ruby")
        if not ruby:
            raise RuntimeError(f"Cannot parse YAML without PyYAML or ruby: {path}")
        proc = subprocess.run(
            [ruby, "-ryaml", "-rjson", "-e", "puts JSON.generate(YAML.safe_load(File.read(ARGV[0])))", str(path)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise ValueError(proc.stderr.strip() or f"Invalid YAML in {path}")
        return json.loads(proc.stdout)
    return yaml.safe_load(text)


def _validate_yaml_and_deploy_file(rel: str, root: Path) -> list[str]:
    target = root / rel
    if not target.is_file():
        return []
    if is_workflow_yaml(rel):
        data = _parse_yaml_file(target)
        if not isinstance(data, dict):
            return [f"{rel} must parse to a YAML mapping"]
        if not any(k in data for k in ("on", True, "true")):
            return [f"{rel} missing required top-level 'on:' trigger mapping"]
        jobs = data.get("jobs")
        if not isinstance(jobs, dict) or not jobs:
            return [f"{rel} missing non-empty top-level 'jobs:' mapping"]
        errors: list[str] = []
        for job_id, job in jobs.items():
            if not isinstance(job, dict) or not ("runs-on" in job or "uses" in job):
                errors.append(f"{rel} job '{job_id}' must define 'runs-on' or 'uses'")
        return errors
    if rel == "docker-compose.yml":
        data = _parse_yaml_file(target)
        if not isinstance(data, dict) or not isinstance(data.get("services"), dict) or not data["services"]:
            return [f"{rel} must define a non-empty 'services:' mapping"]
        return []
    if is_systemd_unit(rel):
        parser = configparser.ConfigParser(strict=False, interpolation=None)
        parser.read_string(target.read_text(encoding="utf-8"))
        errors = []
        for section in ("Unit", "Service", "Install"):
            if not parser.has_section(section):
                errors.append(f"{rel} missing [{section}] section")
        if parser.has_section("Service") and not parser.get("Service", "ExecStart", fallback="").strip():
            errors.append(f"{rel} [Service] missing ExecStart")
        return errors
    return []


def validate_lightweight_inputs(paths: list[str], root: Path | None = None) -> None:
    """Run fast stdlib/YAML static checks for docs, packaging, browser tests, and deploy configs."""
    base = root or Path.cwd()
    violations = check_doc_and_packaging_redlines(paths, base)
    for rel in paths:
        target = base / rel
        if not target.is_file():
            if rel in REQUIRED_LIGHTWEIGHT_FILES:
                violations.append(f"Required repository file was deleted or is missing: {rel}")
            continue
        if is_browser_test(rel):
            violations.extend(_validate_browser_test_file(target, base))
        elif rel == "requirements-ci-browser.txt":
            violations.extend(_validate_requirements_file(target, base))
        elif is_workflow_yaml(rel) or rel == "docker-compose.yml" or is_systemd_unit(rel):
            violations.extend(_validate_yaml_and_deploy_file(rel, base))
    if violations:
        raise RuntimeError("Lightweight CI scope validation failed:\n" + "\n".join(violations))


def validate_branch_flow(base_ref: str, head_ref: str) -> list[str]:
    """Enforce branch promotion policy: main <- dev <- feature/* | fix/* (hotfix/* may target main directly)."""
    base = (base_ref or "").strip()
    head = (head_ref or "").strip()
    if not base or not head:
        return []
    if base == "main":
        if head == "dev" or (head.startswith("hotfix/") and len(head) > len("hotfix/")):
            return []
        return [
            f"Branch policy violation: PRs targeting `main` must come from `dev` or `hotfix/*`, got `{head}`."
        ]
    if base == "dev":
        if head == "main" or any(head.startswith(prefix) and len(head) > len(prefix) for prefix in ("feature/", "fix/", "hotfix/")):
            return []
        return [
            f"Branch policy violation: PRs targeting `dev` must come from `feature/*`, `fix/*`, `hotfix/*`, or `main`, got `{head}`."
        ]
    return []


def classify_paths(paths: list[str]) -> dict[str, bool]:
    if not paths:
        return {"run_build": True, "run_core": True, "run_ml": True, "run_image": True, "run_browser": False}

    run_build = False
    run_core = False
    run_ml = False
    run_image = False

    for path in paths:
        parts = PurePosixPath(path).parts
        if is_doc_or_meta(path) or is_browser_test(path) or path == "requirements-ci-browser.txt":
            continue
        if path in UPSTREAM_PATHS or path == "ruff.toml":
            run_core = True
        elif path == ".github/workflows/build-and-deploy.yml":
            run_image = True
        elif path == ".github/workflows/browser-weekly.yml":
            continue
        elif path == ".github/scripts/verify_contracts.py":
            run_build = True
        elif is_ci_infra(path):
            run_build = True
            run_core = True
            run_ml = True
            if path == ".github/workflows/quality.yml":
                run_image = True
        elif parts[:1] == ("web",):
            run_build = True
            if path in WEB_FILES_READ_BY_CORE:
                run_core = True
        elif path == "requirements-ci.txt":
            run_ml = True
        elif path == "requirements-ci-light.txt":
            run_core = True
            run_ml = True
        elif path in {"requirements.txt", "app.py"}:
            run_build = True
            run_core = True
            run_ml = True
            run_image = True
        elif is_image_path(path):
            run_image = True
        elif path in ML_TEST_SET:
            run_ml = True
        elif is_ml_path(path):
            run_build = True
            run_core = True
            run_ml = True
        elif parts[:1] == ("tests",):
            run_core = True
            if path in CONTRACT_TEST_FIXTURES:
                run_build = True
        elif parts[:1] == ("draw_studio",):
            run_build = True
            run_core = True
        else:
            run_build = True
            run_core = True

    return {
        "run_build": run_build,
        "run_core": run_core,
        "run_ml": run_ml,
        "run_image": run_image,
        "run_browser": False,
    }


def _changed_paths(event: str, base: str) -> list[str] | None:
    if not base or base == ZERO_SHA:
        return None
    if event == "pull_request":
        try:
            parent = subprocess.check_output(["git", "rev-parse", "HEAD^1"], text=True).strip()
        except subprocess.CalledProcessError:
            return None
        if parent != base:
            return None
    else:
        check = subprocess.run(["git", "cat-file", "-e", f"{base}^{{commit}}"], stderr=subprocess.DEVNULL)
        if check.returncode != 0:
            return None
    # Include both sides of renames so moving product code into docs still runs checks.
    diff = subprocess.check_output(["git", "diff", "--no-renames", "--name-only", "-z", base, "HEAD"])
    return [os.fsdecode(name) for name in diff.split(b"\0") if name]


def select_checks(
    event: str,
    base: str = "",
    include_browser: bool = False,
    ref: str = "",
    skip_image: bool = False,
    base_ref: str = "",
    head_ref: str = "",
) -> dict[str, bool]:
    if event == "pull_request":
        branch_errors = validate_branch_flow(base_ref, head_ref)
        if branch_errors:
            raise RuntimeError("\n".join(branch_errors))

    is_tag = ref.startswith("refs/tags/")
    if include_browser or is_tag or event in {"workflow_call", "workflow_dispatch"}:
        return {
            "run_build": True,
            "run_core": True,
            "run_ml": True,
            "run_image": not skip_image,
            "run_browser": include_browser or is_tag,
        }

    paths = _changed_paths(event, base)
    if paths is None:
        return {
            "run_build": True,
            "run_core": True,
            "run_ml": True,
            "run_image": not skip_image,
            "run_browser": False,
        }

    flags = classify_paths(paths)
    if skip_image:
        flags["run_image"] = False
    if paths and all(is_doc_or_meta(p) for p in paths):
        subprocess.run(["git", "-c", "core.whitespace=-blank-at-eol", "diff", "--check", base, "HEAD"], check=True)
    validate_lightweight_inputs(paths)
    return flags


def main():
    event = os.environ.get("GITHUB_EVENT_NAME", "pull_request")
    base = os.environ.get("BASE_SHA", "")
    ref = os.environ.get("GITHUB_REF", "")
    base_ref = os.environ.get("BASE_REF", "")
    head_ref = os.environ.get("HEAD_REF", "")
    include_browser = os.environ.get("INCLUDE_BROWSER", "").lower() == "true"
    skip_image = os.environ.get("SKIP_IMAGE", "").lower() == "true"
    flags = select_checks(
        event,
        base,
        include_browser=include_browser,
        ref=ref,
        skip_image=skip_image,
        base_ref=base_ref,
        head_ref=head_ref,
    )
    summary = ", ".join(f"{k}={str(v).lower()}" for k, v in flags.items())
    print(f"Selected checks ({event}): {summary}")
    output_path = os.environ.get("GITHUB_OUTPUT")
    if output_path:
        with Path(output_path).open("a", encoding="utf-8") as output:
            for key, value in flags.items():
                print(f"{key}={str(value).lower()}", file=output)


if __name__ == "__main__":
    main()
