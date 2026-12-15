"""Select CI jobs from the event type and changed paths."""
import os
import py_compile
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
    "draw_studio/colab/worker.py",
    "draw_studio/colab/qwen_image.py",
    "draw_studio/colab/model_registry.py",
    "draw_studio/colab/image_offload.py",
    "draw_studio/colab/memory_planner.py",
    "draw_studio/colab/diffusion_estimate.py",
    "draw_studio/generation/diffusion_estimate.py",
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


def is_doc_or_meta(path: str) -> bool:
    parts = PurePosixPath(path).parts
    return (
        path in META_FILES
        or (parts[:1] == ("docs",) and path.endswith(".md"))
        or parts[:1] == (".agents",)
        or parts[:2] == (".github", "rulesets")
    )


def is_browser_test(path: str) -> bool:
    p = PurePosixPath(path)
    return p.parts[:1] == ("tests",) and p.name.startswith("test_web_browser") and path.endswith(".py")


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
        if path in UPSTREAM_PATHS:
            run_core = True
        elif path == ".github/workflows/build-and-deploy.yml":
            run_image = True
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


def select_checks(event: str, base: str = "", include_browser: bool = False, ref: str = "") -> dict[str, bool]:
    is_tag = ref.startswith("refs/tags/")
    if include_browser or is_tag or event in {"workflow_call", "workflow_dispatch"}:
        return {
            "run_build": True,
            "run_core": True,
            "run_ml": True,
            "run_image": True,
            "run_browser": include_browser or is_tag,
        }

    paths = _changed_paths(event, base)
    if paths is None:
        return {"run_build": True, "run_core": True, "run_ml": True, "run_image": True, "run_browser": False}

    flags = classify_paths(paths)
    if paths and all(is_doc_or_meta(p) for p in paths):
        subprocess.run(["git", "-c", "core.whitespace=-blank-at-eol", "diff", "--check", base, "HEAD"], check=True)
    for path in paths:
        if is_browser_test(path) and Path(path).is_file():
            py_compile.compile(path, doraise=True)
    return flags


def main():
    event = os.environ.get("GITHUB_EVENT_NAME", "pull_request")
    base = os.environ.get("BASE_SHA", "")
    ref = os.environ.get("GITHUB_REF", "")
    include_browser = os.environ.get("INCLUDE_BROWSER", "").lower() == "true"
    flags = select_checks(event, base, include_browser=include_browser, ref=ref)
    summary = ", ".join(f"{k}={str(v).lower()}" for k, v in flags.items())
    print(f"Selected checks ({event}): {summary}")
    output_path = os.environ.get("GITHUB_OUTPUT")
    if output_path:
        with Path(output_path).open("a", encoding="utf-8") as output:
            for key, value in flags.items():
                print(f"{key}={str(value).lower()}", file=output)


if __name__ == "__main__":
    main()
