import ast
import subprocess
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

from ci_scope import (
    ML_PATHS,
    check_doc_and_packaging_redlines,
    classify_paths,
    is_doc_or_meta,
    is_ml_path,
    select_checks,
    validate_lightweight_inputs,
)
from run_tests import ML_TESTS, ROOT, _ShardPlugin, parse_shard, suite_selection
from verify_contracts import parse_html_assets, verify_mock_bundle_html


class ProductScopeTests(unittest.TestCase):
    def test_docs_and_metadata_skip_all_heavy_jobs(self):
        for path in [
            "README.md",
            "CONTRIBUTING.md",
            "AGENTS.md",
            "docs/harness/overview.md",
            "benchmarks/h3/README.md",
            "benchmarks/h3/results/v2-adaptive/README.md",
            ".agents/install.sh",
            ".github/pull_request_template.md",
            ".github/rulesets/main-pr-policy.json",
        ]:
            with self.subTest(path=path):
                self.assertTrue(is_doc_or_meta(path))
                self.assertEqual(
                    classify_paths([path]),
                    {"run_build": False, "run_core": False, "run_ml": False, "run_image": False, "run_browser": False},
                )
        # Executable benchmark scripts/evidence still run build + core.
        self.assertFalse(is_doc_or_meta("benchmarks/h3/calibrate.py"))
        self.assertEqual(
            classify_paths(["benchmarks/h3/calibrate.py"]),
            {"run_build": True, "run_core": True, "run_ml": False, "run_image": False, "run_browser": False},
        )

    def test_frontend_only_runs_build_without_core_ml_or_image(self):
        self.assertEqual(
            classify_paths(["web/src/App.tsx", "web/src/features/workflow/workbench.css"]),
            {"run_build": True, "run_core": False, "run_ml": False, "run_image": False, "run_browser": False},
        )
        # agentCopy.ts is asserted by tests/test_harness_tools.py
        self.assertEqual(
            classify_paths(["web/src/features/workflow/agentCopy.ts"]),
            {"run_build": True, "run_core": True, "run_ml": False, "run_image": False, "run_browser": False},
        )

    def test_core_tests_and_non_torch_h3_tests_run_core_only(self):
        for path in [
            "tests/test_workflows.py",
            "tests/test_web_api.py",
            "tests/test_architecture_guards.py",
            "tests/test_h3_calibration.py",
            "tests/test_h3_search.py",
        ]:
            with self.subTest(path=path):
                self.assertFalse(is_ml_path(path))
                self.assertEqual(
                    classify_paths([path]),
                    {"run_build": False, "run_core": True, "run_ml": False, "run_image": False, "run_browser": False},
                )

    def test_contract_fixtures_run_build_and_core(self):
        for path in ["tests/harness_fixture.py", "tests/http_fixture.py"]:
            with self.subTest(path=path):
                self.assertEqual(
                    classify_paths([path]),
                    {"run_build": True, "run_core": True, "run_ml": False, "run_image": False, "run_browser": False},
                )

    def test_backend_changes_skip_ml_browser_and_image(self):
        self.assertEqual(
            classify_paths(["draw_studio/api/workflows.py", "tests/test_workflows.py"]),
            {"run_build": True, "run_core": True, "run_ml": False, "run_image": False, "run_browser": False},
        )

    def test_ml_production_paths_and_dedicated_ml_tests(self):
        for path in [
            "draw_studio/colab/__init__.py",
            "draw_studio/colab/worker.py",
            "draw_studio/colab/worker_loras.py",
            "draw_studio/colab/worker_comfy.py",
            "draw_studio/colab/qwen_image.py",
            "draw_studio/colab/model_registry.py",
            "draw_studio/colab/h3_runner.py",
            "draw_studio/colab/image_offload.py",
            "draw_studio/colab/memory_planner.py",
            "draw_studio/colab/diffusion_estimate.py",
            "draw_studio/generation/diffusion_estimate.py",
            "draw_studio/generation/worker_bundle.py",
        ]:
            with self.subTest(path=path):
                self.assertTrue(is_ml_path(path))
                self.assertEqual(
                    classify_paths([path]),
                    {"run_build": True, "run_core": True, "run_ml": True, "run_image": False, "run_browser": False},
                )

        self.assertTrue(set(ML_TESTS).issubset(ML_PATHS))
        for path in ML_TESTS:
            with self.subTest(path=path):
                self.assertEqual(
                    classify_paths([path]),
                    {"run_build": False, "run_core": False, "run_ml": True, "run_image": False, "run_browser": False},
                )

    def test_requirements_and_image_paths_trigger_targeted_jobs(self):
        self.assertEqual(
            classify_paths(["Dockerfile"]),
            {"run_build": False, "run_core": False, "run_ml": False, "run_image": True, "run_browser": False},
        )
        self.assertEqual(
            classify_paths([".dockerignore", "deploy/service.yml"]),
            {"run_build": False, "run_core": False, "run_ml": False, "run_image": True, "run_browser": False},
        )
        self.assertEqual(
            classify_paths(["requirements-ci-light.txt"]),
            {"run_build": False, "run_core": True, "run_ml": True, "run_image": False, "run_browser": False},
        )
        self.assertEqual(
            classify_paths(["requirements-ci.txt"]),
            {"run_build": False, "run_core": False, "run_ml": True, "run_image": False, "run_browser": False},
        )
        self.assertEqual(
            classify_paths(["requirements-ci-browser.txt"]),
            {"run_build": False, "run_core": False, "run_ml": False, "run_image": False, "run_browser": False},
        )
        for full in ["requirements.txt", "app.py", ".github/workflows/quality.yml"]:
            with self.subTest(path=full):
                self.assertEqual(
                    classify_paths([full]),
                    {"run_build": True, "run_core": True, "run_ml": True, "run_image": True, "run_browser": False},
                )

    def test_mixed_changes_and_empty_paths(self):
        self.assertEqual(
            classify_paths(["tests/test_workflows.py", "Dockerfile"]),
            {"run_build": False, "run_core": True, "run_ml": False, "run_image": True, "run_browser": False},
        )
        self.assertEqual(
            classify_paths(["web/src/App.tsx", "tests/test_h3_adaptive.py"]),
            {"run_build": True, "run_core": False, "run_ml": True, "run_image": False, "run_browser": False},
        )
        self.assertEqual(
            classify_paths([]),
            {"run_build": True, "run_core": True, "run_ml": True, "run_image": True, "run_browser": False},
        )

    def test_browser_test_only_never_runs_browser_on_pr(self):
        self.assertEqual(
            classify_paths(["tests/test_web_browser_graph.py"]),
            {"run_build": False, "run_core": False, "run_ml": False, "run_image": False, "run_browser": False},
        )

    def test_release_workflow_call_enables_browser_only_when_requested(self):
        # Reusable workflow called from build-and-deploy on tag push sees event="push" + include_browser=True
        self.assertEqual(
            select_checks("push", include_browser=True, ref="refs/tags/v0.11.0"),
            {"run_build": True, "run_core": True, "run_ml": True, "run_image": True, "run_browser": True},
        )
        self.assertEqual(
            select_checks("push", include_browser=False, ref="refs/tags/v0.11.0"),
            {"run_build": True, "run_core": True, "run_ml": True, "run_image": True, "run_browser": True},
        )
        self.assertEqual(
            select_checks("workflow_call", include_browser=True),
            {"run_build": True, "run_core": True, "run_ml": True, "run_image": True, "run_browser": True},
        )
        self.assertEqual(
            select_checks("workflow_call", include_browser=True, skip_image=True),
            {"run_build": True, "run_core": True, "run_ml": True, "run_image": False, "run_browser": True},
        )
        self.assertEqual(
            select_checks("push", include_browser=True, ref="refs/tags/v0.11.0", skip_image=True),
            {"run_build": True, "run_core": True, "run_ml": True, "run_image": False, "run_browser": True},
        )
        self.assertEqual(
            select_checks("workflow_dispatch", include_browser=False),
            {"run_build": True, "run_core": True, "run_ml": True, "run_image": True, "run_browser": False},
        )

    def test_git_diff_and_renames_and_browser_syntax_check(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            def git(*args):
                return subprocess.check_output(
                    ["git", "-c", "user.name=Fixture", "-c", "user.email=ci@example.org", *args],
                    text=True,
                ).strip()

            git("init", "-q")
            Path("app.py").write_text("print(1)\n")
            git("add", ".")
            git("commit", "-qm", "base")
            base = git("rev-parse", "HEAD")

            Path("docs").mkdir()
            Path("docs/guide.md").write_text("Guide\n")
            git("add", ".")
            git("commit", "-qm", "docs")
            self.assertEqual(
                select_checks("pull_request", base),
                {"run_build": False, "run_core": False, "run_ml": False, "run_image": False, "run_browser": False},
            )
            # Mismatched base parent falls back safely to full non-browser checks.
            self.assertEqual(
                select_checks("pull_request", "other-base"),
                {"run_build": True, "run_core": True, "run_ml": True, "run_image": True, "run_browser": False},
            )

            base = git("rev-parse", "HEAD")
            git("mv", "app.py", "docs/example.md")
            git("commit", "-qm", "move source")
            flags = select_checks("pull_request", base)
            self.assertTrue(flags["run_build"] and flags["run_core"] and flags["run_image"])
            self.assertFalse(flags["run_browser"])

            base = git("rev-parse", "HEAD")
            Path("docs/example.md").unlink()
            git("add", "-A")
            git("commit", "-qm", "delete doc")
            self.assertEqual(
                select_checks("pull_request", base),
                {"run_build": False, "run_core": False, "run_ml": False, "run_image": False, "run_browser": False},
            )

            base = git("rev-parse", "HEAD")
            Path("tests").mkdir()
            Path("tests/test_web_browser_bad.py").write_text("def broken(:\n")
            git("add", ".")
            git("commit", "-qm", "bad browser test")
            with self.assertRaises(Exception):
                select_checks("pull_request", base)

    def test_shard_parsing_and_deterministic_partition(self):
        self.assertEqual(parse_shard("2/4"), (2, 4))
        self.assertIsNone(parse_shard(None))
        for bad in ("0/4", "5/4", "1/0", "abc"):
            with self.subTest(bad=bad), self.assertRaises(Exception):
                parse_shard(bad)

        class _Item:
            def __init__(self, nodeid):
                self.nodeid = nodeid

        class _Hook:
            def __init__(self):
                self.deselected = []

            def pytest_deselected(self, items):
                self.deselected.extend(items)

        class _Cfg:
            def __init__(self):
                self.hook = _Hook()

        nodeids = [f"tests/test_a.py::t{i}" for i in range(10)]
        seen = []
        for idx in range(1, 5):
            items = [_Item(nid) for nid in reversed(nodeids)]
            cfg = _Cfg()
            _ShardPlugin(idx, 4).pytest_collection_modifyitems(cfg, items)
            seen.extend(item.nodeid for item in items)
            self.assertEqual(len(items) + len(cfg.hook.deselected), len(nodeids))
        self.assertEqual(sorted(seen), sorted(nodeids))

    def test_core_suite_excludes_all_torch_and_selenium_tests(self):
        self.assertIn("tests/test_worker_bundle.py", ML_TESTS)
        selection = suite_selection("core")
        for ml_test in ML_TESTS:
            self.assertIn(f"--ignore={ml_test}", selection)

        heavy_pkgs = {"torch", "safetensors", "selenium"}
        ml_set = set(ML_TESTS)
        for test_file in sorted((ROOT / "tests").glob("test_*.py")):
            rel = test_file.relative_to(ROOT).as_posix()
            if rel in ml_set or test_file.name.startswith("test_web_browser"):
                continue
            tree = ast.parse(test_file.read_text(encoding="utf-8"), filename=str(test_file))
            imported: list[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".", 1)[0] in heavy_pkgs:
                            imported.append(alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.split(".", 1)[0] in heavy_pkgs:
                        imported.append(node.module)
            with self.subTest(test=rel):
                self.assertEqual(imported, [], f"Core test {rel} must not import ML/browser packages")

    def test_lightweight_doc_packaging_and_deploy_validations_pass_on_repo(self):
        repo_paths = [
            "Dockerfile",
            "docker-compose.yml",
            "deploy/colab-playground.service",
            "requirements-ci-browser.txt",
            ".agents/install.sh",
            ".github/scripts/image_smoke.py",
            ".github/workflows/quality.yml",
            ".github/workflows/build-and-deploy.yml",
            "docs/harness/tool-catalog.md",
            "docs/harness/overview.md",
            "benchmarks/h3/README.md",
            *(p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "tests").glob("test_web_browser*.py"))),
        ]
        validate_lightweight_inputs(repo_paths, root=ROOT)

    def test_lightweight_validators_reject_regressions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs" / "harness").mkdir(parents=True)
            (root / "draw_studio" / "workflows").mkdir(parents=True)
            (root / "tests").mkdir()
            (root / "deploy").mkdir()
            (root / ".github" / "workflows").mkdir(parents=True)

            # 1. Standalone CPA in docs/benchmarks
            (root / "docs" / "note.md").write_text("Deploy to CPA now\n", encoding="utf-8")
            self.assertTrue(check_doc_and_packaging_redlines(["docs/note.md"], root=root))

            # 2. Ghost tool in docs
            (root / "docs" / "ghost.md").write_text("Use studio_shot_timing\n", encoding="utf-8")
            self.assertTrue(check_doc_and_packaging_redlines(["docs/ghost.md"], root=root))

            # 3. Tool catalog drift (missing tool or unknown tool)
            (root / "draw_studio" / "workflows" / "tool_schema.py").write_text(
                'TOOLS = {"studio_alpha": (), "studio_beta": ()}\n', encoding="utf-8"
            )
            (root / "docs" / "harness" / "tool-catalog.md").write_text("`studio_alpha`\n", encoding="utf-8")
            errs = check_doc_and_packaging_redlines(["docs/harness/tool-catalog.md"], root=root)
            self.assertTrue(any("omits registered tools" in e for e in errs))

            # 4. Dead pnpm in Dockerfile
            (root / "Dockerfile").write_text("FROM python:3.13\nRUN pnpm install\n", encoding="utf-8")
            self.assertTrue(check_doc_and_packaging_redlines(["Dockerfile"], root=root))

            # 5. Missing imported symbol in browser test
            (root / "tests" / "http_fixture.py").write_text("def png(): pass\n", encoding="utf-8")
            (root / "tests" / "test_web_browser_bad_import.py").write_text(
                "from tests.http_fixture import nonexistent_helper\n", encoding="utf-8"
            )
            with self.assertRaises(RuntimeError):
                validate_lightweight_inputs(["tests/test_web_browser_bad_import.py"], root=root)

            # 6. Broken requirements-ci-browser.txt referencing missing file
            (root / "requirements-ci-browser.txt").write_text("-r missing.txt\nselenium==4.54.0\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                validate_lightweight_inputs(["requirements-ci-browser.txt"], root=root)

            # 7. Broken workflow YAML & systemd unit
            (root / ".github" / "workflows" / "bad.yml").write_text("name: broken\njobs: {}\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                validate_lightweight_inputs([".github/workflows/bad.yml"], root=root)
            (root / "deploy" / "bad.service").write_text("[Unit]\nDescription=x\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                validate_lightweight_inputs(["deploy/bad.service"], root=root)

    def test_verify_mock_bundle_html_rejects_broken_singlefile_variants(self):
        valid = (
            '<!doctype html><html><head><script>theme()</script></head>'
            '<body><div id="root"></div><script type="module">console.log("app")</script></body></html>'
        )
        verify_mock_bundle_html(valid)
        assets = parse_html_assets(
            '<div id="root"></div><script src="/assets/a.js"></script>'
            '<link rel="stylesheet" href="assets/b.css">'
            '<link rel="modulepreload" href="./assets/c.js">'
        )
        self.assertEqual(assets.external_scripts, ["/assets/a.js"])
        self.assertEqual(assets.stylesheet_links, ["assets/b.css"])
        self.assertEqual(assets.modulepreload_links, ["./assets/c.js"])

        for bad in (
            '<div id="root"></div><script src="/assets/missing.js"></script>',
            '<div id="root"></div><script type="module">1</script><link rel="stylesheet" href="/assets/x.css">',
            '<div id="root"></div><script type="module">1</script><link rel="modulepreload" href="assets/c.js">',
            '<div id="root"></div><script>themeOnly()</script>',
            '<div id="root"></div><script type="application/json">{}</script>',
            '<script type="module">console.log(1)</script>',
        ):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                verify_mock_bundle_html(bad)

    def test_w2a_p1_20_deleting_required_docs_fails_lightweight_validation(self):
        """W2A-P1-20: Deleting required docs (tool-catalog.md, AGENTS.md) fails lightweight validation instead of 0-job pass."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Direct deletion probe without file on disk.
            for req in ("docs/harness/tool-catalog.md", "AGENTS.md", "README.md", "Dockerfile"):
                with self.subTest(req=req):
                    errs = check_doc_and_packaging_redlines([req], root=root)
                    self.assertTrue(any("deleted or is missing" in e and req in e for e in errs), errs)
                    with self.assertRaises(RuntimeError):
                        validate_lightweight_inputs([req], root=root)

        # End-to-end git diff deletion of docs/harness/tool-catalog.md via select_checks().
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            def git(*args):
                return subprocess.check_output(
                    ["git", "-c", "user.name=Fixture", "-c", "user.email=ci@example.org", *args],
                    text=True,
                ).strip()

            git("init", "-q")
            (Path("docs") / "harness").mkdir(parents=True)
            (Path("docs") / "harness" / "tool-catalog.md").write_text("`studio_read_workflow`\n", encoding="utf-8")
            git("add", ".")
            git("commit", "-qm", "base")
            base = git("rev-parse", "HEAD")

            (Path("docs") / "harness" / "tool-catalog.md").unlink()
            git("add", "-A")
            git("commit", "-qm", "delete required catalog")
            with self.assertRaises(RuntimeError):
                select_checks("pull_request", base)

    def test_w2a_p2_04_release_candidate_image_tags_are_unique_across_run_ids(self):
        """W2A-P2-04: Two release runs on the same tag, commit, and attempt 1 produce distinct candidate image tags."""
        import os
        from ci_scope import _parse_yaml_file

        workflow = _parse_yaml_file(ROOT / ".github" / "workflows" / "build-and-deploy.yml")
        steps = workflow["jobs"]["build-and-deploy"]["steps"]
        meta_step = next(s for s in steps if s.get("id") == "meta")
        script = meta_step["run"]

        def run_meta(run_id: str, attempt: str = "1", ref: str = "refs/tags/v0.11.0") -> dict[str, str]:
            with tempfile.NamedTemporaryFile(mode="w+", encoding="utf-8") as out_file:
                env = {
                    **os.environ,
                    "GITHUB_REF": ref,
                    "GITHUB_RUN_ID": run_id,
                    "GITHUB_RUN_ATTEMPT": attempt,
                    "IMAGE_REPO": "us-docker.pkg.dev/demo/repo/colabreel",
                    "GITHUB_OUTPUT": out_file.name,
                }
                proc = subprocess.run(["bash", "-euo", "pipefail", "-c", script], cwd=ROOT, env=env, capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                out_file.seek(0)
                return dict(line.strip().split("=", 1) for line in out_file if "=" in line)

        first = run_meta("100001", "1")
        second = run_meta("100002", "1")
        rerun = run_meta("100001", "2")
        self.assertEqual(first["version"], "v0.11.0")
        self.assertEqual(second["version"], "v0.11.0")
        self.assertNotEqual(first["tag"], second["tag"])
        self.assertNotEqual(first["tag"], rerun["tag"])
        self.assertNotEqual(first["full_image"], second["full_image"])
        self.assertIn("100001", first["tag"])
        self.assertIn("100002", second["tag"])

    def test_branch_flow_policy_enforces_main_dev_and_hotfix_rules(self):
        from ci_scope import validate_branch_flow

        # Allowed promotions into main: dev and hotfix/*
        self.assertEqual(validate_branch_flow("main", "dev"), [])
        self.assertEqual(validate_branch_flow("main", "hotfix/urgent-crash"), [])
        # Disallowed direct merges into main
        for bad_head in ("feature/new-ui", "fix/minor-typo", "chore/cleanup", "hotfix/"):
            with self.subTest(base="main", head=bad_head):
                self.assertTrue(validate_branch_flow("main", bad_head))
                with self.assertRaises(RuntimeError):
                    select_checks("pull_request", base_ref="main", head_ref=bad_head)

        # Allowed branches into dev: feature/*, fix/*, hotfix/*, main (back-merge)
        for ok_head in ("feature/new-ui", "fix/minor-typo", "hotfix/urgent-crash", "main"):
            with self.subTest(base="dev", head=ok_head):
                self.assertEqual(validate_branch_flow("dev", ok_head), [])
        # Disallowed branches into dev
        for bad_head in ("chore/cleanup", "random-branch", "feature/", "fix/"):
            with self.subTest(base="dev", head=bad_head):
                self.assertTrue(validate_branch_flow("dev", bad_head))
                with self.assertRaises(RuntimeError):
                    select_checks("pull_request", base_ref="dev", head_ref=bad_head)

        # Stacked PRs targeting non-protected working branches are unrestricted
        self.assertEqual(validate_branch_flow("feature/parent", "feature/child"), [])

    def test_ruff_config_and_weekly_browser_workflow_scope(self):
        from ci_scope import _parse_yaml_file

        self.assertEqual(
            classify_paths(["ruff.toml"]),
            {"run_build": False, "run_core": True, "run_ml": False, "run_image": False, "run_browser": False},
        )
        self.assertEqual(
            classify_paths([".github/workflows/browser-weekly.yml"]),
            {"run_build": False, "run_core": False, "run_ml": False, "run_image": False, "run_browser": False},
        )
        validate_lightweight_inputs([".github/workflows/browser-weekly.yml"], root=ROOT)

        release_wf = _parse_yaml_file(ROOT / ".github" / "workflows" / "build-and-deploy.yml")
        self.assertIn("verify-tag", release_wf["jobs"])
        self.assertEqual(release_wf["jobs"]["test"]["needs"], "verify-tag")
        self.assertEqual(release_wf["jobs"]["build-and-deploy"]["needs"], ["verify-tag", "test"])
