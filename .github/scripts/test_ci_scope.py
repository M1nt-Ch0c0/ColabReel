import subprocess
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

from ci_scope import classify_paths, is_doc_or_meta, select_checks
from run_tests import _ShardPlugin, parse_shard


class ProductScopeTests(unittest.TestCase):
    def test_docs_and_metadata_skip_all_heavy_jobs(self):
        for path in [
            "README.md",
            "CONTRIBUTING.md",
            "docs/harness/overview.md",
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

    def test_backend_changes_skip_ml_browser_and_image(self):
        self.assertEqual(
            classify_paths(["draw_studio/api/workflows.py", "tests/test_workflows.py"]),
            {"run_build": True, "run_core": True, "run_ml": False, "run_image": False, "run_browser": False},
        )

    def test_ml_and_image_paths_trigger_their_targeted_jobs(self):
        self.assertEqual(
            classify_paths(["draw_studio/colab/h3_runner.py"]),
            {"run_build": True, "run_core": True, "run_ml": True, "run_image": False, "run_browser": False},
        )
        self.assertEqual(
            classify_paths(["Dockerfile"]),
            {"run_build": False, "run_core": False, "run_ml": False, "run_image": True, "run_browser": False},
        )
        self.assertEqual(
            classify_paths(["requirements.txt"]),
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
            select_checks("workflow_call", include_browser=True),
            {"run_build": True, "run_core": True, "run_ml": True, "run_image": True, "run_browser": True},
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
