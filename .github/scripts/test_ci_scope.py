import subprocess
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

from ci_scope import documentation_only, select_checks


class ProductScopeTests(unittest.TestCase):
    def test_only_repository_guides_and_markdown_under_docs_qualify(self):
        self.assertTrue(documentation_only(["README.md", "CONTRIBUTING.md", "docs/harness/overview.md"]))
        for path in [".github/workflows/quality.yml", "docs/media/workbench.webp", "app.py",
                     "draw_studio/workflows/prompts/change.md", "requirements-ci.txt"]:
            with self.subTest(path=path):
                self.assertFalse(documentation_only(["docs/guide.md", path]))
        self.assertFalse(documentation_only([]))

    def test_classifies_the_tested_diff_and_both_sides_of_renames(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            def git(*args):
                return subprocess.check_output(["git", "-c", "user.name=Fixture", "-c", "user.email=ci@example.org",
                                                *args], text=True).strip()

            git("init", "-q")
            Path("app.py").write_text("print(1)\n")
            git("add", ".")
            git("commit", "-qm", "base")
            base = git("rev-parse", "HEAD")
            Path("docs").mkdir()
            Path("docs/a guide.md").write_text("A guide\n")
            git("add", ".")
            git("commit", "-qm", "guide")
            self.assertEqual(select_checks(base), "docs")
            self.assertEqual(select_checks("other-base"), "full")
            base = git("rev-parse", "HEAD")
            git("mv", "app.py", "docs/example.md")
            git("commit", "-qm", "move source")
            self.assertEqual(select_checks(base), "full")
