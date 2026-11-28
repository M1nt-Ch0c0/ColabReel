import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from defusedxml.common import DTDForbidden

from ci_triage import CHECKS, failure_signals, main, render_selection, repro_commands


class TriageTests(unittest.TestCase):
    def test_only_known_case_and_failure_category_leave_the_report(self):
        xml = b"""<testsuite>
          <testcase classname="tests.test_web.Example" name="test_fit[private-value]">
            <failure message="TimeoutException: private-value">trace and fixture data</failure>
          </testcase>
          <testcase classname="untrusted" name="secret"><error message="prompt text"/></testcase>
          <testcase name="passed"/>
        </testsuite>"""
        self.assertEqual(failure_signals(xml, {("test_web", "test_fit")}),
                         [("test_web::test_fit", "TimeoutException"), ("unrecognized test", "other failure")])

    def test_dtd_is_rejected(self):
        with self.assertRaises(DTDForbidden):
            failure_signals(b'<!DOCTYPE suite><suite/>', set())

    def test_model_can_only_rank_applicable_investigations(self):
        evidence = {"jobs": ["Test browser"]}
        self.assertEqual(render_selection('{"checks":["click_target"]}', evidence), "1. " + CHECKS["click_target"])
        for choice in ("image_volume", "invented command"):
            with self.assertRaises(ValueError):
                render_selection('{"checks":["' + choice + '"]}', evidence)
        self.assertEqual(repro_commands(evidence), ["python .github/scripts/run_tests.py browser"])

    def test_http_failure_enables_only_an_explicit_cpu_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            signals = Path(directory) / "signals.json"
            summary = Path(directory) / "summary.md"
            signals.write_text("{}")
            for fallback, expected in [("false", 1), ("true", 0)]:
                error = HTTPError("https://example.test", 403, "Forbidden", {},
                                  io.BytesIO(b'{"error":{"message":"sensitive", "status":"PERMISSION_DENIED"}}'))
                with patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary), "CPU_FALLBACK": fallback}), \
                     patch.object(sys, "argv", ["triage", "advise", str(signals)]), \
                     patch("ci_triage.advise", side_effect=error):
                    self.assertEqual(main(), expected)
            self.assertIn("Gemini HTTP 403 PERMISSION_DENIED", summary.read_text())
            self.assertNotIn("sensitive", summary.read_text())
