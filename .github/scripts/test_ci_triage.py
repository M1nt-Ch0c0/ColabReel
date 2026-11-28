import unittest

from defusedxml.common import DTDForbidden

from ci_triage import failure_signals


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
