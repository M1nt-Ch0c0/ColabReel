import unittest

from ci_latency import gate_runs


class TimingTests(unittest.TestCase):
    def test_only_the_latest_successful_product_check_counts_once(self):
        repo = "example/studio"
        job = {"workflowName": "Product quality", "name": "PR CI", "conclusion": "SUCCESS", "completedAt": "b",
               "detailsUrl": "https://github.com/example/studio/actions/runs/2/job/22"}
        older = {**job, "completedAt": "a", "detailsUrl": "https://github.com/example/studio/actions/runs/1/job/11"}
        prs = [{"number": 3, "mergedAt": "d", "statusCheckRollup": [job, {**job, "completedAt": "c", "conclusion": "CANCELLED"}]},
               {"number": 2, "mergedAt": "b", "statusCheckRollup": [older, job, {**job, "completedAt": "d"}]},
               {"number": 1, "mergedAt": "a", "statusCheckRollup": [{**job, "workflowName": "PR policy"}]}]
        self.assertEqual(list(gate_runs(prs, repo)), [(2, "b", "2")])
