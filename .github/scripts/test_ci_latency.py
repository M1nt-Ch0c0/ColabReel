import unittest

from ci_latency import gate_runs, timing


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

    def test_counts_failed_retried_and_overlapping_runs_without_counting_idle_time(self):
        def attempt(run_id, number, created, start, finish, outcome):
            def stamp(minute):
                return f"2026-12-01T00:{minute:02}:00Z"
            return dict(id=run_id, run_attempt=number, created_at=stamp(created), run_started_at=stamp(start),
                        updated_at=stamp(finish), conclusion=outcome)

        records = [attempt(1, 1, 0, 1, 5, "cancelled"), attempt(2, 1, 3, 3, 7, "failure"),
                   attempt(2, 2, 3, 12, 14, "success")]
        self.assertEqual(timing(records, 2), (120, 540, 2, 3, 1, 1))
