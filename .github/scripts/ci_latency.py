"""Sample one successful product gate per merged PR using GitHub's run timestamps."""
import json
import math
import os
import re
import statistics
import subprocess
from datetime import datetime

LIMIT = 20
TARGET_SECONDS = 8 * 60


def gh(*args, allow_missing=False):
    result = subprocess.run(["gh", *args], text=True, capture_output=True, timeout=45)
    if result.returncode:
        if allow_missing and "HTTP 404" in result.stderr:
            return None  # GitHub may have expired older run data.
        raise RuntimeError(result.stderr.strip())
    return json.loads(result.stdout)


def gate_runs(prs, repo):
    pattern = re.compile(r"https://github\.com/" + re.escape(repo) + r"/actions/runs/(\d+)/job/\d+")
    for pr in sorted(prs, key=lambda row: row["mergedAt"], reverse=True):
        checks = sorted(pr["statusCheckRollup"], key=lambda item: item.get("completedAt") or "", reverse=True)
        for check in checks:
            if (check.get("workflowName"), check.get("name")) != ("Product quality", "PR CI"):
                continue
            if (check.get("completedAt") or "") > pr["mergedAt"]:
                continue
            match = pattern.fullmatch(check.get("detailsUrl") or "")
            if match:
                if check.get("conclusion") == "SUCCESS":
                    yield pr["number"], pr["mergedAt"], match[1]
                break


def main():
    repo = os.environ["GITHUB_REPOSITORY"]
    prs = gh("pr", "list", "--repo", repo, "--base", "main", "--state", "merged", "--limit", "100",
             "--json", "number,mergedAt,statusCheckRollup")
    rows = []
    for number, merged_at, run_id in gate_runs(prs, repo):
        run = gh("api", f"repos/{repo}/actions/runs/{run_id}", allow_missing=True)
        if not run or run["path"] != ".github/workflows/quality.yml" or run["conclusion"] != "success" or run["updated_at"] > merged_at:
            continue
        finished = datetime.fromisoformat(run["updated_at"].replace("Z", "+00:00"))
        started = datetime.fromisoformat(run["run_started_at"].replace("Z", "+00:00"))
        seconds = (finished - started).total_seconds()
        rows.append((number, run_id, int(seconds)))
        if len(rows) == LIMIT:
            break
    lines = [f"## 合入前测试耗时 · {len(rows)}/{LIMIT} 个 PR", ""]
    if rows:
        values = sorted(row[2] for row in rows)
        p95 = values[math.ceil(0.95 * len(values)) - 1]
        lines += [f"P50 {statistics.median(values):.0f} 秒，P95 {p95} 秒。目标 {TARGET_SECONDS} 秒。", "",
                  "| PR | 完成测试 |", "| --- | ---: |"]
        lines.extend(f"| #{number} | [{seconds} 秒](https://github.com/{repo}/actions/runs/{run_id}) |"
                     for number, run_id, seconds in rows)
        if len(rows) == LIMIT and p95 > TARGET_SECONDS:
            print(f"::warning::PR CI P95 {p95}s exceeded {TARGET_SECONDS}s over {LIMIT} merged PRs")
    lines += ["", "从最近创建且已合并的 100 个 PR 中按合并时间取样，每个 PR 只计一次成功的最终检查。"
              "统计 Actions 报告的 run_started_at 至 updated_at，满 20 个样本后启用时长提醒。"]
    report = "\n".join(lines) + "\n"
    print(report)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
        summary.write(report)


if __name__ == "__main__":
    main()
