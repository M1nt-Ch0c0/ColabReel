"""Report the final product gate and all pre-merge CI attempts for the same PR."""
import json
import math
import os
import re
import statistics
import subprocess
from collections import Counter
from datetime import datetime
from urllib.parse import urlencode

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


def pr_attempts(repo, pr, final):
    endpoint = f"repos/{repo}/actions"
    query = urlencode({"event": "pull_request", "branch": final["head_branch"], "per_page": 100,
                       "created": f"{pr['createdAt']}..{pr['mergedAt']}"})
    pages = gh("api", "--paginate", "--slurp", f"{endpoint}/workflows/quality.yml/runs?{query}")
    runs = [run for page in pages for run in page["workflow_runs"]]
    if len(runs) < pages[0]["total_count"]:
        raise ValueError("GitHub truncated the list of workflow runs")
    for run in runs:
        # GitHub commonly clears pull_requests after merge. The workflow only targets main.
        linked = {item["number"] for item in run["pull_requests"]}
        if linked and pr["number"] not in linked:
            continue
        if not linked and run["id"] != final["id"]:
            if not run["head_repository"] or not final["head_repository"]:
                raise ValueError("Source repository unavailable for branch match")
            if run["head_repository"]["id"] != final["head_repository"]["id"]:
                continue
        for attempt in range(1, run["run_attempt"] + 1):
            data = run if attempt == run["run_attempt"] else gh(
                "api", f"{endpoint}/runs/{run['id']}/attempts/{attempt}", allow_missing=True)
            if data is None:
                raise ValueError(f"Missing run {run['id']} attempt {attempt}")
            if data["conclusion"] and data["updated_at"] <= pr["mergedAt"]:
                yield data


def seconds(start, finish):
    return int((datetime.fromisoformat(finish) - datetime.fromisoformat(start)).total_seconds())


def timing(attempts, final_id):
    final = max((a for a in attempts if a["id"] == final_id and a["conclusion"] == "success"),
                key=lambda a: a["run_attempt"], default=None)
    if final is None:
        raise ValueError("Final successful attempt missing")
    intervals = sorted((a["created_at"] if a["run_attempt"] == 1 else a["run_started_at"], a["updated_at"])
                       for a in attempts)
    active = 0
    end = intervals[0][0]
    for start, finish in intervals:
        if finish > end:
            active += seconds(max(end, start), finish)
            end = finish
    outcomes = Counter(a["conclusion"] for a in attempts)
    return (seconds(final["run_started_at"], final["updated_at"]), active,
            len({a["id"] for a in attempts}), len(attempts), outcomes["failure"], outcomes["cancelled"])


def main():
    repo = os.environ["GITHUB_REPOSITORY"]
    prs = gh("pr", "list", "--repo", repo, "--base", "main", "--state", "merged", "--limit", "100",
             "--json", "number,createdAt,mergedAt,statusCheckRollup")
    by_number = {p["number"]: p for p in prs}
    rows = []
    missing = []
    for number, _, run_id in gate_runs(prs, repo):
        run = gh("api", f"repos/{repo}/actions/runs/{run_id}", allow_missing=True)
        try:
            if not run or run["path"] != ".github/workflows/quality.yml":
                raise ValueError("Final product run unavailable")
            stats = timing(list(pr_attempts(repo, by_number[number], run)), run["id"])
        except ValueError as exc:
            missing.append(f"#{number} ({exc})")
            continue
        rows.append((number, run_id, *stats))
        if len(rows) == LIMIT:
            break
    lines = [f"## 合入前产品 CI · {len(rows)}/{LIMIT} 个 PR", ""]
    if rows:
        values = sorted(row[2] for row in rows)
        p95 = values[math.ceil(0.95 * len(values)) - 1]
        lines += [f"最后一次成功检查 P50 {statistics.median(values):.0f} 秒，P95 {p95} 秒。目标 {TARGET_SECONDS} 秒。", "",
                  "| PR | 最后成功 | 有 CI 在运行 | 运行数 | 尝试数 | 失败 | 取消 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for number, run_id, final, active, runs, attempts, failed, cancelled in rows:
            lines.append(f"| #{number} | [{final} 秒](https://github.com/{repo}/actions/runs/{run_id}) |"
                         f" {active} 秒 | {runs} | {attempts} | {failed} | {cancelled} |")
        if len(rows) == LIMIT and p95 > TARGET_SECONDS:
            print(f"::warning::PR CI P95 {p95}s exceeded {TARGET_SECONDS}s over {LIMIT} merged PRs")
    lines += ["", "统计 PR 打开后至合入前已结束的产品检查。首次尝试从创建计时，重跑从开始执行计时。"
              "相互重叠的运行时间只计一次，中间没有 CI 的时间不计入。GitHub 清空 PR 关联后，按源仓库、分支和开合时间匹配。"]
    if missing:
        lines.append("运行记录不完整，已排除 " + "、".join(missing))
    report = "\n".join(lines) + "\n"
    print(report)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
        summary.write(report)


if __name__ == "__main__":
    main()
