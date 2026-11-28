"""Summarize a failed Product quality run using identifiers from trusted source only."""
import argparse
import ast
import html
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from defusedxml import ElementTree

ROOT = Path(__file__).resolve().parents[2]
JOBS = {"Build web and verify sources", "Actions and OpenAPI compatibility", "Production image and persistent volume",
        "Test core", "Test browser", "PR CI"}
ERRORS = ("ElementClickInterceptedException", "StaleElementReferenceException", "TimeoutException",
          "ReadTimeout", "ConnectionError", "AssertionError", "FileNotFoundError", "KeyError", "ImportError")


def trusted_cases():
    cases = set()
    for directory in (ROOT / "tests", ROOT / ".github/scripts"):
        for path in directory.glob("test_*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                    cases.add((path.stem, node.name))
    return cases


def failure_signals(xml, allowed):
    rows = set()
    for case in ElementTree.fromstring(xml, forbid_dtd=True).iter("testcase"):
        failed = case.find("failure")
        if failed is None:
            failed = case.find("error")
        if failed is None:
            continue
        module = next((p for p in case.get("classname", "").split(".") if p.startswith("test_")), "")
        name = case.get("name", "").split("[", 1)[0]
        label = f"{module}::{name}" if (module, name) in allowed else "unrecognized test"
        category = next((e for e in ERRORS if e in failed.get("message", "")), "other failure")
        rows.add((label, category))
    return sorted(rows)


def collect(run_id):
    if not re.fullmatch(r"[1-9][0-9]{0,19}", run_id):
        raise ValueError("A numeric Actions run ID is required")
    repo = os.environ["GITHUB_REPOSITORY"]

    def api(path):
        return subprocess.check_output(["gh", "api", f"repos/{repo}/actions/{path}"], timeout=45)

    run = json.loads(api(f"runs/{run_id}"))
    if run["path"] != ".github/workflows/quality.yml" or run["conclusion"] != "failure":
        raise ValueError("Choose a completed, failed Product quality run")
    jobs = json.loads(api(f"runs/{run_id}/jobs?per_page=100"))["jobs"]
    result = {"jobs": sorted({j["name"] for j in jobs if j["name"] in JOBS and j["conclusion"] == "failure"}),
              "tests": [], "reports": []}
    allowed = trusted_cases()
    for artifact in json.loads(api(f"runs/{run_id}/artifacts?per_page=100"))["artifacts"]:
        if artifact["name"] not in {"evidence-core", "evidence-browser"} or artifact["expired"]:
            continue
        if artifact["size_in_bytes"] > 32 * 1024 * 1024:
            continue
        suite = artifact["name"].removeprefix("evidence-")
        with zipfile.ZipFile(io.BytesIO(api(f"artifacts/{int(artifact['id'])}/zip"))) as archive:
            if suite + ".xml" not in archive.namelist():
                continue
            report = archive.getinfo(suite + ".xml")
            if report.file_size > 2 * 1024 * 1024:
                continue
            result["tests"].extend(failure_signals(archive.read(report), allowed))
            result["reports"].append(suite)
    return result


def advise(signals):
    model = os.environ["TRIAGE_MODEL"].removeprefix("models/")
    key = os.environ["GEMINI_API_KEY"]
    if not key or not model:
        raise ValueError("Configure GEMINI_API_KEY and GEMINI_MODEL for AI suggestions")
    instruction = ("为 ColabReel 维护者提出最多三条复核建议。仅依据下列已失败任务和测试标识，"
                   "区分观察和假设，建议一个可在修复前后运行的回归用例。用简短中文纯文本。\n")
    payload = {"contents": [{"parts": [{"text": instruction + json.dumps(signals)}]}],
               "generationConfig": {"maxOutputTokens": 1200}}
    req = Request("https://generativelanguage.googleapis.com/v1beta/models/" + quote(model, safe="") + ":generateContent",
                  data=json.dumps(payload).encode(), headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urlopen(req, timeout=45) as response:
        body = json.load(response)
    parts = body.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    answer = "\n".join(p["text"] for p in parts if p.get("text") and not p.get("thought")).strip()
    if not answer:
        raise ValueError("The model returned no suggestion")
    return answer[:5000]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "advise"))
    parser.add_argument("signals", type=Path)
    args = parser.parse_args()
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
        if args.command == "collect":
            run_id = os.environ["TARGET_RUN"]
            signals = collect(run_id)
            args.signals.write_text(json.dumps(signals), encoding="utf-8")
            repo = os.environ["GITHUB_REPOSITORY"]
            print(f"### [失败运行 {run_id}](https://github.com/{repo}/actions/runs/{run_id})\n", file=summary)
            print("失败任务 " + ", ".join(signals["jobs"]), file=summary)
            print("\n可读的 JUnit 报告 " + (", ".join(signals["reports"]) or "0"), file=summary)
            for name, category in signals["tests"]:
                print(f"\n- {name} · {category}", file=summary)
        else:
            try:
                answer = advise(json.loads(args.signals.read_text(encoding="utf-8")))
            except HTTPError as exc:
                print(f"模型服务返回 HTTP {exc.code}。已采集的测试证据见前一步。", file=summary)
                return 1
            print("\n### AI 复核建议\n\n<pre>" + html.escape(answer) + "</pre>", file=summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
