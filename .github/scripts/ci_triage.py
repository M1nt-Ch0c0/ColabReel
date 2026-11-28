"""Summarize a failed Product quality run using identifiers from trusted source only."""
import argparse
import ast
import html
import io
import json
import os
import re
import socket
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import ProxyHandler, Request, build_opener, urlopen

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


def diagnostic_prompt(signals):
    return ("为 ColabReel 的维护者提出最多两条具体的复核建议。只依据已观察到的测试名和异常类别，"
            "区分事实和假设，给出一个可以在修复前后重跑的验证步骤。用简短中文纯文本。\n" + json.dumps(signals))


def advise(signals):
    model = os.environ["TRIAGE_MODEL"].removeprefix("models/")
    key = os.environ["GEMINI_API_KEY"]
    if not key or not model:
        raise ValueError("Configure GEMINI_API_KEY and GEMINI_MODEL for AI suggestions")
    payload = {"contents": [{"parts": [{"text": diagnostic_prompt(signals)}]}],
               "generationConfig": {"maxOutputTokens": 1200}}
    req = Request("https://generativelanguage.googleapis.com/v1beta/models/" + quote(model, safe="") + ":generateContent",
                  data=json.dumps(payload).encode(), headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urlopen(req, timeout=45) as response:
        body = json.load(response)
    parts = next(iter(body.get("candidates", [])), {}).get("content", {}).get("parts", [])
    answer = "\n".join(p["text"] for p in parts if p.get("text") and not p.get("thought")).strip()
    if not answer:
        raise ValueError("The model returned no suggestion")
    return answer[:5000]


def local_advice(signals):
    # Use a random loopback port; each manual run owns and reaps its model server.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    local_http = build_opener(ProxyHandler({}))
    command = [os.environ["LLAMA_SERVER"], "--model", os.environ["GGUF_FILE"], "--host", "127.0.0.1",
               "--port", str(port), "--ctx-size", "3072", "--threads", "4", "--parallel", "1", "--n-gpu-layers", "0"]
    with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as server:
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"CPU model server exited with {server.returncode}")
                try:
                    with local_http.open(base + "/health", timeout=2) as health:
                        if json.load(health).get("status") == "ok":
                            break
                except (OSError, ValueError):
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("CPU model failed to become ready")
            payload = {"messages": [{"role": "user", "content": diagnostic_prompt(signals)}],
                       "temperature": 0.2, "max_tokens": 320, "seed": 42}
            request = Request(base + "/v1/chat/completions", data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json"})
            with local_http.open(request, timeout=100) as response:
                answer = json.load(response)["choices"][0]["message"]["content"].strip()
            if not answer:
                raise ValueError("The CPU model returned no suggestion")
            return answer[:5000]
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()


def cloud_failure(exc):
    if isinstance(exc, HTTPError):
        # Google error bodies can contain project identifiers. Only print recognized reasons.
        try:
            info = json.loads(exc.read(16384)).get("error", {})
            reasons = {d.get("reason") for d in info.get("details", []) if isinstance(d, dict)}
            reasons.add(info.get("status"))
        except (ValueError, AttributeError):
            reasons = set()
        public = reasons & {"UNAUTHENTICATED", "NOT_FOUND", "PERMISSION_DENIED", "RESOURCE_EXHAUSTED",
                            "INVALID_ARGUMENT", "UNAVAILABLE", "API_KEY_INVALID", "API_KEY_SERVICE_BLOCKED"}
        return f"Gemini HTTP {exc.code} " + ", ".join(sorted(public))
    return "Gemini 未返回可用建议 (" + type(exc).__name__ + ")"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "advise", "local"))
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
            return 0
        elif args.command == "advise":
            try:
                answer = advise(json.loads(args.signals.read_text(encoding="utf-8")))
            except (URLError, TimeoutError, ValueError) as exc:
                message = cloud_failure(exc)
                print(message, file=sys.stderr)
                print(message, file=summary)
                return 0 if os.environ.get("CPU_FALLBACK") == "true" else 1
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
                print("delivered=true", file=output)
            provider = "Gemini"
        else:
            answer = local_advice(json.loads(args.signals.read_text(encoding="utf-8")))
            provider = "Qwen CPU"
        print(f"\n### {provider} 复核建议\n\n<pre>" + html.escape(answer) + "</pre>", file=summary)
        args.signals.with_name("advice.txt").write_text(f"{provider}\n\n{answer}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
