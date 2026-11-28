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
CHECKS = {
    "click_target": "查看 evidence-browser 的截图，在同一视口检查按钮中心的命中元素，核对遮挡、滚动及底栏位置。",
    "browser_state": "对照失败截图与控制台日志，确认等待的元素、页面状态和视频解码能力。",
    "stream_timing": "检查本地 HTTP 用例的连接与读取耗时，以及 heartbeat、session 和终止事件的先后顺序。",
    "api_contract": "对同一组输入复核 FastAPI 和 Vite mock 的状态码、错误码及响应结构。",
    "image_volume": "用候选镜像重复写入、重建容器、读取数据卷三步，核对 build_id 和运行用户。",
    "runner_tools": "核对失败 job 的 Python、Node、pnpm、Chrome/Driver 与构建产物版本。",
    "compare_revision": "在修复前后分别执行同一组测试，比较 JUnit 断言及失败附件。",
}


def options(signals):
    jobs = set(signals["jobs"])
    candidates = ["compare_revision", "runner_tools"]
    if "Test browser" in jobs:
        candidates.extend(["click_target", "browser_state"])
    if jobs & {"Test core", "Build web and verify sources", "Actions and OpenAPI compatibility"}:
        candidates.extend(["api_contract", "stream_timing"])
    if "Production image and persistent volume" in jobs:
        candidates.append("image_volume")
    return {key: CHECKS[key] for key in candidates}


def repro_commands(signals):
    return [f"python .github/scripts/run_tests.py {suite}" for suite in ("core", "browser")
            if "Test " + suite in signals["jobs"]]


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
    return ("按相关性为以下 ColabReel 失败证据选择最多两项调查，最值得先做的排第一。"
            '只返回 JSON {"checks":["调查标识"]}。\n' + json.dumps({"evidence": signals, "choices": options(signals)},
                                                                    ensure_ascii=False))


def selection_schema(signals):
    checks = {"type": "array", "minItems": 1, "maxItems": 2,
              "items": {"type": "string", "enum": list(options(signals))}}
    return {"type": "object", "properties": {"checks": checks},
            "required": ["checks"], "additionalProperties": False}


def render_selection(answer, signals):
    selection = json.loads(answer)
    keys = selection.get("checks") if isinstance(selection, dict) else None
    choices = options(signals)
    if not isinstance(keys, list) or not 1 <= len(keys) <= 2 or not all(isinstance(k, str) and k in choices for k in keys):
        raise ValueError("Model did not select known diagnostic checks")
    rows = [choices[k] for k in dict.fromkeys(keys)]
    return "\n".join(f"{i}. {row}" for i, row in enumerate(rows, 1))


def advise(signals):
    model = os.environ["TRIAGE_MODEL"].removeprefix("models/")
    key = os.environ["GEMINI_API_KEY"]
    if not key or not model:
        raise ValueError("Configure GEMINI_API_KEY and GEMINI_MODEL for AI suggestions")
    payload = {"contents": [{"parts": [{"text": diagnostic_prompt(signals)}]}],
               "generationConfig": {"maxOutputTokens": 1200, "responseMimeType": "application/json",
                                    "responseJsonSchema": selection_schema(signals)}}
    req = Request("https://generativelanguage.googleapis.com/v1beta/models/" + quote(model, safe="") + ":generateContent",
                  data=json.dumps(payload).encode(), headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urlopen(req, timeout=45) as response:
        body = json.load(response)
    parts = next(iter(body.get("candidates", [])), {}).get("content", {}).get("parts", [])
    answer = "\n".join(p["text"] for p in parts if p.get("text") and not p.get("thought")).strip()
    if not answer:
        raise ValueError("The model returned no suggestion")
    return render_selection(answer, signals)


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
            output_schema = {"name": "diagnosis", "strict": True, "schema": selection_schema(signals)}
            payload = {"messages": [{"role": "user", "content": diagnostic_prompt(signals)}],
                       "temperature": 0, "max_tokens": 96, "seed": 42,
                       "response_format": {"type": "json_schema", "json_schema": output_schema}}
            request = Request(base + "/v1/chat/completions", data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json"})
            with local_http.open(request, timeout=100) as response:
                answer = json.load(response)["choices"][0]["message"]["content"].strip()
            if not answer:
                raise ValueError("The CPU model returned no suggestion")
            return render_selection(answer, signals)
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
            for command in repro_commands(signals):
                print(f"\n`{command}`", file=summary)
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
