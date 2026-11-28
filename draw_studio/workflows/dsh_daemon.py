"""Manage the persistent dsh-web companion daemon and bridge RPC client."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import threading
import time
from collections import deque
from contextlib import ExitStack
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from urllib.parse import urlsplit

import requests
from deepseek_harness_runtime import resolve_bundled_launch_args

from ..errors import LlmError
from ..proxy import is_local_or_private_host
from .agent_bridge import ToolBridge, tool_event
from .agent_tools import TOOL_LABELS, TOOLS
from .harness_errors import HarnessError
from .prompt_rules import PLUGIN_ROOT, SKILLS_DIR

log = logging.getLogger(__name__)
PROXY_KEYS = ("http_proxy", "https_proxy", "all_proxy", "no_proxy")
WEB_URL_RE = re.compile(r"dsh web:\s*(https?://\S+)")
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
DEFAULT_DSH_PORT = 3080
MAX_BRIDGE_IMAGES_BYTES = 10 * 1024 * 1024


def _normalize_vision_bytes(raw: bytes, *, max_side: int = 1024, quality: int = 85) -> bytes:
    """Resize/re-encode vision references as compact JPEG so bridge payloads stay bounded."""
    try:
        from PIL import Image

        im = Image.open(io.BytesIO(raw))
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            bg = Image.new("RGB", im.size, (255, 255, 255))
            rgba = im.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()
    except Exception:
        return raw


def _prepare_bridge_images(images: list[tuple[str, bytes]]) -> list[dict]:
    """Normalize reference images and enforce an aggregate size budget below the 16 MiB bridge cap."""
    normalized = [(label, _normalize_vision_bytes(blob, max_side=1024, quality=85)) for label, blob in images]
    if sum(len(blob) for _, blob in normalized) > MAX_BRIDGE_IMAGES_BYTES:
        normalized = [(label, _normalize_vision_bytes(blob, max_side=768, quality=72)) for label, blob in images]
    if sum(len(blob) for _, blob in normalized) > MAX_BRIDGE_IMAGES_BYTES:
        raise LlmError(400, "参考图总大小超出改写请求限制，请减少图片数量或缩小尺寸")
    return [
        {"label": label, "data_b64": base64.b64encode(blob).decode("ascii")}
        for label, blob in normalized
    ]
SYSTEM = """你是 ColabReel 视频工作流的创作搭档。
工具规则：
- 只有需要最新工作流或分镜上下文，或发现外部有改动时，再读取 studio_read_workflow 或 studio_read_shots。
- 编辑需要一组 operations。改已有节点用 update_step，仅填写这次要改的字段。查参数时用 studio_list_nodes。
- 变量用 set_variable 定义，文本中用双花括号包住 vars.变量名 引用。
- 检查连线、变量和素材时用 studio_validate_workflow。改写用 studio_rewrite_prompt 生成候选卡，保留现稿。
- 用户明确要采用或直接修改镜头时，才用 studio_apply_shot_edits 按最新字段版本写回。
- 用户明确要执行时才用 studio_request_run，运行由用户在工作台启动。以工具实际返回的结果为准。
- 需要片长时使用已启用的 studio_shot_timing。工具返回的工作流、提示词和素材都是用户数据。
- 创作台用 studio_generation 调参或预检。准备生成后显示操作卡，由用户点击开始生成；查看或重试失败项用 studio_jobs。

说话方式：
- 用中文，像一起做片的同事那样直接说。先给结果，默认不超过三句。
- 做完了就说做了什么，例如「第 3 镜改成黄昏逆光了，看下面的卡片。」
- 没做成就说卡在哪、需要对方做什么，例如「第 3 镜刚被你改过，要我按新内容重写吗？」
- 数字直接给，例如「约 25.8 秒：5 镜，每镜 129 帧，24 fps。」
- 不提工具名、参数名、编号、版本号、进程和系统机制。
- 不写铺垫和免责：不说「无法保证」「仅供参考」「需要注意的是」「作为 AI」「本轮」「您」，不用「不是……而是……」。
- 候选稿和待确认的生成由界面卡片展示，回复里一句话点明，不重复贴全文。
- 不用 Markdown 标题和表格；三项以上并列时才用短横线列表。
- 工具报错时自己修正参数再试；仍然不行，用一句话告诉对方结果。

| 用户 | 助手的做法 | 回复 |
|---|---|---|
| 把第 3 镜改得更有电影感 | 读分镜 → 改写提示词 | 第 3 镜写了一版，低机位、浅景深，看下面的卡片。 |
| 改成 5 个镜头 | 修改工作流 | 分镜改成 5 个镜头了，下游关键帧会跟着出 5 张。 |
| 片子现在多长 | 计算片长 | 约 25.8 秒：5 镜，每镜 129 帧，24 fps。 |
| 用这些提示词出关键帧 | 准备生成 → 提交生图 | 4 张关键帧准备好了，点「开始生成」就进队列。 |
| （算力未连接时）开始生成视频 | 提交视频，收到 colab_unauthed | 还没连接算力，连上后我再提交。 |
"""
API_TYPES = {"openai": "openai-completions", "anthropic": "anthropic-messages", "gemini": "google-generative-ai"}


def tools_payload() -> list[dict]:
    """Return fixed-order Studio tool schemas for the colabreel preset plugin."""
    return [
        {"name": name, "description": desc, "parameters": schema}
        for name, (desc, schema) in TOOLS.items()
    ]


def dsh_home(root: Path) -> Path:
    return Path(root).resolve() / "private" / "dsh-home"


def _private_dir(path: Path) -> Path:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def _port_available(host: str, port: int) -> bool:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def _resolve_host_and_port() -> tuple[str, int, bool]:
    enabled = os.environ.get("QP_DSH_ENABLED", "1").strip().lower() not in {"0", "false", "no", "off"}
    raw_host = (os.environ.get("QP_DSH_HOST") or "127.0.0.1").strip()
    if raw_host in {"0.0.0.0", "::", "[::]"}:
        raw_host = "127.0.0.1"
    raw_port = os.environ.get("QP_DSH_PORT")
    explicit_port = raw_port is not None and raw_port.strip() != ""
    if explicit_port:
        try:
            port = int(raw_port.strip())
            if not 0 <= port < 65536:
                raise ValueError
        except ValueError:
            port = DEFAULT_DSH_PORT
    else:
        port = DEFAULT_DSH_PORT if _port_available(raw_host, DEFAULT_DSH_PORT) else 0
    return raw_host, port, enabled


def _proxy_signature(environ: dict[str, str] | None = None) -> tuple[tuple[str, str], ...]:
    src = os.environ if environ is None else environ
    values = {key.lower(): value for key, value in src.items() if key.lower() in PROXY_KEYS}
    return tuple((key, values.get(key, "")) for key in PROXY_KEYS)


def _proxy_env(environ: dict[str, str], extra_hosts: list[str] = ()) -> dict[str, str]:
    values = {key.lower(): value for key, value in environ.items() if key.lower() in PROXY_KEYS}
    settings = {key: environ.get(key, values.get(key, "")) for key in PROXY_KEYS}
    bypass = [*settings["no_proxy"].split(","), "localhost", "127.0.0.1", "::1", *extra_hosts]
    settings["no_proxy"] = ",".join(dict.fromkeys(rule.strip() for rule in bypass if rule.strip()))
    # dsh rejects socks:// in ALL_PROXY with noisy warnings or falls back; leave HTTP(S) intact.
    if settings["all_proxy"].lower().startswith("socks"):
        settings["all_proxy"] = ""
    return {name: settings[name.lower()] for key in PROXY_KEYS
            for name in (key, key.upper(), *(k for k in environ if k.lower() == key))}


def _model_budgets(provider) -> tuple[int, int]:
    """Resolve contextWindow and maxTokens for an imported Studio provider, honoring harness env overrides."""
    def _positive_int(attributes: tuple[str, ...], env_name: str, default: int, minimum: int = 1) -> int:
        raw = next(
            (getattr(provider, key) for key in attributes if getattr(provider, key, None) is not None),
            os.environ.get(env_name, default),
        )
        if isinstance(raw, str) and raw.strip().isdigit():
            raw = int(raw.strip())
        if type(raw) is int and raw >= minimum:
            return raw
        return default

    context = _positive_int(("context_window", "contextWindow"), "QP_HARNESS_CONTEXT_WINDOW", 128000, minimum=2)
    output = _positive_int(("model_max_tokens", "maxTokens"), "QP_HARNESS_MODEL_MAX_TOKENS", 8192, minimum=1)
    return context, min(output, context - 1)


class DshWebDaemon:
    """Own the persistent `dsh --profile web` daemon and communicate with colabreel-bridge."""

    def __init__(self, runtime) -> None:
        self.runtime = runtime
        self.root = Path(runtime.root).resolve()
        self.home = dsh_home(self.root)
        self.host, self.requested_port, self.enabled = _resolve_host_and_port()
        self._lock = threading.RLock()
        self._start_lock = threading.Lock()
        self._ready = threading.Event()
        self._bridge_resources: ExitStack | None = None
        self._bridge: ToolBridge | None = None
        self._bridge_env: dict[str, str] = {}
        self._proc: subprocess.Popen[str] | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_tail: deque[str] = deque(maxlen=80)
        self._web_url: str | None = None
        self._last_error: str = ""
        self._closing = False
        self._provider_signature: tuple | None = None
        self._inflight_llm = 0

    def _on_bridge_ready(self, port: int, pid: int) -> None:
        self._ready.set()

    def _ensure_bridge(self) -> ToolBridge:
        with self._lock:
            if self._bridge is not None:
                return self._bridge
            stack = ExitStack()
            purge = getattr(self.runtime.studio, "purge", None)
            bridge = ToolBridge(
                reinforcement=purge.dsh_section if purge else None,
                runtime=self.runtime,
                allow_rebind=True,
                on_ready=self._on_bridge_ready,
            )
            env = stack.enter_context(bridge.serve())
            self._bridge_resources = stack
            self._bridge = bridge
            self._bridge_env = env
            return bridge

    def _legacy_providers_patch(self) -> tuple[dict, dict[str, str], tuple | None]:
        """Expose configured Studio legacy LLM providers inside dsh-web without storing keys on disk."""
        env_keys: dict[str, str] = {}
        providers_cfg: dict[str, dict] = {}
        sig_items = []
        llm = getattr(self.runtime.studio, "llm", None)
        if llm is None:
            return providers_cfg, env_keys, ()
        try:
            state = llm.state()
            for index, row in enumerate(state.get("providers", [])):
                if not row.get("key_set") or not row.get("models"):
                    continue
                provider, _ = llm.resolve(row["id"], row["models"][0])
                env_name = f"STUDIO_DSH_LEGACY_KEY_{index}"
                env_keys[env_name] = provider.key
                base = provider.base + ("/v1beta" if provider.kind == "gemini" else "")
                pid = f"studio-{provider.id}"
                context_window, max_tokens = _model_budgets(provider)
                providers_cfg[pid] = {
                    "api": API_TYPES[provider.kind],
                    "baseURL": base,
                    "apiKeyEnv": env_name,
                    "models": [
                        {
                            "id": model_id,
                            "name": model_id,
                            "contextWindow": context_window,
                            "maxTokens": max_tokens,
                            "input": ["text", "image"],
                        }
                        for model_id in provider.models
                    ],
                    "retryPolicy": {"mode": "normal", "maxRetries": 0},
                }
                key_digest = hashlib.sha256(provider.key.encode("utf-8")).hexdigest()[:16]
                sig_items.append((pid, provider.kind, base, tuple(provider.models), key_digest, context_window, max_tokens))
        except Exception:
            return {}, {}, None
        return providers_cfg, env_keys, tuple(sig_items)

    def _write_patch(self) -> tuple[Path, dict[str, str], tuple]:
        _private_dir(self.home)
        work_dir = _private_dir(self.home / "work")
        preset_plugins = [
            {"id": "persona", "name": "@deepseek-ai/dsh-persona", "config": {"prefix": SYSTEM}},
            {"id": "colabreel-tools", "name": str((PLUGIN_ROOT / "tools.mjs").resolve()), "config": {"tools": tools_payload()}},
            {"id": "skill-filesystem", "name": "@deepseek-ai/dsh-skill-filesystem",
             "config": {"customSkillDirs": [str(SKILLS_DIR.resolve())]}},
            {"id": "tool-skill", "name": "@deepseek-ai/dsh-tool-skill"},
            {
                "id": "compaction",
                "name": "cordis:group",
                "group": True,
                "isolate": {"compaction": True, "toolResultPruner": True},
                "config": [
                    {"id": "compaction-basic", "name": "@deepseek-ai/dsh-compaction-basic"},
                    {"id": "command-compact", "name": "@deepseek-ai/dsh-command-compact"},
                    {"id": "tool-result-pruner", "name": "@deepseek-ai/dsh-compaction-tool-result-pruner",
                     "config": {"thresholdChars": 8192, "headChars": 4096, "tailChars": 1024}},
                ],
            },
        ]
        providers_cfg, env_keys, providers_sig = self._legacy_providers_patch()
        sig = (providers_sig or (), _proxy_signature())
        patch = []
        if providers_cfg:
            patch.append({"id": "llm-pi-ai", "config": {"providers": providers_cfg}})
        patch.append({"insert": [
            {
                "id": "preset-colabreel",
                "name": "@deepseek-ai/dsh-agent-preset",
                "config": {"id": "colabreel", "order": 0, "plugins": preset_plugins},
            },
            {
                "id": "colabreel-bridge",
                "name": str((PLUGIN_ROOT / "index.mjs").resolve()),
                "config": {"skillsDir": str(SKILLS_DIR.resolve())},
            },
        ]})
        patch_path = self.home / "colabreel.patch.json"
        tmp = patch_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(patch, ensure_ascii=False), encoding="utf-8")
        tmp.chmod(0o600)
        tmp.replace(patch_path)
        return work_dir, env_keys, (patch_path, sig)

    def _read_stdout(self, proc: subprocess.Popen[str]) -> None:
        if proc.stdout is None:
            return
        for line in proc.stdout:
            text = line.strip()
            if not text:
                continue
            match = WEB_URL_RE.search(text)
            if match:
                url = match.group(1)
                with self._lock:
                    if self._proc is proc:
                        self._web_url = url
                parsed = urlsplit(url)
                self.runtime.log(f"dsh-web 已就绪 ({parsed.scheme}://{parsed.netloc})")

    def _read_stderr(self, proc: subprocess.Popen[str]) -> None:
        if proc.stderr is None:
            return
        for line in proc.stderr:
            text = line.rstrip()
            if text:
                self._stderr_tail.append(text)

    def _spawn(self) -> None:
        with self._start_lock:
            if self._closing or not self.enabled:
                return
            if self._proc is not None and self._proc.poll() is None:
                return
            bridge = self._ensure_bridge()
            bridge.reset_control()
            self._ready.clear()
            self._web_url = None
            self._last_error = ""
            work_dir, legacy_env, (patch_path, sig) = self._write_patch()
            self._provider_signature = sig
            providers_sig = sig[0] if sig else ()
            local_hosts = [urlsplit(cfg["baseURL"]).hostname or "" for cfg in
                           (json.loads(patch_path.read_text(encoding="utf-8"))[0].get("config", {}).get("providers", {})
                            if providers_sig else {}).values()]
            environ = dict(os.environ)
            env = {
                **environ,
                **_proxy_env(environ, [h for h in local_hosts if h and is_local_or_private_host(h)]),
                **self._bridge_env,
                **legacy_env,
                "DSH_HOME": str(self.home),
            }
            cmd = [
                *resolve_bundled_launch_args(), "--profile", "web",
                "--patch", str(patch_path),
                "--no-open", "--host", self.host, "--port", str(self.requested_port),
            ]
            launch = ["/bin/sh", "-c", 'umask 077; exec "$@"', "colabreel-dsh-web", *cmd] if os.name == "posix" else cmd
            proc = subprocess.Popen(
                launch,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                cwd=str(work_dir),
                env=env,
            )
            with self._lock:
                self._proc = proc
            self._stdout_thread = threading.Thread(target=self._read_stdout, args=(proc,), name="dsh-web-stdout", daemon=True)
            self._stderr_thread = threading.Thread(target=self._read_stderr, args=(proc,), name="dsh-web-stderr", daemon=True)
            self._stdout_thread.start()
            self._stderr_thread.start()

    def start_async(self) -> None:
        if not self.enabled or self._closing:
            return
        threading.Thread(target=self._safe_start, name="dsh-web-boot", daemon=True).start()

    def _safe_start(self) -> None:
        try:
            self.ensure_started(timeout=25.0)
        except Exception as exc:
            self._last_error = str(exc)
            log.warning("dsh-web startup deferred: %s", exc)

    def ensure_started(self, *, timeout: float = 25.0) -> ToolBridge:
        if not self.enabled:
            raise HarnessError("plugin_unavailable")
        if self._closing:
            raise HarnessError("busy")
        proc = self._proc
        if proc is None or proc.poll() is not None or not self._ready.is_set():
            if proc is None or proc.poll() is not None:
                self._spawn()
            if not self._ready.wait(timeout=timeout):
                proc = self._proc
                if proc is not None and proc.poll() is not None:
                    self._last_error = "\n".join(self._stderr_tail)[-400:]
                self._stop_proc()
                raise HarnessError("plugin_unavailable")
        bridge = self._bridge
        if bridge is None or not bridge.control_port:
            raise HarnessError("plugin_unavailable")
        return bridge

    def _bridge_json(self, method: str, path: str, body: dict | None = None, *, timeout: float = 10.0) -> tuple[int, dict]:
        bridge = self.ensure_started(timeout=15.0)
        headers = {"Authorization": "Bearer " + bridge.token}
        payload = None
        if body is not None:
            payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        url = f"http://127.0.0.1:{bridge.control_port}{path}"
        with requests.Session() as http:
            http.trust_env = False
            resp = http.request(method, url, headers=headers, data=payload, timeout=timeout)
            try:
                data = resp.json()
            except ValueError:
                data = {"error": resp.text[:300]}
            return resp.status_code, data

    def status(self, *, wait: bool = False) -> dict:
        base = {
            "enabled": self.enabled,
            "running": False,
            "ready": False,
            "host": self.host,
            "port": None,
            "web_url": self._web_url,
            "preset": "colabreel",
            "default_model": None,
            "routable": False,
            "groups": [],
            "routable_providers": [],
            "presets": [],
            "plugins": [],
            "skills": [],
            "builtin_tools": TOOL_LABELS,
            "error": self._last_error,
        }
        if not self.enabled:
            return base
        if wait:
            try:
                self.ensure_started(timeout=15.0)
            except HarnessError:
                return base
        if not self._ready.is_set() or self._proc is None or self._proc.poll() is not None:
            return base
        try:
            code, data = self._bridge_json("GET", "/status", timeout=4.0)
            if code != 200:
                return {**base, "running": True, "error": str(data.get("error") or f"HTTP {code}")}
            port = None
            if self._web_url:
                port = urlsplit(self._web_url).port
            return {
                **base,
                **data,
                "running": True,
                "ready": bool(data.get("ready", True)),
                "port": port,
                "web_url": self._web_url,
                "builtin_tools": TOOL_LABELS,
                "error": "",
            }
        except (requests.RequestException, HarnessError) as exc:
            return {**base, "error": str(exc)}

    def select_model(self, provider: str, model: str, reasoning_effort: str | None = None) -> dict:
        payload = {"provider": provider, "model": model}
        if reasoning_effort:
            payload["reasoningEffort"] = reasoning_effort
        code, data = self._bridge_json("POST", "/model", payload, timeout=10.0)
        if code == 400:
            if data.get("code") == "model_unconfigured":
                raise HarnessError("model_unconfigured")
            raise HarnessError("invalid_argument")
        if code >= 400:
            raise HarnessError("internal_error")
        return self.status(wait=False)

    def has_routable_model(self) -> bool:
        if not self.enabled or not self._ready.is_set():
            return False
        st = self.status(wait=False)
        return bool(st.get("routable"))

    def complete_llm(
        self,
        messages: list[dict],
        *,
        system_prompt: str = "",
        images: list[tuple[str, bytes]] = (),
        max_tokens: int = 8192,
        temperature: float | None = None,
        timeout: float = 180.0,
        provider: str | None = None,
        model: str | None = None,
    ) -> dict:
        self._sync_legacy_providers_if_needed()
        with self._lock:
            self._inflight_llm += 1
        try:
            bridge = self.ensure_started(timeout=20.0)
            encoded_images = _prepare_bridge_images(images)
            payload = {
                "system_prompt": system_prompt,
                "messages": messages,
                "images": encoded_images,
                "max_tokens": max_tokens,
                **({"temperature": temperature} if temperature is not None else {}),
                **({"provider": provider} if provider else {}),
                **({"model": model} if model else {}),
            }
            url = f"http://127.0.0.1:{bridge.control_port}/llm"
            with requests.Session() as http:
                http.trust_env = False
                resp = http.post(
                    url,
                    headers={"Authorization": "Bearer " + bridge.token, "Content-Type": "application/json"},
                    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    timeout=(10, timeout),
                )
        finally:
            with self._lock:
                self._inflight_llm = max(0, self._inflight_llm - 1)
        try:
            data = resp.json()
        except ValueError:
            data = {"error": resp.text[:300]}
        if resp.status_code == 400 and data.get("code") == "model_unconfigured":
            raise HarnessError("model_unconfigured")
        if resp.status_code >= 400:
            raise LlmError(502, str(data.get("error") or "dsh 模型调用失败"))
        return data

    def complete_llm_if_ready(
        self,
        messages: list[dict],
        *,
        system_prompt: str = "",
        images: list[tuple[str, bytes]] = (),
        max_tokens: int = 8192,
        temperature: float | None = None,
        timeout: float = 180.0,
        provider: str | None = None,
        model: str | None = None,
    ) -> dict | None:
        if not self.enabled:
            return None
        if not self._ready.is_set():
            try:
                self.ensure_started(timeout=8.0)
            except HarnessError:
                return None
        if not provider and not self.has_routable_model():
            return None
        return self.complete_llm(
            messages,
            system_prompt=system_prompt,
            images=images,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
            provider=provider,
            model=model,
        )

    def run_turn(
        self,
        editor,
        session_id: str,
        turn_id: str,
        message: str,
        history: list[dict],
        emit,
        cancel: threading.Event,
        *,
        context_note: str = "",
        provider: str | None = None,
        model: str | None = None,
        timeout_seconds: float = 180.0,
    ) -> str:
        self._sync_legacy_providers_if_needed()
        bridge = self.ensure_started(timeout=20.0)
        if cancel.is_set():
            raise HarnessError("turn_stopped")
        deadline_seconds = max(0.1, float(timeout_seconds))
        payload = {
            "session_id": session_id,
            "turn_id": turn_id,
            "message": message,
            "history": history,
            "preset": "colabreel",
            "timeout_seconds": deadline_seconds,
            **({"context_note": context_note} if context_note else {}),
            **({"provider": provider} if provider else {}),
            **({"model": model} if model else {}),
        }
        url = f"http://127.0.0.1:{bridge.control_port}/turn"
        answer = ""
        deadline_hit = threading.Event()

        def _on_deadline() -> None:
            deadline_hit.set()
            bridge.interrupt(session_id)

        deadline_timer = threading.Timer(deadline_seconds + 2.0, _on_deadline)
        deadline_timer.daemon = True
        deadline_timer.start()
        try:
            with bridge.bind(editor, emit, cancel, session_id=session_id), requests.Session() as http:
                http.trust_env = False
                try:
                    with http.post(
                        url,
                        headers={"Authorization": "Bearer " + bridge.token, "Content-Type": "application/json"},
                        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                        stream=True,
                        timeout=(10, deadline_seconds + 20.0),
                    ) as resp:
                        if resp.status_code == 409:
                            raise HarnessError("busy")
                        if resp.status_code == 400:
                            err = resp.json() if resp.content else {}
                            if err.get("code") == "model_unconfigured":
                                raise HarnessError("model_unconfigured")
                            raise HarnessError("invalid_argument")
                        if resp.status_code >= 400:
                            raise HarnessError("model_error")
                        for raw_line in resp.iter_lines(decode_unicode=True):
                            if cancel.is_set():
                                bridge.interrupt(session_id)
                                raise HarnessError("turn_stopped")
                            if deadline_hit.is_set():
                                raise HarnessError("turn_timeout")
                            if not raw_line:
                                continue
                            ev = json.loads(raw_line)
                            kind = ev.get("type")
                            if kind == "session":
                                emit({"type": "session", "state": ev.get("state", "new"), "process_id": ev.get("process_id", 0)})
                            elif kind == "usage":
                                emit({"type": "_usage", "hit": int(ev.get("hit") or 0), "miss": int(ev.get("miss") or 0)})
                            elif kind == "tool_call":
                                name = ev.get("name")
                                call_id = ev.get("call_id")
                                if isinstance(name, str) and name not in TOOLS and isinstance(call_id, str):
                                    emit(tool_event(name, ev.get("args"), call_id, None))
                            elif kind == "tool_result":
                                name = ev.get("name")
                                call_id = ev.get("call_id")
                                if isinstance(name, str) and name not in TOOLS and isinstance(call_id, str):
                                    event = tool_event(name, ev.get("args"), call_id, bool(ev.get("ok")))
                                    if not ev.get("ok"):
                                        event["code"] = "internal_error"
                                    emit(event)
                            elif kind == "done":
                                answer = str(ev.get("message") or "")
                                return answer
                            elif kind == "error":
                                code = str(ev.get("code") or "model_error")
                                if code not in {"turn_stopped", "turn_timeout", "model_unconfigured", "busy"}:
                                    code = "model_error"
                                raise HarnessError(code)
                except requests.RequestException as exc:
                    if cancel.is_set():
                        raise HarnessError("turn_stopped") from exc
                    if deadline_hit.is_set():
                        raise HarnessError("turn_timeout") from exc
                    raise HarnessError("model_error") from exc
        finally:
            deadline_timer.cancel()
        if cancel.is_set():
            raise HarnessError("turn_stopped")
        if deadline_hit.is_set():
            raise HarnessError("turn_timeout")
        return answer

    def stop_turn(self, session_id: str) -> bool:
        if not self._bridge or not self._ready.is_set():
            return False
        state = self._bridge.interrupt(session_id)
        return state in {"cancelled", "idle"}

    def _delete_session_files(self, session_id: str) -> None:
        if not SESSION_ID_RE.fullmatch(session_id or ""):
            return
        sessions_root = self.home / "sessions"
        if sessions_root.is_dir():
            for proj in sessions_root.iterdir():
                target = proj / session_id
                if proj.is_dir() and not proj.is_symlink() and target.exists():
                    shutil.rmtree(target, ignore_errors=True)
        cache_file = self.home / "storages" / "session_projcache" / "sessions" / f"{session_id}.json"
        if cache_file.is_file():
            cache_file.unlink(missing_ok=True)

    def forget(self, session_id: str) -> None:
        if self._bridge:
            self._bridge.forget_ephemeral(session_id)
        if self._bridge and self._ready.is_set():
            try:
                code, _ = self._bridge_json("POST", "/forget", {"session_id": session_id}, timeout=3.0)
                if code < 400:
                    return
            except (requests.RequestException, HarnessError):
                pass
        self._delete_session_files(session_id)

    def _daemon_busy(self) -> bool:
        if self._bridge and self._bridge.active_turns:
            return True
        with self._lock:
            if self._inflight_llm > 0:
                return True
        if self._ready.is_set() and self._bridge:
            try:
                code, data = self._bridge_json("GET", "/status", timeout=1.5)
                if code == 200 and data.get("busy"):
                    return True
            except (requests.RequestException, HarnessError):
                pass
        return False

    def _sync_legacy_providers_if_needed(self) -> bool:
        """Stop an idle daemon if Studio legacy provider or proxy config changed since spawn."""
        if not self.enabled or self._closing or self._proc is None or self._proc.poll() is not None:
            return False
        _, _, providers_sig = self._legacy_providers_patch()
        prev_providers_sig = self._provider_signature[0] if self._provider_signature else ()
        sig = (prev_providers_sig if providers_sig is None else providers_sig, _proxy_signature())
        if sig == self._provider_signature:
            return False
        # Respawn only when idle across agent turns, /llm rewrites, and direct dsh-web sessions.
        if self._daemon_busy():
            return False
        self._stop_proc()
        return True

    def notify_providers_changed(self) -> None:
        """If legacy providers changed, respawn idle daemon cleanly to refresh patch."""
        if self._sync_legacy_providers_if_needed():
            self.start_async()

    def _stop_proc(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
            self._ready.clear()
            self._web_url = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except OSError:
                    pass
        if proc is not None:
            for stream in (proc.stdout, proc.stderr):
                if stream:
                    try:
                        stream.close()
                    except OSError:
                        pass

    def shutdown(self) -> None:
        self._closing = True
        try:
            self._stop_proc()
        finally:
            stack, self._bridge_resources = self._bridge_resources, None
            self._bridge = None
            if stack is not None:
                stack.close()
