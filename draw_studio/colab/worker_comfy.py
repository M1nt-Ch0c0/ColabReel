"""ComfyUI runtime lifecycle, asset staging, and collision-free prompt graph builder.

Safe to import both as ``draw_studio.colab.worker_comfy`` and as a flat ``worker_comfy``
module under ``/content`` on Colab GPU kernels.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any


_RESERVED_STATIC_NODE_IDS: frozenset[str] = frozenset(
    {"1", "2", "3", "20", "21", "22", "23", "24", "25", "26", "27", "28"}
)


class _NodeIdAllocator:
    """Collision-free ComfyUI string node ID allocator that preserves legacy static IDs."""

    def __init__(self, reserved: frozenset[str] = _RESERVED_STATIC_NODE_IDS) -> None:
        self._used: set[str] = set(reserved)

    def alloc(self, preferred: int | None = None, *, start: int = 10) -> str:
        if preferred is not None and str(preferred) not in self._used:
            nid = str(preferred)
            self._used.add(nid)
            return nid
        candidate = start
        while str(candidate) in self._used:
            candidate += 1
        nid = str(candidate)
        self._used.add(nid)
        return nid


def comfy_http(worker: Any, path: str, data: dict | None = None, timeout: float = 20.0) -> Any:
    url = worker.COMFY_BASE_URL + path
    body = None
    headers = {"Accept": "application/json"}
    if data is not None:
        body = json.dumps(data).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        url, data=body, headers=headers, method="POST" if data is not None else "GET"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        if not raw:
            return {}
        try:
            return json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            return raw.decode("utf-8", "replace")


def comfy_is_up(worker: Any) -> bool:
    try:
        worker._comfy_http("/system_stats", timeout=2.5)
        return True
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return False


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            text = stat_path.read_text(encoding="utf-8", errors="replace")
            rparen = text.rfind(")")
            if rparen >= 0 and len(text) > rparen + 2 and text[rparen + 2] == "Z":
                return False
        except OSError:
            pass
    return True


def pid_start_ticks(pid: int) -> int | None:
    stat_path = Path(f"/proc/{pid}/stat")
    if not stat_path.exists():
        return None
    try:
        text = stat_path.read_text(encoding="utf-8", errors="replace")
        rparen = text.rfind(")")
        if rparen < 0:
            return None
        fields = text[rparen + 2 :].split()
        # fields[0] is state (field 3), so starttime (field 22) is index 19.
        return int(fields[19]) if len(fields) > 19 else None
    except (OSError, ValueError):
        return None


def pid_cmdline(pid: int) -> str:
    cmd_path = Path(f"/proc/{pid}/cmdline")
    if cmd_path.exists():
        try:
            return cmd_path.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
        except OSError:
            return ""
    try:
        return subprocess.check_output(
            ["ps", "-p", str(pid), "-o", "command="],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def is_comfy_cmdline(worker: Any, cmd: str) -> bool:
    if not cmd:
        return False
    return str(worker.COMFY_DIR / "main.py") in cmd or "ComfyUI/main.py" in cmd


def pid_matches_comfy(worker: Any, pid: int, expected_start_ticks: int | None = None) -> bool:
    if not worker._pid_alive(pid):
        return False
    if not is_comfy_cmdline(worker, worker._pid_cmdline(pid)):
        return False
    if expected_start_ticks is not None:
        actual_ticks = worker._pid_start_ticks(pid)
        if actual_ticks is not None and actual_ticks != expected_start_ticks:
            return False
    return True


def read_comfy_pid_file(worker: Any) -> tuple[int, int | None] | None:
    pid_path = worker.COMFY_PID_PATH
    if not pid_path.exists():
        return None
    try:
        raw = pid_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw:
        return None
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            pid = int(data.get("pid") or 0)
            ticks_val = data.get("start_ticks")
            start_ticks = int(ticks_val) if ticks_val is not None else None
            return (pid, start_ticks) if pid > 0 else None
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    try:
        pid = int(raw)
        return (pid, None) if pid > 0 else None
    except ValueError:
        return None


def find_comfy_pids(worker: Any) -> list[int]:
    me = os.getpid()
    pids: list[int] = []
    if worker._COMFY_PROC is not None:
        if worker._COMFY_PROC.poll() is None and worker._COMFY_PROC.pid != me:
            pids.append(worker._COMFY_PROC.pid)
        else:
            worker._COMFY_PROC = None
    pid_entry = read_comfy_pid_file(worker)
    if pid_entry is not None:
        raw_pid, expected_ticks = pid_entry
        if raw_pid != me and raw_pid not in pids:
            if worker._pid_matches_comfy(raw_pid, expected_ticks):
                pids.append(raw_pid)
            else:
                worker.COMFY_PID_PATH.unlink(missing_ok=True)
    proc_root = Path("/proc")
    if proc_root.is_dir():
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid == me or pid in pids:
                continue
            try:
                cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace")
            except OSError:
                continue
            if is_comfy_cmdline(worker, cmd):
                pids.append(pid)
    return [p for p in pids if worker._pid_alive(p)]


def signal_pid_or_group(pid: int, sig: int) -> None:
    try:
        pgid = os.getpgid(pid)
        if pgid != os.getpgrp():
            os.killpg(pgid, sig)
            return
    except OSError:
        pass
    try:
        os.kill(pid, sig)
    except OSError:
        pass


def stop_comfy_server(worker: Any, reason: str = "", wait_s: float = 8.0) -> bool:
    was_up = worker._comfy_is_up()
    if was_up:
        try:
            worker._comfy_http("/interrupt", {}, timeout=3.0)
        except (urllib.error.URLError, OSError, TimeoutError, ValueError):
            pass
        try:
            worker._comfy_http("/free", {"unload_models": True, "free_memory": True}, timeout=3.0)
        except (urllib.error.URLError, OSError, TimeoutError, ValueError):
            pass

    pids = find_comfy_pids(worker)
    if not pids and not was_up:
        worker.COMFY_PID_PATH.unlink(missing_ok=True)
        worker._CACHE["comfy_sig"] = None
        return False

    for pid in pids:
        signal_pid_or_group(pid, signal.SIGTERM)

    deadline = time.time() + max(0.5, float(wait_s))
    while time.time() < deadline:
        if worker._COMFY_PROC is not None and worker._COMFY_PROC.poll() is not None:
            worker._COMFY_PROC = None
        if not any(worker._pid_alive(pid) for pid in pids):
            break
        time.sleep(0.2)

    still_alive = [pid for pid in pids if worker._pid_alive(pid)]
    if still_alive:
        for pid in still_alive:
            signal_pid_or_group(pid, signal.SIGKILL)
        kill_deadline = time.time() + 3.0
        while time.time() < kill_deadline:
            if worker._COMFY_PROC is not None and worker._COMFY_PROC.poll() is not None:
                worker._COMFY_PROC = None
            if not any(worker._pid_alive(pid) for pid in still_alive):
                break
            time.sleep(0.1)

    if worker._COMFY_PROC is not None:
        try:
            worker._COMFY_PROC.wait(timeout=1.0)
        except (subprocess.SubprocessError, OSError):
            pass
        if worker._COMFY_PROC.poll() is not None:
            worker._COMFY_PROC = None

    remaining_alive = [pid for pid in pids if worker._pid_alive(pid)]
    if not remaining_alive:
        worker.COMFY_PID_PATH.unlink(missing_ok=True)
        worker._COMFY_PROC = None
    worker._CACHE["comfy_sig"] = None

    still_up = False
    if not remaining_alive and was_up:
        down_deadline = time.time() + min(1.5, max(0.2, float(wait_s)))
        while True:
            if not worker._comfy_is_up():
                still_up = False
                break
            still_up = True
            if time.time() >= down_deadline:
                break
            time.sleep(0.1)
    elif remaining_alive:
        still_up = worker._comfy_is_up()

    pid_txt = ", ".join(str(p) for p in pids) if pids else "none"
    reason_txt = f"（{reason}）" if reason else ""
    if remaining_alive or still_up:
        print(
            f"警告：常驻 ComfyUI 进程未能完全停止（PID: {pid_txt}, remaining={remaining_alive}, still_up={still_up}）{reason_txt}",
            flush=True,
        )
        return False
    print(f"已停止常驻 ComfyUI 进程（PID: {pid_txt}）以彻底释放显存{reason_txt}", flush=True)
    return True


def _gguf_marker_path(worker: Any) -> Path:
    marker = getattr(worker, "COMFY_GGUF_MARKER", None)
    if marker is not None:
        return Path(marker)
    return Path(worker.COMFY_ENV_MARKER).with_name(".comfy_gguf_v1")


def _gguf_files_present(worker: Any) -> bool:
    gguf_node_dir = worker.COMFY_DIR / "custom_nodes" / "ComfyUI-GGUF"
    if not gguf_node_dir.is_dir():
        return False
    return (gguf_node_dir / "__init__.py").is_file() or (gguf_node_dir / "nodes.py").is_file()


def _gguf_extension_ready(worker: Any) -> bool:
    marker = _gguf_marker_path(worker)
    return marker.exists() and _gguf_files_present(worker)


def comfy_has_gguf_node(worker: Any) -> bool:
    """Return True iff the running ComfyUI server exposes the UnetLoaderGGUF custom node."""
    try:
        info = worker._comfy_http("/object_info/UnetLoaderGGUF", timeout=5.0)
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return False
    return isinstance(info, dict) and bool(info.get("UnetLoaderGGUF"))


def _verify_or_stop_comfy_for_gguf(worker: Any) -> None:
    """Confirm any running ComfyUI server either already exposes UnetLoaderGGUF or has fully stopped."""
    if not worker._comfy_is_up():
        return
    if comfy_has_gguf_node(worker):
        if _gguf_files_present(worker) and not _gguf_marker_path(worker).exists():
            _gguf_marker_path(worker).write_text("ok\n", encoding="utf-8")
        return
    _gguf_marker_path(worker).unlink(missing_ok=True)
    stopped = worker._stop_comfy_server(reason="已安装 ComfyUI-GGUF 扩展，重启以加载自定义节点")
    if not stopped or worker._comfy_is_up():
        raise RuntimeError("旧 ComfyUI 服务未能停止，无法重新加载 ComfyUI-GGUF 扩展")


def ensure_comfy_gguf(worker: Any, *, required: bool = False) -> bool:
    """Install ComfyUI-GGUF files on disk; COMFY_GGUF_MARKER is written only once server node readiness is verified."""
    if _gguf_files_present(worker):
        return True
    gguf_node_dir = worker.COMFY_DIR / "custom_nodes" / "ComfyUI-GGUF"
    marker = _gguf_marker_path(worker)
    marker.unlink(missing_ok=True)
    print("安装 ComfyUI-GGUF 扩展以支持 .gguf 权重…", flush=True)
    if gguf_node_dir.exists():
        shutil.rmtree(gguf_node_dir, ignore_errors=True)
    gguf_node_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        worker._sh(
            ["git", "clone", "--depth", "1", "https://github.com/city96/ComfyUI-GGUF.git", str(gguf_node_dir)]
        )
        if not _gguf_files_present(worker):
            raise RuntimeError("ComfyUI-GGUF 克隆目录不完整（缺少 __init__.py/nodes.py）")
        return True
    except Exception as exc:
        marker.unlink(missing_ok=True)
        shutil.rmtree(gguf_node_dir, ignore_errors=True)
        if required:
            raise RuntimeError(f"ComfyUI-GGUF 扩展安装失败，无法加载 .gguf 权重：{exc}") from exc
        print(f"提示：ComfyUI-GGUF 安装跳过（{exc}），safetensors 权重不受影响", flush=True)
        return False


def ensure_comfy_env(worker: Any, *, require_gguf: bool = False) -> None:
    # Share the conservative HF Xet policy owned by worker.py (never enable HF_XET_HIGH_PERFORMANCE=1).
    worker._apply_hf_env_policy()
    core_ready = worker.COMFY_ENV_MARKER.exists() and (worker.COMFY_DIR / "main.py").exists()
    if core_ready:
        if require_gguf:
            if _gguf_extension_ready(worker):
                if worker._comfy_is_up() and not comfy_has_gguf_node(worker):
                    _verify_or_stop_comfy_for_gguf(worker)
                return
            ensure_comfy_gguf(worker, required=True)
            _verify_or_stop_comfy_for_gguf(worker)
        return
    print("正在初始化 ComfyUI 运行环境（首次约 1–2 分钟）…", flush=True)
    if not (worker.COMFY_DIR / "main.py").exists():
        if worker.COMFY_DIR.exists():
            shutil.rmtree(worker.COMFY_DIR, ignore_errors=True)
        worker._sh(
            ["git", "clone", "--depth", "1", "https://github.com/Comfy-Org/ComfyUI.git", str(worker.COMFY_DIR)]
        )

    # Filter out torch/torchvision/torchaudio so Colab's preinstalled CUDA/Blackwell PyTorch stays intact
    req_in = worker.COMFY_DIR / "requirements.txt"
    req_filtered = worker.Path("/content/.comfy_requirements_filtered.txt")
    if req_in.exists():
        lines = []
        for raw in req_in.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            low = s.lower()
            if not s or s.startswith("#"):
                continue
            if low.startswith(("torch", "torchvision", "torchaudio")):
                pkg_name = low.split("=")[0].split(">")[0].split("<")[0].split("~")[0].split("[")[0].strip()
                if pkg_name in {"torch", "torchvision", "torchaudio"}:
                    continue
            lines.append(s)
        req_filtered.write_text("\n".join(lines) + "\n", encoding="utf-8")
        worker._sh([sys.executable, "-m", "pip", "install", "-q", "-r", str(req_filtered)])

    worker._sh(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "-U",
            "huggingface_hub",
            "hf_xet",
            "websocket-client",
            "safetensors",
            "gguf",
        ]
    )

    worker.COMFY_ENV_MARKER.write_text("ok\n", encoding="utf-8")
    installed = ensure_comfy_gguf(worker, required=require_gguf)
    if require_gguf and installed:
        _verify_or_stop_comfy_for_gguf(worker)
    print("ComfyUI 运行环境准备完成", flush=True)


def ensure_comfy_server(worker: Any, vram_gb: float, *, require_gguf: bool = False) -> None:
    need_gguf = bool(require_gguf or worker._CACHE.get("comfy_require_gguf"))
    if worker._comfy_is_up():
        if need_gguf:
            if comfy_has_gguf_node(worker):
                if _gguf_files_present(worker) and not _gguf_marker_path(worker).exists():
                    _gguf_marker_path(worker).write_text("ok\n", encoding="utf-8")
                return
            _gguf_marker_path(worker).unlink(missing_ok=True)
            stopped = worker._stop_comfy_server(reason="当前 ComfyUI 服务缺少 UnetLoaderGGUF，重启以加载扩展")
            if not stopped or worker._comfy_is_up():
                raise RuntimeError("旧 ComfyUI 服务未能停止，无法重新加载 ComfyUI-GGUF 扩展")
        else:
            if _gguf_files_present(worker) and not _gguf_marker_path(worker).exists() and comfy_has_gguf_node(worker):
                _gguf_marker_path(worker).write_text("ok\n", encoding="utf-8")
            return
    cmd = [
        sys.executable,
        str(worker.COMFY_DIR / "main.py"),
        "--listen",
        "127.0.0.1",
        "--port",
        str(worker.COMFY_PORT),
        "--disable-auto-launch",
    ]
    print(f"启动常驻 ComfyUI 服务（动态显存管理 · VRAM={vram_gb:.1f}G）…", flush=True)
    with worker.COMFY_LOG_PATH.open("ab") as log_fh:
        worker._COMFY_PROC = subprocess.Popen(
            cmd,
            cwd=str(worker.COMFY_DIR),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            env=os.environ.copy(),
            start_new_session=True,
        )
    try:
        pid_meta = {
            "pid": worker._COMFY_PROC.pid,
            "start_ticks": worker._pid_start_ticks(worker._COMFY_PROC.pid),
        }
        worker.COMFY_PID_PATH.write_text(json.dumps(pid_meta) + "\n", encoding="utf-8")
    except OSError:
        pass
    deadline = time.time() + 180.0
    while time.time() < deadline:
        if worker._comfy_is_up():
            if _gguf_files_present(worker):
                if comfy_has_gguf_node(worker):
                    _gguf_marker_path(worker).write_text("ok\n", encoding="utf-8")
                elif need_gguf:
                    _gguf_marker_path(worker).unlink(missing_ok=True)
                    raise RuntimeError("ComfyUI 已启动但未检测到 UnetLoaderGGUF 节点，请检查 ComfyUI-GGUF 扩展安装")
            elif need_gguf:
                _gguf_marker_path(worker).unlink(missing_ok=True)
                raise RuntimeError("未安装 ComfyUI-GGUF 扩展，无法加载 .gguf 权重")
            print("ComfyUI 服务已就绪（模型将常驻显存复用）", flush=True)
            return
        if worker._COMFY_PROC.poll() is not None:
            tail = ""
            try:
                tail = "\n".join(
                    worker.COMFY_LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
                )
            except OSError:
                pass
            raise RuntimeError(f"ComfyUI 启动退出（code={worker._COMFY_PROC.returncode}）：\n{tail}")
        time.sleep(1.5)
    raise RuntimeError("等待 ComfyUI 启动超时（180s）")


def comfy_asset_name(spec: dict) -> str:
    if spec.get("source") == "hf":
        repo_id = str(spec["repo_id"])
        filename = str(spec["filename"])
        revision = str(spec.get("revision") or "main")
        digest = hashlib.sha256(
            json.dumps([repo_id, revision, filename], separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:12]
        repo_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", repo_id.replace("/", "__")).strip("_")[:48] or "hf"
        base = Path(filename).name
        stem = Path(base).stem
        ext = Path(base).suffix
        safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("_")[:80] or "asset"
        return f"{repo_tag}__{safe_stem}__{digest}{ext}"
    h = hashlib.sha256(str(spec.get("url") or "").encode("utf-8")).hexdigest()[:12]
    base = Path(str(spec.get("basename") or "model.safetensors")).name
    stem = Path(base).stem
    ext = Path(base).suffix
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("_")[:80] or "model"
    return f"url_{h}__{safe_stem}{ext}"


def _safe_log_url(url: str) -> str:
    """Strip credentials, query string, and fragment from a URL before logging."""
    parts = urllib.parse.urlsplit(str(url or ""))
    netloc = parts.netloc
    if "@" in netloc:
        netloc = "***@" + netloc.rsplit("@", 1)[1]
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def download_comfy_asset(worker: Any, spec: dict, subdir: str, label: str, hf_token: str | None) -> str:
    models_sub = worker.COMFY_DIR / "models" / subdir
    models_sub.mkdir(parents=True, exist_ok=True)
    target_name = comfy_asset_name(spec)
    target_path = models_sub / target_name
    if target_path.exists() and target_path.stat().st_size > 1024:
        print(f"命中本地缓存（{label}）：{spec.get('basename') or target_name}", flush=True)
        return target_name

    if spec.get("source") == "hf":
        from huggingface_hub import hf_hub_download

        repo_id = str(spec["repo_id"])
        filename = str(spec["filename"])
        revision = str(spec.get("revision") or "main")
        print(f"下载 {label}：{repo_id} :: {filename}", flush=True)
        repo_digest = hashlib.sha256(
            json.dumps([repo_id, revision], separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:12]
        cache_dir = worker.COMFY_CACHE_DIR / f"{repo_id.replace('/', '__')}__{repo_digest}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        local_src = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                revision=revision,
                local_dir=str(cache_dir),
                token=hf_token or None,
            )
        )
        if target_path.exists() or target_path.is_symlink():
            target_path.unlink()
        try:
            target_path.symlink_to(local_src.resolve())
        except OSError:
            shutil.copy2(local_src, target_path)
    else:
        url = str(spec["url"])
        safe_url = _safe_log_url(url)
        print(f"下载 {label}：{safe_url}", flush=True)
        tmp = target_path.with_suffix(target_path.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "ColabStudio/2.1"})
        try:
            with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                last_pct = -10
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    if total > 0:
                        pct = int(done * 100 / total)
                        if pct >= last_pct + 10:
                            last_pct = pct
                            print(f"下载 {label}: {pct}% ({done // 1048576}/{total // 1048576} MB)", flush=True)
            os.replace(tmp, target_path)
        except urllib.error.HTTPError as exc:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"下载 {label} 失败（HTTP {exc.code}）：{safe_url}") from None
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    # Touch directory mtime so ComfyUI's folder_paths picks up the new file immediately
    try:
        os.utime(models_sub, None)
    except OSError:
        pass
    return target_name


def build_comfy_prompt(
    job: dict,
    files: dict[str, Any],
    has_ref: bool,
    ref_image_name: str = "colab_ref.png",
    ref_image_names: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Build a ComfyUI /prompt API graph and human-readable node labels with collision-free IDs."""
    names = [n for n in (ref_image_names or []) if n]
    if not names and has_ref and ref_image_name:
        names = [ref_image_name]
    has_ref = bool(names)
    primary_ref = names[0] if names else ref_image_name
    comfy = job["comfy"]
    template = str(comfy.get("template") or "qwen-image-2.1")
    clip_type = str(comfy.get("clip_type") or "qwen_image")
    sampler = str(comfy.get("sampler") or "euler")
    scheduler = str(comfy.get("scheduler") or "simple")
    denoise = float(comfy.get("denoise", 1.0))

    width = int(job.get("width") or 1024)
    height = int(job.get("height") or 1536)
    steps = int(job.get("steps") or 35)
    cfg = float(job.get("cfg") or 5.0)
    seed = int(job["seed"]) if job.get("seed") is not None else 42
    prompt_text = str(job["prompt"])
    negative_text = str(job.get("negative") or "")

    diff_file = str(files["diffusion"])
    te_file = str(files["text_encoder"])
    vae_file = str(files["vae"])
    lora_files = list(files.get("loras") or [])

    allocator = _NodeIdAllocator()
    graph: dict[str, Any] = {}
    labels: dict[str, str] = {}

    if diff_file.lower().endswith(".gguf"):
        graph["1"] = {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": diff_file}}
    else:
        graph["1"] = {"class_type": "UNETLoader", "inputs": {"unet_name": diff_file, "weight_dtype": "default"}}
    labels["1"] = "加载扩散模型"

    graph["2"] = {
        "class_type": "CLIPLoader",
        "inputs": {"clip_name": te_file, "type": clip_type, "device": "default"},
    }
    labels["2"] = "加载文本编码器"

    graph["3"] = {"class_type": "VAELoader", "inputs": {"vae_name": vae_file}}
    labels["3"] = "加载 VAE"

    model_ref: list[Any] = ["1", 0]
    for idx, lf in enumerate(lora_files):
        nid = allocator.alloc(10 + idx, start=10)
        graph[nid] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": lf["filename"],
                "strength_model": float(lf["scale"]),
            },
        }
        labels[nid] = f"加载 LoRA #{idx + 1}"
        model_ref = [nid, 0]

    if template == "qwen-image-2.1":
        graph["20"] = {
            "class_type": "QwenImage21Cache",
            "inputs": {"model": model_ref, "device": "auto", "dtype": "default"},
        }
        labels["20"] = "初始化 Qwen 2.1 KV Cache"

        graph["21"] = {
            "class_type": "ModelSamplingFlux",
            "inputs": {
                "model": ["20", 0],
                "max_shift": 0.6935483870967742,
                "base_shift": 0.5,
                "width": width,
                "height": height,
            },
        }
        labels["21"] = "配置采样偏移"

        graph["22"] = {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        }
        labels["22"] = "准备潜空间"

        enc_inputs: dict[str, Any] = {
            "clip": ["2", 0],
            "prompt": prompt_text,
            "negative_prompt": negative_text,
            "resolution": max(width, height),
        }
        if has_ref:
            enc_inputs["vae"] = ["3", 0]
            for idx, rname in enumerate(names[:16]):
                if idx == 0:
                    load_nid, join_nid = "23", "24"
                else:
                    load_nid = allocator.alloc(30 + idx * 2, start=30)
                    join_nid = allocator.alloc(31 + idx * 2, start=30)
                graph[load_nid] = {"class_type": "LoadImage", "inputs": {"image": rname}}
                labels[load_nid] = f"读取参考图 #{idx + 1}" if len(names) > 1 else "读取参考图"
                graph[join_nid] = {
                    "class_type": "JoinImageWithAlpha",
                    "inputs": {"image": [load_nid, 0], "alpha": [load_nid, 1]},
                }
                labels[join_nid] = f"准备参考图 #{idx + 1} 通道" if len(names) > 1 else "准备参考图通道"
                enc_inputs[f"images.image_{idx + 1}"] = [join_nid, 0]

        graph["25"] = {"class_type": "TextEncodeQwenImage21", "inputs": enc_inputs}
        labels["25"] = "编码提示词" + (
            f"与 {len(names)} 张参考图" if len(names) > 1 else "与参考图" if has_ref else ""
        )

        graph["26"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": ["21", 0],
                "positive": ["25", 0],
                "negative": ["25", 1],
                "latent_image": ["22", 0],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": sampler,
                "scheduler": scheduler,
                "denoise": denoise,
            },
        }
        labels["26"] = "正在采样出图"

    elif template == "flux":
        graph["20"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt_text}}
        labels["20"] = "编码正向提示词"
        graph["21"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}}
        labels["21"] = "编码空负向提示词"
        graph["25"] = {
            "class_type": "FluxGuidance",
            "inputs": {"conditioning": ["20", 0], "guidance": cfg},
        }
        labels["25"] = "配置 Flux Guidance"
        if has_ref:
            graph["23"] = {"class_type": "LoadImage", "inputs": {"image": primary_ref}}
            labels["23"] = "读取参考图"
            graph["22"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["23", 0], "vae": ["3", 0]}}
            labels["22"] = "编码参考图潜空间"
        else:
            graph["22"] = {
                "class_type": "EmptySD3LatentImage",
                "inputs": {"width": width, "height": height, "batch_size": 1},
            }
            labels["22"] = "准备潜空间"
        graph["26"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": model_ref,
                "positive": ["25", 0],
                "negative": ["21", 0],
                "latent_image": ["22", 0],
                "seed": seed,
                "steps": steps,
                "cfg": 1.0,
                "sampler_name": sampler,
                "scheduler": scheduler,
                "denoise": denoise,
            },
        }
        labels["26"] = "正在采样出图"

    else:  # sd-generic
        graph["20"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt_text}}
        labels["20"] = "编码正向提示词"
        graph["21"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": negative_text}}
        labels["21"] = "编码负向提示词"
        if has_ref:
            graph["23"] = {"class_type": "LoadImage", "inputs": {"image": primary_ref}}
            labels["23"] = "读取参考图"
            graph["22"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["23", 0], "vae": ["3", 0]}}
            labels["22"] = "编码参考图潜空间"
        else:
            graph["22"] = {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": width, "height": height, "batch_size": 1},
            }
            labels["22"] = "准备潜空间"
        graph["26"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": model_ref,
                "positive": ["20", 0],
                "negative": ["21", 0],
                "latent_image": ["22", 0],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": sampler,
                "scheduler": scheduler,
                "denoise": denoise,
            },
        }
        labels["26"] = "正在采样出图"

    graph["27"] = {"class_type": "VAEDecode", "inputs": {"samples": ["26", 0], "vae": ["3", 0]}}
    labels["27"] = "VAE 解码图像"
    graph["28"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["27", 0], "filename_prefix": "colab_studio"},
    }
    labels["28"] = "保存输出图像"
    return graph, labels


def _comfy_vram_used_gb(worker: Any) -> float | None:
    """Read ComfyUI child process VRAM usage from /system_stats (in GiB)."""
    try:
        stats = worker._comfy_http("/system_stats", timeout=3.0)
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return None
    devices = stats.get("devices") if isinstance(stats, dict) else None
    if not isinstance(devices, list):
        return None
    for dev in devices:
        if not isinstance(dev, dict):
            continue
        dtype = str(dev.get("type") or "").lower()
        if dtype and dtype != "cuda":
            continue
        torch_total = dev.get("torch_vram_total")
        if isinstance(torch_total, (int, float)) and not isinstance(torch_total, bool) and torch_total > 0:
            return round(float(torch_total) / 1024**3, 2)
        vtotal = dev.get("vram_total")
        vfree = dev.get("vram_free")
        if (
            isinstance(vtotal, (int, float))
            and isinstance(vfree, (int, float))
            and not isinstance(vtotal, bool)
            and not isinstance(vfree, bool)
            and vtotal > 0
        ):
            return round(max(0.0, float(vtotal) - float(vfree)) / 1024**3, 2)
    return None


def run_comfy_image_job(worker: Any, job: dict, hf_token: str | None, vram_gb: float) -> None:
    import websocket
    from PIL import Image

    worker._clear_cache()
    comfy = job["comfy"]
    diff_spec = comfy.get("diffusion") if isinstance(comfy, dict) else {}
    needs_gguf = isinstance(diff_spec, dict) and any(
        str(diff_spec.get(k) or "").lower().endswith(".gguf") for k in ("filename", "basename", "url")
    )
    worker.ensure_comfy_env(require_gguf=needs_gguf)

    diff_name = worker._download_comfy_asset(comfy["diffusion"], "diffusion_models", "扩散模型", hf_token)
    if diff_name.lower().endswith(".gguf"):
        if not needs_gguf:
            worker.ensure_comfy_env(require_gguf=True)
        needs_gguf = True
    te_name = worker._download_comfy_asset(comfy["text_encoder"], "text_encoders", "文本编码器", hf_token)
    vae_name = worker._download_comfy_asset(comfy["vae"], "vae", "VAE", hf_token)

    loras_mod = worker._worker_module("worker_loras")
    lora_files = []
    for idx, item in enumerate(worker._normalize_loras(job.get("loras"))):
        repo_id = item["repo_id"]
        weight_name = item["weight_name"]
        if not weight_name:
            from huggingface_hub import list_repo_files

            files = list_repo_files(repo_id, revision=item.get("revision", "main"), token=hf_token or None)
            weight_name = loras_mod.select_lora_weight_file(list(files))
            if not weight_name:
                raise RuntimeError(f"LoRA 仓库 {repo_id} 中未找到 .safetensors 文件")
        lspec = {
            "source": "hf",
            "repo_id": repo_id,
            "filename": weight_name,
            "revision": item.get("revision", "main"),
            "basename": weight_name.rsplit("/", 1)[-1],
        }
        local_lora = worker._download_comfy_asset(lspec, "loras", f"LoRA #{idx + 1}", hf_token)
        lora_files.append({"filename": local_lora, "scale": item["scale"]})

    ref_names: list[str] = []
    created_ref_paths: list[Path] = []
    try:
        ref_paths = worker._load_ref_paths(job)
        if ref_paths:
            inp_dir = worker.COMFY_DIR / "input"
            inp_dir.mkdir(parents=True, exist_ok=True)
            ts_tag = int(time.time() * 1000) % 1000000
            sizes: list[str] = []
            for idx, rp in enumerate(ref_paths):
                with Image.open(rp) as src_img:
                    img = src_img.copy()
                if img.mode not in ("RGB", "RGBA"):
                    img = img.convert("RGBA")
                rname = f"colab_ref_{ts_tag}_{idx}.png"
                rpath = inp_dir / rname
                img.save(rpath, format="PNG")
                created_ref_paths.append(rpath)
                ref_names.append(rname)
                sizes.append(str(img.size))
            print(f"启用 ComfyUI 参考图编辑（{len(ref_names)} 张）：{', '.join(sizes)}", flush=True)

        prev_req_gguf = worker._CACHE.get("comfy_require_gguf")
        worker._CACHE["comfy_require_gguf"] = needs_gguf
        try:
            worker._ensure_comfy_server(vram_gb)
        finally:
            if prev_req_gguf is None:
                worker._CACHE.pop("comfy_require_gguf", None)
            else:
                worker._CACHE["comfy_require_gguf"] = prev_req_gguf

        comfy_sig = (
            diff_name,
            te_name,
            vae_name,
            tuple((x["filename"], x["scale"]) for x in lora_files),
        )
        if worker._CACHE.get("comfy_sig") is not None and worker._CACHE.get("comfy_sig") != comfy_sig:
            try:
                worker._comfy_http("/free", {"unload_models": True, "free_memory": True}, timeout=10.0)
                print("ComfyUI 模型组合变化，先卸载旧权重…", flush=True)
            except (urllib.error.URLError, OSError, TimeoutError, ValueError):
                pass
        worker._CACHE["comfy_sig"] = comfy_sig

        graph, labels = worker._build_comfy_prompt(
            job,
            {"diffusion": diff_name, "text_encoder": te_name, "vae": vae_name, "loras": lora_files},
            has_ref=bool(ref_names),
            ref_image_name=ref_names[0] if ref_names else "colab_ref.png",
            ref_image_names=ref_names,
        )
        client_id = uuid.uuid4().hex
        ws = websocket.create_connection(f"ws://127.0.0.1:{worker.COMFY_PORT}/ws?clientId={client_id}", timeout=60)
        prompt_id = ""
        try:
            try:
                resp = worker._comfy_http("/prompt", {"prompt": graph, "client_id": client_id}, timeout=30.0)
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", "replace")[:800]
                raise RuntimeError(f"ComfyUI 校验工作流失败（HTTP {exc.code}）：{err_body}") from exc
            if isinstance(resp, dict) and resp.get("node_errors"):
                raise RuntimeError(f"ComfyUI 节点校验失败：{json.dumps(resp['node_errors'], ensure_ascii=False)[:600]}")
            prompt_id = str(resp.get("prompt_id") or "")
            if not prompt_id:
                raise RuntimeError(f"ComfyUI 未返回 prompt_id：{resp}")

            step_t0 = 0.0
            last_node = ""
            prog_last_val = 0
            prog_last_t = 0.0
            prog_dts: list[float] = []
            while True:
                try:
                    raw_msg = ws.recv()
                except websocket.WebSocketTimeoutException:
                    hist = worker._comfy_http(f"/history/{prompt_id}", timeout=10.0)
                    if isinstance(hist, dict) and prompt_id in hist:
                        break
                    continue
                if not isinstance(raw_msg, str):
                    continue
                msg = json.loads(raw_msg)
                mtype = msg.get("type")
                mdata = msg.get("data") or {}
                if mdata.get("prompt_id") and mdata.get("prompt_id") != prompt_id:
                    continue
                if mtype == "executing":
                    node = mdata.get("node")
                    if node is None:
                        break
                    if node != last_node:
                        last_node = str(node)
                        step_t0 = time.monotonic()
                        prog_last_val = 0
                        prog_last_t = 0.0
                        prog_dts.clear()
                        print(f"ComfyUI：{labels.get(last_node, '执行节点 ' + last_node)}…", flush=True)
                elif mtype == "progress":
                    val = int(mdata.get("value") or 0)
                    mx = max(1, int(mdata.get("max") or 1))
                    pct = int(round(val * 100 / mx))
                    now = time.monotonic()
                    if prog_last_val > 0 and val > prog_last_val:
                        prog_dts.append(max(0.001, (now - prog_last_t) / (val - prog_last_val)))
                    elif val < prog_last_val:
                        prog_dts.clear()
                    prog_last_val, prog_last_t = val, now
                    if prog_dts:
                        step_s = statistics.median(prog_dts[-6:])
                        rem = int(max(0, mx - val) * step_s)
                        elap = int(max(0.0, now - (step_t0 or now)))
                        rate_txt = f"{step_s:.1f}s/step" if step_s >= 1.0 else f"{1.0 / max(0.001, step_s):.2f}it/s"
                        tail = f" [{elap // 60:02d}:{elap % 60:02d}<{rem // 60:02d}:{rem % 60:02d}, {rate_txt}]"
                    else:
                        tail = ""
                    print(
                        f"ComfyUI 采样: {pct:3d}%|{'█' * (pct // 10)}{' ' * (10 - pct // 10)}| {val}/{mx}{tail}",
                        flush=True,
                    )
                elif mtype == "execution_error":
                    ntype = mdata.get("node_type") or mdata.get("node_id") or "unknown"
                    emsg = mdata.get("exception_message") or str(mdata)
                    low_emsg = str(emsg).lower()
                    if "out of memory" in low_emsg or ("cuda" in low_emsg and "oom" in low_emsg):
                        worker._stop_comfy_server(reason="ComfyUI 显存溢出，重启以释放显存")
                    raise RuntimeError(f"ComfyUI 执行失败（{ntype}）：{emsg}")
        except KeyboardInterrupt:
            try:
                worker._comfy_http("/interrupt", {}, timeout=5.0)
            except (urllib.error.URLError, OSError, TimeoutError):
                pass
            raise
        finally:
            try:
                ws.close()
            except OSError:
                pass

        hist = worker._comfy_http(f"/history/{prompt_id}", timeout=15.0)
        entry = hist.get(prompt_id) if isinstance(hist, dict) else None
        outputs = (entry or {}).get("outputs") or {}
        saved_file: Path | None = None
        for node_out in outputs.values():
            imgs = node_out.get("images") if isinstance(node_out, dict) else None
            if imgs:
                info = imgs[0]
                sub = str(info.get("subfolder") or "").strip("/")
                fname = str(info.get("filename") or "")
                cand = (worker.COMFY_DIR / "output" / sub / fname) if sub else (worker.COMFY_DIR / "output" / fname)
                if cand.exists():
                    saved_file = cand
                    break
        if not saved_file:
            raise RuntimeError("ComfyUI 已完成但未找到输出图片")

        out_path = worker.Path("/content/generated.png")
        with Image.open(saved_file) as img:
            img.save(out_path, format="PNG")
            worker._save_thumb(img)
            size = img.size
        comfy_vram = _comfy_vram_used_gb(worker)
        vram_suffix = f" comfy_vram_gb={comfy_vram}" if comfy_vram is not None else ""
        print(f"saved_image {size} engine=comfyui{vram_suffix}", flush=True)
    finally:
        for rpath in created_ref_paths:
            try:
                rpath.unlink(missing_ok=True)
            except OSError:
                pass
