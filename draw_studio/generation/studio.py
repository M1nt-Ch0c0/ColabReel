"""Generation queue, reference slots and Colab runtime coordination."""
from __future__ import annotations

import base64
import collections
import errno
import hashlib
import inspect
import io
import json
import os
import random
import re
import shutil
import tempfile
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from ..colab import WORKER_SCRIPT
from ..colab.client import ColabBackend
from ..colab.h3_telemetry import append_event, calibration, eta_rate, summarize
from ..errors import LlmError, StateConflict
from ..gallery import Store
from ..llm import Providers, chat
from ..logs import LogBuffer, redact_secrets
from ..proxy import ProxyProfiles
from ..workflows.prompt_rules import PromptConversation, build_rewrite_prompt, load_h3_guide
from .catalog import (
    COMFY_PRESETS_MAX, DEFAULTS, GPUS, LIMITS, QUEUE_MAX, RECENT_MODELS_MAX, STUDIO_PRESETS_MAX,
    VIDEO_WORKFLOWS,
)
from .lora_compat import LoraMismatch, inspect_loras, list_files
from .parameters import (
    as_float, as_int, clamp, comfy_template_by_id, expand_prompt_wildcards, normalize_comfy_config,
    normalize_grab, normalize_h3_precision, normalize_idle_minutes, normalize_loras, normalize_video_offload_mode,
    snap_size, validate_image_model, validate_video_model,
)
from .video_reference import VIDEO_TASKS, probe_reference_video, reference_prompt
from .masked_edit import MaskedEdit, source_image
from ..media import image_thumbnail


if TYPE_CHECKING:
    from colab_cli.state import SessionState


def _h3_progress(event, total, denoise_start_s=None):
    """Show real worker boundaries. Percentages apply only to completed denoiser calls."""
    if event["event"] not in ("stage_start", "heartbeat"):
        return None
    stage = event.get("stage") or ""
    if stage == "denoise.denoise":
        if not total:  # shadow execution or lost plan event
            done = event.get("forwards_finished", 0)
            step_s = event.get("step_s")
            rate = ""
            if type(step_s) in (int, float) and 0 < step_s < float("inf"):
                rate = f"{step_s:.1f}s/step" if step_s >= 1.0 else f"{1.0 / max(0.001, step_s):.2f}step/s"
            return dict(label="H3 去噪", pct=None, detail=f"已完成 {done} 轮" if done else "", rate=rate)
        done = min(total, event.get("forwards_finished", 0))
        step_s = event.get("step_s")
        if (type(step_s) not in (int, float) or step_s <= 0) and done > 0 and denoise_start_s is not None:
            elapsed_s = event.get("elapsed_s")
            if type(elapsed_s) in (int, float) and elapsed_s > denoise_start_s:
                step_s = (elapsed_s - denoise_start_s) / done
        step_rate = ""
        if type(step_s) in (int, float) and 0 < step_s < float("inf"):
            step_rate = f"{step_s:.1f}s/step" if step_s >= 1.0 else f"{1.0 / max(0.001, step_s):.2f}step/s"
        eta = eta_rate(event)
        rate = f"{step_rate} · {eta}" if (step_rate and eta) else (step_rate or eta)
        return dict(label="H3 去噪", pct=round(100 * done / total),
                    detail=f"{done}/{total}", rate=rate)
    label = {"probe": "评估资源", "load": "加载模型", "media": "读取素材", "before_encode": "准备编码",
             "text_encoder": "编码提示词", "vae_encoder": "编码素材", "denoise": "准备去噪",
             "decode": "解码音视频", "export": "封装视频"}.get(stage.split(".")[0])
    if label:
        return dict(label="H3 " + label, pct=None, detail="", rate="")


_MINOR_MARKERS = (
    "未成年", "未满18", "未满 18", "未满十八", "幼女", "幼童", "幼男",
    "萝莉", "正太", "小学生", "初中生", "儿童", "小孩", "女童", "男童",
    "loli", "lolita", "shota", "underage", "preteen", "child porn",
)
_SEXUAL_MARKERS = (
    "裸", "色情", "性爱", "性交", "强奸", "口交", "自慰", "精液",
    "nsfw", "nude", "naked", "porn", "erotic", "sex",
)


def _has_marker(text: str, markers: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(marker.lower() in lowered for marker in markers)


def _minor_sexual_request(text: str) -> bool:
    """True when one request clearly pairs a minor with sexual content."""
    raw = str(text or "")
    if not raw.strip():
        return False
    if not _has_marker(raw, _MINOR_MARKERS) or not _has_marker(raw, _SEXUAL_MARKERS):
        return False
    window = 24
    lowered = raw.lower()
    minor_at = [i for marker in _MINOR_MARKERS for i in _find_all(lowered, marker.lower())]
    sexual_at = [i for marker in _SEXUAL_MARKERS for i in _find_all(lowered, marker.lower())]
    return any(abs(a - b) <= window for a in minor_at for b in sexual_at)


def _find_all(haystack: str, needle: str) -> list[int]:
    if not needle:
        return []
    found = []
    start = 0
    while True:
        at = haystack.find(needle, start)
        if at < 0:
            return found
        found.append(at)
        start = at + len(needle)


_REFUSAL_PREFIXES = (
    "抱歉", "对不起", "我不能", "我无法", "无法为", "无法协助", "不能协助",
    "不能提供", "无法提供", "作为ai", "作为 ai", "i can't", "i cannot",
    "i'm sorry", "i am sorry", "sorry,", "i must refuse", "i won't",
)


SESSION_NAME = "colab-studio"


def _can_retry(job: dict) -> bool:
    return job.get("status") == "error" and bool(job.get("retryable")) and not job.get("retried_as")


def _held_only(payload: dict) -> bool:
    return bool(payload.get("held_only") or payload.get("workflow_run_id") or payload.get("runtime_endpoint"))


def _opt_str_id(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text or None


class Studio:
    """Owns the job queue (persisted to disk) and the Colab runtime lifecycle."""

    def __init__(self, root: Path, secret: dict, colab: ColabBackend, store: Store, log: LogBuffer, idle_seconds: int) -> None:
        self.root = root
        self.secret = secret
        self.llm = Providers(root)
        self.colab = colab
        self.store = store
        self.log = log
        self.worker_path = WORKER_SCRIPT
        self.refs_path = root / "refs.json"
        self.refs_dir = root / "refs"
        self.queue_state_path = store.out / "queue.json"
        self.queue_refs_dir = store.out / "queue_refs"
        self._lock = threading.RLock()
        self._work = threading.Condition(self._lock)
        self._schedule_revision = 0
        self._release_lock = threading.Lock()
        self._releasing: set[str] = set()
        self._releasing_all = False
        self._closing = False
        self.phase = "idle"  # idle | starting | ready | generating | stopping | error
        self.error = ""
        self._error_id: str | None = None
        self.active_gpu = ""
        self.idle_seconds = idle_seconds
        self.idle_deadline = 0.0
        self._idle_timer: threading.Timer | None = None
        self._queue: collections.deque[dict] = collections.deque()
        self._running: dict[str, dict] = {}
        self._history: collections.deque[dict] = collections.deque(maxlen=100)
        self._runner: threading.Thread | None = None
        self._grab_canceled = False
        self._grabbing = False
        self._grab_progress: dict | None = None
        self._grab_plan: dict | None = None  # Automatic grab requested by a queued job.
        self._job_seq = 0
        self.on_job_finished: Callable[[dict], None] | None = None
        self._recent_models: list[str] = []
        self._recent_loras: list[dict] = []
        self._comfy_presets: list[dict] = []
        self._studio_presets: list[dict] = []
        self._remote_ref_cache: dict[tuple[str, str], set[str]] = {}
        self.dsh = None
        self.prompt_turn = None
        self.proxies = ProxyProfiles(root, secret, self.queue_state_path, on_change=self._proxy_changed, log=log)

    def _proxy_changed(self) -> None:
        if hasattr(self.colab, "clear_gpu_health"):
            self.colab.clear_gpu_health()
        else:
            self.colab.invalidate_status()
        if self.dsh is not None:
            self.dsh.notify_providers_changed()

    # ── recent models & ComfyUI presets ───────────────────────────────

    def check_loras(self, payload: dict) -> list[dict]:
        if not payload.get("loras"):
            return []
        token = self.colab.get_hf_token(self.secret.get("hf_token") or "")
        return inspect_loras(payload, token)

    @staticmethod
    def _lora_key(payload: dict) -> str:
        return json.dumps([payload.get(k) for k in ("mode", "model", "engine", "comfy", "loras")], sort_keys=True)

    def prefetch_lora_checks(self, payloads) -> dict:
        """Read remote evidence outside the queue/approval lock for immutable job recipes."""
        checks = {}
        for payload in payloads:
            if payload.get("loras"):
                key = self._lora_key(payload)
                if key not in checks:
                    checks[key] = self.check_loras(payload)
        return checks

    def resolve_loras(self, payload: dict, prefetched=None) -> list[dict]:
        rows = normalize_loras(payload.get("loras"))
        checks = prefetched.get(self._lora_key(payload)) if prefetched else None
        if checks is None:
            checks = self.check_loras(payload)
        for row, result in zip(rows, checks, strict=True):
            if result["status"] == "mismatch":
                raise LoraMismatch(f"LoRA {row['repo_id']} / {result['weight_name']} 不匹配：{result['reason']}")
            row["weight_name"] = result["weight_name"]
            if result["revision"] != "main":
                row["revision"] = result["revision"]
        return rows

    def _remember_loras_locked(self, rows: list[dict]) -> None:
        def identity(row):
            return row["repo_id"], row.get("revision", "main"), row["weight_name"]

        seen = set()
        recent = []
        for row in [*rows, *self._recent_loras]:
            key = identity(row)
            if key not in seen:
                seen.add(key)
                recent.append(row)
        self._recent_loras = recent[:RECENT_MODELS_MAX]

    def recent_loras(self) -> list[dict]:
        with self._lock:
            return list(self._recent_loras)

    def save_recent_lora(self, raw) -> list[dict]:
        rows = normalize_loras([raw])
        if not rows:
            raise ValueError("请先填写 LoRA 仓库")
        with self._lock:
            previous = self._recent_loras
            self._remember_loras_locked(rows)
            try:
                self._save_state_locked(strict=True)
            except Exception:
                self._recent_loras = previous
                raise
            return list(self._recent_loras)

    def recent_models(self) -> list[str]:
        with self._lock:
            return list(self._recent_models)

    def add_recent_model(self, raw_model: str) -> list[str]:
        model = validate_image_model(raw_model)
        with self._lock:
            self._recent_models = [m for m in self._recent_models if m != model]
            self._recent_models.insert(0, model)
            del self._recent_models[RECENT_MODELS_MAX:]
            self._save_state_locked()
            return list(self._recent_models)

    def remove_recent_model(self, raw_model: str) -> list[str]:
        model = str(raw_model or "").strip().strip("/")
        with self._lock:
            before = len(self._recent_models)
            self._recent_models = [m for m in self._recent_models if m != model]
            if len(self._recent_models) != before:
                self._save_state_locked()
            return list(self._recent_models)

    def comfy_presets(self) -> list[dict]:
        with self._lock:
            return [dict(p) for p in self._comfy_presets]

    def save_comfy_preset(self, body: dict) -> tuple[dict, list[dict]]:
        name = str(body.get("name") or "").strip()
        if not name or len(name) > 60:
            raise ValueError("组合名称不能为空且不超过 60 字")
        comfy_cfg = normalize_comfy_config(body.get("comfy") if isinstance(body.get("comfy"), dict) else body, body)
        loras = normalize_loras(body.get("loras"))
        tpl_def = comfy_template_by_id(comfy_cfg["template"])["defaults"]
        try:
            width = snap_size(as_int(body.get("width"), tpl_def["width"]) or tpl_def["width"])
            height = snap_size(as_int(body.get("height"), tpl_def["height"]) or tpl_def["height"])
            steps = int(clamp(as_int(body.get("steps"), tpl_def["steps"]), LIMITS["steps_min"], LIMITS["steps_max"]))
            cfg = round(clamp(as_float(body.get("cfg"), tpl_def["cfg"]), LIMITS["cfg_min"], LIMITS["cfg_max"]), 2)
        except (TypeError, ValueError) as exc:
            raise ValueError("组合参数格式不对") from exc

        req_id = str(body.get("id") or "").strip()
        if req_id.startswith("builtin:"):
            req_id = ""
        if req_id and not re.fullmatch(r"cp_[A-Za-z0-9_-]{4,40}", req_id):
            raise ValueError("无效的组合 ID")

        now = int(time.time())
        preset_id = req_id or f"cp_{now % 1000000:06d}_{random.randint(1000, 9999)}"
        entry = {
            "id": preset_id,
            "builtin": False,
            "name": name,
            "template": comfy_cfg["template"],
            "clip_type": comfy_cfg["clip_type"],
            "diffusion": comfy_cfg["diffusion"]["raw"],
            "text_encoder": comfy_cfg["text_encoder"]["raw"],
            "vae": comfy_cfg["vae"]["raw"],
            "loras": loras,
            "sampler": comfy_cfg["sampler"],
            "scheduler": comfy_cfg["scheduler"],
            "denoise": comfy_cfg["denoise"],
            "steps": steps,
            "cfg": cfg,
            "width": width,
            "height": height,
            "updated_at": now,
        }
        with self._lock:
            self._comfy_presets = [
                p for p in self._comfy_presets
                if p.get("id") != preset_id and p.get("name") != name
            ]
            self._comfy_presets.insert(0, entry)
            del self._comfy_presets[COMFY_PRESETS_MAX:]
            self._save_state_locked()
            return dict(entry), [dict(p) for p in self._comfy_presets]

    def delete_comfy_preset(self, preset_id: str) -> tuple[bool, list[dict]]:
        pid = str(preset_id or "").strip()
        with self._lock:
            before = len(self._comfy_presets)
            self._comfy_presets = [p for p in self._comfy_presets if p.get("id") != pid]
            removed = len(self._comfy_presets) != before
            if removed:
                self._save_state_locked()
            return removed, [dict(p) for p in self._comfy_presets]

    # ── SwarmUI-style general studio parameter presets ────────────────

    def studio_presets(self) -> list[dict]:
        with self._lock:
            return [dict(p) for p in self._studio_presets]

    def save_studio_preset(self, body: dict) -> tuple[dict, list[dict]]:
        name = str(body.get("name") or "").strip()
        if not name or len(name) > 60:
            raise ValueError("预设名称不能为空且不超过 60 字")
        mode = "video" if body.get("mode") == "video" else "image"
        d = DEFAULTS[mode]
        valid_gpus = {g["id"] for g in GPUS}
        gpu = str(body.get("gpu") or DEFAULTS["gpu"]).upper().strip()
        if gpu not in valid_gpus:
            gpu = DEFAULTS["gpu"]
        try:
            width = snap_size(as_int(body.get("width"), d["width"]) or d["width"])
            height = snap_size(as_int(body.get("height"), d["height"]) or d["height"])
            steps = int(clamp(as_int(body.get("steps"), d["steps"]), LIMITS["steps_min"], LIMITS["steps_max"]))
            cfg = round(clamp(as_float(body.get("cfg"), d["cfg"]), LIMITS["cfg_min"], LIMITS["cfg_max"]), 2)
        except (TypeError, ValueError) as exc:
            raise ValueError("预设参数格式不对") from exc

        req_id = str(body.get("id") or "").strip()
        if req_id.startswith("builtin:"):
            req_id = ""
        if req_id and not re.fullmatch(r"sp_[A-Za-z0-9_-]{4,40}", req_id):
            raise ValueError("无效的预设 ID")

        loras = normalize_loras(body.get("loras"))
        now = int(time.time())
        preset_id = req_id or f"sp_{now % 1000000:06d}_{random.randint(1000, 9999)}"
        entry: dict[str, Any] = {
            "id": preset_id,
            "builtin": False,
            "name": name,
            "mode": mode,
            "gpu": gpu,
            "width": width,
            "height": height,
            "steps": steps,
            "cfg": cfg,
            "negative": str(body.get("negative") or "")[: LIMITS["negative_max"]],
            "loras": loras,
            "hint": str(body.get("hint") or "").strip()[:120],
            "updated_at": now,
        }
        if mode == "video":
            entry["model"] = validate_video_model(body.get("model"))
            wf = str(body.get("workflow") or "t2va")
            entry["workflow"] = wf if wf in {w["id"] for w in VIDEO_WORKFLOWS} else "t2va"
            if wf == "ref2va" and body.get("video_task"):
                task = str(body["video_task"])
                if task not in VIDEO_TASKS:
                    raise ValueError("不支持的视频参考用途")
                entry["video_task"] = task
            try:
                frames = as_int(body.get("num_frames"), d["num_frames"])
            except (TypeError, ValueError) as exc:
                raise ValueError("帧数格式不对") from exc
            entry["num_frames"] = int(clamp(frames, LIMITS["frames_min"], LIMITS["frames_max"]))
            om = normalize_video_offload_mode(body.get("offload_mode"), body.get("auto_offload", True))
            entry["offload_mode"] = om
            entry["h3_precision"] = normalize_h3_precision(body.get("h3_precision"))
            entry["auto_offload"] = om != "none"
        else:
            engine = "comfyui" if str(body.get("engine") or "").strip().lower() == "comfyui" else "diffusers"
            entry["engine"] = engine
            if engine == "comfyui" and isinstance(body.get("comfy"), dict) and body["comfy"].get("diffusion"):
                cfg_c = normalize_comfy_config(body.get("comfy"), body)
                entry["comfy"] = {
                    "template": cfg_c["template"],
                    "clip_type": cfg_c["clip_type"],
                    "diffusion": cfg_c["diffusion"]["raw"],
                    "text_encoder": cfg_c["text_encoder"]["raw"],
                    "vae": cfg_c["vae"]["raw"],
                    "sampler": cfg_c["sampler"],
                    "scheduler": cfg_c["scheduler"],
                    "denoise": cfg_c["denoise"],
                }
            else:
                entry["engine"] = "diffusers"
                entry["model"] = validate_image_model(body.get("model"))
        with self._lock:
            self._studio_presets = [
                p for p in self._studio_presets
                if p.get("id") != preset_id and not (p.get("name") == name and p.get("mode") == mode)
            ]
            self._studio_presets.insert(0, entry)
            del self._studio_presets[STUDIO_PRESETS_MAX:]
            self._save_state_locked()
            return dict(entry), [dict(p) for p in self._studio_presets]

    def delete_studio_preset(self, preset_id: str) -> tuple[bool, list[dict]]:
        pid = str(preset_id or "").strip()
        with self._lock:
            before = len(self._studio_presets)
            self._studio_presets = [p for p in self._studio_presets if p.get("id") != pid]
            removed = len(self._studio_presets) != before
            if removed:
                self._save_state_locked()
            return removed, [dict(p) for p in self._studio_presets]

    # ── persistence ───────────────────────────────────────────────────

    def _ref_snapshot_path(self, job_id: str, slot: str) -> Path:
        return self.queue_refs_dir / f"{job_id}_{slot}.bin"

    def _write_job_refs(self, job: dict, video_path: Path | None = None) -> None:
        self.queue_refs_dir.mkdir(parents=True, exist_ok=True)
        if video_path:
            snapshot = self._ref_snapshot_path(job["id"], "video")
            try:
                os.link(video_path, snapshot)
            except OSError as exc:
                if exc.errno not in (errno.EXDEV, errno.EPERM, errno.ENOTSUP):
                    raise
                shutil.copyfile(video_path, snapshot)
        refs = job.get("ref_blobs") or ([job["first_ref"]] if job.get("first_ref") else [])
        if refs:
            p = self._ref_snapshot_path(job["id"], "first")
            tmp = p.with_suffix(".bin.tmp")
            tmp.write_bytes(refs[0])
            os.replace(tmp, p)
            for idx, blob in enumerate(refs[1:], start=1):
                ep = self._ref_snapshot_path(job["id"], f"ref_{idx}")
                etmp = ep.with_suffix(".bin.tmp")
                etmp.write_bytes(blob)
                os.replace(etmp, ep)
        last_blob = job.get("last_ref")
        if last_blob:
            lp = self._ref_snapshot_path(job["id"], "last")
            ltmp = lp.with_suffix(".bin.tmp")
            ltmp.write_bytes(last_blob)
            os.replace(ltmp, lp)

    def _cleanup_job_refs(self, job_id: str) -> None:
        for slot in ("first", "last", "video"):
            self._ref_snapshot_path(job_id, slot).unlink(missing_ok=True)
        if self.queue_refs_dir.exists():
            for p in self.queue_refs_dir.glob(f"{job_id}_ref_*.bin"):
                p.unlink(missing_ok=True)

    def _serialize_job(self, job: dict) -> dict:
        refs = job.get("ref_blobs") or ([job["first_ref"]] if job.get("first_ref") else [])
        out = {
            "id": job["id"],
            "payload": job["payload"],
            "runtime_endpoint": job.get("runtime_endpoint", ""),
            "runtime_gpu": job.get("runtime_gpu", ""),
            "status": job["status"],
            "stage": job.get("stage"),
            "created_at": job["created_at"],
            "started_at": job.get("started_at"),
            "finished_at": job.get("finished_at"),
            "round_id": job.get("round_id"),
            "error": job.get("error", ""),
            "has_first_blob": bool(refs),
            "ref_blob_count": len(refs),
            "has_last_blob": bool(job.get("last_ref")),
            "retryable": bool(job.get("retryable")),
            "retried_as": job.get("retried_as"),
        }
        return out

    def _remember_job(self, job: dict) -> None:
        if len(self._history) == self._history.maxlen:
            self._cleanup_job_refs(self._history[-1]["id"])
        self._history.appendleft(job)
        if self.on_job_finished:
            try:
                self.on_job_finished(job)
            except Exception as exc:
                self.log(f"任务结束回调失败：{exc}")

    def _save_state_locked(self, *, strict=False) -> None:
        try:
            self.queue_state_path.parent.mkdir(parents=True, exist_ok=True)
            running = [self._serialize_job(j) for j in self._running.values()]
            data = {
                "version": 2,
                "idle_minutes": 0 if self.idle_seconds <= 0 else int(
                    clamp(self.idle_seconds // 60, LIMITS["idle_minutes_min"], LIMITS["idle_minutes_max"])
                ),
                "job_seq": self._job_seq,
                "recent_models": list(self._recent_models),
                "recent_loras": self._recent_loras,
                "comfy_presets": list(self._comfy_presets),
                "studio_presets": list(self._studio_presets),
                "current": running[0] if running else None,
                "running": running,
                "queue": [self._serialize_job(j) for j in self._queue],
                "history": [self._serialize_job(j) for j in self._history],
                "grab_plan": self._grab_plan,
            }
            tmp = self.queue_state_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.queue_state_path)
        except Exception as exc:
            if strict:
                raise
            self.log(f"保存队列状态失败：{exc}")

    def recover(self) -> dict:
        """Restore persisted idle_minutes, job history, and queued jobs on startup."""
        recovered_queued = 0
        interrupted_id = None
        with self._lock:
            if not self.queue_state_path.exists():
                return {"queued": 0, "interrupted": None}
            try:
                data = json.loads(self.queue_state_path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    return {"queued": 0, "interrupted": None}
            except (OSError, json.JSONDecodeError) as exc:
                self.log(f"读取历史队列状态失败（已忽略）：{exc}")
                return {"queued": 0, "interrupted": None}

            saved_idle = data.get("idle_minutes")
            if saved_idle == 0:
                self.idle_seconds = 0
            elif isinstance(saved_idle, int) and not isinstance(saved_idle, bool):
                self.idle_seconds = int(clamp(saved_idle, LIMITS["idle_minutes_min"], LIMITS["idle_minutes_max"])) * 60
            saved_seq = data.get("job_seq")
            if isinstance(saved_seq, int) and saved_seq > self._job_seq:
                self._job_seq = saved_seq

            saved_loras = data.get("recent_loras")
            if isinstance(saved_loras, list):
                restored = []
                for row in saved_loras[:RECENT_MODELS_MAX]:
                    try:
                        restored.extend(normalize_loras([row]))
                    except ValueError:
                        continue
                self._remember_loras_locked(restored)
            saved_recent = data.get("recent_models")
            if isinstance(saved_recent, list):
                cleaned: list[str] = []
                for item in saved_recent:
                    try:
                        m = validate_image_model(item)
                        if m not in cleaned:
                            cleaned.append(m)
                    except ValueError:
                        continue
                self._recent_models = cleaned[:RECENT_MODELS_MAX]

            saved_cp = data.get("comfy_presets")
            if isinstance(saved_cp, list):
                cleaned_cp: list[dict] = []
                for item in saved_cp:
                    if isinstance(item, dict) and item.get("id") and item.get("name") and item.get("diffusion"):
                        cleaned_cp.append(dict(item))
                self._comfy_presets = cleaned_cp[:COMFY_PRESETS_MAX]

            saved_sp = data.get("studio_presets")
            if isinstance(saved_sp, list):
                cleaned_sp: list[dict] = []
                for item in saved_sp:
                    if isinstance(item, dict) and item.get("id") and item.get("name"):
                        cleaned_sp.append(dict(item))
                self._studio_presets = cleaned_sp[:STUDIO_PRESETS_MAX]

            # Restore history oldest-to-newest so appendleft ends with newest first
            self._history.clear()
            for item in reversed((data.get("history") or [])[:self._history.maxlen]):
                if isinstance(item, dict) and isinstance(item.get("payload"), dict) and item.get("id"):
                    item.setdefault("progress", None)
                    self._history.appendleft(item)

            # Mark any previously running job as interrupted
            running = data.get("running")
            if not isinstance(running, list):
                running = [data.get("current")]
            for prev_cur in running:
                if not (isinstance(prev_cur, dict) and isinstance(prev_cur.get("payload"), dict) and prev_cur.get("id")):
                    continue
                prev_cur["status"] = "error"
                prev_cur["error"] = "服务重启，任务已中断"
                prev_cur["finished_at"] = int(time.time())
                prev_cur["progress"] = None
                payload = prev_cur["payload"]
                if payload.get("mode") == "video":
                    attempts = self.memory_attempts(str(prev_cur["id"])) or []
                    if attempts and attempts[-1]["status"] == "running":
                        self._record_memory(prev_cur, dict(v=2, attempt=attempts[-1]["attempt"], seq=-1,
                                                           event="host_terminal", status="interrupted",
                                                           kernel_restart=None))
                prev_cur["retryable"] = (not payload.get("workflow_run_id") and not payload.get("operation_id")
                                         and (not payload.get("chain") or payload.get("chain_resolved", False)))
                self._remember_job(prev_cur)
                interrupted_id = interrupted_id or prev_cur["id"]
                self.log(f"上次服务重启中断了任务 {prev_cur['id']}，已记入历史")

            # Restore queued jobs and their reference snapshots
            self._queue.clear()
            active_ids: set[str] = set()
            for item in (data.get("queue") or [])[:QUEUE_MAX]:
                if not (isinstance(item, dict) and isinstance(item.get("payload"), dict) and item.get("id")):
                    continue
                jid = str(item["id"])
                job: dict[str, Any] = {
                    "id": jid,
                    "payload": item["payload"],
                    "workflow_run_id": _opt_str_id(item.get("workflow_run_id") if item.get("workflow_run_id") is not None else item["payload"].get("workflow_run_id")),
                    "workflow_step_id": _opt_str_id(item.get("workflow_step_id") if item.get("workflow_step_id") is not None else item["payload"].get("workflow_step_id")),
                    "status": "queued",
                    "stage": "waiting_for_gpu" if item["payload"].get("wait_for_gpu") else "queued",
                    "created_at": int(item.get("created_at") or time.time()),
                    "progress": None,
                    "first_ref": None,
                    "ref_blobs": [],
                    "last_ref": None,
                }
                missing_ref = False
                missing_video = bool(job["payload"].get("video_task")) and not self._ref_snapshot_path(jid, "video").is_file()
                ref_blob_count = int(item.get("ref_blob_count") or (1 if item.get("has_first_blob") else 0))
                if item.get("has_first_blob") or ref_blob_count > 0:
                    fp = self._ref_snapshot_path(jid, "first")
                    if fp.exists():
                        first_bytes = fp.read_bytes()
                        job["first_ref"] = first_bytes
                        blobs = [first_bytes]
                        for ridx in range(1, ref_blob_count):
                            ep = self._ref_snapshot_path(jid, f"ref_{ridx}")
                            if ep.exists():
                                blobs.append(ep.read_bytes())
                            else:
                                missing_ref = True
                        job["ref_blobs"] = blobs
                    else:
                        missing_ref = True
                if item.get("has_last_blob"):
                    lp = self._ref_snapshot_path(jid, "last")
                    if lp.exists():
                        job["last_ref"] = lp.read_bytes()
                    else:
                        missing_ref = True
                if missing_ref or missing_video:
                    job["status"] = "error"
                    job["error"] = "服务重启后参考视频快照丢失" if missing_video else "服务重启后参考图快照丢失"
                    job["finished_at"] = int(time.time())
                    self._cleanup_job_refs(jid)
                    self._remember_job(job)
                    continue
                job["recovered"] = True
                self._queue.append(job)
                active_ids.add(jid)
                recovered_queued += 1

            if isinstance(data.get("grab_plan"), dict) and any(j["payload"].get("wait_for_gpu") for j in self._queue):
                try:
                    self._grab_plan = normalize_grab(data["grab_plan"])
                except ValueError as exc:
                    self.log(f"未恢复抢卡计划：{exc}")

            # Prune orphan ref blobs
            active_ids.update(h["id"] for h in self._history if _can_retry(h))
            if self.queue_refs_dir.exists():
                for p in self.queue_refs_dir.iterdir():
                    if not p.is_file():
                        continue
                    jid = p.name.split("_", 1)[0]
                    if jid not in active_ids:
                        p.unlink(missing_ok=True)

            self._save_state_locked()

        if self.idle_seconds <= 0:
            self.cancel_idle()
        elif self.active_gpu and not recovered_queued:
            self.arm_idle()
        if recovered_queued:
            if self.colab.has_credentials():
                self.log(f"已从磁盘恢复 {recovered_queued} 个排队任务，自动继续执行")
                self.resume_queue()
            else:
                self.log(f"已从磁盘恢复 {recovered_queued} 个排队任务，完成 Colab 授权后自动继续执行")
        return {"queued": recovered_queued, "interrupted": interrupted_id}

    def resume_queue(self) -> bool:
        """Start the queue runner thread if there are pending jobs and Colab is authorized."""
        with self._lock:
            if not self._queue or not self.colab.has_credentials():
                return False
            return self._start_runner_locked()

    def _wake_runner_locked(self) -> None:
        self._schedule_revision += 1
        self._work.notify_all()

    def _start_runner_locked(self) -> bool:
        self._wake_runner_locked()
        if self._runner is not None and self._runner.is_alive():
            return False
        self._runner = threading.Thread(target=self._run_loop, name="colab-queue", daemon=True)
        self._runner.start()
        return True

    def shutdown(self) -> None:
        """Flush state cleanly before process exit."""
        with self._work:
            self._closing = True
            self._grab_canceled = True
            for job in self._running.values():
                job["cancel_requested"] = True
            runner = self._runner
            interrupt = bool(self._running)
            self.cancel_idle()
            self._save_state_locked()
            self._wake_runner_locked()
        if isinstance(runner, threading.Thread) and runner.is_alive():
            if interrupt:
                self.colab.interrupt_active()
            runner.join()
        with self._work:
            self._work.wait_for(lambda: not (self._grabbing or self._releasing_all or self._releasing))
        self.proxies.close()

    # ── references (multi-image list + dedicated last-frame slot) ─────

    def ref_file(self, slot: str) -> Path:
        return self.root / ("last_frame.bin" if slot == "last" else "reference.bin")

    def _ref_item_path(self, ref_id: str) -> Path:
        return self.refs_dir / f"{ref_id}.bin"

    def ref_item_file(self, ref_id: str) -> Path | None:
        rid = str(ref_id or "").strip()
        if rid == "legacy":
            f = self.ref_file("first")
            return f if f.exists() else None
        if not re.fullmatch(r"r[A-Za-z0-9_-]{4,32}", rid):
            return None
        p = self._ref_item_path(rid)
        return p if p.exists() else None

    def _refs_meta(self) -> dict:
        try:
            data = json.loads(self.refs_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_refs_meta_locked(self, meta: dict) -> None:
        mtmp = self.refs_path.with_suffix(".json.tmp")
        mtmp.write_text(json.dumps(meta), encoding="utf-8")
        os.replace(mtmp, self.refs_path)

    def _ref_items_locked(self) -> list[dict]:
        meta = self._refs_meta()
        raw_items = meta.get("items")
        items: list[dict] = []
        if isinstance(raw_items, list):
            for it in raw_items:
                if not isinstance(it, dict):
                    continue
                rid = str(it.get("id") or "").strip()
                if not re.fullmatch(r"r[A-Za-z0-9_-]{4,32}", rid):
                    continue
                p = self._ref_item_path(rid)
                if not p.exists():
                    continue
                items.append({
                    "id": rid,
                    "bytes": p.stat().st_size,
                    "source": str(it.get("source") or "upload"),
                    "updated_at": float(it.get("updated_at") or p.stat().st_mtime),
                })
        if not items:
            first_f = self.ref_file("first")
            if first_f.exists():
                finfo = meta.get("first") if isinstance(meta.get("first"), dict) else {}
                items.append({
                    "id": "legacy",
                    "bytes": first_f.stat().st_size,
                    "source": str(finfo.get("source") or "legacy"),
                    "updated_at": float(finfo.get("updated_at") or first_f.stat().st_mtime),
                })
        return items

    def _materialize_legacy_locked(self, items: list[dict]) -> list[dict]:
        """Promote a legacy reference.bin entry into refs/ before mutating the list."""
        if len(items) == 1 and items[0]["id"] == "legacy":
            first_f = self.ref_file("first")
            if first_f.exists():
                self.refs_dir.mkdir(parents=True, exist_ok=True)
                rid = f"r{int(time.time() * 1000) % 100000000:08d}_{random.randint(1000, 9999)}"
                dest = self._ref_item_path(rid)
                tmp = dest.with_suffix(".bin.tmp")
                tmp.write_bytes(first_f.read_bytes())
                os.replace(tmp, dest)
                items = [{
                    "id": rid,
                    "bytes": dest.stat().st_size,
                    "source": items[0]["source"],
                    "updated_at": items[0]["updated_at"],
                }]
            else:
                items = []
        return items

    def _sync_first_locked(self, items: list[dict], meta: dict) -> None:
        """Keep legacy reference.bin and meta['first'] in sync with items[0]."""
        first_f = self.ref_file("first")
        if items:
            head = items[0]
            src_path = self.ref_item_file(head["id"])
            if src_path and src_path.exists() and src_path != first_f:
                tmp = first_f.with_suffix(".bin.tmp")
                tmp.write_bytes(src_path.read_bytes())
                os.replace(tmp, first_f)
            meta["first"] = {"source": head["source"], "updated_at": head["updated_at"]}
            meta["items"] = [
                {"id": it["id"], "source": it["source"], "updated_at": it["updated_at"]}
                for it in items
            ]
        else:
            first_f.unlink(missing_ok=True)
            meta.pop("first", None)
            meta["items"] = []
        self._save_refs_meta_locked(meta)

    def ref_blobs(self) -> list[bytes]:
        with self._lock:
            blobs: list[bytes] = []
            for it in self._ref_items_locked():
                p = self.ref_item_file(it["id"])
                if p and p.exists():
                    blobs.append(p.read_bytes())
            return blobs

    def ref_count(self) -> int:
        with self._lock:
            return len(self._ref_items_locked())

    def refs_report(self) -> dict:
        with self._lock:
            meta = self._refs_meta()
            items = self._ref_items_locked()
            first_item = items[0] if items else None
            last_f = self.ref_file("last")
            last_info = meta.get("last") if isinstance(meta.get("last"), dict) else {}
            return {
                "first": {
                    "set": first_item is not None,
                    "bytes": first_item["bytes"] if first_item else 0,
                    "source": first_item["source"] if first_item else "",
                    "updated_at": first_item["updated_at"] if first_item else 0,
                },
                "last": {
                    "set": last_f.exists(),
                    "bytes": last_f.stat().st_size if last_f.exists() else 0,
                    "source": last_info.get("source") or ("legacy" if last_f.exists() else ""),
                    "updated_at": float(last_info.get("updated_at") or (last_f.stat().st_mtime if last_f.exists() else 0)),
                },
                "items": items,
                "video": meta.get("video"),
                "max": LIMITS["refs_max"],
            }

    def video_ref_file(self, ref_id: str) -> Path | None:
        with self._lock:
            entry = self._refs_meta().get("video")
            if not entry or entry["id"] != ref_id:
                return None
            return self.refs_dir / f"{ref_id}.mp4"

    def set_video_ref(self, data: bytes | Path, source: str) -> None:
        size = len(data) if isinstance(data, bytes) else data.stat().st_size
        if not 0 < size <= LIMITS["video_upload_max_mb"] * 1048576:
            raise ValueError(f"参考视频为空或超过 {LIMITS['video_upload_max_mb']} MB")
        self.refs_dir.mkdir(parents=True, exist_ok=True)
        ref_id = "v" + uuid.uuid4().hex
        path = self.refs_dir / f"{ref_id}.mp4"
        try:
            if isinstance(data, bytes):
                path.write_bytes(data)
            else:
                shutil.copyfile(data, path)
            duration = probe_reference_video(path)
            with self._lock:
                meta = self._refs_meta()
                previous = meta.get("video")
                meta["video"] = {"id": ref_id, "source": source, "bytes": size, "duration_s": duration}
                self._save_refs_meta_locked(meta)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        if previous:
            (self.refs_dir / f"{previous['id']}.mp4").unlink(missing_ok=True)

    def clear_video_ref(self, ref_id: str) -> None:
        with self._lock:
            meta = self._refs_meta()
            entry = meta.get("video")
            if entry:
                if entry["id"] != ref_id:
                    raise StateConflict("参考视频已更换，请刷新后重试")
                del meta["video"]
                self._save_refs_meta_locked(meta)
                (self.refs_dir / f"{ref_id}.mp4").unlink(missing_ok=True)

    def add_ref(self, data: bytes, source: str) -> dict:
        now = time.time()
        with self._lock:
            meta = self._refs_meta()
            items = self._materialize_legacy_locked(self._ref_items_locked())
            if len(items) >= LIMITS["refs_max"]:
                raise ValueError(f"最多可添加 {LIMITS['refs_max']} 张参考图，请先移除不需要的图片")
            self.refs_dir.mkdir(parents=True, exist_ok=True)
            rid = f"r{int(time.time() * 1000) % 100000000:08d}_{random.randint(1000, 9999)}"
            dest = self._ref_item_path(rid)
            tmp = dest.with_suffix(".bin.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, dest)
            entry = {"id": rid, "bytes": len(data), "source": source, "updated_at": now}
            items.append(entry)
            self._sync_first_locked(items, meta)
            total = len(items)
        self.log(f"已添加参考图 #{total}（{source}，{len(data) // 1024} KB）")
        return entry

    def replace_ref(self, ref_id: str, data: bytes, source: str) -> dict:
        now = time.time()
        with self._lock:
            meta = self._refs_meta()
            items = self._materialize_legacy_locked(self._ref_items_locked())
            idx = next((i for i, it in enumerate(items) if it["id"] == ref_id), -1)
            if idx < 0:
                if ref_id == "legacy" and items:
                    idx = 0
                else:
                    raise ValueError("未找到要替换的参考图")
            rid = items[idx]["id"]
            self.refs_dir.mkdir(parents=True, exist_ok=True)
            dest = self._ref_item_path(rid)
            tmp = dest.with_suffix(".bin.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, dest)
            items[idx] = {"id": rid, "bytes": len(data), "source": source, "updated_at": now}
            self._sync_first_locked(items, meta)
        self.log(f"已替换参考图 #{idx + 1}（{source}，{len(data) // 1024} KB）")
        return items[idx]

    def remove_ref(self, ref_id: str) -> bool:
        with self._lock:
            meta = self._refs_meta()
            items = self._ref_items_locked()
            if ref_id == "legacy":
                if not items or items[0]["id"] != "legacy":
                    return False
                self._sync_first_locked([], meta)
                return True
            kept = []
            removed = False
            for it in items:
                if it["id"] == ref_id:
                    self._ref_item_path(ref_id).unlink(missing_ok=True)
                    removed = True
                else:
                    kept.append(it)
            if not removed:
                return False
            self._sync_first_locked(kept, meta)
            return True

    def set_ref(self, slot: str, data: bytes, source: str) -> None:
        now = time.time()
        with self._lock:
            if slot == "last":
                tmp = self.ref_file("last").with_suffix(".bin.tmp")
                tmp.write_bytes(data)
                os.replace(tmp, self.ref_file("last"))
                meta = self._refs_meta()
                meta["last"] = {"source": source, "updated_at": now}
                self._save_refs_meta_locked(meta)
            else:
                meta = self._refs_meta()
                items = self._materialize_legacy_locked(self._ref_items_locked())
                self.refs_dir.mkdir(parents=True, exist_ok=True)
                if items:
                    rid = items[0]["id"]
                    dest = self._ref_item_path(rid)
                    tmp = dest.with_suffix(".bin.tmp")
                    tmp.write_bytes(data)
                    os.replace(tmp, dest)
                    items[0] = {"id": rid, "bytes": len(data), "source": source, "updated_at": now}
                else:
                    rid = f"r{int(time.time() * 1000) % 100000000:08d}_{random.randint(1000, 9999)}"
                    dest = self._ref_item_path(rid)
                    tmp = dest.with_suffix(".bin.tmp")
                    tmp.write_bytes(data)
                    os.replace(tmp, dest)
                    items = [{"id": rid, "bytes": len(data), "source": source, "updated_at": now}]
                self._sync_first_locked(items, meta)
        self.log(f"已设置{'尾帧' if slot == 'last' else '参考图 / 首帧'}（{source}，{len(data) // 1024} KB）")

    def clear_ref(self, slot: str) -> None:
        with self._lock:
            meta = self._refs_meta()
            if slot == "last":
                self.ref_file("last").unlink(missing_ok=True)
                meta.pop("last", None)
                self._save_refs_meta_locked(meta)
            else:
                for it in self._ref_items_locked():
                    if it["id"] != "legacy":
                        self._ref_item_path(it["id"]).unlink(missing_ok=True)
                self._sync_first_locked([], meta)

    def prepend_ref(self, data: bytes, source: str) -> dict:
        now = time.time()
        with self._lock:
            meta = self._refs_meta()
            items = self._materialize_legacy_locked(self._ref_items_locked())
            existing_idx = next((i for i, it in enumerate(items) if it.get("source") == source), -1)
            if existing_idx >= 0:
                rid = items.pop(existing_idx)["id"]
            else:
                if len(items) >= LIMITS["refs_max"]:
                    raise ValueError(f"最多可添加 {LIMITS['refs_max']} 张参考图，请先移除不需要的图片")
                rid = f"r{int(time.time() * 1000) % 100000000:08d}_{random.randint(1000, 9999)}"
            self.refs_dir.mkdir(parents=True, exist_ok=True)
            dest = self._ref_item_path(rid)
            tmp = dest.with_suffix(".bin.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, dest)
            entry = {"id": rid, "bytes": len(data), "source": source, "updated_at": now}
            items.insert(0, entry)
            self._sync_first_locked(items, meta)
        self.log(f"已设为首帧并保留其余参考图（{source}，{len(data) // 1024} KB）")
        return entry

    def use_round(self, rid: str, slot: str = "first", append: bool = False, prepend: bool = False) -> None:
        found = self.store.media_path(rid)
        if slot == "video":
            if not found or found[0] != "video":
                raise ValueError("请选择视频作品作为参考视频")
            try:
                self.set_video_ref(found[1], f"round:{rid}")
            except FileNotFoundError as exc:
                raise ValueError("视频作品已移除，请重新选择") from exc
            return
        if not found or found[0] != "image":
            raise RuntimeError("只能把图片作品设为参考图或首尾帧")
        data = found[1].read_bytes()
        if slot == "last":
            self.set_ref("last", data, f"round:{rid}")
        elif prepend:
            self.prepend_ref(data, f"round:{rid}")
        elif append:
            self.add_ref(data, f"round:{rid}")
        else:
            self.set_ref("first", data, f"round:{rid}")

    # ── prompt helpers (MiniMax-H3 official skills + multimodal vision) ──

    @staticmethod
    def _rewrite_refused(text: str) -> bool:
        stripped = str(text or "").strip()
        if not stripped:
            return True
        if stripped.startswith("REFUSED_MINOR"):
            return False
        first = stripped.splitlines()[0].strip()[:160].lower().replace("’", "'").replace("‘", "'")
        return any(first.startswith(prefix) for prefix in _REFUSAL_PREFIXES)

    @staticmethod
    def _load_h3_guide(kind: str) -> str:
        return load_h3_guide(kind)

    @staticmethod
    def _encode_vision_image(raw: bytes, max_side: int = 1024) -> str:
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
            im.save(buf, format="JPEG", quality=85, optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"
        except Exception:
            mime = (
                "image/png"
                if raw.startswith(b"\x89PNG")
                else "image/webp"
                if raw.startswith(b"RIFF")
                else "image/jpeg"
            )
            b64 = base64.b64encode(raw).decode("ascii")
            return f"data:{mime};base64,{b64}"

    @staticmethod
    def _clean_prompt_output(raw: str) -> str:
        s = str(raw or "").strip()
        if s.startswith("```"):
            lines = s.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            s = "\n".join(lines).strip()
        if len(s) >= 2 and s[0] == '"' and s[-1] == '"' and "\n" not in s:
            s = s[1:-1].strip()
        return s

    def _collect_prompt_images(
        self,
        mode: str,
        workflow: str,
        editing: bool,
        chain: bool,
        has_last_image: bool,
        has_image: bool = True,
    ) -> list[tuple[str, bytes]]:
        images: list[tuple[str, bytes]] = []
        if mode == "video":
            if workflow == "ref2va":
                for idx, blob in enumerate(self.ref_blobs()[: LIMITS["refs_max"]], start=1):
                    images.append((f"<Picture {idx}>", blob))
            elif workflow == "fl2va":
                blobs = self.ref_blobs() if has_image else []
                if blobs:
                    images.append(("<Picture 1> (First Frame at 0.00s)", blobs[0]))
                if has_last_image:
                    lf = self.ref_file("last")
                    if not lf.is_file():
                        raise ValueError("已选择的尾帧不存在，请重新设置尾帧")
                    images.append((f"<Picture {len(images) + 1}> (Last Frame at end)", lf.read_bytes()))
        else:
            if chain:
                latest = self.store.latest("image")
                if latest:
                    p = self.store.rounds / f"{latest['id']}.png"
                    if p.exists():
                        images.append(("图1（最新生成作品）", p.read_bytes()))
            elif editing:
                for idx, blob in enumerate(self.ref_blobs()[: LIMITS["refs_max"]], start=1):
                    images.append((f"图{idx}", blob))
        return images

    def _dsh_routable_model(self) -> tuple[str, str] | None:
        if self.dsh is None:
            return None
        st = self.dsh.status(wait=False)
        dm = st.get("default_model") or {}
        if st.get("routable") and dm.get("provider") and dm.get("model"):
            return str(dm["provider"]), str(dm["model"])
        return None

    def _resolve_dsh_selection(self, dsh_sel: tuple[str, str]) -> tuple[Any | None, str, bool]:
        dsh_provider, dsh_model = dsh_sel
        if dsh_provider.startswith("studio-"):
            try:
                provider, resolved = self.llm.resolve(dsh_provider[len("studio-"):], dsh_model)
                return provider, resolved, False
            except ValueError:
                return None, dsh_model, True
        return None, dsh_model, True

    def _resolve_llm_target(
        self,
        provider_id: str | None = None,
        model: str | None = None,
        *,
        ensure_dsh_on_fallback: bool = True,
    ) -> tuple[Any | None, str, bool]:
        """Resolve (legacy_provider, model, use_dsh) honoring explicit overrides, dsh default (including studio-*), then legacy active."""
        if provider_id is not None or model is not None:
            provider, resolved = self.llm.resolve(provider_id, model)
            return provider, resolved, False
        dsh_sel = self._dsh_routable_model()
        if dsh_sel:
            return self._resolve_dsh_selection(dsh_sel)
        try:
            provider, resolved = self.llm.resolve()
            return provider, resolved, False
        except ValueError:
            if self.dsh is not None:
                if not ensure_dsh_on_fallback:
                    return None, "", True
                try:
                    self.dsh.ensure_started(timeout=15.0)
                    res_sel = self._dsh_routable_model()
                except Exception:
                    res_sel = None
                if res_sel:
                    return self._resolve_dsh_selection(res_sel)
            raise

    @staticmethod
    def _vision_fallback_error(exc: Exception, *, fallback_provider: Any = None, fallback_model: str = "",
                               fallback_exc: Exception | None = None) -> Exception:
        safe_exc = redact_secrets(str(exc))
        if fallback_exc is not None:
            pname = getattr(fallback_provider, "name", "") or "本地改写模型"
            safe_fb = redact_secrets(str(fallback_exc))
            msg = f"DSH 视觉模型失败（{safe_exc}），回退模型 {pname} / {fallback_model} 也失败（{safe_fb}）"
            if isinstance(fallback_exc, LlmError):
                return LlmError(fallback_exc.status, msg)
            if hasattr(fallback_exc, "code") and hasattr(fallback_exc, "status"):
                return type(fallback_exc)(fallback_exc.code, status=fallback_exc.status, message=msg,
                                          details=getattr(fallback_exc, "details", {}))
            return RuntimeError(msg)
        msg = f"DSH 视觉模型无法处理附带图片的请求（{safe_exc}），且未配置可用的本地改写模型作为回退"
        if hasattr(exc, "code") and hasattr(exc, "status"):
            return type(exc)(exc.code, status=exc.status, message=msg,
                             details={**getattr(exc, "details", {}), "vision_fallback": "unconfigured"})
        if isinstance(exc, LlmError):
            return LlmError(exc.status, msg)
        return RuntimeError(msg)

    def _build_vision_messages(self, messages: list[dict], images: list[tuple[str, bytes]]) -> list[dict]:
        if not images or not messages:
            return messages
        copied = [dict(m) for m in messages]
        last = copied[-1]
        if isinstance(last.get("content"), str):
            parts: list[dict[str, Any]] = [{"type": "text", "text": last["content"]}]
            for label, blob in images:
                parts.extend([{"type": "text", "text": f"{label}:"},
                              {"type": "image_url", "image_url": {"url": self._encode_vision_image(blob)}}])
            last["content"] = parts
        return copied

    def _write_in_chat(self, conversation, guide, user, images, provider, model, use_dsh,
                       *, temperature, max_tokens, timeout):
        def make_direct(target_provider, target_model):
            def direct(history):
                content = user
                if images:
                    content = [{"type": "text", "text": user}]
                    for label, blob in images:
                        content.extend([{"type": "text", "text": f"{label}:"},
                                        {"type": "image_url", "image_url": {"url": self._encode_vision_image(blob)}}])
                messages = [{"role": "system", "content": guide},
                            *({"role": m["role"], "content": m["text"]} for m in history),
                            {"role": "user", "content": content}]
                return chat(target_provider, target_model, messages,
                            temperature=temperature, max_tokens=max_tokens, timeout=timeout)
            return direct

        if self.prompt_turn is None:
            # Standalone Studio instances have no assistant or conversation store.
            if provider is None:
                provider, model = self.llm.resolve()
            return make_direct(provider, model)([]), model
        native_provider = None
        if provider is not None and self.dsh is not None and self.dsh.connected:
            status = self.dsh.status(wait=False)
            route = f"studio-{provider.id}"
            if route in status.get("routable_providers", ()):
                native_provider = route
        direct_fn = None if (use_dsh or native_provider) else make_direct(provider, model)
        try:
            return self.prompt_turn(conversation, guide, user, images, model, timeout=timeout,
                                    direct=direct_fn, native_provider=native_provider)
        except Exception as exc:
            cancelled = (
                (conversation.cancel is not None and conversation.cancel.is_set())
                or getattr(exc, "code", None) == "turn_stopped"
            )
            if not images or direct_fn is not None or cancelled or getattr(exc, "code", None) == "busy":
                raise
            fb_provider, fb_model = provider, model
            if fb_provider is None:
                try:
                    fb_provider, fb_model = self.llm.resolve()
                except ValueError as cfg_exc:
                    raise self._vision_fallback_error(exc) from cfg_exc
            self.log(f"DSH 多模态改写失败（{exc}），自动回退到改写模型 {fb_provider.name} / {fb_model}")
            try:
                return self.prompt_turn(conversation, guide, user, images, fb_model, timeout=timeout,
                                        direct=make_direct(fb_provider, fb_model), native_provider=None)
            except Exception as fb_exc:
                if (conversation.cancel is not None and conversation.cancel.is_set()) or getattr(fb_exc, "code", None) == "turn_stopped":
                    raise
                raise self._vision_fallback_error(
                    exc, fallback_provider=fb_provider, fallback_model=fb_model, fallback_exc=fb_exc
                ) from fb_exc

    def call_llm(self, messages: list[dict], *, temperature: float = 0.4,
                 max_tokens: int = 8192, timeout: int = 180,
                 conversation: PromptConversation | None = None,
                 images: list[tuple[str, bytes]] = ()) -> tuple[str, str]:
        provider, model, use_dsh = self._resolve_llm_target(ensure_dsh_on_fallback=False)
        img_list = list(images or ())
        if conversation is not None:
            sys_txt = messages[0]["content"] if messages else ""
            user_txt = messages[1]["content"] if len(messages) > 1 else ""
            return self._write_in_chat(conversation, sys_txt, user_txt, img_list,
                                       provider, model, use_dsh, temperature=temperature, max_tokens=max_tokens, timeout=timeout)
        has_images = bool(img_list) or any(
            isinstance(m.get("content"), list)
            and any(isinstance(part, dict) and part.get("type") == "image_url" for part in m["content"])
            for m in messages
        )
        if use_dsh:
            try:
                kw: dict[str, Any] = {"temperature": temperature, "max_tokens": max_tokens, "timeout": timeout}
                if img_list:
                    kw["images"] = img_list
                res = self.dsh.complete_llm(messages, **kw)
                return res["text"], res["model"]
            except Exception as exc:
                if not has_images or getattr(exc, "code", None) in {"turn_stopped", "busy"}:
                    raise
                try:
                    fb_provider, fb_model = self.llm.resolve()
                except ValueError as cfg_exc:
                    raise self._vision_fallback_error(exc) from cfg_exc
                self.log(f"DSH 多模态调用失败（{exc}），自动回退到改写模型 {fb_provider.name} / {fb_model}")
                fb_messages = self._build_vision_messages(messages, img_list)
                try:
                    return chat(fb_provider, fb_model, fb_messages, temperature=temperature,
                                max_tokens=max_tokens, timeout=timeout), fb_model
                except Exception as fb_exc:
                    raise self._vision_fallback_error(
                        exc, fallback_provider=fb_provider, fallback_model=fb_model, fallback_exc=fb_exc
                    ) from fb_exc
        return chat(provider, model, self._build_vision_messages(messages, img_list), temperature=temperature,
                    max_tokens=max_tokens, timeout=timeout), model

    @staticmethod
    def validate_rewrite_request(text: str):
        if _minor_sexual_request(text):
            raise RuntimeError("不能改写涉及未成年人的性内容")

    def clean_rewrite(self, raw: str) -> str:
        content = self._clean_prompt_output(raw)
        if content.startswith("REFUSED_MINOR"):
            raise RuntimeError("不能改写涉及未成年人的性内容")
        if not content or self._rewrite_refused(content):
            raise RuntimeError("模型没有返回可用的提示词")
        # Guard required English MiniMax-H3 alignment headers and normalize localized I2VA headers if emitted.
        if "integrated_multimodal_description:" in content and not content.startswith(
            ("For the target video,", "How the reference pictures align with the target video")
        ):
            content = re.sub(
                r"^[^\n]*对于目标视频[，,]\s*在视频的\s*0(?:\.00)?\s*秒处[，,]\s*<Picture 1>[^\n]*(?:完全参考|被参考)[。.]?\s*",
                "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n",
                content,
                count=1,
            )
        return content[: LIMITS["prompt_max"]]

    def write_prompt_rich(
        self,
        text: str,
        mode: str = "image",
        editing: bool = False,
        ref_count: int = 0,
        workflow: str = "t2va",
        num_frames: int = 124,
        chain: bool = False,
        has_last_image: bool = False,
        override_images: list[tuple[str, bytes]] | None = None,
        *,
        provider_id: str | None = None,
        model: str | None = None,
        video_task: str | None = None,
        has_image: bool = True,
        conversation: PromptConversation | None = None,
    ) -> dict[str, Any]:
        self.validate_rewrite_request(text)
        provider, model, use_dsh = self._resolve_llm_target(provider_id, model, ensure_dsh_on_fallback=True)

        wf = workflow if workflow in {"t2va", "fl2va", "ref2va"} else "t2va"
        if override_images is not None:
            attached = list(override_images[: LIMITS["refs_max"]])
        elif mode == "video" and wf == "ref2va" and video_task in ("edit", "continue") and not ref_count:
            attached = []
        else:
            attached = self._collect_prompt_images(mode, wf, editing, chain, has_last_image, has_image)
        eff_refs = len(attached) if attached else max(0, int(ref_count or 0))

        system_prompt, user_text, fmt_label = build_rewrite_prompt(
            text,
            mode=mode,
            editing=editing,
            workflow=wf,
            num_frames=num_frames,
            attached=attached,
            eff_refs=eff_refs,
            has_last_image=has_last_image,
            video_task=video_task,
            enhanced_rewrite=bool(provider and provider.enhanced_rewrite),
        )

        raw, model = self._write_in_chat(conversation or PromptConversation.composer(mode), system_prompt, user_text,
                                         attached, provider, model, use_dsh, temperature=0.4, max_tokens=8192, timeout=180)
        content = self.clean_rewrite(raw)
        self.log(f"已通过 {model} 改写提示词（{fmt_label}，{len(content)} 字）")
        return {
            "prompt": content,
            "model": model,
            "format": fmt_label,
            "images_used": len(attached),
        }

    def write_prompt(
        self,
        text: str,
        mode: str = "image",
        editing: bool = False,
        ref_count: int = 0,
        workflow: str = "t2va",
        num_frames: int = 124,
        chain: bool = False,
        has_last_image: bool = False,
    ) -> str:
        return self.write_prompt_rich(
            text,
            mode=mode,
            editing=editing,
            ref_count=ref_count,
            workflow=workflow,
            num_frames=num_frames,
            chain=chain,
            has_last_image=has_last_image,
        )["prompt"]

    def list_hf_safetensors(self, repo_id: str, revision="main") -> list[str]:
        rows = normalize_loras([{"repo_id": repo_id, "revision": revision}])
        if not rows:
            raise ValueError("仓库 ID 格式应为 owner/repo")
        return list_files(rows[0], self.colab.get_hf_token(self.secret.get("hf_token") or ""))

    # ── state helpers ─────────────────────────────────────────────────

    def set_phase(self, phase: str, error: str = "") -> None:
        with self._lock:
            self.phase = phase
            self.error = error
            if not (self._grabbing and phase == "error"):
                self._grab_progress = None
            if phase == "error":
                self._error_id = uuid.uuid4().hex

    def cancel_idle(self) -> None:
        with self._lock:
            if self._idle_timer is not None:
                self._idle_timer.cancel()
                self._idle_timer = None
            self.idle_deadline = 0.0

    def arm_idle(self) -> None:
        with self._lock:
            self.cancel_idle()
            if self.idle_seconds <= 0:
                return
            sec = max(120, self.idle_seconds)

            def fire() -> None:
                self.release_all(idle_timer=timer)

            self._idle_timer = timer = threading.Timer(sec, fire)
            self._idle_timer.daemon = True
            self._idle_timer.start()
            self.idle_deadline = time.time() + sec

    def set_idle_minutes(self, minutes: int) -> int:
        minutes = normalize_idle_minutes(minutes)
        with self._lock:
            self.idle_seconds = minutes * 60
            rearm = self._idle_timer is not None or (
                bool(self.active_gpu)
                and not self._running
                and not self._queue
                and self.phase not in {"stopping", "generating", "starting"}
            )
            self._save_state_locked()
        if minutes <= 0:
            self.cancel_idle()
            self.log("已设为永不超期，会一直持有 Colab 运行时，直到手动释放")
        else:
            if rearm:
                self.arm_idle()
            self.log(f"空闲自动释放时间已设为 {minutes} 分钟")
        return minutes

    def _worker_rev(self) -> str:
        digest = hashlib.sha256()
        for path in (self.worker_path, *self._worker_modules()):
            digest.update(path.read_bytes())
        return digest.hexdigest()[:12]

    def memory_attempts(self, job_id):
        if not re.fullmatch(r"j[0-9]+", job_id):
            return None
        path = self.root / "out" / "telemetry" / "h3" / (job_id + ".jsonl")
        return summarize(path) if path.is_file() else None

    def _record_memory(self, job, event):
        if not re.fullmatch(r"j[0-9]+", str(job["id"])):
            return
        try:
            append_event(self.root / "out" / "telemetry" / "h3" / (job["id"] + ".jsonl"), event)
        except Exception as exc:
            if not job.get("h3_recording_error"):
                job["h3_recording_error"] = type(exc).__name__
                self.log(f"H3 遥测写入失败（{type(exc).__name__}），继续生成")

    def _worker_modules(self, mode=None):
        names = ["memory_planner", "h3_telemetry"]
        if mode in (None, "video"):
            names.extend(("h3_execution", "h3_runner"))
        if mode in (None, "image"):
            names.extend(("image_offload", "qwen_image"))
        return [self.worker_path.with_name(name + ".py") for name in names]

    @staticmethod
    def _job_public(job: dict | None) -> dict | None:
        if not job:
            return None
        p = job["payload"]
        return {
            "id": job["id"],
            "status": job["status"],
            "mode": p["mode"],
            "engine": p.get("engine", "diffusers"),
            "model": p.get("model") or "MiniMaxAI/MiniMax-H3",
            "comfy": p.get("comfy"),
            "workflow": p.get("workflow"),
            "gpu": job.get("runtime_gpu") or p["gpu"],
            "runtime_endpoint": job.get("runtime_endpoint") or p.get("runtime_endpoint") or "",
            "held_only": _held_only(p),
            "width": p["width"],
            "height": p["height"],
            "steps": p["steps"],
            "seed": p["seed"],
            "prompt": p["prompt"][:160],
            "created_at": job["created_at"],
            "started_at": job.get("started_at"),
            "finished_at": job.get("finished_at"),
            "stage": job.get("stage"),
            "progress": job.get("progress"),
            "round_id": job.get("round_id"),
            "boot_s": job.get("boot_s"),
            "infer_s": job.get("infer_s"),
            "error": job.get("error", ""),
            "retryable": _can_retry(job),
            "retried_as": job.get("retried_as"),
            "workflow_run_id": _opt_str_id(job.get("workflow_run_id") if job.get("workflow_run_id") is not None else p.get("workflow_run_id")),
            "workflow_step_id": _opt_str_id(job.get("workflow_step_id") if job.get("workflow_step_id") is not None else p.get("workflow_step_id")),
        }

    # ── queue API ─────────────────────────────────────────────────────

    def enqueue(self, payload: dict, *, grab: dict | None = None, wait_for_gpu: bool = False) -> list[dict]:
        if (grab is not None or wait_for_gpu) and (payload.get("runtime_endpoint") or payload.get("workflow_run_id")):
            raise ValueError("指定算力或工作流任务不能同时发起抢卡")
        last_ref = None
        ref_blobs: list[bytes] = []
        if payload["has_image"] and not payload.get("chain"):
            mask = payload.get("edit_mask")
            if mask:
                refs = [source_image(self.store, mask["source_id"])]
            elif ids := payload.get("reference_round_ids"):
                refs = [source_image(self.store, rid) for rid in ids]
            else:
                refs = self.ref_blobs()
            if not refs:
                if payload.get("video_task") == "motion":
                    raise ValueError("白模动作参考需要一张人设图，请先上传或从作品库选择")
                raise ValueError("当前没有参考图 / 首帧，请先上传或从作品中选择")
            if payload["mode"] == "video" and payload.get("workflow") == "fl2va":
                refs = refs[:1]
            ref_blobs = refs
            payload["ref_count"] = len(refs)
        if payload.get("has_last_image"):
            if rid := payload.get("last_frame_round_id"):
                last_ref = source_image(self.store, rid)
            else:
                f = self.ref_file("last")
                last_ref = f.read_bytes() if f.exists() else None
            if last_ref is None:
                raise ValueError("已选择的尾帧不存在，请重新设置尾帧")
        return self._enqueue_internal(payload, ref_blobs=ref_blobs, last_ref=last_ref, grab=grab, wait_for_gpu=wait_for_gpu)

    def enqueue_with_refs(
        self,
        payload: dict,
        ref_blobs: list[bytes] | None = None,
        last_ref: bytes | None = None,
    ) -> list[dict]:
        """Enqueue a normalized job with explicit image blobs without touching Tab 1/2 user refs."""
        p = dict(payload)
        blobs = [b for b in (ref_blobs or []) if b][: LIMITS["refs_max"]]
        if p["mode"] == "video" and p.get("workflow") == "fl2va":
            blobs = blobs[:1]
        if blobs:
            p["has_image"] = True
            p["ref_count"] = len(blobs)
        else:
            p["has_image"] = False
            p["ref_count"] = 0
        if p.get("has_last_image") and last_ref:
            p["has_last_image"] = True
        else:
            p["has_last_image"] = False
            last_ref = None
        return self._enqueue_internal(p, ref_blobs=blobs, last_ref=last_ref)

    def _enqueue_internal(
        self,
        payload: dict,
        *,
        ref_blobs: list[bytes],
        last_ref: bytes | None,
        video_snapshot: Path | None = None,
        retrying: dict | None = None,
        frozen_jobs: list[tuple[str, dict]] | None = None,
        lora_checks=None,
        grab: dict | None = None,
        wait_for_gpu: bool = False,
    ) -> list[dict]:
        # Resolve each frozen input before writing any refs or queue entries.
        # The worker uses the same file and revision that supplied the evidence.
        originals = [p for _, p in frozen_jobs] if frozen_jobs is not None else [payload]
        checked = []
        recent = []
        for original in originals:
            prepared = dict(original)
            if original.get("loras"):
                mounted = self.resolve_loras(original, lora_checks)
                prepared["loras"] = mounted
                # Keep the selected file and user's branch in history. Execution uses the inspected commit.
                for row, resolved in zip(normalize_loras(original["loras"]), mounted, strict=True):
                    recent.append(dict(row, weight_name=resolved["weight_name"]))
            checked.append(prepared)
        payload = checked[0]
        if frozen_jobs is not None:
            frozen_jobs = [(jid, p) for (jid, _), p in zip(frozen_jobs, checked, strict=True)]
        count = len(frozen_jobs) if frozen_jobs is not None else payload.pop("count", 1)
        base_seed = payload["seed"]
        if base_seed is None or base_seed < 0:
            base_seed = random.randint(0, 2**31 - 2)
        first_ref = ref_blobs[0] if ref_blobs else None
        if not first_ref and payload.get("video_task") == "motion":
            raise ValueError("白模动作参考需要一张人设图")
        if len(ref_blobs) > 1 and payload.get("engine") == "comfyui" and payload["comfy"]["template"] != "qwen-image-2.1":
            raise ValueError("这个 ComfyUI 模板只接收一张改图底图，多图参考可选择 Qwen-Image 2.1")
        pending = []
        with self._lock:
            if self._releasing_all or self._closing:
                raise StateConflict("算力正在释放或服务正在关闭，请稍后再提交")
            wait_for_gpu = (wait_for_gpu or grab is not None
                            or (self._grabbing and (frozen_jobs is not None or _held_only(payload))))
            if self._grabbing and not wait_for_gpu:
                raise StateConflict("正在抢卡，请等算力就绪后再提交任务")
            if len(self._queue) + count > QUEUE_MAX:
                raise StateConflict(f"队列已满（最多 {QUEUE_MAX} 个任务），请稍后再提交")
            video_path = video_snapshot
            if not video_path and (video_round := payload.get("video_round_id")):
                found = self.store.media_path(video_round)
                if not found or found[0] != "video":
                    raise ValueError(f"视频作品 #{video_round} 不存在或已移除")
                video_path = found[1]
                if video_path.stat().st_size > LIMITS["video_upload_max_mb"] * 1048576:
                    raise ValueError("参考视频超过上传上限，请先裁段")
                probe_reference_video(video_path)
                payload["video_reference_source"] = f"round:{video_round}"
            elif not video_path and (video_id := payload.get("video_reference_id")):
                video_path = self.video_ref_file(video_id)
                if not video_path or not video_path.is_file():
                    raise StateConflict("参考视频已移除或更换，请重新选择")
                payload["video_reference_source"] = self._refs_meta()["video"]["source"]
            for i in range(count):
                if frozen_jobs is None:
                    self._job_seq += 1
                    jid = f"j{int(time.time()) % 100000:05d}{self._job_seq:03d}"
                    p = dict(payload, seed=(base_seed + i) % (2**31 - 1))
                else:
                    jid, original = frozen_jobs[i]
                    p = dict(original)
                if p.get("runtime_endpoint") in self._releasing:
                    raise StateConflict("指定的算力正在释放，请重新选择")
                if wait_for_gpu and not (p.get("runtime_endpoint") or p.get("workflow_run_id")):
                    p.update(held_only=True, wait_for_gpu=True)
                orig_prompt = str(p.get("prompt") or "")
                expanded_prompt = orig_prompt if retrying else expand_prompt_wildcards(orig_prompt, p["seed"])
                if expanded_prompt != orig_prompt:
                    p["prompt_template"] = orig_prompt
                    p["prompt"] = expanded_prompt[: LIMITS["prompt_max"]]
                wf_run_id = _opt_str_id(p.get("workflow_run_id"))
                wf_step_id = _opt_str_id(p.get("workflow_step_id"))
                if wf_run_id is not None:
                    p["workflow_run_id"] = wf_run_id
                else:
                    p.pop("workflow_run_id", None)
                if wf_step_id is not None:
                    p["workflow_step_id"] = wf_step_id
                else:
                    p.pop("workflow_step_id", None)
                job = {
                    "id": jid,
                    "payload": p,
                    "workflow_run_id": wf_run_id,
                    "workflow_step_id": wf_step_id,
                    "first_ref": first_ref,
                    "ref_blobs": list(ref_blobs),
                    "last_ref": last_ref,
                    "status": "queued",
                    "stage": "waiting_for_gpu" if p.get("wait_for_gpu") else "queued",
                    "created_at": int(time.time()),
                    "progress": None,
                }
                pending.append(job)
            try:
                for job in pending:
                    self._write_job_refs(job, video_path)
            except Exception:
                for job in pending:
                    self._cleanup_job_refs(job["id"])
                raise
            self._queue.extend(pending)
            previous_plan = self._grab_plan
            waiting = any(j["payload"].get("wait_for_gpu") for j in pending)
            if waiting and grab is not None and not self._grabbing and self._grab_plan is None:
                self._grab_plan = grab
            previous_loras = self._recent_loras
            previous_models = self._recent_models
            if recent:
                self._remember_loras_locked(recent)
            if payload.get("mode") == "image" and payload.get("engine", "diffusers") == "diffusers" and payload.get("model"):
                m = str(payload["model"])
                self._recent_models = [m, *(x for x in self._recent_models if x != m)][:RECENT_MODELS_MAX]
            if retrying:
                retrying["retried_as"] = pending[0]["id"]
            try:
                self._save_state_locked(strict=frozen_jobs is not None or waiting)
            except Exception:
                self._recent_loras = previous_loras
                self._recent_models = previous_models
                self._grab_plan = previous_plan
                if retrying:
                    retrying.pop("retried_as", None)
                for job in pending:
                    self._queue.pop()
                    self._cleanup_job_refs(job["id"])
                raise
            created = [self._job_public(job) for job in pending]
            self._start_runner_locked()
        if _held_only(payload):
            target = payload.get("runtime_endpoint") or "空闲的已持有 GPU"
        else:
            target = "/".join(payload.get("gpu_pool") or [payload["gpu"]])
        self.log(
            f"已加入队列：{'视频 (MiniMax-H3)' if payload['mode'] == 'video' else '生图 ' + payload.get('model', '')}"
            f" × {count}，算力={target}，{payload['width']}x{payload['height']}，steps={payload['steps']}"
        )
        return created

    def enqueue_frozen(self, jobs: list[tuple[str, dict]], refs: list[bytes], last: bytes | None,
                       video: Path | None, *, lora_checks=None, grab: dict | None = None,
                       wait_for_gpu: bool = False) -> list[dict]:
        """Commit a validated batch with ledger-reserved IDs before the runner can see it."""
        return self._enqueue_internal(jobs[0][1], ref_blobs=refs, last_ref=last, video_snapshot=video,
                                      frozen_jobs=jobs, lora_checks=lora_checks, grab=grab, wait_for_gpu=wait_for_gpu)

    def retry_job(self, job_id: str) -> str:
        with self._lock:
            candidates = [j["payload"] for j in self._history if j["id"] == job_id and _can_retry(j)]
        checks = self.prefetch_lora_checks(candidates)
        with self._lock:
            job = next((j for j in self._history if j["id"] == job_id), None)
            if not job:
                raise ValueError("找不到这次失败的任务")
            if job.get("retried_as"):
                return job["retried_as"]
            if not _can_retry(job):
                raise StateConflict("这条历史记录没有可重试的素材快照")
            p = dict(job["payload"], retry_of=job_id, count=1)
            slots = ["first", *(f"ref_{i}" for i in range(1, p.get("ref_count", 1)))] if p.get("has_image") else []
            clip = self._ref_snapshot_path(job_id, "video") if p.get("video_task") else None
            try:
                refs = [self._ref_snapshot_path(job_id, slot).read_bytes() for slot in slots]
                last = self._ref_snapshot_path(job_id, "last").read_bytes() if p.get("has_last_image") else None
                if clip and not clip.is_file():
                    raise FileNotFoundError
                created = self._enqueue_internal(p, ref_blobs=refs, last_ref=last, video_snapshot=clip, retrying=job, lora_checks=checks)
            except FileNotFoundError as exc:
                raise StateConflict("这次任务的素材快照已丢失，请重新选择素材") from exc
            self._cleanup_job_refs(job_id)
            return created[0]["id"]

    def delete_failed_job(self, job_id: str) -> bool:
        with self._lock:
            for index, job in enumerate(self._history):
                if job["id"] != job_id:
                    continue
                if not _can_retry(job):
                    raise StateConflict("只能删除仍可重试的失败任务")
                del self._history[index]
                try:
                    self._save_state_locked(strict=True)
                except Exception:
                    self._history.insert(index, job)
                    raise
                try:
                    self._cleanup_job_refs(job_id)
                except OSError as exc:
                    # Recovery prunes leftover snapshots once the history change is durable.
                    self.log(f"清理已删除任务 {job_id} 的素材快照失败：{exc}")
                return True
            return False

    def find_job(self, job_id: str) -> dict | None:
        with self._lock:
            if job_id in self._running:
                return self._job_public(self._running[job_id])
            for j in self._queue:
                if j["id"] == job_id:
                    return self._job_public(j)
            for j in self._history:
                if j["id"] == job_id:
                    return self._job_public(j)
        return None

    def wait_for_job(
        self,
        job_id: str,
        cancel_check: Callable[[], bool] | None = None,
        timeout: float = 7200.0,
    ) -> dict:
        """Wait until job_id finishes; cancels the job if cancel_check returns True."""
        deadline = time.time() + max(5.0, float(timeout))
        while time.time() < deadline:
            with self._lock:
                info = self.find_job(job_id)
                if info is None:
                    return {"id": job_id, "status": "error", "error": "任务已不存在"}
                if job_id not in self._running and info["status"] in {"done", "error", "canceled"}:
                    return info
            if cancel_check and cancel_check():
                self.cancel_job(job_id)
                time.sleep(0.25)
                continue
            time.sleep(0.25)
        return {"id": job_id, "status": "error", "error": "等待任务超时"}

    def remove_queued(self, job_id: str) -> bool:
        with self._lock:
            for job in list(self._queue):
                if job["id"] == job_id:
                    self._queue.remove(job)
                    job["status"] = "canceled"
                    job["finished_at"] = int(time.time())
                    job.pop("first_ref", None)
                    job.pop("ref_blobs", None)
                    job.pop("last_ref", None)
                    self._cleanup_job_refs(job_id)
                    self._remember_job(job)
                    self._cancel_unused_grab_locked()
                    self._save_state_locked()
                    self._wake_runner_locked()
                    self.log(f"已从队列移除任务 {job_id}")
                    return True
        return False

    def cancel_job(self, job_id: str) -> bool:
        with self._work:
            if self.remove_queued(job_id):
                return True
            job = self._running.get(job_id)
            if not job or job["status"] not in {"queued", "running"}:
                return False
            if job.get("cancel_requested"):
                return True
            job["cancel_requested"] = True
            endpoint = job.get("runtime_endpoint")
            job["interrupting"] = bool(endpoint)
        if endpoint:
            try:
                self.colab.interrupt_active(endpoint)
            finally:
                with self._work:
                    job["interrupting"] = False
                    self._work.notify_all()
        self.log(f"已发送取消信号给任务 {job_id}")
        return True

    def clear_queue(self) -> int:
        with self._lock:
            n = len(self._queue)
            while self._queue:
                job = self._queue.popleft()
                job["status"] = "canceled"
                job["finished_at"] = int(time.time())
                job.pop("first_ref", None)
                job.pop("ref_blobs", None)
                job.pop("last_ref", None)
                self._cleanup_job_refs(job["id"])
                self._remember_job(job)
            if n:
                self._cancel_unused_grab_locked()
                self._save_state_locked()
                self._wake_runner_locked()
        if n:
            self.log(f"已清空队列（{n} 个任务）")
        return n

    def cancel_current(self, clear_queue: bool = False) -> None:
        with self._lock:
            if clear_queue:
                self.clear_queue()
            current = next(iter(self._running), None)
            self.cancel_grab()
        if current:
            self.cancel_job(current)

    def cancel_grab(self) -> None:
        with self._work:
            if self._grabbing:
                self._grab_canceled = True
            if self._grab_plan is not None:
                self._grab_plan = None
                self._save_state_locked()
                self._wake_runner_locked()

    def _cancel_unused_grab_locked(self) -> None:
        if self._grab_plan is not None and not any(j["payload"].get("wait_for_gpu") for j in self._queue):
            self._grab_plan = None
            self._grab_canceled = True

    def release_endpoint(self, endpoint: str) -> bool:
        if not isinstance(endpoint, str) or not endpoint.strip():
            raise ValueError("请指定要释放的算力端点")
        with self._release_lock:
            with self._work:
                if self._grabbing or self._releasing_all or self._closing:
                    raise StateConflict("正在申请或释放算力，请稍后重试")
                for job in self._running.values():
                    if not job.get("runtime_endpoint") or job["runtime_endpoint"] == endpoint:
                        raise StateConflict(f"任务 {job['id']} 正在使用或连接算力，请等任务结束后释放")
                for job in self._queue:
                    if job["payload"].get("runtime_endpoint") == endpoint:
                        raise StateConflict(f"排队任务 {job['id']} 已指定此卡，请等任务结束或移出队列后释放")
                self._releasing.add(endpoint)
                self._wake_runner_locked()
            try:
                released, remaining = self.colab.release_endpoint(endpoint)
                with self._work:
                    for k in [key for key in self._remote_ref_cache if key[0] == endpoint]:
                        self._remote_ref_cache.pop(k, None)
                    self.active_gpu = ", ".join(remaining)
                    if not self._running and not self._releasing_all:
                        self.set_phase("ready" if remaining else "idle")
                        if not remaining:
                            self.cancel_idle()
                self.log(f"已释放算力 {endpoint}" if released else f"算力 {endpoint} 已不在持有列表")
                return released
            finally:
                with self._work:
                    self._releasing.discard(endpoint)
                    if (self.active_gpu and not self._running and not self._queue and not self._closing
                            and not self._releasing_all and self.idle_deadline <= time.time()):
                        self.arm_idle()
                    self._wake_runner_locked()

    def _begin_release_all_locked(self, *, idle_timer: threading.Timer | None = None) -> bool:
        if self._releasing_all or self._closing:
            return False
        if idle_timer and (idle_timer is not self._idle_timer or self._running or self._queue or self._grabbing
                           or self._releasing):
            return False
        if idle_timer:
            self.log("空闲倒计时结束，正在释放 Colab 运行时")
        self._releasing_all = True
        self._grab_canceled = True
        for job in self._running.values():
            job["cancel_requested"] = True
            job["release_all"] = True
        self.clear_queue()
        self.cancel_idle()
        self.set_phase("stopping")
        self._wake_runner_locked()
        return True

    def _finish_release_all(self) -> None:
        try:
            self.colab.interrupt_active()
            with self._release_lock:
                released = self.colab.release_all()
            with self._lock:
                self._remote_ref_cache.clear()
                self.active_gpu = ""
                self.set_phase("idle")
            if released:
                self.log("已释放 Colab 运行时：" + "、".join(released) + "。算力已停止计费。")
            else:
                self.log("当前没有运行中的 Colab 实例。")
        except Exception as exc:
            self.log(f"释放算力失败：{exc}")
            self.set_phase("error", str(exc))
        finally:
            with self._work:
                self._releasing_all = False
                self._wake_runner_locked()

    def start_release_all(self) -> bool:
        with self._work:
            if not self._begin_release_all_locked():
                return False
        try:
            threading.Thread(target=self._finish_release_all, daemon=True).start()
        except Exception:
            with self._work:
                self._releasing_all = False
                self._wake_runner_locked()
            raise
        return True

    def release_all(self, *, idle_timer: threading.Timer | None = None) -> None:
        with self._work:
            if not self._begin_release_all_locked(idle_timer=idle_timer):
                return
        self._finish_release_all()

    # ── runner ────────────────────────────────────────────────────────

    def _run_loop(self) -> None:
        while True:
            with self._work:
                if not self._running and (not self._queue or self._closing):
                    self._runner = None
                    if self.active_gpu and not self._closing and not self._grabbing and self.phase not in {"stopping", "idle"}:
                        self.arm_idle()
                    return
                if (not self._queue or self._closing or self._releasing_all or self._grabbing
                        or any(not j.get("runtime_endpoint") for j in self._running.values())):
                    self._work.wait()
                    continue
                first = self._queue[0]
                if not _held_only(first["payload"]) and not self._running and not self._releasing:
                    self._start_job_locked(first)
                    continue
                occupied = self._releasing | {j["runtime_endpoint"] for j in self._running.values()}
                jobs = [j for j in self._queue if _held_only(j["payload"])
                        and j["payload"].get("runtime_endpoint") not in occupied]
                if not jobs:
                    self._work.wait()
                    continue
                revision = self._schedule_revision
            # Never hold the queue lock across an assignment-list request.
            try:
                sessions = self.colab.held_gpu_sessions()
                error = ""
            except Exception as exc:
                sessions = {}
                error = f"查询已持有 GPU 失败：{exc}"
            with self._work:
                if revision != self._schedule_revision:
                    continue
                if self._grab_plan is not None:
                    if sessions:
                        self._grab_plan = None
                        self._save_state_locked()
                    elif not self._running and not self._releasing and self.colab.has_credentials():
                        self._start_grab_locked(**self._grab_plan)
                        continue
                available = {ep: session for ep, session in sessions.items() if ep not in occupied}
                pinned = {j["payload"].get("runtime_endpoint") for j in jobs}
                started = False
                for job in jobs:
                    endpoint = job["payload"].get("runtime_endpoint")
                    if not endpoint:
                        endpoint = next((ep for ep in available if ep not in pinned), next(iter(available), None))
                    session = available.pop(endpoint, None)
                    if not session and sessions and (not endpoint or endpoint in sessions):
                        continue  # A matching card exists and is reserved by another job.
                    if not session and job["payload"].get("wait_for_gpu"):
                        continue
                    reason = error or (f"指定端点 {endpoint} 不是已持有的 GPU" if endpoint else "当前没有已持有的 GPU")
                    self._start_job_locked(job, session, "" if session else reason)
                    started = True
                if not started:
                    # A paused prestart must not block the next ordinary job from acquiring compute.
                    next_job = next((j for j in self._queue if not j["payload"].get("wait_for_gpu")), None)
                    if next_job and not _held_only(next_job["payload"]) and not self._running and not self._releasing:
                        self._start_job_locked(next_job)
                        continue
                    # Woken immediately on enqueue/completion. Also notice new external assignments.
                    self._work.wait(timeout=15)

    def _start_job_locked(self, job: dict, session: SessionState | None = None, error: str = "") -> None:
        self._queue.remove(job)
        if session:
            job.update(runtime_endpoint=session.endpoint, runtime_gpu=session.accelerator)
        job.update(status="running", stage="provisioning", started_at=int(time.time()))
        self._running[job["id"]] = job
        self.cancel_idle()
        self._update_running_phase_locked()
        self._save_state_locked()
        threading.Thread(target=self._job_worker, args=(job, session, error), daemon=True, name=job["id"]).start()

    def _job_worker(self, job: dict, session: SessionState | None, error: str) -> None:
        try:
            self._run_job(job, session, error)
        finally:
            with self._work:
                # Keep the endpoint reserved until a concurrent /cancel has finished interrupting it.
                self._work.wait_for(lambda: not job.get("interrupting"))
                self._running.pop(job["id"])
                self._remember_job(job)
                if not self._releasing_all and not job.get("release_all"):
                    if self._running:
                        self._update_running_phase_locked()
                    elif job["status"] == "error":
                        self.set_phase("error", job["error"])
                    else:
                        self.set_phase("ready" if self.active_gpu else "idle")
                self._save_state_locked()
                self._wake_runner_locked()

    def _update_running_phase_locked(self) -> None:
        if self._running and not self._releasing_all and not all(j.get("release_all") for j in self._running.values()):
            generating = any(j["stage"] in {"generating", "downloading", "done"} for j in self._running.values())
            self.set_phase("generating" if generating else "starting")

    def _stage(self, job: dict, stage: str) -> None:
        with self._lock:
            job["stage"] = stage
            job["progress"] = None
            self._update_running_phase_locked()

    def _acquire_session(self, candidates: list[str], poll_rounds: int, poll_all_proxies: bool, cancel_check=None,
                         *, prefer_held=False, on_allocated=None):
        # Older adapters omit polling keywords. Negotiate before calling: an exception
        # inside the allocator must never cause another assignment request.
        ensure = self.colab.ensure_session
        params = inspect.signature(ensure).parameters
        with self.proxies.allocation_routes(all_routes=poll_all_proxies) as routes:
            options = {"poll_rounds": poll_rounds, "proxy_hooks": routes}
            if self._grabbing:
                options["on_attempt"] = self._record_grab_attempt
            if prefer_held:
                options["prefer_held"] = True
            if on_allocated and "on_allocated" in params:
                options["on_allocated"] = on_allocated
            if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                options = {k: v for k, v in options.items() if k in params}
            session = ensure(gpu=candidates[0], high_mem=True, session_name=SESSION_NAME,
                             cancel_check=cancel_check or (lambda: self._grab_canceled), fallback_gpus=candidates[1:] or None, **options)
            if on_allocated and "on_allocated" not in params:
                on_allocated()  # Older adapters only report that the requested session is ready.
            return session

    def _record_grab_attempt(self, gpu: str, round_number: int, route: str) -> None:
        rounds = 0
        with self._lock:
            if self.phase == "starting" and self._grab_progress is not None:
                self._grab_progress.update(gpu=gpu, round=round_number, route=route)
                rounds = int(self._grab_progress.get("rounds") or 0)
        if rounds and hasattr(self.colab, "set_grab_state"):
            self.colab.set_grab_state(grabbing=True, gpu=gpu, round=round_number, rounds=rounds, route=route)

    def grab_card(self, gpu_pool: list[str], poll_rounds: int, poll_all_proxies: bool) -> None:
        """Assign a runtime from Settings, including for tasks already waiting on a GPU."""
        with self._work:
            if (self._grabbing or self._running or self._releasing or self._releasing_all or self._closing
                    or any(not j["payload"].get("wait_for_gpu") for j in self._queue)
                    or self.phase in {"starting", "generating", "stopping"}):
                raise StateConflict("当前有任务或正在申请算力，请稍后再抢卡")
            if self._grab_plan is not None:
                self._grab_plan = None
                self._save_state_locked()
            self._start_grab_locked(gpu_pool, poll_rounds, poll_all_proxies)

    def _start_grab_locked(self, gpu_pool: list[str], poll_rounds: int, poll_all_proxies: bool) -> None:
        self._grabbing = True
        self._grab_canceled = False
        self._grab_progress = {"gpu": gpu_pool[0], "round": 0, "rounds": poll_rounds, "route": ""}
        if hasattr(self.colab, "set_grab_state"):
            self.colab.set_grab_state(grabbing=True, gpu=gpu_pool[0], round=0, rounds=poll_rounds, route="")
        self.phase = "starting"
        self.error = ""
        self.cancel_idle()
        self._wake_runner_locked()
        threading.Thread(
            target=self._grab_worker,
            args=(list(gpu_pool), int(poll_rounds), bool(poll_all_proxies), self._grab_plan is not None),
            daemon=True,
            name="colab-grab",
        ).start()

    def _rearm_idle_if_holding(self) -> None:
        """Put the previous hold policy back after a grab that did not take a new card."""
        with self._lock:
            hold = (
                bool(self.active_gpu)
                and not self._grab_canceled
                and self.phase not in {"stopping", "idle"}
                and not self._running
                and not self._queue
            )
            minutes = self.idle_seconds // 60
        if not hold:
            return
        if minutes <= 0:
            self.cancel_idle()
            return
        self.arm_idle()
        self.log(f"抢卡未成功，原运行时仍按空闲 {minutes} 分钟后释放")

    def _release_late_session(self, session: SessionState) -> None:
        try:
            with self._release_lock:
                self.colab.discard_acquired_session(session)
            self.log(f"已释放晚到的算力 {session.endpoint}")
        except Exception as exc:
            self.log(f"释放晚到的算力 {session.endpoint} 失败：{exc}")
            self.set_phase("error", str(exc))

    def _grab_worker(self, pool: list[str], rounds: int, all_proxies: bool, prefer_held: bool) -> None:
        allocated = False

        def mark_allocated() -> None:
            nonlocal allocated
            allocated = True

        try:
            self.log(f"开始抢卡：{'/'.join(pool)}，{rounds} 轮" + ("，全部代理" if all_proxies else ""))
            session = self._acquire_session(pool, rounds, all_proxies, prefer_held=prefer_held, on_allocated=mark_allocated)
            with self._work:
                aborted = self._grab_canceled or self.phase in {"stopping", "idle"}
                if not aborted:
                    self.active_gpu = f"{session.accelerator} ({session.machine_shape})"
                    self.set_phase("ready")
                    self.colab.invalidate_status()
                    if self._grab_plan is not None:
                        self._grab_plan = None
                        self._save_state_locked()
                    waiting = next((j for j in self._queue if j["payload"].get("wait_for_gpu")), None)
                    if waiting:
                        self.log(f"已持有 {session.accelerator}，开始执行等待任务 {waiting['id']}")
                        self._start_job_locked(waiting, session)
                    elif self.idle_seconds <= 0:
                        self.log(f"已持有 {session.accelerator}，设置为永不超期，不会自动释放。")
                    else:
                        self.arm_idle()
                        self.log(f"已持有 {session.accelerator}，空闲 {self.idle_seconds // 60} 分钟后自动释放。")
            if aborted and allocated:
                self._release_late_session(session)
        except Exception as exc:
            with self._work:
                aborted = self.phase in {"stopping", "idle"} or self._grab_canceled
                if aborted:
                    self.log("抢卡已取消：" + str(exc))
                else:
                    self.log("抢卡失败：" + str(exc))
                    self.set_phase("error", str(exc)[:400])
                    self._rearm_idle_if_holding()
        finally:
            with self._work:
                if self._grab_canceled and self.phase == "starting" and self._grab_progress is not None and not self._closing:
                    self.set_phase("ready" if self.active_gpu else "idle")
                    if self.active_gpu and not self._queue:
                        self.arm_idle()
                if not self._closing and self._grab_plan is not None:
                    self._grab_plan = None
                    self._save_state_locked()
                self._grabbing = False
                if hasattr(self.colab, "set_grab_state"):
                    self.colab.set_grab_state(grabbing=False)
                self._wake_runner_locked()

    def _legacy_job_session(self, p: dict, cancel_check: Callable[[], bool]):
        candidates = list(p.get("gpu_pool") or [p["gpu"]])
        if p.get("auto_fallback") and len(candidates) == 1:
            order = (
                ["H100", "G4", "A100", "L4", "T4"]
                if (p["mode"] == "video" or p.get("model") in {"flux2-dev", "black-forest-labs/FLUX.2-dev"})
                else ["A100", "H100", "G4", "L4", "T4"]
            )
            try:
                rep = self.colab.status_report(blocking=False)
            except TypeError:
                rep = self.colab.status_report()
            elig = [str(x).upper() for x in (rep.get("eligible_gpus") or [])]
            for g in order:
                if (not elig or g in elig) and g not in candidates:
                    candidates.append(g)

        poll_rounds = int(p.get("poll_rounds") or 1)
        return self._acquire_session(candidates, poll_rounds, bool(p.get("poll_all_proxies")), cancel_check)

    def _run_job(self, job: dict, session: SessionState | None = None, routing_error: str = "") -> None:
        p = job["payload"]

        def canceled() -> bool:
            return bool(job.get("cancel_requested"))

        job["status"] = "running"
        job["started_at"] = int(time.time())
        t0 = time.time()
        tmpdir = None
        try:
            tmpdir = Path(tempfile.mkdtemp(prefix="qp-job-"))
            self.cancel_idle()
            if job.get("recovered") and p.get("loras"):
                p["loras"] = self.resolve_loras(p)
            if p.get("chain") and not p.get("chain_resolved"):
                latest = self.store.latest("image")
                refs = [source_image(self.store, latest["id"])] if latest else []
                with self._lock:
                    job["ref_blobs"] = refs
                    self._write_job_refs(job)
                    p.update(chain_resolved=True, chain_from=latest["id"] if latest else None,
                             has_image=bool(refs), ref_count=len(refs))
                    self._save_state_locked()
                self.log(f"接着改：以第 {int(latest['id'])} 号作品为参考图" if latest else "接着改：暂无历史图片，改为文生图")
            if "idle_minutes" in p and not _held_only(p):
                with self._lock:
                    self.idle_seconds = max(0, int(p["idle_minutes"])) * 60
                    self._save_state_locked()
            self._stage(job, "provisioning")
            if _held_only(p):
                if not session:
                    raise RuntimeError(routing_error or "当前没有已持有的 GPU")
            else:
                session = self._legacy_job_session(p, canceled)
            with self._work:
                if not job.get("runtime_endpoint"):
                    job.update(runtime_endpoint=session.endpoint, runtime_gpu=session.accelerator)
                    self._save_state_locked()
                    self._wake_runner_locked()
                if not job.get("release_all"):
                    self.active_gpu = f"{session.accelerator} ({session.machine_shape})"
            if canceled():
                if job.get("release_all") and not _held_only(p):
                    self._release_late_session(session)
                raise RuntimeError("任务已取消")

            self._stage(job, "uploading")
            def upload(local: Path, remote_path: str) -> None:
                if canceled():
                    raise RuntimeError("任务已取消")
                self.colab.upload_file(session, local, remote_path)

            self.log(f"上传执行脚本与任务 {job['id']} 到 {session.endpoint}…")
            upload(self.worker_path, "content/colab_worker.py")
            if p.get("engine") != "comfyui":
                for module_path in self._worker_modules(p["mode"]):
                    upload(module_path, "content/" + module_path.name)

            remote = dict(p, gpu=session.accelerator, runtime_endpoint=session.endpoint)
            if p["mode"] == "video":
                try:
                    remote["_h3_history"] = calibration(self.root / "out" / "telemetry" / "h3")
                except (OSError, ValueError, TypeError, KeyError):
                    remote["_h3_history"] = []
                version = os.environ.get("COLABREEL_H3_PLANNER", "v2")
                if p.get("h3_precision", "bf16") == "bf16" and version in ("v1", "shadow"):
                    remote["h3_planner"] = version
            refs_to_upload: list[bytes] = list(job.get("ref_blobs") or [])
            if not refs_to_upload and job.get("first_ref"):
                refs_to_upload = [job["first_ref"]]
            edit = None
            if p.get("edit_mask"):
                edit = MaskedEdit(refs_to_upload[0], p["edit_mask"])
                refs_to_upload[0] = edit.reference()
                cw, ch = edit.crop.size
                scale = max(p["width"], p["height"]) / max(cw, ch)
                remote.update(width=snap_size(round(cw * scale)), height=snap_size(round(ch * scale)))
                remote.pop("edit_mask", None)
            runtime_key = (str(getattr(session, "endpoint", "") or ""), str(getattr(session, "url", "") or ""))
            remote_cached = self.colab.remote_cached_refs(session) if hasattr(self.colab, "remote_cached_refs") else None
            if isinstance(remote_cached, set):
                with self._lock:
                    self._remote_ref_cache[runtime_key] = set(remote_cached)
                known_hashes = remote_cached
            else:
                with self._lock:
                    known_hashes = set(self._remote_ref_cache.get(runtime_key, ()))
            uploaded_hashes: set[str] = set()
            if remote.get("has_image") and refs_to_upload:
                ref_hashes = [hashlib.sha256(b).hexdigest() for b in refs_to_upload]
                remote["ref_hashes"] = ref_hashes
                remote["ref_count"] = len(refs_to_upload)
                to_upload: list[tuple[int, bytes, str]] = []
                for idx, (blob, h) in enumerate(zip(refs_to_upload, ref_hashes)):
                    if h in known_hashes or h in uploaded_hashes:
                        continue
                    uploaded_hashes.add(h)
                    to_upload.append((idx, blob, h))
                if to_upload:
                    upload_kb = sum(len(b) for _, b, _ in to_upload) // 1024
                    if len(to_upload) < len(refs_to_upload):
                        cached_n = len(refs_to_upload) - len(to_upload)
                        self.log(f"命中远程参考图缓存 {cached_n} 张，仅上传 {len(to_upload)} 张新参考图（{upload_kb} KB）…")
                    elif len(refs_to_upload) == 1:
                        self.log(f"上传参考图 / 首帧（{upload_kb} KB）…")
                    else:
                        self.log(f"上传 {len(refs_to_upload)} 张参考图（合计 {upload_kb} KB）…")
                    for idx, blob, _h in to_upload:
                        if idx == 0:
                            f0 = tmpdir / "reference.bin"
                            f0.write_bytes(blob)
                            upload(f0, "content/reference.bin")
                        fi = tmpdir / f"reference_{idx}.bin"
                        fi.write_bytes(blob)
                        upload(fi, f"content/reference_{idx}.bin")
                else:
                    self.log(f"命中远程参考图缓存，复用 {len(refs_to_upload)} 张已上传参考图（跳过上传）")
            else:
                remote["has_image"] = False
                remote["ref_count"] = 0
            last = job.get("last_ref")
            if remote.get("has_last_image") and last:
                last_h = hashlib.sha256(last).hexdigest()
                remote["last_ref_hash"] = last_h
                if last_h in known_hashes or last_h in uploaded_hashes:
                    self.log("命中远程参考图缓存，复用已上传尾帧图（跳过上传）")
                else:
                    uploaded_hashes.add(last_h)
                    f = tmpdir / "last_frame.bin"
                    f.write_bytes(last)
                    self.log(f"上传尾帧图（{len(last) // 1024} KB）…")
                    upload(f, "content/last_frame.bin")
            else:
                remote["has_last_image"] = False
            if p.get("video_task"):
                clip = self._ref_snapshot_path(job["id"], "video")
                self.log(f"上传参考视频（{clip.stat().st_size // 1024} KB）…")
                upload(clip, "content/reference_video.mp4")
                remote["has_video"] = True
                remote["prompt"] = reference_prompt(remote["prompt"], p["video_task"], remote["ref_count"])
            job_file = tmpdir / "job.json"
            job_file.write_text(json.dumps(remote, ensure_ascii=False), encoding="utf-8")
            upload(job_file, "content/job.json")

            self._stage(job, "generating")
            t_infer_start = time.time()
            job["boot_s"] = round(t_infer_start - t0, 1)
            hf_tok = self.colab.get_hf_token(self.secret.get("hf_token") or "")
            rev = self._worker_rev()
            runner_code = (
                "import importlib, os, sys\n"
                f"os.environ['HF_TOKEN'] = {hf_tok!r}\n"
                "if '/content' not in sys.path: sys.path.insert(0, '/content')\n"
                "import colab_worker\n"
                f"if getattr(colab_worker, '_LOADED_REV', None) != {rev!r}:\n"
                "    if colab_worker._CACHE.get('pipe') is not None: colab_worker._clear_cache()\n"
                "    for _key in tuple(colab_worker._CACHE):\n"
                "        if _key.startswith(('h3_', 'image_')): colab_worker._CACHE.pop(_key)\n"
                f"    for _part in {tuple(path.stem for path in self._worker_modules())!r}: sys.modules.pop(_part, None)\n"
                "    colab_worker = importlib.reload(colab_worker)\n"
                f"    colab_worker._LOADED_REV = {rev!r}\n"
                "colab_worker.run_job('/content/job.json')\n"
            )
            self.log(f"开始在 Colab GPU 上执行任务 {job['id']}（seed={p['seed']}）…")
            progress_seq = {}
            denoise_state = {"start_s": None}

            def on_progress(info: dict) -> None:
                if "h3_event" in info:
                    if p["mode"] != "video":
                        return
                    event = info["h3_event"]
                    self._record_memory(job, event)
                    attempt = event["attempt"]
                    # The kernel stream may replay output after reconnecting. Keep its
                    # journal, but never replace a new attempt's progress with old events.
                    if attempt in progress_seq:
                        if job.get("h3_attempt") != attempt or event["seq"] <= progress_seq[attempt]:
                            return
                    else:
                        job["h3_attempt"] = attempt
                        job["h3_evaluations"] = 0
                        job.pop("h3_plan", None)
                        job.pop("h3_peak_gib", None)
                        job["progress"] = None
                        denoise_state["start_s"] = None
                    progress_seq[attempt] = event["seq"]
                    if event["event"] == "plan":
                        job["h3_plan"] = event["signature"]
                        job["h3_evaluations"] = event.get("workload", {}).get("evaluations", 0)
                    if event["event"] == "stage_start" and event.get("stage") == "denoise.denoise":
                        denoise_state["start_s"] = event.get("elapsed_s")
                    progress = _h3_progress(event, job.get("h3_evaluations"), denoise_state["start_s"])
                    if progress:
                        job["progress"] = progress
                    if event["event"] == "finish":
                        job["h3_peak_gib"] = event.get("gpu_peak")
                    if event["event"] in ("finish", "oom", "promotion_oom", "replan", "host_pressure"):
                        job["progress"] = None
                    return
                if not job.get("h3_attempt") or job["h3_attempt"].endswith("-shadow"):
                    cur = job.get("progress")
                    if isinstance(cur, dict) and cur.get("label") == "图像去噪" and not info.get("label"):
                        return
                    job["progress"] = info

            self.colab.execute_code(
                session, runner_code, cancel_check=canceled, idle_timeout=0.0, progress_cb=on_progress
            )
            if uploaded_hashes:
                with self._lock:
                    self._remote_ref_cache.setdefault(runtime_key, set()).update(uploaded_hashes)
            if canceled():
                raise RuntimeError("任务已取消")
            t_infer_end = time.time()
            job["infer_s"] = round(t_infer_end - t_infer_start, 1)

            self._stage(job, "downloading")
            video = p["mode"] == "video"
            out = tmpdir / ("generated.mp4" if video else "generated.png")
            self.log("正在从 Colab 拉回生成的" + ("视频（含音轨）…" if video else "图片…"))
            self.colab.download_file(session, "content/" + out.name, out)
            if not out.exists() or out.stat().st_size < 1024:
                raise RuntimeError("拉回的文件无效或为空")
            if not video and not out.read_bytes()[:8].startswith(b"\x89PNG"):
                raise RuntimeError("拉回的文件不是有效的 PNG 图片")
            thumb = tmpdir / "thumb.jpg"
            try:
                self.colab.download_file(session, "content/generated_thumb.jpg", thumb)
            except Exception:
                thumb = None  # older worker / thumbnail failed: gallery falls back to full media

            meta = {k: p.get(k) for k in (
                "prompt", "prompt_template", "negative", "idea", "engine", "model", "comfy", "workflow", "gpu", "width", "height", "steps",
                "cfg", "seed", "num_frames", "loras", "has_image", "has_last_image", "chain",
                "custom_transformer_repo", "custom_transformer_file", "auto_offload", "offload_mode", "h3_precision",
                "workflow_run_id", "workflow_step_id", "video_task", "video_reference_source",
            )}
            if video:
                req_model = str(p.get("model") or "").strip()
                meta["model"] = (
                    "MiniMaxAI/MiniMax-H3"
                    if (not req_model or req_model in {"minimax-h3", "MiniMax-H3"})
                    else req_model
                )
            source = p.get("video_reference_source", "")
            meta["chain_from"] = source.removeprefix("round:") if source.startswith("round:") else remote.get("chain_from")
            sources = [*p.get("reference_round_ids", []), p.get("last_frame_round_id"), meta["chain_from"]]
            if any(sources):
                meta["source_rounds"] = list(dict.fromkeys(rid for rid in sources if rid))
            meta["ref_count"] = remote.get("ref_count", 1 if remote.get("has_image") else 0)
            meta.update(job_id=job["id"], gpu=session.accelerator, runtime_endpoint=session.endpoint)
            meta["boot_s"] = job.get("boot_s")
            meta["infer_s"] = job.get("infer_s")
            if job.get("h3_attempt"):
                meta.update(h3_attempt=job["h3_attempt"], h3_plan=job.get("h3_plan"),
                            h3_peak_gib=job.get("h3_peak_gib"), h3_precision=p.get("h3_precision", "bf16"))
            meta["duration_s"] = round(time.time() - t0, 1)
            if edit:
                from PIL import Image

                with Image.open(out) as generated:
                    result = edit.composite(generated)
                result.save(out)
                thumb = tmpdir / "thumb.jpg"
                image_thumbnail(result, thumb)
                source_id = p["edit_mask"]["source_id"]
                meta.update(width=result.width, height=result.height, edit_source_id=source_id, source_rounds=[source_id],
                            media_operation="masked_edit", edit_mask=p["edit_mask"],
                            sampling_width=p["width"], sampling_height=p["height"])
            with self._lock:
                if canceled():
                    raise RuntimeError("任务已取消")
                rid = self.store.save(out, "video" if video else "image", meta, thumb)
                job.update(round_id=rid, status="done")
            if job.get("h3_attempt"):
                self._record_memory(job, dict(v=2, attempt=job["h3_attempt"], seq=-1, event="host_terminal",
                                              status="ok", round_id=rid, duration_s=meta["duration_s"],
                                              boot_s=meta["boot_s"], infer_s=meta["infer_s"],
                                              queue_wait_s=max(0, job["started_at"] - job.get("created_at", job["started_at"]))))
            self._stage(job, "done")
            self.colab.invalidate_status()
            hold = (
                "已设为保持持有，不会自动释放。"
                if self.idle_seconds <= 0
                else f"空闲 {self.idle_seconds // 60} 分钟后自动释放算力。"
            )
            self.log(
                f"第 {int(rid)} 号作品已保存（{out.stat().st_size // 1024} KB，用时 {meta['duration_s']:.0f}s）。"
                f"模型常驻 Kernel，{hold}"
            )
        except Exception as exc:
            was_canceled = canceled() or str(exc).strip() == "任务已取消"
            if self._closing:
                exc = RuntimeError("服务重启，任务已中断")
                was_canceled = False
            if p.get("mode") == "video":
                self._record_memory(job, {"v": 2, "attempt": job.get("h3_attempt", "host"), "seq": -1,
                                          "event": "host_terminal", "status": "canceled" if was_canceled else "error",
                                          "kernel_restart": "kernel restarting" in str(exc).lower()})
            job["status"] = "canceled" if was_canceled else "error"
            job["error"] = str(exc)[:800]
            self.log(f"任务 {job['id']} " + ("已取消：" if was_canceled else "失败：") + str(exc))
            if not was_canceled:
                tb_lines = [line for line in traceback.format_exc().splitlines() if line.strip()]
                for line in tb_lines[-6:]:
                    self.log(line)
            self.colab.invalidate_status()
        finally:
            job["finished_at"] = int(time.time())
            job["retryable"] = (job["status"] == "error" and not p.get("workflow_run_id") and not p.get("operation_id")
                                and (not p.get("chain") or p.get("chain_resolved", False)))
            job.pop("first_ref", None)
            job.pop("ref_blobs", None)
            job.pop("last_ref", None)
            if not job["retryable"]:
                self._cleanup_job_refs(job["id"])
            if tmpdir:
                shutil.rmtree(tmpdir, ignore_errors=True)

    # ── snapshot ──────────────────────────────────────────────────────

    def job_stage_on(self, endpoint: str) -> str | None:
        snapshot = self.snapshot()
        for job in snapshot.get("running", [snapshot.get("current")]):
            if job and job.get("runtime_endpoint") == endpoint and job["status"] == "running":
                return job["stage"]
        return None

    def snapshot(self) -> dict:
        with self._lock:
            running = [self._job_public(j) for j in self._running.values()]
            return {
                "phase": self.phase,
                "error": self.error,
                "error_id": self._error_id if self.phase == "error" else None,
                "active_gpu": self.active_gpu,
                "grab": dict(self._grab_progress) if self._grab_progress is not None else None,
                "idle_minutes": 0 if self.idle_seconds <= 0 else self.idle_seconds // 60,
                "idle_deadline": int(self.idle_deadline) if self.idle_deadline else None,
                "current": running[0] if running else None,
                "running": running,
                "releasing_endpoints": sorted(self._releasing),
                "queue": [self._job_public(j) for j in self._queue],
                "history": [self._job_public(j) for j in list(self._history)[:10]],
            }

    def list_history(self, *, limit: int = 10, offset: int = 0, status: str | None = None) -> tuple[list[dict], int]:
        with self._lock:
            rows = [self._job_public(j) for j in self._history]
        if status:
            mapped = "error" if status == "failed" else status
            rows = [r for r in rows if r["status"] == mapped]
        total = len(rows)
        return rows[offset:offset + limit], total

    def busy(self) -> bool:
        with self._lock:
            return bool(self._running or self._queue)
