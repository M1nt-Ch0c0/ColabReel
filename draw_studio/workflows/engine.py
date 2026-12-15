"""Persistent workflow runs, review checkpoints and step dispatch."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

from .. import media
from ..errors import StateConflict
from ..gallery import Store, probe_image_dimensions
from ..generation.catalog import DEFAULTS, LIMITS, VIDEO_WORKFLOWS
from ..generation.parameters import normalize_job
from ..generation.prompt_guard import evaluate_image_guards
from ..generation.masked_edit import source_image
from ..generation.video_reference import VIDEO_TASKS, probe_reference_video
from ..logs import redact_secrets
from . import video, web_assets
from .definitions import (
    BUILTIN_WORKFLOWS, STEP_CATALOG, normalize_auto_chain, normalize_scene_index, normalize_workflow_def,
    render_template, upgrade_stored_workflow, without_run_assets,
)
from .graph import WorkflowGraph, active_port, input_values
from .harness_errors import HarnessError
from .prompt_rules import PromptConversation, normalize_h3_prompt
from .harness_store import SHOT_LISTS, HarnessStore, stamp_shots


WORKFLOWS_MAX = 40
RUNS_MAX = 40
ASSET_NAME_RE = re.compile(r"[A-Za-z0-9._-]{1,120}")
RUN_ID_RE = re.compile(r"wr_[A-Za-z0-9_-]{4,48}")


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = str(raw or "").strip()
    if not text:
        return None
    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S | re.I)
    candidates = [fence.group(1)] if fence else []
    candidates.append(text)
    first = text.find("{")
    last = text.rfind("}")
    if first >= 0 and last > first:
        candidates.append(text[first : last + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def _pending_step(previous=None):
    state = {"status": "pending", "started_at": None, "finished_at": None, "progress": "", "output": {}, "error": ""}
    if previous and "shot_generation" in previous:
        state["shot_generation"] = previous["shot_generation"]
    return state


class WorkflowEngine:
    """Manages composable workflow definitions, persistent runs, and background execution."""

    def __init__(self, root: Path, studio: Any, store: Store, log: Callable[[str], None]) -> None:
        self.root = root
        self.studio = studio
        self.store = store
        self.log = log
        self.dir = root / "workflows"
        self.defs_path = self.dir / "definitions.json"
        self.runs_dir = self.dir / "runs"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._definitions: list[dict[str, Any]] = self._load_definitions()
        self._active_run_id: str | None = None
        self._active_thread: threading.Thread | None = None
        self._cancel_event = threading.Event()
        self._paused: dict[str, tuple[int, dict]] = {}
        self.harness_store: HarnessStore | None = None
        self._recover_interrupted_runs()

    # ── definitions ───────────────────────────────────────────────────

    def _load_definitions(self) -> list[dict[str, Any]]:
        if not self.defs_path.exists():
            return []
        try:
            data = json.loads(self.defs_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                saved = [d for d in data if isinstance(d, dict) and d.get("id") and d.get("steps")][:WORKFLOWS_MAX]
                return [without_run_assets(upgrade_stored_workflow(d)) for d in saved]
        except (OSError, json.JSONDecodeError):
            pass
        return []

    def _save_definitions_locked(self) -> None:
        tmp = self.defs_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._definitions, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.defs_path)

    def list_workflows(self) -> dict[str, Any]:
        with self._lock:
            custom = copy.deepcopy(self._definitions)
        return {
            "builtin": copy.deepcopy(BUILTIN_WORKFLOWS),
            "custom": custom,
            "step_catalog": copy.deepcopy(STEP_CATALOG),
            "ffmpeg_available": video.ffmpeg_available(),
            "runs": self.list_runs(),
        }

    def get_workflow(self, wf_id: str) -> dict[str, Any] | None:
        for b in BUILTIN_WORKFLOWS:
            if b["id"] == wf_id:
                return copy.deepcopy(b)
        with self._lock:
            for d in self._definitions:
                if d["id"] == wf_id:
                    return copy.deepcopy(d)
        return None

    def save_workflow(self, body: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        entry = without_run_assets(normalize_workflow_def(body))
        with self._lock:
            self._definitions = [
                d for d in self._definitions if d.get("id") != entry["id"] and d.get("name") != entry["name"]
            ]
            self._definitions.insert(0, entry)
            del self._definitions[WORKFLOWS_MAX:]
            self._save_definitions_locked()
            return copy.deepcopy(entry), copy.deepcopy(self._definitions)

    def delete_workflow(self, wf_id: str) -> tuple[bool, list[dict[str, Any]]]:
        wid = str(wf_id or "").strip()
        if wid.startswith("builtin:"):
            raise ValueError("内置工作流模板不可删除")
        with self._lock:
            before = len(self._definitions)
            self._definitions = [d for d in self._definitions if d.get("id") != wid]
            removed = len(self._definitions) != before
            if removed:
                self._save_definitions_locked()
            return removed, copy.deepcopy(self._definitions)

    # ── run persistence ───────────────────────────────────────────────

    def _run_dir(self, run_id: str) -> Path:
        if not RUN_ID_RE.fullmatch(run_id or ""):
            raise ValueError("无效的运行 ID")
        return self.runs_dir / run_id

    def _run_file(self, run_id: str) -> Path:
        return self._run_dir(run_id) / "run.json"

    def _assets_dir(self, run_id: str) -> Path:
        d = self._run_dir(run_id) / "assets"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _read_run_locked(self, run_id: str, *, sync_shots=True) -> dict[str, Any] | None:
        try:
            p = self._run_file(run_id)
        except ValueError:
            return None
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        if isinstance(data.get("workflow"), dict):
            workflow = upgrade_stored_workflow(data["workflow"])
            states = data.setdefault("step_states", {})
            for step in workflow.get("steps", ()):
                if step["id"] not in states:
                    states[step["id"]] = _pending_step()
            if sync_shots:
                self._sync_shots_locked(data)
        return data

    def _write_run_locked(self, run: dict[str, Any], *, touch=True) -> None:
        if touch:
            run["updated_at"] = int(time.time())
        p = self._run_file(run["id"])
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, p)
        if run["status"] == "paused":
            self._paused[run["id"]] = (p.stat().st_mtime_ns, self._run_summary(run))
        else:
            self._paused.pop(run["id"], None)

    def _sync_shots_locked(self, run):
        if self.harness_store is None:
            return
        changed = False
        for step in run["workflow"]["steps"]:
            state = run.get("step_states", {}).get(step["id"])
            if step["type"] in SHOT_LISTS and state is not None:
                changed |= self.harness_store.sync_shots(run["id"], step["id"], state, step["type"])
        if changed:
            self._write_run_locked(run, touch=False)

    @contextmanager
    def shot_run(self, run_id, *, write=False):
        with self._lock:
            run = self._read_run_locked(run_id)
            if not run:
                raise HarnessError("not_found")
            if write and (self._active_run_id == run_id or run["status"] == "running"):
                raise HarnessError("running_locked")
            yield run

    def mirror_shot_write(self, run):
        # A committed field version is recoverable from SQLite if the JSON mirror cannot be replaced.
        try:
            self._write_run_locked(run)
        except OSError as exc:
            self.log(f"分镜输出同步失败 ({type(exc).__name__})")

    def detach_harness(self):
        with self._lock:
            self._cancel_event.set()
            store, self.harness_store = self.harness_store, None
        if store is not None:
            store.close()

    def _recover_interrupted_runs(self) -> None:
        with self._lock:
            for d in self.runs_dir.iterdir():
                if not d.is_dir() or not RUN_ID_RE.fullmatch(d.name):
                    continue
                run = self._read_run_locked(d.name, sync_shots=False)
                if not run:
                    continue
                if run.get("status") == "running":
                    run["status"] = "paused"
                    run["current_step_id"] = None
                    run["pause_reason"] = "服务重启，工作流已暂停，可点击「继续」恢复执行"
                    for sid, state in run.get("step_states", {}).items():
                        if state.get("status") == "running":
                            run["step_states"][sid] = _pending_step(state)
                    self._write_run_locked(run)
                elif run.get("status") == "paused":
                    self._paused[run["id"]] = (self._run_file(run["id"]).stat().st_mtime_ns, self._run_summary(run))

    @staticmethod
    def _run_summary(run: dict[str, Any]) -> dict[str, Any]:
        steps = run.get("workflow", {}).get("steps") or []
        states = run.get("step_states") or {}
        done_n = sum(1 for s in steps if (states.get(s["id"]) or {}).get("status") in {"done", "skipped"})
        # Gallery round IDs increase at publication. A downstream cut can precede its
        # source on the canvas and both can finish in the same clock second.
        cuts = [(st.get("finished_at") or 0, int(rid), rid) for st in states.values()
                if st.get("status") == "done" and Store.valid_id(rid := (st.get("output") or {}).get("final_round_id"))]
        final_rid = max(cuts)[2] if cuts else None
        return {
            "id": run["id"],
            "workflow_id": run.get("workflow", {}).get("id", ""),
            "workflow_name": run.get("workflow", {}).get("name", ""),
            "topic": str(run.get("topic") or "")[:120],
            "status": run.get("status", "draft"),
            "current_step_id": run.get("current_step_id"),
            "done_steps": done_n,
            "total_steps": len(steps),
            "final_round_id": final_rid,
            "created_at": run.get("created_at", 0),
            "updated_at": run.get("updated_at", 0),
            "pause_reason": run.get("pause_reason", ""),
            "error": run.get("error", ""),
        }

    def list_runs(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        with self._lock:
            for d in self.runs_dir.iterdir():
                if not d.is_dir() or not RUN_ID_RE.fullmatch(d.name):
                    continue
                run = self._read_run_locked(d.name, sync_shots=False)
                if run:
                    out.append(self._run_summary(run))
        out.sort(key=lambda r: r.get("updated_at") or 0, reverse=True)
        return out[:RUNS_MAX]

    def active_summary(self) -> dict[str, Any] | None:
        with self._lock:
            if self._active_run_id:
                run = self._read_run_locked(self._active_run_id, sync_shots=False)
                if run and run["status"] == "running":
                    return self._run_summary(run)
            recent = max(self._paused.values(), key=lambda item: (item[0], item[1]["id"]), default=None)
            return dict(recent[1]) if recent else None

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            run = self._read_run_locked(run_id)
            if not run:
                return None
            run = copy.deepcopy(run)
            run["assets"] = self._list_assets_locked(run_id)
            return run

    def create_run(self, body: dict[str, Any]) -> dict[str, Any]:
        if isinstance(body.get("workflow"), dict) and "steps" in body["workflow"]:
            raw_wf = dict(body["workflow"])
            raw_wf.setdefault("name", "自定义工作流")
        else:
            wf_id = str(body.get("workflow_id") or "builtin:agent-long-video").strip()
            raw_wf = self.get_workflow(wf_id)
            if not raw_wf:
                raise ValueError(f"未找到工作流：{wf_id}")
        wf_obj = normalize_workflow_def({**raw_wf, "id": ""})
        wf_obj["id"] = str(raw_wf.get("id") or wf_obj["id"])
        wf_obj["builtin"] = any(w["id"] == wf_obj["id"] for w in BUILTIN_WORKFLOWS)

        topic = str(body.get("topic") if body.get("topic") is not None else wf_obj.get("default_topic") or "").strip()
        if len(topic) > 2000:
            raise ValueError("主题描述不超过 2000 字")

        now = int(time.time())
        request_id = body.get("request_id")
        if request_id is not None and (not isinstance(request_id, str) or not re.fullmatch(r"[a-f0-9]{32}", request_id)):
            raise ValueError("无效的草稿请求 ID")
        run_id = "wr_" + (request_id or uuid.uuid4().hex)
        step_states = {st["id"]: _pending_step() for st in wf_obj["steps"]}
        run: dict[str, Any] = {
            "id": run_id,
            "topic": topic,
            "workflow": wf_obj,
            "status": "draft",  # draft | running | paused | done | error | canceled
            "current_step_id": None,
            "pause_reason": "",
            "error": "",
            "step_states": step_states,
            "logs": [f"{time.strftime('%H:%M:%S')}  已创建工作流实例「{wf_obj['name']}」"],
            "created_at": now,
            "updated_at": now,
        }
        with self._lock:
            if request_id and self._run_file(run_id).exists():
                existing = self.get_run(run_id)
                if existing is None:
                    raise OSError("无法读取已创建的草稿")
                return existing
            self._assets_dir(run_id)
            self._write_run_locked(run)
            run["assets"] = []
        return copy.deepcopy(run)

    def update_run_config(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Update topic and/or workflow step definitions on a non-running run."""
        with self._lock:
            if self._active_run_id == run_id:
                if "if_revision" in body:
                    raise HarnessError("running_locked")
                raise StateConflict("工作流正在运行，请先暂停或停止后再修改步骤配置")
            run = self._read_run_locked(run_id)
            if "if_revision" in body:
                from .agent_tools import editor_revision
                if not run:
                    raise HarnessError("not_found", details={"reason": "run_not_found", "run_id": run_id})
                current_revision = editor_revision(run)
                if body["if_revision"] != current_revision:
                    raise HarnessError("revision_conflict", details={"current_revision": current_revision})
            if not run:
                raise ValueError("运行记录不存在")
            if "topic" in body:
                topic = str(body.get("topic") or "").strip()
                if len(topic) > 2000:
                    raise ValueError("主题描述不超过 2000 字")
                run["topic"] = topic
            removed = set()
            if isinstance(body.get("workflow"), dict) and "steps" in body["workflow"]:
                old_steps = {s["id"]: s for s in run["workflow"]["steps"]}
                raw_wf = dict(body["workflow"])
                raw_wf.setdefault("name", run["workflow"].get("name") or "工作流")
                if "variables" not in raw_wf and run["workflow"].get("variables"):
                    raw_wf["variables"] = run["workflow"]["variables"]
                norm = normalize_workflow_def({**raw_wf, "id": ""})
                norm["id"] = str(raw_wf.get("id") or run["workflow"].get("id") or norm["id"])
                norm["builtin"] = bool(run["workflow"].get("builtin"))
                run["workflow"] = norm
                old_states = run.get("step_states") or {}
                new_states = {}
                changed = set()
                for st in norm["steps"]:
                    sid, kind = st["id"], st["type"]
                    old = old_steps.get(sid)
                    state = old_states.get(sid) or _pending_step()
                    if old is None or old["type"] != kind:
                        state = _pending_step(state)
                        changed.add(sid)
                        if old is not None:
                            removed.add(sid)
                    elif st["enabled"] != old.get("enabled", True) or input_values(st) != input_values(old):
                        changed.add(sid)
                    new_states[sid] = state
                removed.update(old_states.keys() - new_states.keys())
                affected = WorkflowGraph(norm["steps"]).descendants(changed)
                for sid in affected:
                    # Keep the last take available for inspection until the user starts the rerun.
                    state = new_states[sid]
                    new_states[sid] = {**_pending_step(state), "output": state.get("output", {})}
                run["step_states"] = new_states
                if affected or removed:
                    run.pop("execution_scope", None)
                    if run["status"] != "draft" and all(st["status"] in {"done", "skipped"} for st in new_states.values()):
                        run.update(status="done", error="", pause_reason="")
                    elif run["status"] in {"done", "error"} and not any(st["status"] == "error" for st in new_states.values()):
                        run.update(status="paused", error="", pause_reason="工作流连接已更新，继续可执行受影响的步骤")
            self._write_run_locked(run)
            if removed and self.harness_store:
                self.harness_store.clear_shots(run_id, removed)
            run["assets"] = self._list_assets_locked(run_id)
            return copy.deepcopy(run)

    def bind_step_rounds(self, run_id: str, step_id: str, round_ids: list[str]) -> dict[str, Any]:
        """Bind gallery image rounds to an asset_input step (config) or seed an image_gen step's output."""
        with self._lock:
            if self._active_run_id == run_id:
                raise HarnessError("running_locked")
            run = self._read_run_locked(run_id)
            if not run:
                raise HarnessError("not_found", details={"reason": "run_not_found", "run_id": run_id})
            step = next((s for s in run["workflow"]["steps"] if s["id"] == step_id), None)
            if not step:
                raise HarnessError("not_found", details={"reason": "step_not_found", "step_id": step_id})
            stype = step["type"]
            if stype == "asset_input":
                step["config"]["round_ids"] = list(round_ids)
                state = (run.get("step_states") or {}).get(step_id)
                if state and state.get("status") == "done":
                    out = dict(state.get("output") or {})
                    out["round_ids"] = list(round_ids)
                    out["count"] = len(out.get("asset_files") or ()) + len(round_ids)
                    state["output"] = out
            elif stype == "image_gen":
                if not round_ids:
                    run.setdefault("step_states", {})[step_id] = _pending_step(run.get("step_states", {}).get(step_id))
                else:
                    now = int(time.time())
                    items = []
                    for idx, rid in enumerate(round_ids, start=1):
                        asset = self.store.get(rid) or {}
                        items.append({
                            "scene_index": idx,
                            "title": f"镜头 {idx}",
                            "prompt": str(asset.get("prompt") or "")[:400],
                            "round_id": rid,
                            "ref_count": 0,
                            "seed": asset.get("seed"),
                        })
                    run.setdefault("step_states", {})[step_id] = {
                        "status": "done",
                        "started_at": now,
                        "finished_at": now,
                        "progress": f"已绑定 {len(items)} 张画廊作品",
                        "error": "",
                        "output": {"items": items, "round_ids": list(round_ids), "count": len(items)},
                    }
            else:
                raise HarnessError("not_found", details={
                    "reason": "wrong_step_type",
                    "step_id": step_id,
                    "step_type": stype,
                    "expected_types": ["asset_input", "image_gen"],
                })
            self._write_run_locked(run)
            run["assets"] = self._list_assets_locked(run_id)
            return copy.deepcopy(run)

    def delete_run(self, run_id: str) -> bool:
        with self._lock:
            if self._active_run_id == run_id:
                raise StateConflict("该工作流正在运行，请先终止后再删除")
            d = self._run_dir(run_id)
            if not d.exists():
                return False
            if self.harness_store:
                self.harness_store.clear_shots(run_id)
            shutil.rmtree(d)
            self._paused.pop(run_id, None)
            return True

    # ── run assets (human uploads & agent downloads) ──────────────────

    def _list_assets_locked(self, run_id: str) -> list[dict[str, Any]]:
        adir = self._assets_dir(run_id)
        items: list[dict[str, Any]] = []
        for p in sorted(adir.iterdir(), key=lambda x: x.stat().st_mtime):
            if not p.is_file() or p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                continue
            w, h = probe_image_dimensions(p)
            items.append({
                "filename": p.name,
                "bytes": p.stat().st_size,
                "width": w,
                "height": h,
                "updated_at": int(p.stat().st_mtime),
            })
        return items

    def asset_path(self, run_id: str, filename: str) -> Path | None:
        if not ASSET_NAME_RE.fullmatch(filename or "") or ".." in filename or "/" in filename or "\\" in filename:
            return None
        try:
            p = self._run_dir(run_id) / "assets" / filename
        except ValueError:
            return None
        return p if p.is_file() and not p.is_symlink() else None

    def asset_thumbnail(self, run_id: str, filename: str) -> Path | None:
        from PIL import Image, ImageOps

        with self._lock:
            src = self.asset_path(run_id, filename)
            if src is None:
                return None
            dest = self._run_dir(run_id) / "thumbs" / (filename + ".jpg")
            if dest.is_file() and dest.stat().st_mtime_ns >= src.stat().st_mtime_ns:
                return dest
            dest.parent.mkdir(exist_ok=True)
            tmp = dest.with_suffix(".tmp")
            try:
                with Image.open(src) as original:
                    original.thumbnail((480, 480), Image.Resampling.LANCZOS)
                    thumb = ImageOps.exif_transpose(original).convert("RGBA")
                    background = Image.new("RGB", thumb.size, "white")
                    background.paste(thumb, mask=thumb.getchannel("A"))
            except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
                raise ValueError("素材无法解码为缩略图") from exc
            try:
                background.save(tmp, "JPEG", quality=82, optimize=True)
                os.replace(tmp, dest)
            finally:
                tmp.unlink(missing_ok=True)
            return dest

    def upload_asset(self, run_id: str, data: bytes, *, step_id: str = "", label: str = "upload") -> dict[str, Any]:
        if len(data) < 32 or len(data) > web_assets.MAX_WEB_IMAGE_BYTES:
            raise ValueError(f"图片为空或超过 {web_assets.MAX_WEB_IMAGE_BYTES // 1048576}MB")
        ext = web_assets.image_extension(data)
        if not ext:
            raise ValueError("只接受 PNG、JPEG 或 WebP 图片")
        from PIL import Image
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
        except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError("图片数据损坏或尺寸过大") from exc
        safe_prefix = re.sub(r"[^A-Za-z0-9_-]", "", label or "asset")[:24] or "asset"
        digest = hashlib.sha256(step_id.encode() + b"\0" + data).hexdigest()
        fname = f"{safe_prefix}_{digest}{ext}"
        with self._lock:
            run = self._read_run_locked(run_id)
            if not run:
                raise ValueError("运行记录不存在")
            if self._active_run_id == run_id:
                raise StateConflict("请等待工作流暂停后再上传素材")
            if step_id and not any(s["id"] == step_id and s["type"] in {"asset_input", "web_asset_fetch"}
                                   for s in run["workflow"]["steps"]):
                raise ValueError("请选择可接收素材的步骤")
            dest = self._assets_dir(run_id) / fname
            if not dest.exists():
                tmp = dest.with_suffix(ext + ".tmp")
                tmp.write_bytes(data)
                os.replace(tmp, dest)
            w, h = probe_image_dimensions(dest)
            entry = {"filename": fname, "bytes": len(data), "width": w, "height": h, "source": "upload"}
            # Auto-attach to specified step if applicable
            if step_id:
                for st in run["workflow"]["steps"]:
                    if st["id"] != step_id:
                        continue
                    if st["type"] == "asset_input":
                        files = list(st["config"].get("asset_files") or [])
                        if fname not in files:
                            files.append(fname)
                        st["config"]["asset_files"] = files
                    elif st["type"] == "web_asset_fetch":
                        ss = run["step_states"].setdefault(step_id, {"status": "done", "output": {}})
                        out = ss.setdefault("output", {})
                        imgs = [img for img in out.get("images") or [] if img.get("filename") != fname]
                        imgs.append({
                            "filename": fname,
                            "source_url": "",
                            "page_url": "",
                            "title": "手动上传参考图",
                            "bytes": len(data),
                            "width": w,
                            "height": h,
                        })
                        out["images"] = imgs
                        out["count"] = len(imgs)
                        ss["status"] = "done"
                        ss["error"] = ""
                self._write_run_locked(run)
            assets = self._list_assets_locked(run_id)
        return {"asset": entry, "filename": fname, "assets": assets}

    def delete_asset(self, run_id: str, filename: str) -> list[dict[str, Any]]:
        p = self.asset_path(run_id, filename)
        if not p:
            raise ValueError("未找到该资产文件")
        with self._lock:
            if self._active_run_id == run_id:
                raise StateConflict("请等待工作流暂停后再删除素材")
            run = self._read_run_locked(run_id)
            if run:
                for st in run["workflow"]["steps"]:
                    if st["type"] == "asset_input":
                        files = [f for f in (st["config"].get("asset_files") or []) if f != filename]
                        st["config"]["asset_files"] = files
                    ss = run["step_states"].get(st["id"])
                    if ss and isinstance(ss.get("output"), dict) and isinstance(ss["output"].get("images"), list):
                        ss["output"]["images"] = [
                            img for img in ss["output"]["images"] if img.get("filename") != filename
                        ]
                        ss["output"]["count"] = len(ss["output"]["images"])
                self._write_run_locked(run)
            p.unlink(missing_ok=True)
            (self._run_dir(run_id) / "thumbs" / (filename + ".jpg")).unlink(missing_ok=True)
            return self._list_assets_locked(run_id)

    # ── human-in-the-loop editing & step control ──────────────────────

    def update_step_output(self, run_id: str, step_id: str, output_patch: dict[str, Any]) -> dict[str, Any]:
        """Allow the user to edit a step's output (script scenes, H3 prompts, fetched images, etc.) while paused."""
        if not isinstance(output_patch, dict):
            raise ValueError("output 必须是对象")
        with self._lock:
            if self._active_run_id == run_id:
                raise StateConflict("工作流正在运行，请先暂停再修改步骤输出")
            run = self._read_run_locked(run_id)
            if not run:
                raise ValueError("运行记录不存在")
            if step_id not in run.get("step_states", {}):
                raise ValueError(f"未找到步骤：{step_id}")
            ss = run["step_states"][step_id]
            cur_out = dict(ss.get("output") or {})
            step_type = next((step["type"] for step in run["workflow"]["steps"] if step["id"] == step_id), None)
            shot_list = SHOT_LISTS.get(step_type) if self.harness_store else None
            previous = cur_out.get(shot_list) if shot_list else None
            cur_out.update(output_patch)
            ss["output"] = cur_out
            if shot_list and shot_list in output_patch:
                stamp_shots(ss, step_type, previous=previous if isinstance(previous, list) else [])
            if ss.get("status") in {"pending", "error"}:
                ss["status"] = "done"
                ss["error"] = ""
            self._append_log_locked(run, f"人工已编辑步骤「{step_id}」的输出")
            self._write_run_locked(run)
            if shot_list and shot_list in output_patch:
                self._sync_shots_locked(run)
            run["assets"] = self._list_assets_locked(run_id)
            return copy.deepcopy(run)

    def start_run(self, run_id: str, *, from_step_id: str | None = None, single_step: bool = False,
                  draft_only: bool = False, if_revision: str | None = None) -> dict[str, Any]:
        with self._lock:
            if self._active_run_id and self._active_thread and self._active_thread.is_alive():
                if if_revision is not None and self._active_run_id == run_id:
                    raise HarnessError("running_locked")
                raise StateConflict(f"已有工作流正在执行（{self._active_run_id}），请等待或先终止")
            run = self._read_run_locked(run_id)
            if if_revision is not None:
                from .agent_tools import editor_revision
                if not run:
                    raise HarnessError("not_found", details={"reason": "run_not_found", "run_id": run_id})
                current_revision = editor_revision(run)
                if if_revision != current_revision:
                    raise HarnessError("revision_conflict", details={"current_revision": current_revision})
            if not run:
                raise ValueError("运行记录不存在")
            if draft_only and run["status"] != "draft":
                raise StateConflict("这份草稿已经启动，请查看运行记录")
            steps = {s["id"]: s for s in run["workflow"]["steps"]}
            graph = WorkflowGraph(list(steps.values()))
            graph.validate()
            states = run["step_states"]
            finished = {sid for sid, step in steps.items()
                        if states[sid]["status"] == ("done" if step["enabled"] else "skipped")}
            if from_step_id is not None and not isinstance(from_step_id, str):
                raise ValueError("步骤 ID 需要字符串")
            saved_scope = run.get("execution_scope") or {}
            target = from_step_id or saved_scope.get("from_step_id")
            single = single_step if from_step_id else single_step or saved_scope.get("single_step", False)
            if single and not target:
                # Older clients can request one ready step without specifying its ID.
                pending = steps.keys() - finished or set(steps)
                target = next((sid for sid in steps if sid in pending and
                               all(states[src]["status"] == "done" for src in graph.parents[sid])), None)
                if target is None:
                    raise StateConflict("需要先完成上游步骤才能单步执行")
                from_step_id = target
            if target and target not in steps:
                raise ValueError(f"未找到步骤：{target}")
            scope = set(steps)
            if target:
                scope = {target} if single else graph.descendants({target})
            reset = scope if from_step_id or finished == steps.keys() else scope - finished
            for sid in steps:
                if sid in reset and steps[sid]["enabled"]:
                    missing = {src for src in graph.parents[sid] - scope if src not in finished or not steps[src]["enabled"]}
                    if missing:
                        raise StateConflict(f"步骤 {sid} 需要先完成上游步骤：{'、'.join(sorted(missing))}")
            for sid in reset:
                states[sid] = _pending_step(states[sid])
            if target:
                run["execution_scope"] = {"from_step_id": target, "single_step": single}
            run.update(status="running", current_step_id=None, error="", pause_reason="")
            action = "执行工作流"
            if target:
                action = f"单步执行 {target}" if single else f"执行 {target} 及下游步骤"
            self._append_log_locked(run, action)
            self._write_run_locked(run)
            self._active_run_id = run_id
            self._cancel_event.clear()
            t = threading.Thread(
                target=self._execute_run_loop,
                args=(run_id, graph, scope),
                daemon=True,
            )
            self._active_thread = t
            t.start()
            run["assets"] = self._list_assets_locked(run_id)
            return copy.deepcopy(run)

    def cancel_run(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            run = self._read_run_locked(run_id)
            if not run:
                raise ValueError("运行记录不存在")
            if self._active_run_id == run_id:
                self._cancel_event.set()
                self._append_log_locked(run, "已收到终止信号，正在停止当前步骤…")
                self._write_run_locked(run)
            elif run.get("status") in {"paused", "running"}:
                run["status"] = "canceled"
                self._append_log_locked(run, "工作流已终止")
                self._write_run_locked(run)
            run["assets"] = self._list_assets_locked(run_id)
            return copy.deepcopy(run)

    # ── execution loop ────────────────────────────────────────────────

    def _append_log_locked(self, run: dict[str, Any], msg: str) -> None:
        clean_msg = redact_secrets(str(msg))
        line = f"{time.strftime('%H:%M:%S')}  {clean_msg}"
        logs = run.setdefault("logs", [])
        run["log_count"] = run.get("log_count", len(logs)) + 1
        logs.append(line)
        if len(logs) > 200:
            del logs[:-200]
        self.log(f"[WF {run['id']}] {clean_msg}")

    def _append_run_log(self, run: dict[str, Any], msg: str) -> None:
        with self._lock:
            live = self._read_run_locked(run["id"], sync_shots=False)
            if live is not None:
                self._append_log_locked(live, msg)
                self._write_run_locked(live, touch=False)
            else:
                self._append_log_locked(run, msg)

    def _set_step_progress(self, run_id: str, step_id: str, text: str) -> None:
        with self._lock:
            run = self._read_run_locked(run_id, sync_shots=False)
            if not run:
                return
            ss = run["step_states"].setdefault(step_id, {})
            ss["progress"] = redact_secrets(str(text))
            self._write_run_locked(run)

    def _record_step_result(self, run: dict, step: dict, task: Future) -> None:
        state = run["step_states"][step["id"]]
        state["finished_at"] = int(time.time())
        try:
            output = task.result()
        except Exception as exc:
            if self._cancel_event.is_set() or "终止" in str(exc) or "取消" in str(exc):
                self._cancel_event.set()
            else:
                err_text = redact_secrets(str(exc))[:500]
                state.update(status="error", error=err_text, progress="执行失败")
                self._append_log_locked(run, f"步骤「{step['name']}」失败：{err_text}")
                return
        if self._cancel_event.is_set():
            state.update(status="canceled", progress="已终止", error="")
            return
        state.update(status="done", output=output, progress="已完成", error="")
        if self.harness_store and step["type"] in SHOT_LISTS:
            stamp_shots(state, step["type"], replace=True)
        self._append_log_locked(run, f"完成步骤：{step['name']}")
        if step.get("pause_after") and not run["pause_reason"]:
            run["pause_reason"] = f"已在「{step['name']}」后暂停，请检查或编辑结果后继续"

    def _finish_execution(self, run: dict, scope: set[str], graph: WorkflowGraph) -> None:
        states = run["step_states"]
        pending = [sid for sid, state in states.items() if sid in scope and state["status"] == "pending"]
        failures = [f"步骤「{step['name']}」失败：{states[step['id']]['error']}"
                    for step in run["workflow"]["steps"] if states[step["id"]]["status"] == "error"]
        if not pending and all(states[sid]["status"] in {"done", "skipped"} for sid in scope):
            run.pop("execution_scope", None)
        if self._cancel_event.is_set():
            status, message = "canceled", "工作流已终止"
        elif failures:
            status, message = "error", "。".join(failures)
        elif pending and not run["pause_reason"]:
            # The graph is acyclic. Here a required producer was skipped.
            skipped = {sid for sid, state in states.items() if state["status"] == "skipped"}
            blocked = [f"{sid} ← {'、'.join(sorted(sources))}" for sid in pending if (sources := graph.parents[sid] & skipped)]
            status, message = "error", f"以下步骤依赖已禁用的上游：{'；'.join(blocked)}"
        elif all(s["status"] in {"done", "skipped"} for s in states.values()):
            status, message = "done", "工作流全部步骤执行完成！"
        else:
            status, message = "paused", run["pause_reason"] or "所选步骤已完成，可继续执行剩余步骤"
        message = redact_secrets(message)
        run.update(status=status, error=message if status == "error" else "",
                   pause_reason=message if status == "paused" else "", current_step_id=None)
        self._append_log_locked(run, message)

    def _execute_run_loop(self, run_id: str, graph: WorkflowGraph, scope: set[str]) -> None:
        # Only the dispatcher admits steps and commits their results. Workers read a
        # snapshot containing committed inputs and may independently publish progress.
        in_flight: dict[Future, dict] = {}
        try:
            with ThreadPoolExecutor(max_workers=len(scope), thread_name_prefix="workflow") as pool:
                while True:
                    with self._lock:
                        run = self._read_run_locked(run_id, sync_shots=False)
                        if not run:
                            return
                        states = run["step_states"]
                        for task in [f for f in in_flight if f.done()]:
                            self._record_step_result(run, in_flight.pop(task), task)
                        ready = []
                        done = {sid for sid, state in states.items() if state["status"] == "done"}
                        for step in run["workflow"]["steps"]:
                            sid = step["id"]
                            if sid not in scope or states[sid]["status"] != "pending":
                                continue
                            if not step.get("enabled", True):
                                states[sid].update(status="skipped", progress="已禁用跳过")
                                continue
                            waiting = graph.parents[sid] - done
                            if waiting:
                                states[sid]["progress"] = "等待上游：" + "、".join(sorted(waiting))
                            elif not run["pause_reason"] and not self._cancel_event.is_set():
                                ready.append(step)
                                states[sid].update(status="running", started_at=int(time.time()), progress="准备中…")
                                self._append_log_locked(run, f"执行步骤：{step['name']} ({step['type']})")
                        run["current_step_id"] = next((sid for sid, s in states.items() if s["status"] == "running"), None)
                        if not ready and not in_flight:
                            self._finish_execution(run, scope, graph)
                        self._write_run_locked(run)
                        # Stamp IDs/versions before consumers receive their snapshot.
                        self._sync_shots_locked(run)
                        if not ready and not in_flight:
                            self._active_run_id = self._active_thread = None
                            return
                        for step in ready:
                            in_flight[pool.submit(self._run_step, copy.deepcopy(run), step)] = step
                    wait(in_flight, return_when=FIRST_COMPLETED)
        except Exception as exc:
            # Persist dispatcher failures too, even if reconciling a shot record failed.
            with self._lock:
                run = self._read_run_locked(run_id, sync_shots=False)
                if run:
                    message = f"工作流调度失败：{exc}"
                    run.update(status="error", error=message, current_step_id=None)
                    for state in run["step_states"].values():
                        if state["status"] == "running":
                            state.update(status="error", error=message, finished_at=int(time.time()))
                    self._append_log_locked(run, message)
                    self._write_run_locked(run)
        finally:
            with self._lock:
                if self._active_thread is threading.current_thread():
                    self._active_run_id = self._active_thread = None

    # ── step resolvers & helpers ──────────────────────────────────────

    def _template_ctx(self, run: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
        ctx: dict[str, Any] = {"topic": run.get("topic") or ""}
        for sid, ss in (run.get("step_states") or {}).items():
            out = ss.get("output") or {}
            ctx[sid] = out
        if extra:
            ctx.update(extra)
        if variables := run.get("workflow", {}).get("variables"):
            ctx["vars"] = variables
        return ctx

    def _collect_ref_blobs_from_sources(
        self, run: dict[str, Any], source_ids: list[str], *, scene_index: int | None = None
    ) -> list[bytes]:
        """Collect image bytes from referenced steps (asset_input, web_asset_fetch, image_gen)."""
        blobs: list[bytes] = []
        run_id = run["id"]
        states = run.get("step_states") or {}
        steps_by_id = {s["id"]: s for s in run["workflow"]["steps"]}

        for src_id in source_ids or []:
            st = steps_by_id.get(src_id)
            ss = states.get(src_id) or {}
            out = ss.get("output") or {}
            if not st:
                continue
            if st["type"] == "asset_input":
                files = out.get("asset_files") or st["config"].get("asset_files") or []
                for fn in files:
                    p = self.asset_path(run_id, fn)
                    if p:
                        blobs.append(p.read_bytes())
                for rid in (out.get("round_ids") or st["config"].get("round_ids") or []):
                    found = self.store.media_path(str(rid))
                    if found and found[0] == "image":
                        blobs.append(found[1].read_bytes())
            elif st["type"] == "web_asset_fetch":
                imgs = out.get("images") or []
                if scene_index is not None:
                    matched = [im for im in imgs if im.get("scene_index") == scene_index]
                    if matched:
                        pick = matched
                    elif imgs and any(im.get("scene_index") is not None for im in imgs):
                        pick = [imgs[(scene_index - 1) % len(imgs)]]
                    else:
                        pick = imgs
                else:
                    pick = imgs
                for im in pick:
                    p = self.asset_path(run_id, str(im.get("filename") or ""))
                    if p:
                        blobs.append(p.read_bytes())
            elif st["type"] == "image_gen":
                items = out.get("items") or []
                if scene_index is not None:
                    matched = [it for it in items if it.get("scene_index") == scene_index]
                    pick_rids = [it.get("round_id") for it in matched if it.get("round_id")]
                else:
                    pick_rids = [it.get("round_id") for it in items if it.get("round_id")]
                for rid in pick_rids:
                    found = self.store.media_path(str(rid))
                    if found and found[0] == "image":
                        blobs.append(found[1].read_bytes())
        return blobs[: LIMITS["refs_max"]]

    def _get_scenes(self, run: dict[str, Any], scenes_from: str) -> list[dict[str, Any]]:
        if not scenes_from:
            return []
        ss = (run.get("step_states") or {}).get(scenes_from) or {}
        out = ss.get("output") or {}
        scenes = out.get("scenes")
        if isinstance(scenes, list) and scenes:
            return [s for s in scenes if isinstance(s, dict)]
        return []

    # ── 7 step executors ──────────────────────────────────────────────

    def _run_step(self, run: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
        stype = step["type"]
        if stype == "asset_input":
            return self._exec_asset_input(run, step)
        if stype == "llm_script":
            return self._exec_llm_script(run, step)
        if stype == "web_asset_fetch":
            return self._exec_web_asset_fetch(run, step)
        if stype == "image_gen":
            return self._exec_image_gen(run, step)
        if stype == "h3_prompt":
            return self._exec_h3_prompt(run, step)
        if stype == "video_gen":
            return self._exec_video_gen(run, step)
        if stype == "video_stitch":
            return self._exec_video_stitch(run, step)
        raise ValueError(f"未知步骤类型：{stype}")

    def _exec_asset_input(self, run: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
        cfg = step["config"]
        files: list[str] = []
        assets_meta: list[dict[str, Any]] = []
        for fn in cfg.get("asset_files") or []:
            p = self.asset_path(run["id"], str(fn))
            if p:
                w, h = probe_image_dimensions(p)
                files.append(p.name)
                assets_meta.append({"filename": p.name, "bytes": p.stat().st_size, "width": w, "height": h})
        rids: list[str] = []
        for rid in cfg.get("round_ids") or []:
            found = self.store.media_path(str(rid))
            if found and found[0] == "image":
                rids.append(str(rid))
        return {
            "role": str(cfg.get("role") or "character"),
            "asset_files": files,
            "assets": assets_meta,
            "round_ids": rids,
            "count": len(files) + len(rids),
        }

    def _exec_llm_script(self, run: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
        cfg = step["config"]
        scene_count = max(1, min(8, int(cfg.get("scene_count") or 3)))
        out_fmt = "text" if cfg.get("output_format") == "text" else "storyboard"
        ctx = self._template_ctx(run, {"scene_count": scene_count})
        instruction = render_template(cfg.get("instruction") or "请围绕 {{topic}} 编写分镜。", ctx)
        conversation = PromptConversation(run["id"], "workflow", step.get("name") or "分镜脚本",
                                          run["id"], step["id"], self._cancel_event, parallel_step=True)
        self._set_step_progress(run["id"], step["id"], "正在调用 AI 导演撰写分镜脚本…")

        if out_fmt == "text":
            raw, model = self.studio.call_llm(
                [
                    {"role": "system", "content": "你是资深电影导演与分镜策划，输出清晰、可直接执行的创作文本。"},
                    {"role": "user", "content": instruction},
                ],
                temperature=0.5,
                max_tokens=4096,
                conversation=conversation,
            )
            return {"format": "text", "model": model, "text": raw.strip(), "scenes": []}

        sys_prompt = (
            "你是专业 AI 长视频导演与分镜设计师。"
            "请严格输出一个合法 JSON 对象（不要包含任何额外解释文字），结构如下：\n"
            "{\n"
            '  "title": "短片标题",\n'
            '  "style_bible": "统一视觉风格、光影色调与角色服装规范",\n'
            '  "scenes": [\n'
            "    {\n"
            '      "index": 1,\n'
            '      "title": "镜头标题",\n'
            '      "duration_s": 5,\n'
            '      "search_query": "short English search keywords for white-model pose or scene layout reference",\n'
            '      "keyframe_prompt": "详尽的中文生图关键帧提示词（融合参考构图与角色特征、光线材质、景别）",\n'
            '      "video_prompt": "该镜头的动态运镜、人物动作与情绪变化描述",\n'
            '      "audio_notes": "环境音、拟音、对白或配乐设计"\n'
            "    }\n"
            "  ]\n"
            "}\n"
            f"scenes 数组长度必须严格为 {scene_count}，每镜内容连贯、细节具体。"
        )
        raw, model = self.studio.call_llm(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": instruction},
            ],
            temperature=0.45,
            max_tokens=8192,
            conversation=conversation,
        )
        parsed = _extract_json_object(raw)
        if not parsed or not isinstance(parsed.get("scenes"), list) or not parsed["scenes"]:
            raise RuntimeError("助手回复中缺少含非空 scenes 数组的分镜 JSON，可在当前助手对话查看原文")
        scenes: list[dict[str, Any]] = []
        for idx, sc in enumerate(parsed["scenes"][:8], start=1):
            if not isinstance(sc, dict):
                continue
            scenes.append({
                "index": idx,
                "title": str(sc.get("title") or f"镜头 {idx}").strip()[:120],
                "duration_s": max(3, min(15, int(sc.get("duration_s") or 5))),
                "search_query": str(sc.get("search_query") or "").strip()[:200],
                "keyframe_prompt": str(sc.get("keyframe_prompt") or sc.get("prompt") or "").strip()[:3000],
                "video_prompt": str(sc.get("video_prompt") or sc.get("motion") or "").strip()[:2000],
                "audio_notes": str(sc.get("audio_notes") or "").strip()[:800],
            })
        if not scenes:
            raise RuntimeError("分镜 JSON 中没有有效镜头")
        return {
            "format": "storyboard",
            "model": model,
            "title": str(parsed.get("title") or run.get("topic") or "未命名短片").strip()[:120],
            "style_bible": str(parsed.get("style_bible") or "").strip()[:1000],
            "scenes": scenes,
            "text": raw[:4000],
        }

    def _exec_web_asset_fetch(self, run: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
        cfg = step["config"]
        ctx = self._template_ctx(run)
        direct_url = render_template(cfg.get("url") or "", ctx).strip()
        search_query = render_template(cfg.get("search_query") or "", ctx).strip()
        instruction = render_template(cfg.get("instruction") or "选择最清晰契合的参考图", ctx).strip()
        max_images = max(1, min(6, int(cfg.get("max_images") or 2)))
        scenes_from = str(cfg.get("scenes_from") or "").strip()

        candidates: list[dict[str, Any]] = []
        page_summary = ""
        search_failures: list[str] = []

        if direct_url:
            self._set_step_progress(run["id"], step["id"], f"正在抓取网页：{direct_url[:60]}…")
            raw, ctype, final_url = web_assets.fetch_public_bytes(direct_url, max_bytes=web_assets.MAX_WEB_HTML_BYTES, timeout=25)
            # If user pasted a direct image URL, download it directly
            if web_assets.image_extension(raw) or ctype.startswith("image/"):
                candidates.append({"url": final_url, "alt": "direct image", "page_url": final_url, "source": "direct"})
            else:
                parser = web_assets.PageImageExtractor(final_url)
                parser.feed(raw.decode("utf-8", errors="replace"))
                page_summary = f"Title: {parser.title}\n" + " ".join(parser.text_parts)[:1200]
                for img in parser.images[:40]:
                    img["page_url"] = final_url
                    candidates.append(img)
        else:
            scene_list = self._get_scenes(run, scenes_from) if scenes_from else []
            if scene_list:
                query_cache: dict[str, list[dict[str, str]]] = {}
                for pos, sc in enumerate(scene_list[:6], start=1):
                    if self._cancel_event.is_set():
                        raise RuntimeError("已取消")
                    sc_idx = int(sc.get("index") or pos)
                    q = str(sc.get("search_query") or "").strip() or search_query or str(run.get("topic") or "architecture studio reference")
                    if q not in query_cache:
                        self._set_step_progress(run["id"], step["id"], f"轻量 Agent 检索第 {sc_idx} 镜图库：{q[:45]}…")
                        try:
                            query_cache[q] = web_assets.search_wikimedia_images(q, limit=10)
                        except Exception as exc:
                            query_cache[q] = []
                            detail = redact_secrets(f"第 {sc_idx} 镜检索「{q[:40]}」失败：{exc}")
                            search_failures.append(detail)
                            self._append_run_log(run, detail)
                    for cand in query_cache[q]:
                        candidates.append({**cand, "scene_index": sc_idx})
                if not candidates and search_query and search_query not in query_cache:
                    self._set_step_progress(run["id"], step["id"], f"轻量 Agent 检索图库：{search_query[:50]}…")
                    try:
                        for cand in web_assets.search_wikimedia_images(search_query, limit=10):
                            candidates.append({**cand, "scene_index": int(scene_list[0].get("index") or 1)})
                    except Exception as exc:
                        detail = redact_secrets(f"兜底检索「{search_query[:40]}」失败：{exc}")
                        search_failures.append(detail)
                        self._append_run_log(run, detail)
            else:
                queries: list[str] = []
                if search_query:
                    queries.append(search_query)
                if not queries:
                    queries = [str(run.get("topic") or "architecture studio reference")]
                for q in queries[:3]:
                    if self._cancel_event.is_set():
                        raise RuntimeError("已取消")
                    self._set_step_progress(run["id"], step["id"], f"轻量 Agent 检索图库：{q[:50]}…")
                    try:
                        found = web_assets.search_wikimedia_images(q, limit=10)
                        candidates.extend(found)
                    except Exception as exc:
                        detail = redact_secrets(f"检索「{q[:40]}」失败：{exc}")
                        search_failures.append(detail)
                        self._append_run_log(run, detail)

        if not candidates:
            if search_failures:
                raise RuntimeError(
                    f"未从目标网页或检索词找到可用图片（{'；'.join(search_failures[:3])}），请更换网页链接、修改关键词，或暂停后手动上传参考图"
                )
            raise RuntimeError("未从目标网页或检索词找到可用图片，请更换网页链接、修改关键词，或暂停后手动上传参考图")

        # Rank candidates with the selected model; keep source order if ranking fails.
        chosen: list[dict[str, Any]] = []
        if len(candidates) > max_images:
            self._set_step_progress(run["id"], step["id"], f"AI 正在从 {len(candidates)} 张候选图中筛选最佳参考图…")
            try:
                cand_lines = [
                    f"{i}. "
                    + (f"[第 {c['scene_index']} 镜] " if c.get("scene_index") is not None else "")
                    + f"url={c['url']} | alt={c.get('alt', '')[:120]}"
                    for i, c in enumerate(candidates[:25])
                ]
                prompt = (
                    f"主题：{run.get('topic') or ''}\n"
                    f"筛选要求：{instruction}\n"
                    + (f"页面摘要：{page_summary[:600]}\n" if page_summary else "")
                    + "候选图片列表：\n"
                    + "\n".join(cand_lines)
                    + f"\n\n请选出最契合的 {max_images} 张图片（如有多个镜头请尽量每镜均匀覆盖），只输出 JSON：{{\"selected\": [0, 1], \"reason\": \"简短理由\"}}"
                )
                raw_sel, _ = self.studio.call_llm(
                    [
                        {"role": "system", "content": "你是精准的视觉参考图筛选 Agent，只输出合法 JSON。"},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.2,
                    max_tokens=1024,
                    timeout=90,
                )
                obj = _extract_json_object(raw_sel) or {}
                idxs = obj.get("selected") if isinstance(obj.get("selected"), list) else []
                for i in idxs:
                    if isinstance(i, int) and 0 <= i < len(candidates) and candidates[i] not in chosen:
                        chosen.append(candidates[i])
            except Exception as exc:
                self._append_run_log(run, f"LLM 选图降级为顺序选取：{exc}")

        for c in candidates:
            if c not in chosen:
                chosen.append(c)

        # When candidates carry scene_index tags, interleave round-robin per scene so each scene gets its own ref.
        if any(c.get("scene_index") is not None for c in chosen):
            buckets: dict[int | None, list[dict[str, Any]]] = {}
            for c in chosen:
                buckets.setdefault(c.get("scene_index"), []).append(c)
            ordered: list[dict[str, Any]] = []
            while any(buckets.values()):
                for sc_key in list(buckets):
                    bucket = buckets[sc_key]
                    if bucket:
                        ordered.append(bucket.pop(0))
            chosen = ordered

        saved: list[dict[str, Any]] = []
        download_failures: list[str] = []
        adir = self._assets_dir(run["id"])
        for idx, cand in enumerate(chosen[: max(len(chosen), max_images * 2)]):
            if len(saved) >= max_images:
                break
            if self._cancel_event.is_set():
                raise RuntimeError("已取消")
            self._set_step_progress(run["id"], step["id"], f"下载参考图 {len(saved) + 1}/{max_images}…")
            try:
                img_bytes, _, final_img_url = web_assets.fetch_public_bytes(
                    cand["url"], max_bytes=web_assets.MAX_WEB_IMAGE_BYTES, timeout=30, accept="image/*"
                )
                ext = web_assets.image_extension(img_bytes)
                if not ext:
                    download_failures.append("非支持的图片格式")
                    self._append_run_log(run, f"跳过非图片候选：{cand['url'][:80]}")
                    continue
                fname = f"web_{step['id']}_{int(time.time() * 1000) % 100000000:08d}_{idx}{ext}"
                dest = adir / fname
                dest.write_bytes(img_bytes)
                w, h = probe_image_dimensions(dest)
                # Skip tiny icons
                if (w and w < 128) or (h and h < 128):
                    dest.unlink(missing_ok=True)
                    download_failures.append(f"尺寸过小 ({w}x{h})")
                    self._append_run_log(run, f"跳过过小图片 ({w}x{h})：{cand['url'][:80]}")
                    continue
                entry: dict[str, Any] = {
                    "filename": fname,
                    "source_url": final_img_url,
                    "page_url": cand.get("page_url") or direct_url,
                    "title": cand.get("alt") or f"参考图 #{len(saved) + 1}",
                    "bytes": len(img_bytes),
                    "width": w,
                    "height": h,
                }
                if cand.get("scene_index") is not None:
                    entry["scene_index"] = cand["scene_index"]
                saved.append(entry)
            except Exception as exc:
                clean_exc = redact_secrets(str(exc))
                download_failures.append(clean_exc)
                self._append_run_log(run, f"跳过无效图片 {cand['url'][:80]}：{clean_exc}")

        if not saved:
            if download_failures:
                raise RuntimeError(
                    f"候选图片全部下载或校验失败（{download_failures[-1][:160]}），请换一个公开网页 URL 或手动上传参考图"
                )
            raise RuntimeError("候选图片全部下载或校验失败，请换一个公开网页 URL 或手动上传参考图")

        return {
            "source_url": direct_url,
            "search_query": search_query,
            "page_summary": page_summary[:600],
            "images": saved,
            "count": len(saved),
        }

    @staticmethod
    def _select_scenes(scenes: list[dict[str, Any]], scene_index: int | None) -> list[dict[str, Any]]:
        if scene_index is None:
            return scenes
        if not scenes:
            return [{"index": scene_index, "title": f"镜头 {scene_index}"}]
        for pos, sc in enumerate(scenes, start=1):
            idx = sc.get("index", sc.get("scene_index", pos))
            if idx == scene_index:
                return [sc]
        if 1 <= scene_index <= len(scenes):
            return [scenes[scene_index - 1]]
        raise ValueError(f"上游分镜中不存在第 {scene_index} 镜（共 {len(scenes)} 镜）")

    @staticmethod
    def _match_item_for_scene(items: list[dict[str, Any]], sc_idx: int, pos_idx: int, *, explicit_scene: bool) -> dict[str, Any]:
        if not items:
            return {}
        for item in items:
            if isinstance(item, dict) and item.get("scene_index") == sc_idx:
                return item
        if explicit_scene:
            if len(items) == 1:
                return items[0]
            if 1 <= sc_idx <= len(items):
                return items[sc_idx - 1]
            return {}
        return items[pos_idx] if pos_idx < len(items) else (items[0] if len(items) == 1 else {})

    def _keyframe_items(self, run: dict[str, Any], source_id: str) -> list[dict[str, Any]]:
        sid = str(source_id or "").strip()
        if not sid:
            return []
        st = next((s for s in run.get("workflow", {}).get("steps", []) if s["id"] == sid), None)
        out = ((run.get("step_states") or {}).get(sid) or {}).get("output") or {}
        if st and st.get("type") == "asset_input":
            cfg = st.get("config") or {}
            rids = [str(r) for r in (out.get("round_ids") or cfg.get("round_ids") or []) if str(r)]
            files = [str(f) for f in (out.get("asset_files") or cfg.get("asset_files") or []) if str(f)]
            items: list[dict[str, Any]] = []
            for idx, rid in enumerate(rids, start=1):
                items.append({"scene_index": idx, "round_id": rid})
            base_idx = len(items)
            for idx, fname in enumerate(files, start=1):
                items.append({"scene_index": base_idx + idx, "asset_file": fname})
            return items
        return list(out.get("items") or [])

    def _load_keyframe_blob(self, run_id: str, kf: dict[str, Any]) -> tuple[str, bytes | None]:
        rid = str(kf.get("round_id") or "")
        if rid:
            return rid, source_image(self.store, rid)
        fname = str(kf.get("asset_file") or "")
        if fname:
            p = self._assets_dir(run_id) / Path(fname).name
            if p.is_file():
                return "", p.read_bytes()
        return "", None

    def _exec_image_gen(self, run: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
        if not self.studio.colab.has_credentials():
            raise RuntimeError("尚未完成 Google Colab 授权，无法执行生图步骤")
        cfg = step["config"]
        scenes_from = str(cfg.get("scenes_from") or "").strip()
        scenes = self._get_scenes(run, scenes_from)
        target_scene = normalize_scene_index(cfg.get("scene_index"))
        max_scenes = max(1, min(8, int(cfg.get("max_scenes") or 6)))
        if target_scene is not None:
            if scenes:
                scenes = self._select_scenes(scenes, target_scene)
            else:
                scenes = [{"index": target_scene, "title": f"镜头 {target_scene}", "keyframe_prompt": run.get("topic") or ""}]
        elif scenes:
            scenes = scenes[:max_scenes]
        else:
            scenes = [{"index": 1, "title": "单张关键帧", "keyframe_prompt": run.get("topic") or ""}]

        ref_sources = cfg.get("ref_sources") or []
        prompt_tpl = str(cfg.get("prompt_template") or "{{scene.keyframe_prompt}}")
        prefix = str(cfg.get("prompt_prefix") or "").strip()
        items: list[dict[str, Any]] = []
        round_ids: list[str] = []

        for pos, sc in enumerate(scenes, start=1):
            if self._cancel_event.is_set():
                raise RuntimeError("已取消")
            sc_idx = int(target_scene if target_scene is not None else (sc.get("index") or pos))
            self._set_step_progress(run["id"], step["id"], f"正在生成关键帧 {pos}/{len(scenes)}：{sc.get('title', '')}")
            ctx = self._template_ctx(run, {"scene": sc})
            prompt = render_template(prompt_tpl, ctx).strip()
            if prefix:
                prompt = f"{prefix}, {prompt}" if prompt else prefix
            if not prompt:
                prompt = str(sc.get("keyframe_prompt") or run.get("topic") or "").strip()
            width = int(cfg.get("width") or 1280)
            height = int(cfg.get("height") or 768)
            guard_warns, guard_blocks = evaluate_image_guards(
                prompt, width, height, lint=cfg.get("lint"), pose_guard=cfg.get("pose_guard"),
            )
            for warn in guard_warns:
                self._append_run_log(run, f"⚠️ 第 {sc_idx} 镜提示词提醒：{warn['message']} {warn.get('suggestion', '')}")
            if guard_blocks:
                msg = "；".join(f"{b['message']}{b.get('suggestion', '')}" for b in guard_blocks)
                raise ValueError(f"第 {sc_idx} 镜提示词未通过校验：{msg}")
            ref_blobs = self._collect_ref_blobs_from_sources(run, ref_sources, scene_index=sc_idx)

            raw_body: dict[str, Any] = {
                "mode": "image",
                "engine": cfg.get("engine") or "diffusers",
                "model": cfg.get("model") or DEFAULTS["image"]["model"],
                "prompt": prompt,
                "negative": cfg.get("negative") or "",
                "width": width,
                "height": height,
                "steps": cfg.get("steps") or 35,
                "cfg": cfg.get("cfg") or 5.0,
                "seed": cfg.get("seed", -1),
                "gpu": cfg.get("gpu") or DEFAULTS["gpu"],
                "gpu_pool": cfg.get("gpu_pool") or [cfg.get("gpu") or DEFAULTS["gpu"]],
                "poll_rounds": cfg.get("poll_rounds") or 2,
                "poll_all_proxies": cfg.get("poll_all_proxies", False),
                "loras": cfg.get("loras") or [],
                "has_image": bool(ref_blobs),
                "idea": f"[工作流 {run['id']}] {sc.get('title', '')}",
            }
            if cfg.get("comfy"):
                raw_body["comfy"] = cfg["comfy"]
            payload = normalize_job(raw_body)
            payload.update(workflow_run_id=run["id"], workflow_step_id=step["id"],
                           held_only=True, runtime_endpoint=cfg.get("runtime_endpoint", ""))
            created = self.studio.enqueue_with_refs(payload, ref_blobs=ref_blobs)
            job_id = created[0]["id"]
            done = self.studio.wait_for_job(job_id, cancel_check=self._cancel_event.is_set)
            if done.get("status") == "canceled":
                raise RuntimeError("生成任务已取消")
            if done.get("status") != "done" or not done.get("round_id"):
                raise RuntimeError(f"第 {pos} 镜关键帧生成失败：{done.get('error') or done.get('status')}")
            rid = str(done["round_id"])
            round_ids.append(rid)
            items.append({
                "scene_index": sc_idx,
                "title": sc.get("title") or f"镜头 {sc_idx}",
                "prompt": prompt,
                "round_id": rid,
                "ref_count": len(ref_blobs),
                "seed": done.get("seed"),
            })

        return {"items": items, "round_ids": round_ids, "count": len(items)}

    def _video_images(self, run: dict, workflow: str, keyframe: str, sources: list[str] | None,
                      scene_index: int, task: str | None, *, keyframe_blob: bytes | None = None) -> list[bytes]:
        if workflow == "t2va":
            return []
        if keyframe_blob is not None:
            frames = [keyframe_blob]
        elif keyframe:
            frames = [source_image(self.store, keyframe)]
        else:
            frames = []
        refs = self._collect_ref_blobs_from_sources(run, sources, scene_index=scene_index) if sources else []
        if task == "motion" and sources and not refs:
            raise ValueError("所选上游步骤没有可用的人设图，请检查素材")
        # In motion transfer Picture 1 supplies identity. Put selected character assets before the keyframe.
        images = refs + frames if task == "motion" else frames + refs
        if task == "motion" and not images:
            raise ValueError("白模动作参考需要人设图，请选择上游参考图或关键帧")
        return images[:LIMITS["refs_max"]]

    @staticmethod
    def _upstream_video_shots(run: dict, step: dict) -> dict[int, dict]:
        cfg = step["config"]
        source = cfg.get("video_from")
        if not active_port("video_from", cfg) or not source:
            return {}
        for upstream in run["workflow"]["steps"]:
            if upstream["id"] != source:
                continue
            state = run["step_states"].get(source) or {}
            output = state.get("output") or {}
            if state.get("status") == "done":
                if upstream["type"] == "video_stitch" and output.get("final_round_id"):
                    return {1: {"scene_index": 1, "title": upstream["name"], "round_id": output["final_round_id"]}}
                if upstream["type"] == "video_gen" and output.get("items"):
                    return {int(item["scene_index"]): item for item in output["items"]}
            break
        raise ValueError(f"上游步骤 {source} 没有可用的视频产出，请检查所选步骤及运行结果")

    @staticmethod
    def _video_reference(cfg: dict, shots: dict[int, dict], scene_index: int, inherited: dict | None = None) -> dict:
        if cfg.get("workflow") != "ref2va":
            return {}
        if not shots:
            return cfg if cfg.get("video_round_id") else (inherited or {})
        shot = next(iter(shots.values())) if len(shots) == 1 else (shots.get(scene_index) or shots.get(scene_index - 1))
        if not shot or not shot.get("round_id"):
            raise ValueError(f"上游视频步骤没有镜头 {scene_index} 的片段")
        return {**cfg, "video_round_id": shot["round_id"]}

    def _exec_h3_prompt(self, run: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
        cfg = step["config"]
        wf = str(cfg.get("workflow") or "fl2va")
        if wf not in {w["id"] for w in VIDEO_WORKFLOWS}:
            wf = "fl2va"
        num_frames = int(cfg.get("num_frames") or DEFAULTS["video"]["num_frames"])
        scenes_from = str(cfg.get("scenes_from") or "").strip()
        keyframe_from = str(cfg.get("keyframe_from") or "").strip()
        extra_refs = (cfg.get("extra_ref_sources") or []) if active_port("extra_ref_sources", cfg) else []
        target_scene = normalize_scene_index(cfg.get("scene_index"))
        upstream = self._upstream_video_shots(run, step)
        checked_clips = set()
        tail_id = cfg.get("last_frame_round_id") if wf == "fl2va" else None
        tail = source_image(self.store, tail_id) if tail_id else None
        ctx_base = self._template_ctx(run)
        extra_inst = render_template(cfg.get("instruction") or "", ctx_base).strip()

        kf_items = self._keyframe_items(run, keyframe_from)
        script_scenes = self._get_scenes(run, scenes_from)
        if target_scene is not None:
            if script_scenes:
                scenes = self._select_scenes(script_scenes, target_scene)
            elif len(kf_items) > 1:
                scenes = self._select_scenes(kf_items, target_scene)
            else:
                scenes = [{"index": target_scene, "title": f"镜头 {target_scene}"}]
            total = 1
        else:
            scenes = script_scenes or kf_items or list(upstream.values())
            total = max(len(scenes), len(kf_items), 1)
        items: list[dict[str, Any]] = []
        conversation = PromptConversation(run["id"], "workflow", "", run["id"], step["id"], self._cancel_event, parallel_step=True)

        for idx in range(total):
            if self._cancel_event.is_set():
                raise RuntimeError("已取消")
            sc = scenes[idx] if idx < len(scenes) else {"index": idx + 1, "title": f"镜头 {idx + 1}"}
            sc_idx = int(target_scene if target_scene is not None else (sc.get("index") or sc.get("scene_index") or idx + 1))
            kf = self._match_item_for_scene(kf_items, sc_idx, idx, explicit_scene=target_scene is not None)
            reference = self._video_reference(cfg, upstream, sc_idx)
            clip_id = reference.get("video_round_id")
            task = (reference.get("video_task") or "edit") if clip_id else None
            if clip_id and clip_id not in checked_clips:
                found = self.store.media_path(clip_id)
                if not found or found[0] != "video" or task not in VIDEO_TASKS:
                    raise ValueError("请在 H3 提示词步骤重新选择参考视频和用途")
                probe_reference_video(found[1])
                checked_clips.add(clip_id)
            self._set_step_progress(run["id"], step["id"], f"正在看图写 H3 视频提示词 {idx + 1}/{total}…")

            kf_asset = str(kf.get("asset_file") or "") if kf and not kf.get("round_id") else ""
            kf_rid, kf_blob = self._load_keyframe_blob(run["id"], kf) if kf else ("", None)
            image_blobs = self._video_images(run, wf, kf_rid, extra_refs, sc_idx, task, keyframe_blob=kf_blob)
            override_images = [("<Picture 1> (First Frame at 0.00s)" if wf == "fl2va" else f"<Picture {i}>", blob)
                               for i, blob in enumerate(image_blobs, 1)]
            if tail:
                override_images.append((f"<Picture {len(override_images) + 1}> (Last Frame at end)", tail))

            brief_parts = [
                f"Shot title: {sc.get('title') or f'Shot {sc_idx}'}",
                f"Action & camera: {sc.get('video_prompt') or sc.get('keyframe_prompt') or run.get('topic') or ''}",
            ]
            if sc.get("audio_notes"):
                brief_parts.append(f"Audio & dialogue notes: {sc['audio_notes']}")
            if extra_inst:
                brief_parts.append(f"Director guidance: {extra_inst}")
            brief = "\n".join(brief_parts)

            conversation.title = f"{step.get('name') or 'H3 视频提示词'} · 第 {sc_idx} 镜"
            res = self.studio.write_prompt_rich(
                brief,
                mode="video",
                workflow=wf,
                num_frames=num_frames,
                ref_count=len(override_images),
                override_images=override_images,
                conversation=conversation,
                scene_lock=cfg.get("scene_lock"),
                **({"video_task": task} if task else {}),
                **({"has_last_image": True} if tail else {}),
            )
            prompt_text = normalize_h3_prompt(
                res["prompt"],
                workflow=wf,
                num_frames=num_frames,
                has_first_image=bool(image_blobs),
                has_last_image=bool(tail),
            )
            items.append({
                "scene_index": sc_idx,
                "title": sc.get("title") or f"镜头 {sc_idx}",
                "keyframe_round_id": kf_rid,
                **({"keyframe_asset_file": kf_asset} if kf_asset and kf_blob is not None else {}),
                **({"video_round_id": clip_id, "video_task": task, "extra_ref_sources": extra_refs} if clip_id else {}),
                **({"last_frame_round_id": tail_id} if tail else {}),
                "video_prompt": prompt_text,
                "format": res.get("format") or "",
                "images_used": res.get("images_used") or 0,
            })

        return {"workflow": wf, "num_frames": num_frames, "items": items, "count": len(items)}

    def _exec_video_gen(self, run: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
        if not self.studio.colab.has_credentials():
            raise RuntimeError("尚未完成 Google Colab 授权，无法执行生视频步骤")
        cfg = step["config"]
        wf = str(cfg.get("workflow") or "fl2va")
        if wf not in {w["id"] for w in VIDEO_WORKFLOWS}:
            wf = "fl2va"
        target_scene = normalize_scene_index(cfg.get("scene_index"))
        auto_chain = normalize_auto_chain(cfg.get("auto_chain"))
        upstream = self._upstream_video_shots(run, step)
        kf_items = self._keyframe_items(run, str(cfg.get("keyframe_from") or ""))
        pr_items = ((run.get("step_states") or {}).get(str(cfg.get("prompts_from") or "")) or {}).get("output", {}).get("items") or []
        script_scenes = self._get_scenes(run, str(cfg.get("scenes_from") or ""))
        extra_refs = cfg.get("extra_ref_sources") or []
        use_extra_refs = active_port("extra_ref_sources", cfg)

        if target_scene is not None:
            if script_scenes:
                scenes = self._select_scenes(script_scenes, target_scene)
            elif len(pr_items) > 1:
                scenes = self._select_scenes(pr_items, target_scene)
            elif not pr_items and len(kf_items) > 1:
                scenes = self._select_scenes(kf_items, target_scene)
            else:
                scenes = [{"index": target_scene, "title": f"镜头 {target_scene}"}]
            total = 1
        else:
            scenes = script_scenes or pr_items or kf_items or list(upstream.values())
            total = max(len(pr_items), len(kf_items), len(scenes), 1)
        items: list[dict[str, Any]] = []
        round_ids: list[str] = []

        for idx in range(total):
            if self._cancel_event.is_set():
                raise RuntimeError("已取消")
            sc = scenes[idx] if idx < len(scenes) else {"index": idx + 1, "title": f"镜头 {idx + 1}"}
            sc_idx = int(target_scene if target_scene is not None else (sc.get("index") or sc.get("scene_index") or idx + 1))
            pr = self._match_item_for_scene(pr_items, sc_idx, idx, explicit_scene=target_scene is not None)
            if target_scene is None and pr.get("scene_index"):
                sc_idx = int(pr["scene_index"])
            kf = self._match_item_for_scene(kf_items, sc_idx, idx, explicit_scene=target_scene is not None)
            title = pr.get("title") or sc.get("title") or f"镜头 {sc_idx}"
            self._set_step_progress(run["id"], step["id"], f"正在生成视频片段 {idx + 1}/{total}：{title}")

            prompt = str(pr.get("video_prompt") or sc.get("video_prompt") or sc.get("keyframe_prompt") or run.get("topic") or "").strip()
            if not prompt:
                raise RuntimeError(f"第 {idx + 1} 镜缺少视频提示词")

            kf_rid = str(pr.get("keyframe_round_id") or "")
            kf_blob: bytes | None = None
            if not kf_rid and pr.get("keyframe_asset_file"):
                kf_rid, kf_blob = self._load_keyframe_blob(run["id"], {"asset_file": pr["keyframe_asset_file"]})
            if not kf_rid and kf_blob is None and kf:
                kf_rid, kf_blob = self._load_keyframe_blob(run["id"], kf)

            # T5 Plan B: auto_chain extracts the previous segment's last frame as this segment's first frame.
            if auto_chain["enabled"] and wf != "t2va" and not kf_rid and kf_blob is None and upstream:
                prev_shot = (
                    next(iter(upstream.values()))
                    if len(upstream) == 1
                    else (upstream.get(sc_idx - 1) or upstream.get(sc_idx) or list(upstream.values())[-1])
                )
                prev_vid_rid = str((prev_shot or {}).get("round_id") or "")
                found_prev = self.store.media_path(prev_vid_rid) if prev_vid_rid else None
                if not found_prev or found_prev[0] != "video":
                    raise ValueError(f"auto_chain 未找到上游视频片段 {prev_vid_rid or '(空)'}")
                kf_rid = str(media.video_frame(self.store, prev_vid_rid, found_prev[1], "last", 0.0))
                self._append_run_log(run, f"auto_chain 已从上游片段 {prev_vid_rid} 抽取末帧 {kf_rid} 作为第 {sc_idx} 镜首帧")

            # A prompt step can hand off the same clip and character sources to each shot.
            reference = self._video_reference(cfg, upstream, sc_idx, pr)
            clip_id = reference.get("video_round_id")
            task = (reference.get("video_task") or "edit") if clip_id else None
            sources = (extra_refs or (reference.get("extra_ref_sources") if clip_id else [])) if use_extra_refs else []
            ref_blobs = self._video_images(run, wf, kf_rid, sources, sc_idx, task, keyframe_blob=kf_blob)
            tail_id = (cfg.get("last_frame_round_id") or pr.get("last_frame_round_id")) if wf == "fl2va" else None
            tail = source_image(self.store, tail_id) if tail_id else None
            if wf != "t2va" and not (ref_blobs or clip_id or tail):
                raise ValueError(f"第 {idx + 1} 镜缺少参考素材，请选择关键帧、参考素材或文生视频模式")
            raw_body: dict[str, Any] = {
                "mode": "video",
                "model": cfg.get("model") or DEFAULTS["video"]["model"],
                "workflow": wf,
                **({"video_round_id": clip_id, "video_task": task} if clip_id else {}),
                **({"last_frame_round_id": tail_id} if tail else {}),
                "prompt": prompt,
                "negative": cfg.get("negative") or "",
                "width": cfg.get("width") or 1280,
                "height": cfg.get("height") or 768,
                "num_frames": cfg.get("num_frames") or 124,
                "steps": cfg.get("steps") or 30,
                "cfg": cfg.get("cfg") or 5.0,
                "seed": cfg.get("seed", -1),
                "auto_offload": cfg.get("auto_offload", True),
                "offload_mode": cfg.get("offload_mode"),
                "h3_precision": cfg.get("h3_precision", "bf16"),
                "gpu": cfg.get("gpu") or DEFAULTS["gpu"],
                "gpu_pool": cfg.get("gpu_pool") or [cfg.get("gpu") or DEFAULTS["gpu"]],
                "poll_rounds": cfg.get("poll_rounds") or 2,
                "poll_all_proxies": cfg.get("poll_all_proxies", False),
                "loras": cfg.get("loras") or [],
                "has_image": bool(ref_blobs),
                "idea": f"[工作流 {run['id']}] {title}",
            }
            payload = normalize_job(raw_body)
            payload.update(workflow_run_id=run["id"], workflow_step_id=step["id"],
                           held_only=True, runtime_endpoint=cfg.get("runtime_endpoint", ""))
            created = self.studio.enqueue_with_refs(payload, ref_blobs=ref_blobs, last_ref=tail)
            job_id = created[0]["id"]
            done = self.studio.wait_for_job(job_id, cancel_check=self._cancel_event.is_set)
            if done.get("status") == "canceled":
                raise RuntimeError("生成任务已取消")
            if done.get("status") != "done" or not done.get("round_id"):
                raise RuntimeError(f"第 {idx + 1} 镜视频生成失败：{done.get('error') or done.get('status')}")
            rid = str(done["round_id"])
            round_ids.append(rid)
            items.append({
                "scene_index": sc_idx,
                "title": title,
                "keyframe_round_id": kf_rid,
                "prompt": prompt[:400],
                "round_id": rid,
                "seed": done.get("seed"),
            })

        return {"items": items, "round_ids": round_ids, "count": len(items)}

    def _exec_video_stitch(self, run: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
        cfg = step["config"]
        if active_port("clips_from", cfg):
            raw_sources = cfg.get("clips_from")
            src_ids = (
                [str(s).strip() for s in raw_sources if str(s).strip()]
                if isinstance(raw_sources, list)
                else ([str(raw_sources).strip()] if str(raw_sources or "").strip() else [])
            )
            clip_rids: list[str] = []
            for src_id in src_ids:
                src_out = ((run.get("step_states") or {}).get(src_id) or {}).get("output") or {}
                clip_rids.extend(str(r) for r in (src_out.get("round_ids") or []))
        else:
            clip_rids = [str(r).strip() for r in cfg["clip_round_ids"] if str(r).strip()]

        clip_paths: list[Path] = []
        valid_rids: list[str] = []
        for rid in clip_rids:
            found = self.store.media_path(rid)
            if found and found[0] == "video":
                clip_paths.append(found[1])
                valid_rids.append(rid)
        if not clip_paths:
            raise RuntimeError("没有找到可拼接的视频作品（请确认上一步视频生成已完成或手动填入作品 ID）")

        self._set_step_progress(run["id"], step["id"], f"FFmpeg 正在剪辑合成 {len(clip_paths)} 段视频…")
        # The asset list is public while stitching. Publish only the finished gallery round.
        with tempfile.TemporaryDirectory(prefix=".stitch-", dir=self._run_dir(run["id"])) as stage:
            out_mp4 = Path(stage) / "final.mp4"
            out_thumb = Path(stage) / "thumb.jpg"
            info = video.stitch_videos(
                clip_paths,
                out_mp4,
                out_thumb,
                target_width=int(cfg.get("target_width") or 1280),
                target_height=int(cfg.get("target_height") or 768),
                fps=int(cfg.get("fps") or 24),
                transition=cfg.get("transition", "fade"),
                fade_s=float(cfg.get("fade_s") or 0.35),
            )
            if self._cancel_event.is_set():
                raise RuntimeError("已取消")
            meta = {
                "prompt": f"[长视频工作流成片] {run.get('topic') or run['workflow'].get('name')}",
                "model": "Workflow Studio · FFmpeg",
                "workflow": "stitch",
                "width": info["width"],
                "height": info["height"],
                "duration_s": info["duration_s"],
                "workflow_run_id": run["id"],
                "workflow_step_id": step["id"],
                "source_rounds": valid_rids,
                "transition": info["transition"],
            }
            final_rid = self.store.save(out_mp4, "video", meta, out_thumb if out_thumb.exists() else None)
        return {
            "final_round_id": final_rid,
            "source_rounds": valid_rids,
            **info,
        }
