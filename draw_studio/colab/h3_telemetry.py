"""Low-frequency telemetry surviving notebook kernel loss via the Jupyter stream."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import threading
import time
import weakref

if __package__:
    from . import worker_events
else:
    import worker_events



GIB = 1024 ** 3


class HostPressure(RuntimeError):
    """Raised on the inference thread at a boundary where retry can restore state."""


def stage_role(name):
    # Workflow pruning flattens nested blocks, e.g. denoise.denoise and decode.video.
    root = (name or "").split(".", 1)[0]
    return {"text_encoder": "encode", "denoise": "denoise", "vae_encoder": "vae", "decode": "vae"}.get(root)


def positive_residuals(stages, estimated):
    result = {}
    for name, peak in stages.items():
        role = stage_role(name)
        if role in estimated:
            result[role] = max(result.get(role, 0.), peak - estimated[role])
    return result


def remaining_seconds(completed_ms, evaluations, elapsed_s, output_s):
    """Worker ETA during denoise, using only the completed prefix of the live CUDA events."""
    count = len(completed_ms)
    if not 3 <= count < evaluations or not all(math.isfinite(ms) and ms > 0 for ms in completed_ms):
        return None
    # The first forward may include faults and weight setup. Never extrapolate it.
    step = statistics.median(completed_ms[1:]) / 1000
    # Host launch gaps and a partially executed step are indistinguishable here.
    # Credit at most one in-flight step, not all time outside CUDA event pairs.
    partial = min(step, max(0., elapsed_s - sum(completed_ms) / 1000))
    return round((evaluations - count) * step - partial + output_s, 1)


def eta_rate(event):
    seconds = event.get("eta_remaining_s")
    if type(seconds) not in (int, float) or not 0 < seconds < math.inf:
        return ""
    minutes, seconds = divmod(max(1, round(seconds)), 60)
    return "推理约剩 " + (f"{minutes}分{seconds:02d}秒" if minutes else f"{seconds}秒")


def linux_kib(path, names):
    result = {}
    try:
        for line in Path(path).read_text().splitlines():
            key, _, value = line.partition(":")
            if key in names:
                result[names[key]] = int(value.split()[0]) / 1024 ** 2
    except (OSError, ValueError, IndexError):
        pass
    return result


def cgroup_snapshot():
    try:
        memberships = Path("/proc/self/cgroup").read_text().splitlines()
        rel = next((line[3:] for line in memberships if line.startswith("0::")), None)
        if rel is None:
            rel = next(
                parts[2]
                for line in memberships
                for parts in (line.split(":", 2),)
                if len(parts) == 3 and "memory" in parts[1].split(",")
            )
            base = Path("/sys/fs/cgroup/memory")
            node = base / rel.lstrip("/")
            if not (node / "memory.usage_in_bytes").is_file():
                node = base
            caps = []
            for level in (node, *node.parents):
                if level != base and base not in level.parents:
                    break
                cap = int((level / "memory.limit_in_bytes").read_text())
                if cap < 2 ** 60:
                    caps.append(max(0, cap - int((level / "memory.usage_in_bytes").read_text())) / GIB)
            return min(caps, default=None), None
        base = Path("/sys/fs/cgroup")
        member = base / rel.lstrip("/")
        if not (member / "memory.current").is_file():
            member = base
        headrooms = []
        for node in (member, *member.parents):
            if node != base and base not in node.parents:
                break
            cap = (node / "memory.max").read_text().strip()
            if cap != "max":
                headrooms.append(max(0, int(cap) - int((node / "memory.current").read_text())) / GIB)
        events = dict(line.split() for line in (member / "memory.events").read_text().splitlines())
        return min(headrooms, default=None), int(events.get("oom_kill", 0))
    except (OSError, ValueError, StopIteration, IndexError):
        return None, None


def host_snapshot():
    values = linux_kib("/proc/meminfo", {"MemAvailable": "host_free", "MemTotal": "host_total"})
    values.update(linux_kib("/proc/self/status", {"VmRSS": "rss", "VmHWM": "rss_lifetime_peak", "VmLck": "vm_locked"}))
    headroom, kills = cgroup_snapshot()
    if headroom is not None:
        values["cgroup_free"] = headroom
        values["host_free"] = min(values.get("host_free", headroom), headroom)
    if kills is not None:
        values["oom_kill"] = kills
    return values


def process_costs():
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF)
    result = dict(minor_faults=r.ru_minflt, major_faults=r.ru_majflt, user_cpu_s=r.ru_utime, system_cpu_s=r.ru_stime)
    try:
        for line in Path("/proc/self/io").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in ("read_bytes", "write_bytes"):
                result[key] = int(value)
    except (OSError, ValueError):
        pass
    return result


def sample(torch):
    values = host_snapshot()
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        values.update(gpu_free=free / GIB, gpu_total=total / GIB,
                      allocated=torch.cuda.memory_allocated() / GIB,
                      reserved=torch.cuda.memory_reserved() / GIB)
        host_stats = getattr(torch.cuda.memory, "host_memory_stats", None)
        if host_stats is not None:
            try:
                stats = host_stats()
                for key, field in (("allocated_bytes.current", "pinned_owned"), ("active_bytes.current", "pinned_active")):
                    if key in stats:
                        values[field] = stats[key] / GIB
            except (RuntimeError, NotImplementedError):
                pass
    return values


class Trace:
    def __init__(self, torch, attempt, *, interval=.75):
        self.torch = torch
        self.attempt = attempt
        self.reporter = worker_events.current()
        self.interval = interval
        self.start = time.monotonic()
        self.stop = threading.Event()
        self.lock = threading.RLock()
        self.seq = 0
        self.name = None
        self.high = {}
        self.peak = 0.
        self.inference_peak = 0.
        self.last_failure = None
        self.shape_check = None
        self.host_floor = 0.
        self.low_samples = 0
        self.step_times = {}
        self.step_total_s = None
        self.forwards_submitted = 0
        self.completed_events = []
        self.completed_ms = []
        self.evaluations = 0
        self.output_s = 0.
        self.stage_start = self.start
        self.substage = None
        self._last_reported_done = 0
        self._last_progress_emit = 0.
        self.done = {}
        self.thread = threading.Thread(target=self._watch, daemon=True)

    def report_progress(self, *, substage=None, pct=None, detail="", rate="", min_interval=0.):
        now = time.monotonic()
        with self.lock:
            if not self.name:
                return
            if min_interval > 0 and (now - self._last_progress_emit) < min_interval and pct != 100:
                return
            fields = {}
            if substage:
                fields["substage"] = str(substage)[:64]
            if isinstance(pct, int):
                fields["pct"] = max(0, min(100, pct))
            if detail:
                fields["detail"] = str(detail)[:80]
            if rate:
                fields["rate"] = str(rate)[:60]
            self.substage = fields or None
            self._last_progress_emit = now
            self.emit("progress", stage=self.name, **fields)

    def emit(self, event, **fields):
        with self.lock:
            self.seq += 1
            payload = dict(v=2, attempt=self.attempt, seq=self.seq, event=event,
                           elapsed_s=round(time.monotonic() - self.start, 3), **fields)
            self.reporter.emit("telemetry", payload)
            if event == "steps":
                self.step_times = step_statistics(fields["device_ms"])
                self.step_total_s = sum(fields["device_ms"]) / 1000
            if event == "plan":
                self.evaluations = fields["workload"]["evaluations"]
                self.output_s = fields["costs"]["output"]
            if event == "shape" and self.shape_check and fields.get("rows"):
                self.shape_check(fields["stage"], fields["rows"])

    def _observe(self):
        vals = sample(self.torch)
        for key, value in vals.items():
            reducer = min if key.endswith("_free") else max
            self.high[key] = reducer(self.high.get(key, value), value)
        return vals

    def _progress(self):
        # Read only events that have completed. No per-step synchronization on the inference thread.
        while len(self.completed_ms) < len(self.completed_events):
            start, end = self.completed_events[len(self.completed_ms)]
            if not end.query():
                break
            self.completed_ms.append(round(start.elapsed_time(end), 2))
        progress = dict(forwards_submitted=self.forwards_submitted, forwards_finished=len(self.completed_ms))
        if self.name == "denoise.denoise":
            eta = remaining_seconds(self.completed_ms, self.evaluations, time.monotonic() - self.stage_start,
                                    self.output_s)
            if eta is not None:
                progress["eta_remaining_s"] = eta
        return progress

    def _denoise_step_s(self):
        if len(self.completed_ms) < 2:
            return None
        valid_ms = [ms for ms in self.completed_ms[1:] if math.isfinite(ms) and ms > 0]
        return round(statistics.median(valid_ms) / 1000, 3) if valid_ms else None

    def _watch(self):
        last = time.monotonic()
        while not self.stop.wait(self.interval):
            try:
                with self.lock:
                    if self.name:
                        vals = self._observe()
                        if self.host_floor:
                            self.low_samples = self.low_samples + 1 if vals.get("host_free", float("inf")) < self.host_floor else 0
                            if self.low_samples == 2:
                                self.emit("host_pressure", stage=self.name, host_free=vals["host_free"], floor=self.host_floor)
                        now = time.monotonic()
                        if now - last >= 15:
                            prog = self._progress()
                            if self.name == "denoise.denoise":
                                step_s = self._denoise_step_s()
                                if step_s is not None:
                                    prog["step_s"] = step_s
                                self._last_reported_done = prog["forwards_finished"]
                            elif self.substage:
                                prog.update(self.substage)
                            self.emit("heartbeat", stage=self.name, **prog,
                                      **{k: round(v, 3) for k, v in vals.items()})
                            last = now
                        elif self.name == "denoise.denoise" and (now - self._last_progress_emit) >= 1.5:
                            prog = self._progress()
                            if prog["forwards_finished"] > self._last_reported_done:
                                self._last_reported_done = prog["forwards_finished"]
                                step_s = self._denoise_step_s()
                                if step_s is not None:
                                    prog["step_s"] = step_s
                                self._last_progress_emit = now
                                self.emit("progress", stage=self.name, **prog)
            except (RuntimeError, OSError):
                pass

    @contextmanager
    def cost(self, operation):
        t0 = time.monotonic()
        try:
            yield
        finally:
            self.emit("setup_cost", operation=operation, seconds=round(time.monotonic() - t0, 3))

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, typ, exc, tb):
        self.stop.set()
        self.thread.join(timeout=self.interval + 1)
        self.emit("finish", status="ok" if typ is None and self.last_failure is None else "error",
                  error=typ.__name__ if typ else None, failed_stage=self.last_failure, gpu_peak=round(self.peak, 3),
                  inference_peak=round(self.inference_peak, 3))

    @contextmanager
    def stage(self, name):
        with self.lock:
            if self.name is not None:
                raise RuntimeError("overlapping H3 telemetry stages")
            self.name = name
            self.stage_start = time.monotonic()
            self.substage = None
            self._last_reported_done = 0
            self._last_progress_emit = 0.
            self.high = {}
            if self.torch.cuda.is_available():
                self.torch.cuda.reset_peak_memory_stats()
            initial = self._observe()
            self.emit("stage_start", stage=name, **{k: round(v, 3) for k, v in initial.items()})
        t0 = time.monotonic()
        costs0 = process_costs()
        success = False
        try:
            self.check_host(initial.get("host_free"))
            yield
            success = True
        finally:
            with self.lock:
                if not success:
                    self.last_failure = name
                self._observe()
                if self.torch.cuda.is_available():
                    self.high["allocated"] = self.torch.cuda.max_memory_allocated() / GIB
                    self.high["reserved"] = self.torch.cuda.max_memory_reserved() / GIB
                self.peak = max(self.peak, self.high.get("allocated", 0.))
                if name not in ("load", "probe", "media"):
                    self.inference_peak = max(self.inference_peak, self.high.get("allocated", 0.))
                elapsed = time.monotonic() - t0
                cpu_io = {k: round(v - costs0[k], 4) for k, v in process_costs().items() if k in costs0}
                self.done[name] = dict(seconds=elapsed, allocated=self.high.get("allocated", 0.))
                self.emit("stage_end", stage=name, seconds=round(elapsed, 3), ok=success,
                          cpu_io=cpu_io,
                          **{k: round(v, 3) for k, v in self.high.items()})
                self.substage = None
                self.name = None

    def check_host(self, current=None):
        if self.host_floor and (self.low_samples >= 2 or (current is not None and current < min(.75, self.host_floor))):
            current = host_snapshot().get("host_free") if current is None else current
            if current is not None and current < self.host_floor:
                raise HostPressure(f"可用主存仅余 {current:.2f} GiB，低于 {self.host_floor:.2f} GiB 保留量")


@contextmanager
def bridge_tqdm(trace, *, min_interval=1.5):
    """Forward tqdm download/shard-load progress into H3METRIC regardless of TTY or ipywidgets."""
    if trace is None or not hasattr(trace, "report_progress"):
        yield
        return
    try:
        from tqdm.std import tqdm as std_tqdm
    except ImportError:
        yield
        return
    orig_init = std_tqdm.__init__
    orig_update = std_tqdm.update
    orig_iter = std_tqdm.__iter__
    lock = threading.Lock()
    meta: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
    last_t = [0.0]

    def _record_meta(bar, kwargs):
        with lock:
            meta[bar] = {
                "desc": str(kwargs.get("desc") or getattr(bar, "desc", "") or "").strip(" :\t")[:48],
                "unit": str(kwargs.get("unit") or getattr(bar, "unit", "") or ""),
                "unit_scale": bool(kwargs.get("unit_scale", getattr(bar, "unit_scale", False))),
                "n": float(kwargs.get("initial") or getattr(bar, "n", 0) or 0),
                "t0": time.monotonic(),
            }

    def _emit_delta(bar, delta, *, from_iter=False):
        try:
            now = time.monotonic()
            with lock:
                st = meta.get(bar)
                if st is None:
                    st = {
                        "desc": str(getattr(bar, "desc", "") or "").strip(" :\t")[:48],
                        "unit": str(getattr(bar, "unit", "") or ""),
                        "unit_scale": bool(getattr(bar, "unit_scale", False)),
                        "n": float(getattr(bar, "n", 0) or 0),
                        "t0": now,
                    }
                    meta[bar] = st
                disabled = bool(getattr(bar, "disable", False))
                if disabled or from_iter:
                    st["n"] = max(0.0, st["n"] + (delta or 0))
                    cur = max(st["n"], float(getattr(bar, "n", 0) or 0)) if not disabled else st["n"]
                else:
                    cur = float(getattr(bar, "n", 0) or 0)
                    st["n"] = cur
                if cur <= 0:
                    return
                total = getattr(bar, "total", None)
                done = bool(total and total > 0 and cur >= total)
                if not done and (now - last_t[0]) < min_interval:
                    return
                unit = str(getattr(bar, "unit", "") or st["unit"])
                unit_scale = bool(getattr(bar, "unit_scale", st["unit_scale"]))
                is_bytes = unit in ("B", "iB") or (unit_scale and (total or cur) >= 1024 ** 2)
                if is_bytes and total and total < 1024 ** 2:
                    return
                desc = str(getattr(bar, "desc", "") or st["desc"]).strip(" :\t")[:48]
                elapsed = max(0.05, now - st["t0"])
                last_t[0] = now
            pct = max(0, min(100, round(100 * cur / total))) if (total and total > 0) else None
            if is_bytes:
                if total and total >= GIB:
                    detail = f"{cur / GIB:.1f}/{total / GIB:.1f} GiB"
                elif total and total > 0:
                    detail = f"{cur / 1024 ** 2:.0f}/{total / 1024 ** 2:.0f} MiB"
                elif cur >= 1024 ** 2:
                    detail = f"{cur / GIB:.1f} GiB" if cur >= GIB else f"{cur / 1024 ** 2:.0f} MiB"
                else:
                    return
            elif total and total > 0:
                detail = f"{int(cur)}/{int(total)}"
            else:
                return
            raw_rate = None
            if not disabled:
                raw_rate = (getattr(bar, "format_dict", None) or {}).get("rate")
            if not (isinstance(raw_rate, (int, float)) and math.isfinite(raw_rate) and raw_rate > 0):
                raw_rate = cur / elapsed
            rate = ""
            if isinstance(raw_rate, (int, float)) and math.isfinite(raw_rate) and raw_rate > 0:
                if is_bytes:
                    rate = f"{raw_rate / 1024 ** 2:.1f} MB/s"
                else:
                    rate = f"{raw_rate:.1f}it/s" if raw_rate >= 1.0 else f"{1.0 / raw_rate:.1f}s/it"
            trace.report_progress(substage=desc or None, pct=pct, detail=detail, rate=rate)
        except Exception:
            pass

    def wrapped_init(bar, *args, **kwargs):
        orig_init(bar, *args, **kwargs)
        try:
            _record_meta(bar, kwargs)
        except Exception:
            pass

    def wrapped_update(bar, n=1):
        res = orig_update(bar, n=n)
        _emit_delta(bar, n)
        return res

    def wrapped_iter(bar):
        for item in orig_iter(bar):
            yield item
            _emit_delta(bar, 1, from_iter=True)

    std_tqdm.__init__ = wrapped_init
    std_tqdm.update = wrapped_update
    std_tqdm.__iter__ = wrapped_iter
    try:
        yield
    finally:
        std_tqdm.__init__ = orig_init
        std_tqdm.update = orig_update
        std_tqdm.__iter__ = orig_iter


class _TimedBlock:
    def __init__(self, block, name, trace, on_exit=None, on_enter=None):
        self.block, self.name, self.trace, self.on_exit, self.on_enter = block, name, trace, on_exit, on_enter

    def __getattr__(self, key):
        return getattr(self.block, key)

    def __deepcopy__(self, memo):
        # Diffusers exposes a copied graph for introspection. Never copy the trace thread/lock.
        return deepcopy(self.block, memo)

    def __call__(self, pipe, state):
        if self.on_enter is not None:
            self.on_enter()
        with self.trace.stage(self.name):
            output = self.block(pipe, state)
            if self.on_exit is not None:
                self.on_exit()
            return output


@contextmanager
def trace_pipeline(pipe, trace, denoiser, layout=None):
    """Keep block instance types intact after inference; record device timings without per-step sync."""
    # ModularPipeline.blocks returns a deepcopy; __call__ executes the owned _blocks graph.
    stages = pipe._blocks.sub_blocks
    old = dict(stages)
    names = list(old)
    den_name = getattr(layout, "den_name", None)
    if den_name is None and layout is not None and denoiser is not None:
        den_name = next((k for k, m in getattr(layout, "modules", {}).items() if m is denoiser), None)

    def stage_denoiser():
        if layout is None or den_name is None or not callable(getattr(layout, "activate", None)):
            return
        mode = getattr(layout, "modes", {}).get(den_name)
        if mode not in ("full", "partial") or getattr(layout, "active", None) == den_name:
            return
        t0 = time.monotonic()
        last_emit = [0.0]
        logged_start = [False]
        final_total = [0]

        def on_copy(copied, total):
            if total <= 0:
                return
            final_total[0] = total
            if not logged_start[0]:
                logged_start[0] = True
                print(f"正在将去噪器权重载入显存（{total / GIB:.1f} GiB）…", flush=True)
            now = time.monotonic()
            if 0 < copied < total and (now - last_emit[0]) < 1.5:
                return
            last_emit[0] = now
            pct = max(0, min(100, round(100 * copied / total)))
            elapsed = max(0.05, now - t0)
            rate = f"{copied / GIB / elapsed:.1f} GiB/s" if copied > 0 else ""
            if hasattr(trace, "report_progress"):
                trace.report_progress(pct=pct, detail=f"{copied / GIB:.1f}/{total / GIB:.1f} GiB", rate=rate)

        with trace.stage("denoise.stage_weights"):
            layout.activate(den_name, on_progress=on_copy)
        if logged_start[0] and final_total[0] > 0:
            print(
                f"去噪器权重已载入显存（{final_total[0] / GIB:.1f} GiB，用时 {time.monotonic() - t0:.1f}s）",
                flush=True,
            )

    for i, key in enumerate(names):
        next_stage = names[i + 1] if i + 1 < len(names) else None
        boundary = stage_role(key) != stage_role(next_stage) or (key == "decode.video" and next_stage == "decode.audio")
        stages[key] = _TimedBlock(
            old[key], key, trace,
            on_exit=layout.release if layout is not None and boundary else None,
            on_enter=stage_denoiser if key == "denoise.denoise" else None,
        )
    pairs = []
    handles = []
    torch = trace.torch
    if torch.cuda.is_available():
        def begin(_module, args, kwargs):
            trace.check_host()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            pairs.append((a, b))
            trace.forwards_submitted = len(pairs)
            if len(pairs) == 1:
                tags = kwargs.get("token_tags")
                trace.emit("shape", stage="denoise", rows=int(tags.numel()) if tags is not None else None)

        def end(_module, args, output):
            pairs[-1][1].record()
            trace.completed_events.append(pairs[-1])
        handles.append(denoiser.register_forward_pre_hook(begin, with_kwargs=True))
        handles.append(denoiser.register_forward_hook(end))
    try:
        yield
        if pairs:
            pairs[-1][1].synchronize()
            schedules = {}
            for name in ("scheduler", "audio_scheduler"):
                scheduler = getattr(pipe, name, None)
                sigmas = getattr(scheduler, "sigmas", None)
                if sigmas is not None:
                    buf = sigmas.detach().float().cpu().contiguous().numpy().tobytes()
                    schedules[name] = {"type": type(scheduler).__name__, "sigmas_sha256": hashlib.sha256(buf).hexdigest()}
            trace.emit("steps", count=len(pairs), device_ms=[round(a.elapsed_time(b), 2) for a, b in pairs],
                       schedules=schedules)
    finally:
        for handle in handles:
            handle.remove()
        stages.update(old)


def append_event(path, event):
    """Single-host event sink; idempotent across replay and safe for concurrent writers."""
    from filelock import FileLock

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    key = (event["attempt"], event["seq"])
    # A separate lock file allows dashboards to keep reading the journal on Windows.
    with FileLock(str(path) + ".lock", timeout=5), path.open("a+", encoding="utf-8", errors="replace") as f:
        f.seek(0)
        terminated = True
        for line in f:
            terminated = line.endswith("\n")
            try:
                existing = json.loads(line)
            except ValueError:
                continue
            if isinstance(existing, dict) and (existing.get("attempt"), existing.get("seq")) == key:
                return
        f.seek(0, os.SEEK_END)
        if not terminated:
            f.write("\n")
        f.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
        f.flush()


EXTERNAL_CONTENTION_GIB = 1.0


def _is_external_contention(row):
    if row.get("external_contention"):
        return True
    ext = row.get("external_used")
    return isinstance(ext, (int, float)) and not isinstance(ext, bool) and ext >= EXTERNAL_CONTENTION_GIB


def calibration(directory, limit=48):
    """Return a bounded, content-free history of matched successful and censored attempts."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    summaries = []
    for path in sorted(directory.glob("*.jsonl"), key=lambda f: f.stat().st_mtime, reverse=True)[:limit]:
        attempts = {}
        try:
            with path.open(encoding="utf-8", errors="replace") as records:
                for line in records:
                    try:
                        ev = json.loads(line)
                        row = attempts.setdefault(ev["attempt"], {"stages": {}, "last_watermark": {}})
                        kind = ev["event"]
                        if kind in ("admission", "plan"):
                            row.update(bucket=ev["bucket"], signature=ev["signature"], cache=ev.get("cache", "pending"),
                                       predicted=ev["stage_gib"], step_bucket=ev.get("step_bucket"))
                            if "previous_signature" in ev:
                                row["previous_signature"] = ev["previous_signature"]
                        elif kind == "device":
                            row["checkpoint"] = ev.get("checkpoint")
                            ext = ev.get("external_used")
                            if isinstance(ext, (int, float)) and not isinstance(ext, bool) and ext >= 0:
                                row["external_used"] = float(ext)
                        elif kind == "stage_end" and ev.get("ok"):
                            row["stages"][ev["stage"]] = (ev["seconds"], ev.get("allocated", 0.))
                        elif kind == "copy":
                            row["overlap"] = ev.get("overlap", 0.)
                        elif kind == "steps":
                            row["step_times"] = step_statistics(ev["device_ms"])
                            row["step_total_s"] = sum(ev["device_ms"]) / 1000
                        elif kind == "oom":
                            row["oom"] = True
                        elif kind == "host_pressure":
                            row["host_pressure"] = True
                        elif kind == "host_terminal":
                            if ev.get("kernel_restart") is True:
                                row["kernel_restart"] = True
                        elif kind == "finish":
                            row["status"] = ev["status"]
                        if kind in ("heartbeat", "stage_start", "stage_end", "sample", "host_pressure"):
                            wm = row["last_watermark"]
                            for key in ("stage", "host_free", "gpu_free", "allocated", "reserved", "rss"):
                                val = ev.get(key)
                                if val is not None:
                                    wm[key] = val
                    except (KeyError, ValueError, TypeError):
                        continue
        except OSError:
            continue
        for attempt_id, row in attempts.items():
            if "bucket" not in row or "signature" not in row:
                continue
            base = {k: row[k] for k in ("bucket", "signature", "cache")}
            base["attempt"] = attempt_id
            base["step_bucket"] = row.get("step_bucket")
            base.update({k: row[k] for k in ("previous_signature", "checkpoint", "external_used") if k in row})
            if "external_used" in row:
                base["external_contention"] = row["external_used"] >= EXTERNAL_CONTENTION_GIB
            if row.get("oom"):
                summaries.append(dict(base, oom=True))
            elif row.get("host_pressure"):
                extra = {"last_watermark": row["last_watermark"]} if row.get("last_watermark") else {}
                summaries.append(dict(base, host_pressure=True, censored=True, **extra))
            elif row.get("kernel_restart"):
                extra = {"last_watermark": row["last_watermark"]} if row.get("last_watermark") else {}
                summaries.append(dict(base, kernel_restart=True, censored=True, **extra))
            elif row.get("status") == "ok":
                residual = positive_residuals({k: v[1] for k, v in row["stages"].items()}, row["predicted"])
                summaries.append(dict(base, seconds=round(sum(s for k, (s, _) in row["stages"].items() if k != "probe"), 3),
                                      excess=max(residual.values(), default=0.), excess_by_stage=residual, overlap=row.get("overlap", 0.),
                                      step_times=row.get("step_times", {}), step_total_s=row.get("step_total_s"),
                                      stage_seconds={k: val[0] for k, val in row["stages"].items()}))
    return summaries[:limit]


def step_statistics(milliseconds):
    if not milliseconds:
        return {}
    result = {"first": milliseconds[0] / 1000}
    if len(milliseconds) > 2:
        result["steady"] = statistics.median(milliseconds[1:]) / 1000
    return result


def _comparable_load(row, old, checkpoint):
    # Ready and partially downloaded files can share the very same revision and
    # shape bucket. A cold download is not evidence about a reload (or vice versa).
    return (checkpoint == row.get("checkpoint") == "ready" and "previous_signature" in row
            and row["previous_signature"] == old.get("signature"))


def _is_warm_cache(old, signature):
    if not old or old.get("precision") != signature.split("/")[0]:
        return False
    grouped = "group_files" in (old.get("disk_backing") or {}).values()
    if grouped and old.get("signature") != signature:
        return False
    return True


def step_calibration(records, bucket, old, checkpoint=None):
    grouped = {}
    seen = set()
    for row in records:
        if (
            row.get("step_bucket") != bucket
            or row.get("oom")
            or row.get("host_pressure")
            or row.get("kernel_restart")
            or row.get("censored")
            or _is_external_contention(row)
        ):
            continue
        if row.get("attempt") in seen:
            continue
        seen.add(row.get("attempt"))
        sig = row["signature"]
        terms = grouped.setdefault(sig, {})
        stages = row.get("stage_seconds", {})
        warm = _is_warm_cache(old, sig)
        cache_match = row["cache"] == ("weights" if warm else "checkpoint")
        if cache_match and _comparable_load(row, old, checkpoint) and "load" in stages:
            terms.setdefault("load", []).append(stages["load"])
        encode = sum(v for k, v in stages.items() if stage_role(k) == "encode")
        if any(stage_role(k) == "encode" for k in stages):
            terms.setdefault("encode", []).append(encode)
        stage_weights_s = stages.get("denoise.stage_weights", 0.)
        if any(k.split(".")[0] == "decode" for k in stages) and "export" in stages:
            if row.get("step_total_s") is not None and "load" in stages and encode:
                # A CPU wait after the last forward may already be in the CUDA event envelope.
                elapsed = sum(v for k, v in stages.items() if k != "probe")
                remaining = max(0., elapsed - stages["load"] - encode - row["step_total_s"] - stage_weights_s)
            else:
                remaining = sum(v for k, v in stages.items() if k.split(".")[0] in ("media", "before_encode", "vae_encoder", "decode", "export")
                                or k.startswith("denoise.") and k not in ("denoise.denoise", "denoise.stage_weights"))
            terms.setdefault("output", []).append(remaining)
        for term, seconds in row.get("step_times", {}).items():
            if term == "steady":
                terms.setdefault(term, []).append(seconds)
            elif cache_match:
                terms.setdefault(term, []).append(seconds + (stage_weights_s if term == "first" else 0.))
    return {sig: {k: statistics.median(v) for k, v in terms.items()} for sig, terms in grouped.items()}


def calibration_for(records, bucket, old, checkpoint=None):
    grouped = {}
    contended = {}
    failed = set()
    seen = set()
    for row in records:
        if row.get("bucket") != bucket:
            continue
        attempt = row.get("attempt")
        if attempt and attempt in seen:
            continue
        seen.add(attempt)
        signature = row["signature"]
        is_failure = bool(row.get("oom") or row.get("host_pressure") or row.get("kernel_restart"))
        if _is_external_contention(row):
            contended.setdefault(signature, []).append(row)
            continue
        if is_failure:
            failed.add(signature)
        elif row.get("cache") == ("weights" if _is_warm_cache(old, signature) else "checkpoint"):
            grouped.setdefault(signature, []).append(row)
    stats = {}
    for signature, samples in grouped.items():
        residuals = sorted(s["excess"] for s in samples)
        by_role = {}
        for s in samples:
            for role, value in s.get("excess_by_stage", {}).items():
                by_role.setdefault(role, []).append(value)
        # The whole-worker median includes loading. Filtering just the load term
        # would reintroduce unrelated download / model transition times here.
        # Keep the memory guard and measured transfer overlap even with no comparable times.
        times = [s["seconds"] for s in samples if checkpoint is None or _comparable_load(s, old, checkpoint)]
        stats[signature] = dict(seconds=statistics.median(times) if times else 0.,
                                excess=residuals[min(len(residuals) - 1, int(len(residuals) * .95))],
                                excess_by_stage={k: sorted(v)[min(len(v) - 1, int(.95 * len(v)))] for k, v in by_role.items()},
                                overlap=statistics.median(s.get("overlap", 0.) for s in samples),
                                range_s=[min(times), max(times)] if len(times) >= 3 else None,
                                count=len(times))
    for signature, c_samples in contended.items():
        ext_vals = [float(s.get("external_used") or 0.) for s in c_samples]
        ext_summary = dict(
            count=len(c_samples),
            max_external_used=round(max(ext_vals, default=0.), 3),
            failures=sum(1 for s in c_samples if s.get("oom") or s.get("host_pressure") or s.get("kernel_restart")),
        )
        if signature in stats:
            stats[signature]["external_contention"] = ext_summary
        else:
            stats[signature] = dict(
                seconds=0.,
                excess=0.,
                excess_by_stage={},
                overlap=0.,
                range_s=None,
                count=0,
                external_contention=ext_summary,
            )
    return stats, failed


def summarize(path):
    """Read a live or interrupted journal without requiring a finished gallery round."""
    attempts = {}
    with Path(path).open(encoding="utf-8", errors="replace") as records:
        for line in records:
            try:
                ev = json.loads(line)
                row = attempts.setdefault(ev["attempt"], dict(attempt=ev["attempt"], status="running", stages={}))
                kind = ev["event"]
            except (ValueError, KeyError, TypeError):
                continue
            if kind in ("device", "admission", "infeasible", "plan", "steps", "copy",
                        "component_copy", "oom", "promotion_oom", "host_terminal", "host_pressure", "replan"):
                row[kind] = {k: v for k, v in ev.items() if k not in ("v", "attempt", "seq", "event")}
            if kind == "setup_cost":
                row.setdefault("setup_costs", {})[ev["operation"]] = ev["seconds"]
            if kind == "stage_start":
                row["last_stage"] = ev["stage"]
            if kind == "stage_end":
                row["stages"][ev["stage"]] = {k: v for k, v in ev.items() if k not in ("v", "attempt", "seq", "event", "stage")}
            if kind in ("heartbeat", "stage_start", "stage_end"):
                for key, op in (("host_free", min), ("gpu_free", min), ("rss", max), ("reserved", max), ("allocated", max)):
                    if key in ev:
                        row[key] = op(row.get(key, ev[key]), ev[key])
            if kind in ("finish", "host_terminal"):
                row["status"] = ev["status"]
                if "gpu_peak" in ev:
                    row["gpu_peak"] = ev["gpu_peak"]
                    row["inference_peak"] = ev.get("inference_peak")
            if "elapsed_s" in ev:
                row["elapsed_s"] = ev["elapsed_s"]
    return list(attempts.values())
