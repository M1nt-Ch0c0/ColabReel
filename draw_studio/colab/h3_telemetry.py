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


GIB = 1024 ** 3
PREFIX = "H3METRIC "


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
        self.done = {}
        self.thread = threading.Thread(target=self._watch, daemon=True)

    def emit(self, event, **fields):
        with self.lock:
            self.seq += 1
            payload = dict(v=2, attempt=self.attempt, seq=self.seq, event=event,
                           elapsed_s=round(time.monotonic() - self.start, 3), **fields)
            print(PREFIX + json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False), flush=True)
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
                        if time.monotonic() - last >= 15:
                            prog = self._progress()
                            if self.name == "denoise.denoise" and self.completed_ms:
                                valid_ms = [
                                    ms for ms in (self.completed_ms[1:] or self.completed_ms)
                                    if math.isfinite(ms) and ms > 0
                                ]
                                if valid_ms:
                                    prog["step_s"] = round(statistics.median(valid_ms) / 1000, 3)
                            self.emit("heartbeat", stage=self.name, **prog,
                                      **{k: round(v, 3) for k, v in vals.items()})
                            last = time.monotonic()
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
                self.name = None

    def check_host(self, current=None):
        if self.host_floor and (self.low_samples >= 2 or (current is not None and current < min(.75, self.host_floor))):
            current = host_snapshot().get("host_free") if current is None else current
            if current is not None and current < self.host_floor:
                raise HostPressure(f"可用主存仅余 {current:.2f} GiB，低于 {self.host_floor:.2f} GiB 保留量")


class _TimedBlock:
    def __init__(self, block, name, trace, on_exit=None):
        self.block, self.name, self.trace, self.on_exit = block, name, trace, on_exit

    def __getattr__(self, key):
        return getattr(self.block, key)

    def __deepcopy__(self, memo):
        # Diffusers exposes a copied graph for introspection. Never copy the trace thread/lock.
        return deepcopy(self.block, memo)

    def __call__(self, pipe, state):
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
    for i, key in enumerate(names):
        next_stage = names[i + 1] if i + 1 < len(names) else None
        boundary = stage_role(key) != stage_role(next_stage) or (key == "decode.video" and next_stage == "decode.audio")
        stages[key] = _TimedBlock(old[key], key, trace, layout.release if layout is not None and boundary else None)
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
                        row = attempts.setdefault(ev["attempt"], {"stages": {}})
                        kind = ev["event"]
                        if kind in ("admission", "plan"):
                            row.update(bucket=ev["bucket"], signature=ev["signature"], cache=ev.get("cache", "pending"),
                                       predicted=ev["stage_gib"], step_bucket=ev.get("step_bucket"))
                            if "previous_signature" in ev:
                                row["previous_signature"] = ev["previous_signature"]
                        elif kind == "device":
                            row["checkpoint"] = ev.get("checkpoint")
                        elif kind == "stage_end" and ev.get("ok"):
                            row["stages"][ev["stage"]] = (ev["seconds"], ev.get("allocated", 0.))
                        elif kind == "copy":
                            row["overlap"] = ev.get("overlap", 0.)
                        elif kind == "steps":
                            row["step_times"] = step_statistics(ev["device_ms"])
                            row["step_total_s"] = sum(ev["device_ms"]) / 1000
                        elif kind == "oom":
                            row["oom"] = True
                        elif kind == "finish":
                            row["status"] = ev["status"]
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
            base.update({k: row[k] for k in ("previous_signature", "checkpoint") if k in row})
            if row.get("oom"):
                summaries.append(dict(base, oom=True))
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
        if row.get("step_bucket") != bucket or row.get("oom"):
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
        if any(k.split(".")[0] == "decode" for k in stages) and "export" in stages:
            if row.get("step_total_s") is not None and "load" in stages and encode:
                # A CPU wait after the last forward may already be in the CUDA event envelope.
                elapsed = sum(v for k, v in stages.items() if k != "probe")
                remaining = max(0., elapsed - stages["load"] - encode - row["step_total_s"])
            else:
                remaining = sum(v for k, v in stages.items() if k.split(".")[0] in ("media", "before_encode", "vae_encoder", "decode", "export")
                                or k.startswith("denoise.") and k != "denoise.denoise")
            terms.setdefault("output", []).append(remaining)
        for term, seconds in row.get("step_times", {}).items():
            if term == "steady" or cache_match:
                terms.setdefault(term, []).append(seconds)
    return {sig: {k: statistics.median(v) for k, v in terms.items()} for sig, terms in grouped.items()}


def calibration_for(records, bucket, old, checkpoint=None):
    grouped = {}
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
        if row.get("oom"):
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
