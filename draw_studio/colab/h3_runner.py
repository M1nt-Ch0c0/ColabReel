"""H3 workload discovery, plan lifecycle and bounded retry for the notebook worker."""
from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
import os
import shutil
import statistics
import tempfile
import time
import traceback
import uuid
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

_SPOOL_LOCK_NAME = ".h3_owner.lock"
_OFFLOAD_CACHE_DIR = Path("/content/offload_cache")

if __package__:
    from . import h3_execution, h3_loras, h3_telemetry, memory_planner, model_registry
else:
    import h3_execution
    import h3_loras
    import h3_telemetry
    import memory_planner
    import model_registry


def shape_for(job, refs, video, last):
    from PIL import Image
    sizes = []
    for p in [*refs, *([last] if job.get("has_last_image") and last.is_file() else [])]:
        with Image.open(p) as im:
            sizes.append(im.size)
    info = None
    if video is not None:
        import av
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate or stream.guessed_rate or model_registry.H3_TIMING.fps)
            secs = float(stream.duration * stream.time_base) if stream.duration else float(container.duration or 0) / av.time_base
            count = stream.frames or round(secs * fps)
            if count < 1:
                raise ValueError("参考片缺少帧数与时长，不能安全预算整段解码")
            info = (stream.width, stream.height, count, fps)
    return memory_planner.H3Shape(int(job.get("width") or 768), int(job.get("height") or 1280),
                                  model_registry.H3_TIMING.align(job.get("num_frames") or model_registry.H3_TIMING.default), int(job.get("steps") or 30),
                                  tuple(sizes), info, max(64, len(str(job.get("prompt", ""))) + 128),
                                  model_registry.H3_VIDEO.workflow(job.get("workflow")))


def measure_h2d(torch):
    from time import monotonic
    size = 16 * 1024 ** 2
    host = torch.empty(size, dtype=torch.uint8, pin_memory=True)
    pageable = torch.zeros(size, dtype=torch.uint8)
    device = torch.empty(size, dtype=torch.uint8, device="cuda")
    host.fill_(1)
    device.copy_(host, non_blocking=True)
    torch.cuda.synchronize()
    def rate(fn, sync):
        rates = []
        for _ in range(3):
            start = monotonic()
            fn()
            if sync:
                torch.cuda.synchronize()
            rates.append(size / 1024 ** 3 / max(.00001, monotonic() - start))
        return statistics.median(rates)
    return dict(h2d=rate(lambda: device.copy_(host, non_blocking=True), True),
                pageable_h2d=rate(lambda: device.copy_(pageable), True),
                host_copy=rate(lambda: host.copy_(pageable), False))


def measure_compute(torch):
    import torch.nn.functional as functional
    m, k, n = 2048, 4096, 4096
    dtype = torch.bfloat16
    a = torch.zeros((m, k), device="cuda", dtype=dtype)
    b = torch.zeros((k, n), device="cuda", dtype=dtype)
    out = torch.empty((m, n), device="cuda", dtype=dtype)
    q = torch.zeros((1, 8, 2048, 128), device="cuda", dtype=dtype)
    def timed(fn, flops):
        fn()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(5):
            fn()
        end.record()
        end.synchronize()
        return min(10000., max(1., 5 * flops / max(start.elapsed_time(end) / 1000, 1e-6) / 1e12))
    return (timed(lambda: torch.mm(a, b, out=out), 2 * m * k * n),
            timed(lambda: functional.scaled_dot_product_attention(q, q, q), 4 * 8 * 2048 ** 2 * 128))


def _resolve_repo(job, worker=None):
    raw = job.get("model") if isinstance(job, dict) else None
    if worker is not None and hasattr(worker, "_resolve_video_repo"):
        return worker._resolve_video_repo(raw)
    return model_registry.resolve_video_repo(raw)


def _checkpoint_last_encoder_layer(snapshot_root: Path) -> int | None:
    """Inspect the checkpoint & installed Diffusers H3 contract to determine trimmed encoder depth.

    Returns ``None`` (conservative full-encoder estimate) for any unknown architecture or layout.
    """
    try:
        index_path = snapshot_root / "modular_model_index.json"
        te_cfg_path = snapshot_root / "text_encoder" / "config.json"
        if not (index_path.is_file() and te_cfg_path.is_file()):
            return None
        index = json.loads(index_path.read_text(encoding="utf-8"))
        te_cfg = json.loads(te_cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(index, dict) or not isinstance(te_cfg, dict):
        return None
    if index.get("_class_name") != "MiniMaxH3ModularPipeline":
        return None
    archs = te_cfg.get("architectures") or ()
    model_type = str(te_cfg.get("model_type") or "")
    if "Qwen3VLForConditionalGeneration" not in archs and model_type != "qwen3_vl":
        return None
    text_cfg = te_cfg.get("text_config") if isinstance(te_cfg.get("text_config"), dict) else te_cfg
    num_layers = text_cfg.get("num_hidden_layers")
    if type(num_layers) is not int or num_layers <= 1:
        return None

    layer_idx = index.get("text_encoder_layer")
    if type(layer_idx) is not int:
        layer_idx = None
        try:
            from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ModularPipeline

            prop = getattr(MiniMaxH3ModularPipeline, "text_encoder_layer", None)
            if isinstance(prop, property) and prop.fget is not None:
                candidate = prop.fget(None)
                if type(candidate) is int:
                    layer_idx = candidate
            elif type(prop) is int:
                layer_idx = prop
        except (ImportError, AttributeError, TypeError, ValueError):
            layer_idx = None
    if type(layer_idx) is int and 0 < layer_idx < num_layers:
        return layer_idx
    return None


def _acquire_spool_lock(spool: Path) -> int | None:
    if fcntl is None:
        return None
    tmp_lock = spool / f"{_SPOOL_LOCK_NAME}.{os.getpid()}.tmp"
    final_lock = spool / _SPOOL_LOCK_NAME
    try:
        fd = os.open(str(tmp_lock), os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    except OSError:
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.replace(tmp_lock, final_lock)
        return fd
    except OSError:
        try:
            tmp_lock.unlink(missing_ok=True)
        except OSError:
            pass
        _release_spool_lock(fd)
        return None


def _release_spool_lock(fd: int | None) -> None:
    if fd is None:
        return
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass
    try:
        os.close(fd)
    except OSError:
        pass


class _PrepareOwner:
    """Attempt-local owner for provisional spool, pipeline, manager, early groups, and layout."""

    def __init__(self) -> None:
        self.spool: Path | None = None
        self.spool_lock_fd: int | None = None
        self.pipe = None
        self.manager = None
        self.early: list[str] = []
        self.layout = None
        self.committed = False

    def create_spool(self) -> Path:
        if self.spool is None:
            self.spool = Path(tempfile.mkdtemp(prefix="h3-groups-"))
            self.spool_lock_fd = _acquire_spool_lock(self.spool)
        return self.spool

    def cleanup(self, torch_mod=None) -> None:
        if self.committed:
            return
        spool = self.spool
        lock_fd = self.spool_lock_fd
        layout = self.layout
        pipe = self.pipe
        manager = self.manager
        early = list(self.early)
        self.spool = None
        self.spool_lock_fd = None
        self.layout = None
        self.pipe = None
        self.manager = None
        self.early.clear()
        try:
            if layout is not None:
                try:
                    layout.close(discard=True)
                except (RuntimeError, AttributeError, OSError):
                    pass
            elif pipe is not None and early:
                for name in early:
                    mod = getattr(pipe, name, None)
                    if mod is None:
                        continue
                    target = getattr(mod, "model", mod) if name == "text_encoder" else mod
                    try:
                        h3_execution.remove_group(target, discard=True)
                    except (RuntimeError, AttributeError):
                        pass
            if pipe is not None:
                comps = getattr(pipe, "components", None)
                if isinstance(comps, dict):
                    try:
                        comps.clear()
                    except (RuntimeError, TypeError):
                        pass
            if manager is not None:
                for attr in ("disable_auto_cpu_offload", "remove_all"):
                    fn = getattr(manager, attr, None)
                    if callable(fn):
                        try:
                            fn()
                        except (RuntimeError, AttributeError):
                            pass
                m_comps = getattr(manager, "_components", None)
                if isinstance(m_comps, dict):
                    try:
                        m_comps.clear()
                    except (RuntimeError, TypeError):
                        pass
        finally:
            if spool is not None:
                shutil.rmtree(spool, ignore_errors=True)
            _release_spool_lock(lock_fd)
            pipe = None
            manager = None
            layout = None
            gc.collect()
            if torch_mod is not None and torch_mod.cuda.is_available() and torch_mod.cuda.is_initialized():
                try:
                    torch_mod.cuda.empty_cache()
                except RuntimeError:
                    pass


def cache_key(workflow, precision, revision, repo=model_registry.DEFAULT_VIDEO_REPO):
    return f"video:h3:v2:{repo}:{workflow}:{precision}:{revision or 'unknown'}"


def versions(torch, repo=model_registry.DEFAULT_VIDEO_REPO):
    result = {"torch": str(torch.__version__), "cuda": str(torch.version.cuda),
              "gpu": torch.cuda.get_device_name(), "cc": list(torch.cuda.get_device_capability()),
              "repo": repo}
    for name in ("diffusers", "transformers", "accelerate", "torchao"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    try:
        direct = json.loads(importlib.metadata.distribution("diffusers").read_text("direct_url.json") or "{}")
        result["diffusers_revision"] = direct.get("vcs_info", {}).get("commit_id")
    except (importlib.metadata.PackageNotFoundError, OSError, ValueError):
        pass
    try:
        from huggingface_hub import try_to_load_from_cache
        index = try_to_load_from_cache(repo, "modular_model_index.json")
        result["checkpoint_revision"] = Path(index).parent.name if isinstance(index, str) else None
    except (ImportError, OSError, ValueError):
        pass
    return result


def checkpoint_files(workflow, repo=model_registry.DEFAULT_VIDEO_REPO):
    """Inspect the local snapshot without downloading or evicting cached pages."""
    from huggingface_hub import try_to_load_from_cache
    index = try_to_load_from_cache(repo, "modular_model_index.json")
    if not isinstance(index, str):
        return "missing", None
    root = Path(index).parent
    sample_file = None
    for name in ("text_encoder", "transformer_ref" if workflow == "ref2va" else "transformer", "vae", "audio_vae"):
        folder = root / name
        indexes = list(folder.glob("*.safetensors.index.json"))
        if indexes:
            try:
                names = set(json.loads(indexes[0].read_text())["weight_map"].values())
            except (OSError, ValueError, KeyError):
                return "unknown", sample_file
            files = [folder / n for n in sorted(names)]
        else:
            files = list(folder.glob("*.safetensors"))
        if not files or not all(p.is_file() for p in files):
            return "partial", sample_file
        if sample_file is None:
            sample_file = files[0]
    return "ready", sample_file


def measure_disk(path):
    if path is None:
        return 1.2, "prior"
    chunk = 4 * 1024 ** 2
    size = path.stat().st_size
    if size < chunk:
        return 1.2, "prior"
    def physical():
        try:
            lines = Path("/proc/self/io").read_text().splitlines()
            return int(next(k.split()[-1] for k in lines if k.startswith("read_bytes:")))
        except (OSError, ValueError, StopIteration):
            return 0
    before = physical()
    start = time.monotonic()
    with path.open("rb") as f:
        received = sum(len(os.pread(f.fileno(), chunk, int((size - chunk) * position)))
                       for position in (.17, .53, .81))
    speed = received / 1024 ** 3 / max(.0001, time.monotonic() - start)
    warm = physical() - before < received / 2
    # New group files may be cold even if the checkpoint pages were cached.
    return max(.05, min(speed, 1.2 if warm else 20.)), "cached-probe" if warm else "read-probe"


def prepare_precision(requested, trace):
    if requested == "bf16":
        return "none"
    try:
        import torch
        from torchao.quantization import Int8WeightOnlyConfig, quantize_
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            probe = torch.nn.Sequential(torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)).eval()
            quantize_(probe, Int8WeightOnlyConfig(version=2))
            probe.to("cuda")(torch.zeros(1, 64, dtype=torch.bfloat16, device="cuda"))
            torch.cuda.synchronize()
        return "torchao"
    except (ImportError, OSError, TypeError, RuntimeError, AttributeError, ValueError, AssertionError) as exc:
        trace.emit("capability", feature="torchao_int8_v2", supported=False, reason=type(exc).__name__,
                   fallback="pytorch_int8")
        return "pytorch_int8"


def _anonymous():
    return h3_telemetry.linux_kib("/proc/self/status", {"RssAnon": "anon"}).get("anon", 0.)


def _dir_size_bytes(path: Path) -> int:
    total = 0
    try:
        if not path.exists() or path.is_symlink():
            return 0
        for root, _dirs, files in os.walk(path, followlinks=False):
            for fname in files:
                fpath = os.path.join(root, fname)
                try:
                    st = os.lstat(fpath)
                    if not os.path.islink(fpath):
                        total += st.st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _same_filesystem(a: Path, b: Path) -> bool:
    try:
        return a.exists() and b.exists() and os.stat(a).st_dev == os.stat(b).st_dev
    except OSError:
        return False


def _try_reclaim_orphan_spool(entry: Path) -> int:
    """Reclaim an H3 spool directory only when its ownership lock proves no live owner holds it."""
    lock_file = entry / _SPOOL_LOCK_NAME
    if fcntl is None or not lock_file.is_file() or lock_file.is_symlink():
        return 0
    try:
        fd = os.open(str(lock_file), os.O_RDWR)
    except OSError:
        return 0
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if os.fstat(fd).st_ino != os.lstat(lock_file).st_ino:
                return 0
        except OSError:
            return 0
        size = _dir_size_bytes(entry)
        shutil.rmtree(entry, ignore_errors=True)
        return size
    finally:
        _release_spool_lock(fd)


def _available_disk_gib(
    tmp_dir: Path,
    active_spool: Path | None,
    *,
    offload_cache: Path = Path("/content/offload_cache"),
) -> tuple[float, float]:
    """Reclaim dead owned H3 spools / same-FS offload cache and credit active H3 spool.

    Returns ``(available_disk_gib, reclaimed_and_credited_gib)``.
    """
    reclaimed_bytes = 0
    uid = os.getuid() if hasattr(os, "getuid") else None
    active_resolved = active_spool.resolve() if active_spool is not None and active_spool.exists() else None
    try:
        for entry in tmp_dir.iterdir():
            if not entry.name.startswith("h3-groups-") or entry.is_symlink() or not entry.is_dir():
                continue
            try:
                if uid is not None and entry.stat().st_uid != uid:
                    continue
                if active_resolved is not None and entry.resolve() == active_resolved:
                    continue
            except OSError:
                continue
            reclaimed_bytes += _try_reclaim_orphan_spool(entry)
    except OSError:
        pass
    if offload_cache.exists() and not offload_cache.is_symlink() and offload_cache.is_dir():
        if _same_filesystem(tmp_dir, offload_cache):
            reclaimed_bytes += _dir_size_bytes(offload_cache)
            shutil.rmtree(offload_cache, ignore_errors=True)
    free_bytes = shutil.disk_usage(tmp_dir).free
    credited_bytes = 0
    if active_resolved is not None and _same_filesystem(tmp_dir, active_resolved):
        credited_bytes = _dir_size_bytes(active_resolved)
    gib = 1024 ** 3
    return (free_bytes + credited_bytes) / gib, (reclaimed_bytes + credited_bytes) / gib


def _other_model_cache_gib(tmp_dir: Path, repo: str, *, path_cls=Path) -> float:
    """Measure non-current model caches occupying the same filesystem as tmp_dir."""
    candidates: list[Path] = [
        path_cls("/content/models"),
        path_cls("/content/comfy_cache"),
        path_cls("/content/ComfyUI/models"),
    ]
    hub_root = Path(os.environ.get("HF_HUB_CACHE") or (Path.home() / ".cache" / "huggingface" / "hub"))
    current_dir = f"models--{repo.replace('/', '--')}"
    if hub_root.is_dir():
        try:
            for entry in hub_root.iterdir():
                if entry.name.startswith("models--") and entry.name != current_dir and entry.is_dir():
                    candidates.append(entry)
        except OSError:
            pass
    total = 0
    for path in candidates:
        if _same_filesystem(tmp_dir, path):
            total += _dir_size_bytes(path)
    return total / 1024 ** 3


def reclaim_host(torch):
    """Release only unused allocator pages at a model boundary on a persistent Linux VM."""
    gc.collect()
    empty = getattr(getattr(getattr(torch, "accelerator", None), "memory", None), "empty_host_cache", None)
    if empty is not None:
        empty()
    if Path("/proc/self/status").is_file():
        import ctypes
        trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if trim:
            trim(0)


class Attempt:
    def __init__(self, worker, job, trace, index, rejected, resolved, stage_limits):
        self.worker, self.job, self.trace = worker, job, trace
        self.index, self.rejected = index, rejected
        self.resolved = resolved
        self.stage_limits = stage_limits
        self.plan = None
        self.static_retry = False
        self.bucket = None
        self.checkpoint = self.previous_signature = None
        self.external_used = 0.0

    def check_shape(self, stage, rows):
        import torch
        axis = "enc" if stage == "text_encoder" else "den"
        self.resolved[axis] = rows
        p = self.plan
        counts = p["features"]
        free, total = torch.cuda.mem_get_info()
        external = max(0., (total - free - torch.cuda.memory_reserved()) / 1024 ** 3)
        lost = max(0., external - self.external_used)
        if rows <= counts[axis] and lost < .25:
            return
        new = dict(counts, **{axis: rows})
        prev = memory_planner.h3_activation(counts["enc"], counts["den"], p["placement"]["chunk"], p["capture"])
        next_ = memory_planner.h3_activation(new["enc"], new["den"], p["placement"]["chunk"], p["capture"])
        role, idx = ("encode", 0) if axis == "enc" else ("denoise", 1)
        if p["stage_upper_gib"][role] + next_[idx] - prev[idx] > p["resources"]["gpu"] - lost:
            raise ShapeReplan(f"{role} 的真实序列长度 {rows} 超出原计划余量")

    def prepare(self, refs, video, last, hf_token, loras):
        import torch
        cache = self.worker._CACHE
        repo = _resolve_repo(self.job, self.worker)
        prefix = f"video:h3:v2:{repo}:{self.job.get('workflow', 't2va')}:"
        if cache.get("pipe") is not None and not str(cache.get("key")).startswith(prefix):
            self.worker._clear_cache()
        with self.trace.stage("probe"):
            if cache.get("pipe") is None:
                reclaim_host(torch)
            shape = shape_for(self.job, refs, video, last)
            mode = self.job.get("offload_mode") or ("auto" if self.job.get("auto_offload", True) else "none")
            requested_precision = self.job.get("h3_precision", "bf16")
            if requested_precision == "bf16":
                backend = "none"
            else:
                if "h3_quant_backend" not in cache:
                    cache["h3_quant_backend"] = prepare_precision(requested_precision, self.trace)
                backend = cache["h3_quant_backend"]
            v = versions(torch, repo=repo)
            v["quant_backend"] = backend
            revision = getattr(self.worker, "_LOADED_REV", None)
            if not revision:
                modules = (self.worker, memory_planner, h3_execution, h3_telemetry)
                code = [Path(m.__file__).read_bytes() for m in modules] + [Path(__file__).read_bytes()]
                revision = hashlib.sha256(b"".join(code)).hexdigest()[:16]
            v["worker_revision"] = revision
            map_family = (repo, shape.workflow, v.get("checkpoint_revision"))
            verified_maps = cache.setdefault("h3_verified_maps", {}).setdefault(map_family, set())
            if "h3_bandwidth" not in cache:
                cache["h3_bandwidth"] = measure_h2d(torch)
            if "h3_compute" not in cache:
                cache["h3_compute"] = measure_compute(torch)
            if "h3_partial_ok" not in cache:
                try:
                    cache["h3_partial_ok"] = h3_execution.verify_block_swap(torch)
                except (RuntimeError, TypeError, ValueError) as exc:
                    cache["h3_partial_ok"] = False
                    self.trace.emit("capability", feature="partial_swap", supported=False, reason=type(exc).__name__)
            checkpoint, disk_file = checkpoint_files(shape.workflow, repo=repo)
            if "h3_disk" not in cache or (disk_file and cache["h3_disk"][1] == "prior"):
                cache["h3_disk"] = measure_disk(disk_file)
            snap = h3_telemetry.sample(torch)
            self.external_used = max(0., snap["gpu_total"] - snap["gpu_free"] - snap["reserved"])
            old = cache.get("plan") or {}
            self.checkpoint, self.previous_signature = checkpoint, old.get("signature")
            resident = old.get("placement", {}).get("encoder") == "resident"
            gpu, ram = memory_planner.available_memory(
                snap, gpu_weights=old.get("resident_weights", 0.) if resident else 0.,
                host_weights=min(cache.get("h3_cpu_credit", 0.), _anonymous()))
            if "ram" in self.stage_limits:
                ram = min(ram, self.stage_limits["ram"])
            self.trace.host_floor = max(1., min(4., ram * .02))
            tmp_dir = Path(tempfile.gettempdir())
            worker_path_cls = getattr(self.worker, "Path", None)
            path_cls = worker_path_cls or Path
            offload_cache = worker_path_cls("/content/offload_cache") if worker_path_cls is not None else _OFFLOAD_CACHE_DIR
            active_spool = getattr(cache.get("h3_layout"), "spool", None)
            disk_gib, offload_reclaim_gib = _available_disk_gib(
                tmp_dir, active_spool, offload_cache=offload_cache
            )
            if offload_reclaim_gib >= 0.5:
                print(
                    f"已感知/回收陈旧卸载缓存 {offload_reclaim_gib:.1f} GiB，当前可用落盘空间 {disk_gib:.1f} GiB",
                    flush=True,
                )
            hw = memory_planner.Resources(gpu, ram, disk_gib,
                                          **cache["h3_bandwidth"], disk_read=cache["h3_disk"][0], gemm_tflops=cache["h3_compute"][0],
                                          attention_tflops=cache["h3_compute"][1], mapped_origins=tuple(sorted(verified_maps)))
            features = shape.features()
            fingerprint = (v, shape.workflow, shape.width, shape.height, features["frames"],
                           round(gpu / 4), round(ram / 16),
                           round(features["enc"] / 256), round(features["den"] / 512),
                           [(x.get("repo_id"), x.get("revision"), x.get("weight_name"), x.get("scale")) for x in loras])
            self.step_bucket = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:20]
            self.bucket = self.step_bucket + "-" + str(shape.steps)
            local = cache.setdefault("h3_observations", [])
            records = [*self.job.get("_h3_history", []), *local]
            history, past_failures = h3_telemetry.calibration_for(records, self.bucket, old, checkpoint)
            step_samples = h3_telemetry.step_calibration(records, self.step_bucket, old, checkpoint)
            lora_key = tuple((x.get("repo_id"), x.get("revision"), x.get("weight_name")) for x in loras)
            sizes = cache.setdefault("h3_sizes", {}).setdefault((repo, shape.workflow, v.get("checkpoint_revision"), backend, lora_key), {})
            headers = {}
            if checkpoint == "ready" and disk_file is not None and not loras:
                profile_key = (map_family, v.get("diffusers_revision"), backend)
                profiles = cache.setdefault("h3_checkpoint_sizes", {})
                if profile_key not in profiles:
                    snapshot_root = disk_file.parent.parent
                    last_encoder_layer = _checkpoint_last_encoder_layer(snapshot_root)
                    profiles[profile_key] = h3_execution.checkpoint_profiles(
                        snapshot_root, shape.workflow, backend, last_encoder_layer)
                headers = profiles[profile_key]
            self.trace.emit("device", **v, h2d_gib_s=round(hw.h2d, 2), checkpoint=checkpoint,
                            disk_probe=cache["h3_disk"][1], bucket=self.bucket,
                            external_used=round(self.external_used, 3))
            failures = cache.setdefault("h3_failed", {}).setdefault(self.bucket, set()) | past_failures

            def select(precision_policy=requested_precision):
                return memory_planner.choose_plan(shape, hw, mode=mode, precision=precision_policy, cached=old,
                    measured=headers | sizes, has_lora=bool(loras), retry=0 if self.static_retry else self.index,
                    rejected=failures | self.rejected,
                    feedback=history, allow_partial=cache["h3_partial_ok"], resolved=self.resolved,
                    step_samples=step_samples, stage_limits={k: v for k, v in self.stage_limits.items() if k != "ram"})

            def raise_infeasible(exc: ValueError) -> None:
                bottlenecks = tuple(getattr(exc, "bottlenecks", ()))
                other_cache_gib = _other_model_cache_gib(tmp_dir, repo, path_cls=path_cls) if "disk" in bottlenecks else 0.0
                reason = str(exc)
                if "disk" in bottlenecks and other_cache_gib >= 0.5:
                    reason = f"{reason}；同分区另检测到其他模型缓存约 {other_cache_gib:.1f} GiB"
                self.trace.emit(
                    "infeasible",
                    bucket=self.bucket,
                    reason=reason,
                    bottlenecks=list(bottlenecks),
                    gpu_gib=round(hw.gpu, 2),
                    ram_gib=round(hw.ram, 2),
                    disk_gib=round(hw.disk, 2),
                    reclaimable_offload_gib=round(offload_reclaim_gib, 2),
                    other_cache_gib=round(other_cache_gib, 2),
                    workload=features,
                )
                if reason != str(exc):
                    raise memory_planner.InfeasiblePlanError(reason, bottlenecks=bottlenecks) from exc
                raise exc

            try:
                self.plan = select(requested_precision)
            except ValueError as exc:
                raise_infeasible(exc)
            plan = self.plan
            quality_key = plan["precision"]
            component_sizes = headers.get(quality_key, {})
            source = "checkpoint_headers" if component_sizes else "prior"
            if quality_key in sizes:
                component_sizes, source = sizes[quality_key], "loaded"
            # A kernel can disappear while weights are being loaded or converted.
            self.trace.emit("admission", bucket=self.bucket, step_bucket=self.step_bucket, signature=plan["signature"],
                            weight_source=source, component_gib=component_sizes,
                            checkpoint_profiles_gib=headers if requested_precision == "auto_int8" else None,
                            stage_gib=plan["stage_gib"], stage_upper_gib=plan["stage_upper_gib"],
                            ram_gib=round(plan["ram"], 3), disk_gib=round(plan["disk"], 3),
                            predicted_s=round(plan["seconds"], 3))
        with self.trace.stage("load"):
            den = "transformer_ref" if shape.workflow == "ref2va" else "transformer"
            reloaded_any = False
            for load_pass in range(2):
                identity = cache_key(shape.workflow, plan["precision"], v.get("checkpoint_revision"), repo=repo)
                disk_layout = "disk" in (old.get("placement", {}).get("encoder"), old.get("placement", {}).get("denoiser"))
                if disk_layout and old.get("disk_backing"):
                    disk_layout = "group_files" in old["disk_backing"].values()
                reload = (
                    load_pass > 0
                    or cache.get("key") != identity
                    or cache.get("pipe") is None
                    or (disk_layout and (old.get("signature") != plan["signature"] or cache.get("loras") != loras))
                )
                if not reload and old.get("signature") == plan["signature"] and cache.get("loras") == loras:
                    pipe = cache["pipe"]
                    plan["resident_weights"] = old.get("resident_weights", 0.)
                    cache["plan"] = plan
                    break

                owner = _PrepareOwner()
                warm_mutated = False
                pipe = None
                manager = None
                blocks = None
                previous = None
                try:
                    if reload:
                        reloaded_any = True
                        self.worker._clear_cache()
                        anon_before = _anonymous()
                        spool = owner.create_spool()
                        early = [k for k, role in (("text_encoder", "encoder"), (den, "denoiser"))
                                 if plan["placement"][role] == "disk"]
                        owner.early = list(early)
                        extra_repo = {"repo": repo} if repo != model_registry.DEFAULT_VIDEO_REPO else {}
                        pipe, manager = self.worker._read_h3_components(
                            shape.workflow, hf_token, plan["precision"], early,
                            spool, trim=True, quant_backend=backend, trace=self.trace, **extra_repo,
                        )
                        owner.pipe = pipe
                        owner.manager = manager
                        actual_rev = v.get("checkpoint_revision") or versions(torch, repo=repo).get("checkpoint_revision")
                        committed_key = cache_key(shape.workflow, plan["precision"], actual_rev, repo=repo)
                        cpu_credit = max(0., _anonymous() - anon_before)
                    else:
                        pipe = cache["pipe"]
                        manager = cache.get("manager")
                        committed_key = cache.get("key")
                        anon_before = cache.get("h3_anon_before")
                        cpu_credit = cache.get("h3_cpu_credit", 0.)
                        early = []
                        previous = cache.pop("h3_layout", None)
                        warm_mutated = True
                        if previous is not None:
                            with self.trace.cost("detach_old_layout"):
                                previous.close()

                    with self.trace.cost("adapters"):
                        self.worker._apply_loras(
                            getattr(pipe, den), loras, hf_token, safetensors_loader=h3_loras.load_safetensors,
                        )

                    parts = {k: h3_execution.parameter_bytes(getattr(pipe, k)) / 1024 ** 3
                             for k in ("text_encoder", den, "vae", "audio_vae")}
                    blocks = getattr(pipe, den).transformer_blocks
                    measured = dict(
                        text_encoder=parts["text_encoder"],
                        denoiser=parts[den],
                        vae=parts["vae"] + parts["audio_vae"],
                        block=max(h3_execution.parameter_bytes(b) for b in blocks) / 1024 ** 3,
                    )
                    sizes[plan["precision"]] = measured

                    # Refine once from real weights, with any already-spooled layout fixed.
                    if not early:
                        try:
                            plan = self.plan = select(plan["precision"])
                        except ValueError as exc:
                            if requested_precision == "auto_int8" and load_pass == 0:
                                try:
                                    fallback_plan = select(requested_precision)
                                except ValueError as exc2:
                                    raise_infeasible(exc2)
                                if fallback_plan["precision"] != plan["precision"]:
                                    # Never apply an INT8 placement to already-loaded BF16 weights.
                                    self.trace.emit(
                                        "replan",
                                        stage="load",
                                        reason="measured_weights_precision_change",
                                        from_precision=plan["precision"],
                                        to_precision=fallback_plan["precision"],
                                        signature=fallback_plan["signature"],
                                    )
                                    # Drop all strong local references before cleanup & reload so BF16
                                    # tensors are freed before INT8 weights begin loading.
                                    pipe = None
                                    manager = None
                                    blocks = None
                                    previous = None
                                    owner.cleanup(torch)
                                    if warm_mutated:
                                        self.worker._clear_cache()
                                    else:
                                        cache["loras"] = []
                                    gc.collect()
                                    if torch.cuda.is_available() and torch.cuda.is_initialized():
                                        try:
                                            torch.cuda.empty_cache()
                                        except RuntimeError:
                                            pass
                                    plan = self.plan = fallback_plan
                                    old = {}
                                    continue
                                plan = self.plan = fallback_plan
                            else:
                                raise_infeasible(exc)

                    spool_dir = owner.create_spool()
                    print(f"正在安装 H3 执行布局（{plan['signature']}）…", flush=True)
                    if hasattr(self.trace, "report_progress"):
                        self.trace.report_progress(substage="安装执行布局")
                    with self.trace.cost("install_layout"):
                        layout_kwargs = {"repo": repo} if repo != model_registry.DEFAULT_VIDEO_REPO else {}
                        layout = h3_execution.Layout(pipe, den, plan, spool_dir, early, **layout_kwargs)
                        owner.layout = layout
                    plan["resident_weights"] = sum(parts.values())
                    updates = dict(
                        key=committed_key,
                        pipe=pipe,
                        manager=manager,
                        plan=plan,
                        h3_layout=layout,
                        loras=list(loras),
                        h3_owner=True,
                    )
                    if anon_before is not None:
                        updates["h3_anon_before"] = anon_before
                        updates["h3_cpu_credit"] = cpu_credit
                    old_lock_fd = cache.pop("h3_spool_lock_fd", None)
                    if owner.spool_lock_fd is not None:
                        updates["h3_spool_lock_fd"] = owner.spool_lock_fd
                    cache.update(updates)
                    owner.committed = True
                    _release_spool_lock(old_lock_fd)
                    break
                except BaseException:
                    pipe = None
                    manager = None
                    blocks = None
                    previous = None
                    owner.cleanup(torch)
                    if warm_mutated:
                        self.worker._clear_cache()
                    elif reload:
                        cache["loras"] = []
                    raise

            # A warm layout can serve a different frame/step count. Refresh admission
            # limits even if the placement signature itself did not change.
            swap = cache["h3_layout"].swap
            if swap is not None:
                adaptive = mode == "auto" and not self.index and plan["features"]["evaluations"] >= 5
                swap.reserve_gib = plan["reserve"] if adaptive else None
                swap.peak_gib = plan["stage_gib"]["denoise"]
            plan["disk_backing"] = {}
            for name, role in (("text_encoder", "encoder"), (den, "denoiser")):
                if plan["placement"][role] == "disk":
                    target = pipe.text_encoder.model if role == "encoder" else getattr(pipe, name)
                    plan["disk_backing"][role] = getattr(target, "_h3_backing_kind", "group_files")
                    if plan["disk_backing"][role] == "checkpoint_mmap":
                        verified_maps.add(role)
            self.cache_state = "checkpoint" if reloaded_any else "weights"
            self.trace.shape_check = self.check_shape
            self.trace.emit("plan", bucket=self.bucket, step_bucket=self.step_bucket, cache=self.cache_state,
                            previous_signature=self.previous_signature,
                            signature=plan["signature"], candidates=plan["candidate_count"],
                            workload=plan["features"], stage_gib=plan["stage_gib"],
                            component_gib=sizes.get(plan["precision"], {}), disk_backing=plan["disk_backing"],
                            stage_upper_gib=plan["stage_upper_gib"], alternatives=plan["alternatives"],
                            rejection_reasons=plan["rejection_reasons"], observed_time_range_s=plan["observed_time_range_s"],
                            predicted_s=round(plan["seconds"], 3), ram_gib=round(plan["ram"], 3),
                            transfer_gib=round(plan["transfer_gib"], 3), costs=plan["time_s"],
                            prior=plan["estimate"], measured_step_terms=plan["measured_step_terms"], budget=plan["resources"])
            return pipe, plan


class ShapeReplan(RuntimeError):
    pass


def run(worker, job, token):
    try:
        return _run_attempts(worker, job, token)
    except (Exception, KeyboardInterrupt):
        worker._clear_cache()
        raise


def _run_attempts(worker, job, token):
    import torch
    root = uuid.uuid4().hex[:14]
    rejected = set()
    resolved = {}
    stage_limits = {}
    static_retry = False
    for idx in range(3):
        error = None
        with h3_telemetry.Trace(torch, f"{root}-{idx}") as trace:
            attempt = Attempt(worker, job, trace, idx, rejected, resolved, stage_limits)
            attempt.static_retry, static_retry = static_retry, False
            try:
                worker._run_video_job(job, token, attempt=attempt)
            except (torch.OutOfMemoryError, ShapeReplan, h3_telemetry.HostPressure) as exc:
                error = str(exc)
                is_oom = isinstance(exc, torch.OutOfMemoryError)
                host_pressure = isinstance(exc, h3_telemetry.HostPressure)
                swap = getattr(worker._CACHE.get("h3_layout"), "swap", None)
                # A speculative promotion may have consumed workspace. Do not blacklist
                # the admitted static plan until it also fails without any promotion.
                static_retry = (is_oom and idx == 0 and trace.last_failure == "denoise.denoise"
                                and getattr(swap, "active", False) and bool(swap.promoted or swap.growth))
                del swap  # Do not retain the previous CPU model across a retry.
                event = "host_pressure" if host_pressure else "replan"
                if is_oom:
                    event = "promotion_oom" if static_retry else "oom"
                trace.emit(event, stage=trace.last_failure, message=error[:350],
                           signature=attempt.plan and attempt.plan["signature"])
                traceback.clear_frames(exc.__traceback__)
            else:
                seconds = sum(v["seconds"] for k, v in trace.done.items() if k != "probe")
                if "h3_anon_before" in worker._CACHE:
                    logical = attempt.plan.get("resident_weights", 0.)
                    worker._CACHE["h3_cpu_credit"] = min(logical, max(0., _anonymous() - worker._CACHE["h3_anon_before"]))
                history = worker._CACHE["h3_observations"]
                swap = worker._CACHE["h3_layout"].swap
                overlap = (swap.timing or {}).get("overlap", 0.) if swap else 0.
                estimates = attempt.plan["stage_gib"]
                bias = h3_telemetry.positive_residuals({k: v["allocated"] for k, v in trace.done.items()}, estimates)
                history.append(dict(attempt=trace.attempt, bucket=attempt.bucket, signature=attempt.plan["signature"],
                                    cache=attempt.cache_state, seconds=seconds, excess=max(bias.values(), default=0.),
                                    excess_by_stage=bias, overlap=overlap,
                                    step_bucket=attempt.step_bucket, step_times=trace.step_times, step_total_s=trace.step_total_s,
                                    previous_signature=attempt.previous_signature, checkpoint=attempt.checkpoint,
                                    external_used=round(attempt.external_used, 3),
                                    external_contention=attempt.external_used >= h3_telemetry.EXTERNAL_CONTENTION_GIB,
                                    stage_seconds={k: v["seconds"] for k, v in trace.done.items()}))
                del history[:-48]
                return
            if error:
                trace.last_failure = trace.last_failure or "inference"
        if attempt.plan is None or job.get("offload_mode") == "none" or idx == 2:
            worker._clear_cache()
            kind = torch.OutOfMemoryError if is_oom else h3_telemetry.HostPressure if host_pressure else ShapeReplan
            raise kind(error)
        if not static_retry:
            rejected.add(attempt.plan["signature"])
        if host_pressure:
            stage_limits["ram"] = max(0., attempt.plan["ram"] - 2.)
        if is_oom and not static_retry:
            worker._CACHE["h3_failed"][attempt.bucket].add(attempt.plan["signature"])
            role = h3_telemetry.stage_role(trace.last_failure)
            memory_planner.reject_stage(rejected, stage_limits, attempt.plan["signature"], attempt.plan["stage_gib"],
                                        role, margin=max(1., .025 * attempt.plan["resources"]["gpu"]))
        worker._clear_cache()
        gc.collect()
        torch.cuda.empty_cache()
