"""Cache ownership, VRAM release, and host/GPU inspection helpers for the Colab worker.

Safe to import both as ``draw_studio.colab.worker_cache`` and as a flat ``worker_cache``
module under ``/content`` on Colab GPU kernels.
"""
from __future__ import annotations

import gc
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any


def clear_last_exception() -> None:
    """Clear traceback frames & IPython last-result refs that can pin CUDA tensors."""
    tb = getattr(sys, "last_traceback", None)
    if tb is not None:
        try:
            traceback.clear_frames(tb)
        except (RuntimeError, AttributeError):
            pass
    for attr in ("last_traceback", "last_value", "last_type", "last_exc"):
        if hasattr(sys, attr):
            try:
                setattr(sys, attr, None)
            except (AttributeError, TypeError):
                pass
    try:
        ip = sys.modules.get("IPython")
        get_ip = getattr(ip, "get_ipython", None) if ip is not None else None
        shell = get_ip() if callable(get_ip) else None
        if shell is not None:
            if hasattr(shell, "last_execution_result"):
                shell.last_execution_result = None
            ns = getattr(shell, "user_ns", None)
            if isinstance(ns, dict):
                for key in ("_", "__", "___", "_oh", "_dh"):
                    val = ns.get(key)
                    if isinstance(val, dict):
                        val.clear()
                    elif isinstance(val, list):
                        val.clear()
                    elif key in ns:
                        ns[key] = None
    except (AttributeError, RuntimeError, TypeError):
        pass


def iter_pipeline_modules(pipe: Any) -> dict[str, Any]:
    """Return {name: nn.Module} for any Diffusers DiffusionPipeline or ModularPipeline."""
    mods: dict[str, Any] = {}
    comps = getattr(pipe, "components", None)
    if isinstance(comps, dict):
        for name, comp in comps.items():
            if comp is not None and hasattr(comp, "parameters") and hasattr(comp, "to"):
                mods[str(name)] = comp
    if not mods:
        for name in (
            "transformer",
            "transformer_2",
            "unet",
            "text_encoder",
            "text_encoder_2",
            "text_encoder_3",
            "image_encoder",
            "vae",
            "audio_vae",
            "vocoder",
        ):
            comp = getattr(pipe, name, None)
            if comp is not None and hasattr(comp, "parameters") and hasattr(comp, "to"):
                mods[name] = comp
    return mods


def sys_ram_gb() -> tuple[float, float]:
    """Return (total_ram_gb, available_ram_gb) from Linux /proc/meminfo."""
    total = avail = 0.0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                total = int(line.split()[1]) / (1024.0 * 1024.0)
            elif line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError):
        pass
    return total, (avail or total)


def gpu_vram_gb() -> tuple[float, float]:
    """Return (total_vram_gb, free_vram_gb) for CUDA device 0."""
    import torch

    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    try:
        free, _ = torch.cuda.mem_get_info(0)
        return total, free / 1024**3
    except (RuntimeError, AttributeError):
        return total, total


def list_other_gpu_processes() -> list[tuple[int, str, str]]:
    """Return [(pid, name, used_memory)] for other processes using GPU compute."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    me = os.getpid()
    found: list[tuple[int, str, str]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid == me:
            continue
        found.append((pid, parts[1], parts[2]))
    return found


def clear_cache(worker: Any) -> None:
    """Release cached pipelines, hooks, and spools safely without re-allocating disk-backed H3 weights."""
    cache = worker._CACHE
    worker._clear_last_exception()
    layout = cache.pop("h3_layout", None)
    plan_obj = cache.get("plan")
    image_layout = plan_obj.pop("layout", None) if isinstance(plan_obj, dict) else None
    clear_reason = cache.pop("_clear_reason", None)
    stray_spool = cache.pop("h3_spool", None)
    spool_lock_fd = cache.pop("h3_spool_lock_fd", None)
    h3_owner_flag = bool(cache.pop("h3_owner", False))
    key_str = str(cache.get("key") or "")
    # Detect H3 v2 ownership explicitly (including partial preparation before Layout commit).
    discard_v2 = layout is not None or h3_owner_flag or key_str.startswith("video:h3:v2:")
    cache.pop("h3_cpu_credit", None)

    try:
        if layout is not None:
            try:
                layout.close(discard=True)
            except (RuntimeError, AttributeError, OSError) as exc:
                print(f"H3 执行环境释放异常（{type(exc).__name__}），清除整条管线", flush=True)
            del layout

        if image_layout is not None:
            try:
                image_layout.close(discard=True)
            except (RuntimeError, AttributeError, OSError) as exc:
                print(f"图像显存布局释放异常（{type(exc).__name__}），清除整条管线", flush=True)
            del image_layout

        try:
            import torch
        except ImportError:
            torch = None  # type: ignore[assignment]

        had_cached = (cache.get("pipe") is not None) or (cache.get("manager") is not None)
        if had_cached:
            print(clear_reason or "切换模型/工作流，释放旧显存…", flush=True)
            pipe = cache.get("pipe")
            manager = cache.get("manager")
            discard_image = (cache.get("plan") or {}).get("adapter") == "image_v2"
            cache["pipe"] = None
            cache["manager"] = None
            cache["plan"] = None
            cache["key"] = None
            cache["loras"] = []

            # A discarded H3 v2 or image_v2 layout has no external owners; invoking generic
            # hooks or moving disk-backed groups to CPU can re-allocate weights or fail.
            if pipe is not None and not discard_image and not discard_v2:
                maybe_free = getattr(pipe, "maybe_free_model_hooks", None)
                if callable(maybe_free):
                    try:
                        maybe_free()
                    except (RuntimeError, AttributeError):
                        pass
                remove_group_offloading = None
                if "diffusers" in sys.modules:
                    try:
                        from diffusers.hooks import remove_group_offloading
                    except (ImportError, ValueError, AttributeError, RuntimeError):
                        remove_group_offloading = None
                remove_hook_from_module = None
                if "accelerate" in sys.modules:
                    try:
                        from accelerate.hooks import remove_hook_from_module
                    except (ImportError, ValueError, AttributeError, RuntimeError):
                        remove_hook_from_module = None

                for mod in worker._iter_pipeline_modules(pipe).values():
                    if remove_group_offloading is not None:
                        try:
                            remove_group_offloading(mod, recursive=True)
                        except (RuntimeError, AttributeError, ValueError):
                            pass
                    if remove_hook_from_module is not None:
                        try:
                            remove_hook_from_module(mod, recurse=True)
                        except (RuntimeError, AttributeError, ValueError):
                            pass
                    try:
                        mod.to("cpu")
                    except (RuntimeError, AttributeError, TypeError):
                        pass
                comps = getattr(pipe, "components", None)
                if isinstance(comps, dict):
                    try:
                        comps.clear()
                    except (RuntimeError, TypeError):
                        pass
            elif pipe is not None:
                comps = getattr(pipe, "components", None)
                if isinstance(comps, dict):
                    try:
                        comps.clear()
                    except (RuntimeError, TypeError):
                        pass

            if manager is not None:
                for m_attr in ("disable_auto_cpu_offload", "remove_all"):
                    m_fn = getattr(manager, m_attr, None)
                    if callable(m_fn):
                        try:
                            m_fn()
                        except (RuntimeError, AttributeError):
                            pass
                m_comps = getattr(manager, "_components", None)
                if isinstance(m_comps, dict):
                    try:
                        m_comps.clear()
                    except (RuntimeError, TypeError):
                        pass

            pipe = None
            manager = None

        gc.collect()
        gc.collect()

        if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
            try:
                torch.cuda.synchronize()
            except RuntimeError:
                pass
            try:
                torch.cuda.empty_cache()
            except RuntimeError:
                pass
            try:
                torch.cuda.ipc_collect()
            except (RuntimeError, AttributeError):
                pass
            if had_cached:
                vram_total, vram_free = worker._gpu_vram_gb()
                print(f"旧模型显存已释放（当前空闲 VRAM {vram_free:.1f}/{vram_total:.1f}G）", flush=True)
    finally:
        if stray_spool is not None:
            shutil.rmtree(stray_spool, ignore_errors=True)
        if isinstance(spool_lock_fd, int):
            try:
                os.close(spool_lock_fd)
            except OSError:
                pass
        offload_root = worker.Path("/content/offload_cache")
        if offload_root.exists():
            shutil.rmtree(offload_root, ignore_errors=True)


def release_transient_vram(pipe: Any = None, plan: dict[str, Any] | None = None) -> None:
    """Release per-run activations/hooks and return cached CUDA allocations."""
    if pipe is not None and (plan or {}).get("mode") != "none":
        maybe_free = getattr(pipe, "maybe_free_model_hooks", None)
        if callable(maybe_free):
            try:
                maybe_free()
            except (RuntimeError, AttributeError):
                pass
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        try:
            torch.cuda.empty_cache()
        except RuntimeError:
            pass
        try:
            torch.cuda.ipc_collect()
        except (RuntimeError, AttributeError):
            pass
