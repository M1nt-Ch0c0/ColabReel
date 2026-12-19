"""Authoritative remote Colab worker module manifest, hashing, and reload harness."""
from __future__ import annotations

import hashlib
from pathlib import Path

from ..colab import WORKER_SCRIPT, worker_modules_for


def worker_modules(
    worker_path: Path,
    mode: str | None = None,
    engine: str = "diffusers",
    *, model: str | None = None,
) -> list[Path]:
    """Return the ordered list of helper modules to upload alongside colab_worker.py."""
    paths = worker_modules_for(mode, engine, model=model)
    if worker_path == WORKER_SCRIPT:
        return paths
    return [worker_path.with_name(p.name) for p in paths]


def all_worker_modules(worker_path: Path) -> list[Path]:
    """Return the deduplicated union of helper modules across all modes and engines."""
    return worker_modules(worker_path)


def worker_rev(worker_path: Path, modules: list[Path]) -> str:
    """Hash worker + helper module names and length-delimited bytes deterministically."""
    digest = hashlib.sha256()
    for path in (worker_path, *modules):
        name_bytes = path.name.encode("utf-8")
        data = path.read_bytes()
        digest.update(len(name_bytes).to_bytes(4, "big"))
        digest.update(name_bytes)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()[:12]


def build_runner_code(hf_token: str, rev: str, module_names: tuple[str, ...]) -> str:
    """Build remote kernel snippet that evicts old+new helper modules and updates _LOADED_REV after reload."""
    return (
        "import importlib.util, os, sys\n"
        f"os.environ['HF_TOKEN'] = {hf_token!r}\n"
        "if '/content' not in sys.path: sys.path.insert(0, '/content')\n"
        "import colab_worker\n"
        f"if getattr(colab_worker, '_LOADED_REV', None) != {rev!r}:\n"
        "    if colab_worker._CACHE.get('pipe') is not None: colab_worker._clear_cache()\n"
        "    for _key in tuple(colab_worker._CACHE):\n"
        "        if _key.startswith(('h3_', 'image_')): colab_worker._CACHE.pop(_key)\n"
        f"    _evict = set({module_names!r}) | set(getattr(colab_worker, '_LOADED_MODULES', ()))\n"
        "    for _part in _evict: sys.modules.pop(_part, None)\n"
        # Python accepts same-size timestamp bytecode even after a reload.
        # Invalidate only the current manifest's compiled files next to the upload.
        "    _bundle_dir = os.path.dirname(colab_worker.__file__)\n"
        f"    for _part in {('colab_worker', *module_names)!r}:\n"
        "        _source = os.path.join(_bundle_dir, _part + '.py')\n"
        "        try: os.unlink(importlib.util.cache_from_source(_source))\n"
        "        except FileNotFoundError: pass\n"
        "    importlib.invalidate_caches()\n"
        "    colab_worker = importlib.reload(colab_worker)\n"
        f"    colab_worker._LOADED_MODULES = {module_names!r}\n"
        f"    colab_worker._LOADED_REV = {rev!r}\n"
        "colab_worker.run_job('/content/job.json')\n"
    )
