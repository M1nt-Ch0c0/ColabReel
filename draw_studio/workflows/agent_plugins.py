"""Query host assistant plugin/skill inventory and provide private workflow-harness paths."""
from __future__ import annotations

import shutil
from pathlib import Path

TOOL = "studio_shot_timing"
LABEL = "镜头计时尺"


def profile_home(root):
    return Path(root).resolve() / "private" / "workflow-harness"


def private_dir(path: Path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def write_private(path: Path, text: str):
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as pending:
        temporary = Path(pending.name)
        try:
            pending.write(text)
            pending.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def prune_profiles(root):
    """Clean up legacy versioned profile directories left over from earlier versions."""
    legacy = profile_home(root) / "profiles"
    if legacy.is_dir():
        shutil.rmtree(legacy, ignore_errors=True)


def _compat_plugin() -> dict:
    return {
        "id": "colabreel",
        "name": "colabreel-dsh-plugin",
        "version": "1.0.0",
        "description": "ColabReel 助手端预设与内置技能插件",
        "tool": TOOL,
        "installed": True,
        "enabled": True,
    }


def inventory(root, dsh=None):
    from .agent_tools import TOOL_LABELS

    if dsh is not None:
        status = dsh.status(wait=False)
        return {
            "builtin_tools": TOOL_LABELS,
            "plugin": _compat_plugin(),
            "web_url": status.get("web_url"),
            "running": bool(status.get("running")),
            "preset": status.get("preset") or "colabreel",
            "plugins": status.get("plugins") or [],
            "skills": status.get("skills") or [],
        }
    return {
        "builtin_tools": TOOL_LABELS,
        "plugin": _compat_plugin(),
        "web_url": None,
        "running": False,
        "preset": "colabreel",
        "plugins": [],
        "skills": [],
    }
