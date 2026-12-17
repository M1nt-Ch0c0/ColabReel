"""Private filesystem path helpers for the workflow harness."""
from __future__ import annotations

import shutil
from pathlib import Path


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


def write_private_bytes(path: Path, data: bytes):
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as pending:
        temporary = Path(pending.name)
        try:
            pending.write(data)
            pending.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def prune_profiles(root):
    """Clean up legacy versioned profile directories left over from earlier versions."""
    legacy = profile_home(root) / "profiles"
    if legacy.is_dir():
        shutil.rmtree(legacy, ignore_errors=True)
