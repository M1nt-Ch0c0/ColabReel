"""Deterministic LoRA discovery, shared by preflight and flat remote bundles."""
from __future__ import annotations

from collections.abc import Iterable
import re

_TRAINING_STATE = re.compile(r"(?:^|[._-])(?:scheduler|optimizer|checkpoint)(?:[._0-9-]|$)", re.I)
_DEFAULT = "pytorch_lora_weights.safetensors"


def select_lora_weight_file(files: Iterable[str]) -> str:
    """Pick a default independently of list order. An empty result requires a user choice.

    This ranks file names only. Model compatibility is a separate evidence-based
    decision, and an explicitly selected path never goes through this filter.
    """
    def eligible(path: str) -> bool:
        if not isinstance(path, str) or not path.endswith(".safetensors"):
            return False
        # A valid adapter may be *inside* a checkpoint directory.
        return not _TRAINING_STATE.search(path.rsplit("/", 1)[-1])

    def priority(path: str) -> tuple[bool, int, str]:
        return path.rsplit("/", 1)[-1] != _DEFAULT, path.count("/"), path

    return min(filter(eligible, files), key=priority, default="")
