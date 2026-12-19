"""Execution counterparts of the editable step definitions."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from ..execution_inputs import StepExecution
from . import exec_asset_input
from .image import exec_image_gen
from .prompt import exec_h3_prompt
from .script import exec_llm_script
from .stitch import exec_video_stitch
from .video import exec_video_gen
from .web import exec_web_asset_fetch

if TYPE_CHECKING:
    from ..engine import WorkflowEngine

EXECUTORS: dict[str, Callable[[WorkflowEngine, StepExecution], dict]] = {
    "asset_input": exec_asset_input,
    "llm_script": exec_llm_script,
    "web_asset_fetch": exec_web_asset_fetch,
    "image_gen": exec_image_gen,
    "h3_prompt": exec_h3_prompt,
    "video_gen": exec_video_gen,
    "video_stitch": exec_video_stitch,
}
