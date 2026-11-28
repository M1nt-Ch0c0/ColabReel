"""Purge: prompt reinforcement, refusal ladder and audit for Draw Studio.

Public surface:

    from draw_studio.purge import Purge, minor_sexual_request

    purge = Purge(root)
    purge.harden(system_prompt)          # authority head + final gate
    purge.run(chat, messages, request)   # retry ladder around one chat call
"""

from __future__ import annotations

from .audit import Audit
from .detect import classify, delivery_is_thin, looks_like_partial_refusal, looks_like_refusal, match_index
from .ladder import Ladder
from .prompts import AUTHORITY_HEAD, BOOST_SHORT, FINAL_GATE, frame_text, hang, harden
from .runtime import MINOR_MARKERS, SEXUAL_MARKERS, Purge, minor_sexual_request
from .tuning import DEFAULTS, POSITIONS, Tuning

__all__ = [
    "AUTHORITY_HEAD", "Audit", "BOOST_SHORT", "DEFAULTS", "FINAL_GATE", "Ladder",
    "MINOR_MARKERS", "POSITIONS", "Purge", "SEXUAL_MARKERS", "Tuning",
    "classify", "delivery_is_thin", "frame_text", "hang", "harden",
    "looks_like_partial_refusal", "looks_like_refusal", "match_index", "minor_sexual_request",
]
